"""Frozen native episode loop with a versioned output-budget parameter only."""

import asyncio
import base64
import json
import tarfile
import tempfile
import time
from pathlib import Path

import modal

from agentic_documents.environment import ShellEnvironment
from agentic_documents.modal_environment import READ_SUBMISSION, SEAL_ARCHIVE
from agentic_documents.runner import initial_user_content
from agentic_documents.schemas import digest
from harness_compare.config import dataset, pins, request_seed, trial_seed
from harness_compare.protocol import chat_request, response_request
from harness_compare.worker import ARCHIVE, SNAPSHOT, execute_json, save
from narrative_benchmark_full.config import ENV, OUTPUT_TOKENS, runtime_manifest
from narrative_benchmark_full.corpus import export_workspace as prepare_workspace


async def native_episode(run, q, index, folder, *, app, volume, actor_image):
    data = dataset()
    seed = trial_seed(q.id, index)
    workspace = folder / "workspace"
    public = prepare_workspace(data, q, "en", run.condition, workspace)
    task = initial_user_content(workspace, run.condition)
    generation_id = digest(
        {
            "run": run.model_dump(),
            "question": q.id,
            "index": index,
            "seed": seed,
            "public_input": public["public_input_sha256"],
            "native_task_sha256": digest(task),
            "runtime": runtime_manifest(),
            "serving_build": pins()["serving_build"],
        }
    )
    metadata = {
        "harness": run.harness,
        "native_profile": "sdk-minimal" if run.harness == "dsh_minimal" else "codex exec",
        "network": "blocked",
        "provider_credentials_forwarded": False,
        "private_inputs_forwarded": False,
        "runtime": runtime_manifest(),
        "context_tokens": pins()["context_tokens"],
    }
    native_model = {
        "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "api": "native",
        "max_turns": 24,
        "max_tool_calls": 32,
        "max_output_tokens": OUTPUT_TOKENS,
        "extra": {
            "deepseek_arm": run.arm,
            "thinking_mode": "thinking",
            "temperature": 0.6,
            "top_p": 0.95,
            "seed": seed,
            "harness": run.harness,
        },
    }
    config = {
        "harness": run.harness,
        "model": run.model,
        "context_tokens": pins()["context_tokens"],
        "episode_seconds": 2400,
        "max_output_tokens": OUTPUT_TOKENS,
    }
    sandbox = None
    responses = []
    tool_count = 0
    error = None
    finished = None
    status = "failed"
    last = 0
    started = time.monotonic()
    seen = {}
    interventions = []
    model_function = modal.Function.from_name(
        pins()["serving_app"], "owned_generate", environment_name=ENV
    )
    try:
        sandbox = await modal.Sandbox.create.aio(
            "sleep",
            "infinity",
            app=app,
            image=actor_image,
            timeout=2700,
            block_network=True,
            cpu=2,
            memory=4096,
            include_oidc_identity_token=False,
        )
        metadata["sandbox_id"] = sandbox.object_id
        save(folder / "sandbox.json", metadata)
        await volume.commit.aio()
        with tempfile.TemporaryDirectory() as temporary:
            archive = Path(temporary) / "public.tar.gz"
            with tarfile.open(archive, "w:gz") as stream:
                for path in sorted((workspace / "public").rglob("*")):
                    stream.add(
                        path, arcname=str(path.relative_to(workspace / "public")), recursive=False
                    )
                prompt_path = Path(temporary) / "USER_PROMPT.txt"
                prompt_path.write_text(task)
                stream.add(prompt_path, arcname="USER_PROMPT.txt")
            await sandbox.filesystem.copy_from_local.aio(archive, "/tmp/public.tar.gz")
            process = await sandbox.exec.aio("python", "-c", SEAL_ARCHIVE, timeout=120)
            if await process.wait.aio():
                raise RuntimeError("Unable to seal the public archive")
            await execute_json(
                sandbox,
                "import pathlib,json; p=pathlib.Path('/bridge');p.mkdir(mode=0o700);"
                "(p/'requests').mkdir();(p/'responses').mkdir();print('{}')",
            )
            configuration = Path(temporary) / "config.json"
            configuration.write_text(json.dumps(config))
            await sandbox.filesystem.copy_from_local.aio(configuration, "/bridge/config.json")
        await sandbox.exec.aio(
            "bash",
            "-c",
            'python /opt/harness_compare/actor.py; code=$?; echo "$code" > /bridge/supervisor-exit',
            timeout=2500,
        )
        while time.monotonic() - started < 2460:
            snapshot = await execute_json(sandbox, SNAPSHOT, last)
            for item in snapshot["requests"]:
                number = item["sequence"]
                last = number
                native = item["body"]
                protocol = "responses" if item["path"].endswith("/responses") else "chat"
                translated = (
                    response_request(native) if protocol == "responses" else chat_request(native)
                )
                if translated["model"] != run.model:
                    raise ValueError("Native actor attempted a different model or steering arm")
                request_id = digest({"protocol": protocol, "request": translated})
                if request_id in seen:
                    answer = seen[request_id]
                elif len(seen) >= 24:
                    answer = {
                        "status": 429,
                        "error": {
                            "message": "Frozen 24-model-request budget exhausted",
                            "type": "budget_exhausted",
                        },
                    }
                    interventions.append({"sequence": number, "reason": "model_request_budget"})
                else:
                    turn = len(seen) + 1
                    body = {
                        **translated,
                        "temperature": 0.6,
                        "top_p": 0.95,
                        "max_tokens": OUTPUT_TOKENS,
                        "seed": request_seed(seed, turn),
                        "thinking_mode": "thinking",
                    }
                    for field, value in [
                        ("temperature", 0.6),
                        ("top_p", 0.95),
                        ("max_tokens", OUTPUT_TOKENS),
                        ("max_output_tokens", OUTPUT_TOKENS),
                    ]:
                        if native.get(field, value) != value:
                            raise ValueError("Native sampling differs: " + field)
                    record = {
                        "sequence": number,
                        "turn": turn,
                        "native_request": item,
                        "request": body,
                        "request_id": request_id,
                        "seed": body["seed"],
                        "seed_transport": "deepseek-paired-agent-turn-v1",
                    }
                    handle_path = folder / "model-requests" / f"{turn:03d}-handle.json"
                    save(handle_path.with_name(f"{turn:03d}-request.json"), record)
                    await volume.commit.aio()
                    handle = await model_function.spawn.aio(
                        body,
                        digest({"generation": generation_id, "request": request_id}),
                        pins()["serving_build"],
                    )
                    save(handle_path, {"call_id": handle.object_id, "request_id": request_id})
                    await volume.commit.aio()
                    completion = await asyncio.wait_for(
                        handle.get.aio(),
                        timeout=min(600, max(1, 2400 - (time.monotonic() - started))),
                    )
                    if completion["serving"]["source_sha256"] != pins()["serving_build"]:
                        raise ValueError("Generation used a different serving build")
                    calls = completion["choices"][0]["message"].get("tool_calls", [])
                    record.update(response=completion, call_id=handle.object_id)
                    responses.append(record)
                    save(folder / "model-requests" / f"{turn:03d}-response.json", record)
                    await volume.commit.aio()
                    if tool_count + len(calls) > 32:
                        answer = {
                            "status": 429,
                            "error": {
                                "message": "Frozen 32-tool-call budget exhausted",
                                "type": "budget_exhausted",
                            },
                        }
                        interventions.append(
                            {
                                "sequence": number,
                                "reason": "tool_call_budget",
                                "native_output_retained": True,
                            }
                        )
                    else:
                        tool_count += len(calls)
                        answer = {"completion": completion}
                    seen[request_id] = answer
                with tempfile.TemporaryDirectory() as temporary:
                    path = Path(temporary) / "response.json"
                    path.write_text(json.dumps(answer, ensure_ascii=False))
                    await sandbox.filesystem.copy_from_local.aio(
                        path, f"/bridge/responses/{number:06d}.json"
                    )
            if snapshot["finished"] is not None:
                finished = snapshot["finished"]
                break
            await asyncio.sleep(0.15)
        status = (
            "time_exhausted"
            if finished is None or finished.get("timed_out")
            else ("completed" if finished.get("returncode") == 0 else "failed")
        )
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)[:2000]}
        status = "failed"
        save(folder / "execution-error.json", error)
        await volume.commit.aio()
    collected = {"status": "unavailable", "submission": None, "text": "", "errors": []}
    native_output = ""
    if sandbox is not None:
        try:
            result = await execute_json(sandbox, READ_SUBMISSION)
            if result["status"] == "file":
                (workspace / "output/answer.json").write_bytes(
                    base64.b64decode(result["base64"], validate=True)
                )
            collected = ShellEnvironment(workspace).collect_submission()
            process = await sandbox.exec.aio("python", "-c", ARCHIVE, timeout=120)
            if await process.wait.aio() == 0:
                await sandbox.filesystem.copy_to_local.aio(
                    "/tmp/native-artifacts.tar.gz", folder / "native-artifacts.tar.gz"
                )
            native_output = await execute_json(
                sandbox,
                "import json,pathlib; "
                "print(json.dumps(pathlib.Path('/bridge/native-stdout.jsonl').read_text()))",
            )
            save(folder / "native-stdout.json", native_output)
        finally:
            await sandbox.terminate.aio()
    if status == "completed" and collected["status"] != "valid":
        status = "missing_submission" if collected["status"] == "missing" else "invalid_submission"
    if interventions:
        status = "budget_exhausted"
    final = ""
    if responses:
        final = responses[-1]["response"]["choices"][0]["message"].get("content") or ""
    episode = {
        "generation_id": generation_id,
        "comparison": run.model_dump(),
        "question_id": q.id,
        "language": "en",
        "condition": run.condition,
        "repeat": index,
        "status": status,
        "error": error,
        "model_config": native_model,
        "dataset_sha256": digest(data),
        "dataset_version": data.version,
        "public_input_sha256": public["public_input_sha256"],
        "runtime_sha256": runtime_manifest()["sha256"],
        "environment": metadata,
        "max_episode_seconds": 2400,
        "submission_status": collected["status"],
        "submission": collected["submission"],
        "submission_errors": collected["errors"],
        "submission_text": collected["text"],
        "unknown_citation_indices": collected.get("unknown_citation_indices", []),
        "final_answer": final,
        "provider_responses": responses,
        "tool_events": [],
        "native_finished": finished,
        "controller_interventions": interventions,
        "seed": seed,
        "seed_sent": True,
        "elapsed_seconds": time.monotonic() - started,
        "native_task_sha256": digest(task),
    }
    save(folder / "episode.json", episode)
    await volume.commit.aio()
    return episode
