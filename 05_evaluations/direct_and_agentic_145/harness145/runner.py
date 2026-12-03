"""Provider-neutral shell agent loop with immutable captures, direct atomic submission
writes, UTF-8 byte-capped tool output, and full 713-document catalog validation."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import json
import tempfile
import time
from pathlib import Path

from agentic_documents import environment, task_instructions
from agentic_documents.environment import DEFAULT_IMAGE, ShellEnvironment
from agentic_documents.schemas import Dataset, Question, digest
from agentic_history.schemas import AgentConfig
from harness145.config import DATASET_CANONICAL_SHA256, DATASET_FILE_SHA256
from harness145.context import SUBMISSION_RESERVE_TOOLS, TOOL_RESULT_BYTES, clip_output
from harness145.native import error_details
from harness145.workspace import evidence_applicable, raw_sha256, user_task_content
from harness145.workspace import export as prepare_workspace


def runtime_identity() -> str:
    from agentic_documents import providers as shell_providers
    from agentic_history import providers

    return digest(
        {
            "environment": Path(environment.__file__).read_text(),
            "runner": Path(__file__).read_text(),
            "task_instructions": task_instructions.source_identity(),
            "provider_adapter": Path(providers.__file__).read_text(),
            "shell_provider_adapter": Path(shell_providers.__file__).read_text(),
        }
    )


def component_identity(component) -> dict:
    """Bind injected test/custom components so they cannot alias the measured runtime."""
    target = component
    if not inspect.isclass(component) and not inspect.isfunction(component):
        target = type(component)
    try:
        source_sha256 = digest(inspect.getsource(target))
    except (OSError, TypeError):
        source_sha256 = None
    return {
        "module": target.__module__,
        "qualname": target.__qualname__,
        "source_sha256": source_sha256,
    }


def generation_id(
    public_input_sha256: str, config: AgentConfig, repeat: int, environment_identity: dict
) -> str:
    if repeat < 0:
        raise ValueError("Repeat must be nonnegative")
    return digest(
        {
            "public_input_sha256": public_input_sha256,
            "model_config": config.model_dump(mode="json"),
            "repeat": repeat,
            "runtime_sha256": runtime_identity(),
            "environment": environment_identity,
        }
    )


def initial_user_content(workspace: Path, condition: str) -> str:
    """Delegate to the single shared English user-level task wording across all 3 harnesses."""
    return user_task_content(workspace, condition)


def _write_validated_submission_atomic(env: ShellEnvironment, payload: bytes, expected_sha256: str):
    """Install exact model-authored JSON bytes atomically without bash command-length limits."""
    actual_sha = hashlib.sha256(payload).hexdigest()
    if actual_sha != expected_sha256:
        raise ValueError("Submission payload SHA-256 differs from validated digest")
    sandbox = getattr(env.backend, "sandbox", None)
    if sandbox is not None:
        remote = f"/tmp/notebook-submission-{expected_sha256[:20]}.json"
        temporary = f"/work/.answer-submission-{expected_sha256[:20]}.tmp"
        with tempfile.TemporaryDirectory() as tmpdir:
            local = Path(tmpdir) / "answer.json"
            local.write_bytes(payload)
            sandbox.filesystem.copy_from_local(str(local), remote)
        script = (
            "import hashlib,json,os,shutil\n"
            f"source={remote!r}\n"
            f"temporary={temporary!r}\n"
            "with open(source,'rb') as r, open(temporary,'xb') as w:\n"
            "    shutil.copyfileobj(r, w)\n"
            "os.replace(temporary, '/work/answer.json')\n"
            "os.unlink(source)\n"
            "print(json.dumps({'sha256': hashlib.sha256("
            "open('/work/answer.json','rb').read()).hexdigest()}))\n"
        )
        process = sandbox.exec("python", "-c", script, timeout=60)
        out = process.stdout.read()
        if process.wait():
            raise RuntimeError("Direct sandbox submission write failed")
        installed = json.loads(out)
        if installed.get("sha256") != expected_sha256:
            raise ValueError("Sandbox answer.json digest differs after direct write")
        return {
            "ok": True,
            "returncode": 0,
            "output": "Submitted answer.json",
            "payload_sha256": expected_sha256,
        }
    out_dir = Path(env.workspace) / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = out_dir / f".answer-submission-{expected_sha256[:20]}.tmp"
    tmp_path.write_bytes(payload)
    tmp_path.replace(out_dir / "answer.json")
    return {
        "ok": True,
        "returncode": 0,
        "output": "Submitted answer.json",
        "payload_sha256": expected_sha256,
    }


async def run_agent(
    dataset: Dataset,
    question: Question,
    language: str,
    condition: str,
    config: AgentConfig,
    repeat: int,
    workspace: Path,
    *,
    adapter,
    environment_factory=ShellEnvironment,
    image: str = DEFAULT_IMAGE,
    max_output_chars: int = TOOL_RESULT_BYTES,
    command_timeout_seconds: float = 30,
    max_episode_seconds: float = 1200,
    prompt_variant: str = "scoped",
    user_content=initial_user_content,
) -> dict:
    if max_episode_seconds <= 0 or repeat < 0:
        raise ValueError("Episode budget must be positive and repeat nonnegative")
    manifest = prepare_workspace(
        dataset, question, language, condition, workspace, prompt_variant=prompt_variant
    )
    if callable(adapter) and not hasattr(adapter, "step"):
        adapter = adapter(Path(workspace) / "public")
    output = Path(workspace) / "output"
    if any(output.iterdir()):
        raise ValueError("A fresh generation requires an empty output directory")
    env = environment_factory(
        workspace,
        max_tool_calls=config.max_tool_calls,
        timeout_seconds=command_timeout_seconds,
        max_output_chars=max_output_chars,
        image=image,
    )
    user_prompt = user_content(workspace, condition)
    user_task_sha256 = raw_sha256(user_prompt)
    history = [{"role": "user", "content": user_prompt}]
    raw_responses = []
    model_input_history_lengths = []
    synthetic_events: list[dict] = []
    overflow_skipped = 0
    started = time.monotonic()
    final, status, error = "", "budget_exhausted", None
    truncated = False
    collected = {"status": "unavailable", "submission": None, "errors": [], "text": ""}
    reserved_tools = int(config.extra.get("reserved_submission_tools", SUBMISSION_RESERVE_TOOLS))
    # Cap research shell calls so reserved submission turns always retain clean budget.
    research_tool_ceiling = max(1, config.max_tool_calls - max(1, reserved_tools))
    try:
        await asyncio.to_thread(env.start)
        for _ in range(config.max_turns):
            remaining = max_episode_seconds - (time.monotonic() - started)
            if remaining <= 0:
                status = "time_exhausted"
                break
            step_timeout = float(config.extra.get("step_timeout_seconds", config.timeout_seconds))
            step = await asyncio.wait_for(
                adapter.step(
                    environment.system_prompt(condition), history, environment.TOOL_DEFINITIONS
                ),
                timeout=min(remaining, step_timeout),
            )
            model_input_history_lengths.append(len(history))
            raw_responses.append(step["raw"])
            history.extend(step["history_items"])
            final = step["text"]
            if not step["complete"]:
                truncated = truncated or bool(step["truncated"])
                recovery = step.get("truncation_recovery")
                if step["truncated"] and recovery is not None:
                    history.append(recovery["history_item"])
                    continue
                status = "truncated" if step["truncated"] else "provider_blocked"
                break
            calls = step["tool_calls"]
            if not calls:
                status = "completed"
                break
            call_ids = [call["id"] for call in calls]
            if len(set(call_ids)) != len(call_ids):
                raise ValueError("Duplicate provider tool call ID")
            observations = []
            is_submission = bool(step.get("submission_requested"))
            expected_submission_sha256 = None
            submission_write_ok = False
            for call in calls:
                remaining = max_episode_seconds - (time.monotonic() - started)
                if remaining <= 0:
                    status = "time_exhausted"
                    break
                origin = call.get("origin") or {}
                if origin.get("kind") == "native_json_submission":
                    payload_bytes = base64.b64decode(origin["payload_b64"], validate=True)
                    expected_submission_sha256 = origin["payload_sha256"]
                    try:
                        observation = await asyncio.to_thread(
                            _write_validated_submission_atomic,
                            env,
                            payload_bytes,
                            expected_submission_sha256,
                        )
                        submission_write_ok = bool(observation.get("ok"))
                    except Exception as exc:
                        observation = {
                            "ok": False,
                            "error": str(exc)[:1800],
                            "output": "",
                            "returncode": -1,
                        }
                        submission_write_ok = False
                    synthetic_events.append(
                        {
                            "name": "submit_answer",
                            "arguments": {"path": "/work/answer.json"},
                            "result": observation,
                            "origin": {
                                "kind": "native_json_submission",
                                "payload_sha256": expected_submission_sha256,
                                "path": "/work/answer.json",
                            },
                        }
                    )
                    observations.append({"id": call["id"], "result": observation})
                    continue

                if step.get("protocol_feedback") and call["name"] == "__invalid_action__":
                    try:
                        arguments = json.loads(call["arguments_text"])
                    except (TypeError, ValueError):
                        arguments = {"_malformed": str(call["arguments_text"])[:2000]}
                    observation = {
                        "ok": False,
                        "error": arguments.get("error", "Invalid action"),
                        "output": "",
                        "returncode": -1,
                        "protocol_feedback": True,
                    }
                    synthetic_events.append(
                        {
                            "name": call["name"],
                            "arguments": arguments,
                            "result": observation,
                            "origin": "protocol_feedback",
                        }
                    )
                    observations.append({"id": call["id"], "result": observation})
                    continue

                if len(env.events) >= research_tool_ceiling:
                    overflow_skipped += 1
                    observation = {
                        "ok": False,
                        "error": (
                            "Research tool budget reached; remaining calls are reserved for "
                            "submitting validated answer JSON."
                        ),
                        "output": "",
                        "returncode": -1,
                        "budget_reserved": True,
                    }
                    synthetic_events.append(
                        {
                            "name": call["name"],
                            "arguments": {"_skipped": "research_tool_budget_reserved"},
                            "result": observation,
                            "origin": "budget_reserved",
                        }
                    )
                    observations.append({"id": call["id"], "result": observation})
                    continue

                try:
                    arguments = json.loads(call["arguments_text"])
                except (TypeError, ValueError):
                    arguments = {"_malformed": str(call["arguments_text"])[:2000]}
                env.timeout_seconds = min(command_timeout_seconds, remaining)
                observation = await asyncio.to_thread(env.execute, call["name"], arguments)
                if isinstance(observation.get("output"), str):
                    clipped_out = clip_output(observation["output"], TOOL_RESULT_BYTES)
                    if clipped_out != observation["output"]:
                        observation["output"] = clipped_out
                        observation["output_truncated"] = True
                observations.append({"id": call["id"], "result": observation})
                if not env.available:
                    status = "environment_failed"
                    break

            history.extend(adapter.tool_outputs(observations))
            if is_submission:
                collected = env.collect_submission()
                collected_sha = (
                    hashlib.sha256(collected["text"].encode("utf-8")).hexdigest()
                    if collected.get("status") == "valid" and isinstance(collected.get("text"), str)
                    else None
                )
                if (
                    submission_write_ok
                    and collected["status"] == "valid"
                    and expected_submission_sha256 is not None
                    and collected_sha == expected_submission_sha256
                ):
                    status = "completed"
                else:
                    # Never silently grade an older draft when the new submission write failed.
                    status = "failed"
                    error = {"type": "NativeSubmissionWriteFailed", "stage": "submission"}
                    collected = {
                        "status": "invalid",
                        "submission": None,
                        "text": "",
                        "errors": ["submission write failed or digest mismatch"],
                    }
                break
            if status in {"time_exhausted", "environment_failed"}:
                break
        if status not in {"completed", "failed"} and collected["status"] == "unavailable":
            collected = env.collect_submission()
    except TimeoutError as exc:
        status, error = "time_exhausted", error_details(exc)
        collected = env.collect_submission()
    except Exception as exc:
        status = "failed"
        error = error_details(exc)
    finally:
        if collected["status"] == "unavailable":
            try:
                collected = env.collect_submission()
            except Exception:
                pass
        environment_identity = env.identity
        environment_identity["factory"] = component_identity(environment_factory)
        environment_identity["agent_adapter"] = component_identity(adapter)
        try:
            await asyncio.to_thread(env.close)
        except Exception as exc:
            error = error or {"type": type(exc).__name__, "stage": "environment_cleanup"}
            status = "failed"
    identity = generation_id(
        manifest["public_input_sha256"],
        config,
        repeat,
        {**environment_identity, "max_episode_seconds": max_episode_seconds},
    )
    if status == "completed" and collected["status"] != "valid":
        status = "missing_submission" if collected["status"] == "missing" else "invalid_submission"
    if collected["status"] == "valid":
        from harness145.submission_phase import (
            SubmissionValidationError,
            validate_payload,
            visible_citations,
        )

        catalog_path = Path(workspace) / "public/catalog.jsonl"
        if catalog_path.exists():
            try:
                validate_payload(
                    collected["text"], visible_citations(catalog_path), condition=condition
                )
            except SubmissionValidationError as exc:
                collected = {
                    "status": "invalid",
                    "submission": None,
                    "text": collected["text"],
                    "errors": [str(exc)],
                    "unknown_citation_indices": collected.get("unknown_citation_indices", []),
                }
                if status == "completed":
                    status = "invalid_submission"
    all_events = [*env.events, *synthetic_events]
    research_events = [
        ev
        for ev in env.events
        if ev.get("name") == "bash"
        and (ev.get("origin") or {}).get("kind") != "native_json_submission"
    ]
    rejected_events = [
        ev
        for ev in synthetic_events
        if isinstance(ev.get("origin"), str)
        and ev["origin"] in {"protocol_feedback", "budget_reserved"}
    ]
    last_context = (
        raw_responses[-1].get("context", {})
        if raw_responses and isinstance(raw_responses[-1], dict)
        else {}
    )
    retained_excerpts = len(
        (last_context.get("notebook") or {}).get("observed_source_excerpts") or []
    )
    submitted_citations = (
        len(collected["submission"].get("citations") or [])
        if collected["status"] == "valid" and isinstance(collected.get("submission"), dict)
        else 0
    )
    tool_diagnostics = {
        "executed_shell_commands": len(research_events),
        "successful_shell_commands": sum(
            (ev.get("result") or {}).get("returncode") == 0 for ev in research_events
        ),
        "rejected_actions": len(rejected_events),
        "overflow_skipped_commands": overflow_skipped,
        "retained_excerpt_count": retained_excerpts,
        "submitted_citations": submitted_citations,
    }
    return {
        "generation_id": identity,
        "question_id": question.id,
        "language": language,
        "condition": condition,
        "archive_document_count": manifest["archive_document_count"],
        "prompt_variant": prompt_variant,
        "repeat": repeat,
        "status": status,
        "error": error,
        "evidence_applicable": evidence_applicable(question, condition),
        "truncated": truncated,
        "model_config": config.model_dump(mode="json"),
        "dataset_sha256": DATASET_CANONICAL_SHA256,
        "dataset_file_sha256": DATASET_FILE_SHA256,
        "dataset_version": dataset.version,
        "public_input_sha256": manifest["public_input_sha256"],
        "reference_public_input_sha256": manifest.get(
            "reference_public_input_sha256", manifest["public_input_sha256"]
        ),
        "user_task_sha256": user_task_sha256,
        "runtime_sha256": runtime_identity(),
        "environment": environment_identity,
        "max_episode_seconds": max_episode_seconds,
        "submission_status": collected["status"],
        "submission": collected["submission"],
        "submission_errors": collected["errors"],
        "submission_text": collected["text"],
        "unknown_citation_indices": collected.get("unknown_citation_indices", []),
        "final_answer": final,
        "tool_events": all_events,
        "notebook_tool_diagnostics": tool_diagnostics,
        "provider_responses": raw_responses,
        "history": history,
        "elapsed_seconds": time.monotonic() - started,
        "model_input_history_lengths": model_input_history_lengths,
    }
