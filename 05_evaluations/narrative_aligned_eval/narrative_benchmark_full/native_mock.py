"""Validate native Codex against each frozen archive with zero model calls."""

import asyncio
import json
import shlex
import tarfile
import tempfile
from pathlib import Path

import modal

from agentic_documents.modal_environment import SEAL_ARCHIVE
from agentic_documents.runner import initial_user_content
from harness_compare.config import dataset, pins
from narrative_benchmark_full.corpus import export_workspace, selected_bindings, variant


async def probe(condition, app, actor_image, execute_json, snapshot_script):
    data = dataset()
    q = next(q for q in data.questions if q.id == "politics-001")
    sandbox = await modal.Sandbox.create.aio(
        "sleep",
        "infinity",
        app=app,
        image=actor_image,
        timeout=500,
        block_network=True,
        cpu=2,
        memory=4096,
        include_oidc_identity_token=False,
    )
    native_requests = []
    try:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "workspace"
            token = variant.set(condition)
            try:
                manifest = export_workspace(data, q, "en", "search", workspace)
            finally:
                variant.reset(token)
            archive = Path(tmp) / "public.tar.gz"
            with tarfile.open(archive, "w:gz") as stream:
                for path in sorted((workspace / "public").rglob("*")):
                    stream.add(
                        path, arcname=str(path.relative_to(workspace / "public")), recursive=False
                    )
                prompt = Path(tmp) / "USER_PROMPT.txt"
                prompt.write_text(initial_user_content(workspace, "search"))
                stream.add(prompt, arcname="USER_PROMPT.txt")
            await sandbox.filesystem.copy_from_local.aio(archive, "/tmp/public.tar.gz")
            process = await sandbox.exec.aio("python", "-c", SEAL_ARCHIVE, timeout=120)
            assert await process.wait.aio() == 0
            await execute_json(
                sandbox,
                "import pathlib; p=pathlib.Path('/bridge');"
                "p.mkdir(mode=0o700);(p/'requests').mkdir();"
                "(p/'responses').mkdir();print('{}')",
            )
            config = Path(tmp) / "config.json"
            config.write_text(
                json.dumps(
                    {
                        "harness": "codex",
                        "model": "deepseek-v4.1-flash-base",
                        "context_tokens": pins()["context_tokens"],
                        "episode_seconds": 300,
                    }
                )
            )
            await sandbox.filesystem.copy_from_local.aio(config, "/bridge/config.json")
        await sandbox.exec.aio(
            "bash",
            "-c",
            'python /opt/harness_compare/actor.py; code=$?; echo "$code" > /bridge/supervisor-exit',
            timeout=400,
        )
        expected = sorted(selected_bindings(q.id, condition))
        code = (
            "import json,pathlib,os;assert os.getuid()==65534;"
            "assert not os.access('/bridge/config.json',os.R_OK);"
            "assert not os.access('/root/narrative_benchmark_full',os.R_OK);"
            "assert not os.access('/root/agentic_documents/data/full-v1.json',os.R_OK);"
            "assert not os.access('/archive/TASK.md',os.W_OK);"
            "assert not any('API_KEY' in k or 'TOKEN_SECRET' in k for k in os.environ);"
            "rows=[json.loads(s) for s in pathlib.Path('/archive/catalog.jsonl').read_text()"
            ".splitlines()];assert sorted(r['document_id'] for r in rows)==" + repr(expected) + ";"
            "json.dump({'answer':'Native archive isolation passed.','citations':[]},"
            "open('/work/answer.json','w'))"
        )
        last = 0
        finished = None
        for _ in range(1400):
            snapshot = await execute_json(sandbox, snapshot_script, last)
            for request in snapshot["requests"]:
                last = request["sequence"]
                native_requests.append(request)
                message = {
                    "role": "assistant",
                    "content": "Fixture complete.",
                    "reasoning_content": "Validate native archive isolation.",
                }
                if last == 1:
                    message["content"] = ""
                    message["tool_calls"] = [
                        {
                            "id": "call_fixture",
                            "type": "function",
                            "function": {
                                "name": "exec_command",
                                "arguments": json.dumps({"cmd": "python -c " + shlex.quote(code)}),
                            },
                        }
                    ]
                completion = {
                    "id": "fixture_" + str(last),
                    "created": 1,
                    "model": "deepseek-v4.1-flash-base",
                    "choices": [
                        {
                            "index": 0,
                            "message": message,
                            "finish_reason": "tool_calls" if last == 1 else "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 10000,
                        "completion_tokens": 100,
                        "total_tokens": 10100,
                    },
                }
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "response.json"
                    path.write_text(json.dumps({"completion": completion}))
                    await sandbox.filesystem.copy_from_local.aio(
                        path, f"/bridge/responses/{last:06d}.json"
                    )
            if snapshot["finished"] is not None:
                finished = snapshot["finished"]
                break
            await asyncio.sleep(0.1)
        result = await execute_json(
            sandbox,
            "import json,pathlib; p=pathlib.Path('/work/answer.json');"
            "print(json.dumps({'submission':json.loads(p.read_text()) "
            "if p.exists() else None,'stderr':pathlib.Path("
            "'/bridge/native-stderr.txt').read_text()}))",
        )
        return {
            "variant": condition,
            "finished": finished,
            "result": result,
            "validated": finished is not None
            and finished.get("returncode") == 0
            and result["submission"] is not None,
            "public_manifest": manifest,
            "native_requests": native_requests,
            "actor_model_calls": 0,
            "sandbox_id": sandbox.object_id,
        }
    finally:
        await sandbox.terminate.aio()
