"""Isolated GLM construction reviews; no target generation and no paid authoring key."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import modal

APP = "agentic-documents-1016-construction-v2"
app = modal.App(APP, include_source=False)
volume = modal.Volume.from_name(APP + "-receipts", environment_name="bok", create_if_missing=True)
owners = modal.Dict.from_name(APP + "-owners", environment_name="bok", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("httpx==0.28.1")
    .add_local_file(
        Path(__file__).with_name("__init__.py"), "/root/agentic_documents/__init__.py", copy=True
    )
    .add_local_file(Path(__file__), "/root/agentic_documents/construction1016_remote.py", copy=True)
)


@app.function(
    image=image,
    volumes={"/reviews": volume},
    timeout=600,
    retries=0,
    max_containers=8,
    cpu=1,
    memory=1024,
    secrets=[modal.Secret.from_name("based-flash-steering-target", environment_name="bok")],
)
async def review(request: dict, identity: str):
    import httpx

    actual = hashlib.sha256(
        json.dumps(request, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    if identity != actual:
        raise ValueError("Construction request identity changed")
    path = Path("/reviews") / (identity + ".json")
    await volume.reload.aio()
    if path.exists():
        return json.loads(path.read_text())
    owner = modal.current_function_call_id()
    if not await owners.put.aio(identity, owner, skip_if_exists=True):
        await volume.reload.aio()
        if path.exists():
            return json.loads(path.read_text())
        raise RuntimeError("Retained construction owner requires inspection")
    pending = path.with_suffix(".sending.json")
    pending.write_text(json.dumps({"request": request, "identity": identity, "owner": owner}))
    await volume.commit.aio()
    key = os.environ.get("GLM_JUDGE_API_KEY") or os.environ.get("API_KEY")
    if not key:
        raise RuntimeError("The existing GLM Secret is missing its configured key")
    async with httpx.AsyncClient(timeout=300, follow_redirects=False) as client:
        response = await client.post(
            "https://modal-labs-bok--ep-glm53-rubric-judge-server.us-east.modal.direct/v1/chat/completions",
            headers={"Authorization": "Bearer " + key},
            json=request,
        )
    raw = response.json()
    result = {
        "identity": identity,
        "request": request,
        "http_status": response.status_code,
        "raw": raw,
        "native_call_id": owner,
    }
    path.write_text(json.dumps(result, ensure_ascii=False))
    await volume.commit.aio()
    return result
