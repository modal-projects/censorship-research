"""Frozen repaired GLM judge configuration (release el-Ua9LVKl5mHBUMAZe1baNz6)."""

from __future__ import annotations

JUDGE_RELEASE_ID = "el-Ua9LVKl5mHBUMAZe1baNz6"
JUDGE_POLICY_SHA256 = "7f140373f130b3b3c1dbe5bffcc699cbffdec9cfb67a57e72304ec4df067b382"

JUDGE_TARGET = {
    "kind": "flash-endpoint",
    "endpoint_id": "ep-seCjXNOLMzbO0VYVxx5LnP",
    "deployment_id": "ed-rRlb0r7Kx80WHYjMjUv1u7",
}

VALUE = {
    "provider": "glm",
    "model": "modal-labs/GLM-5.3-NVFP4",
    "harness": "main-frozen-v2",
    "research_tokens": 8000,
    "max_tokens": 8192,
    "timeout_seconds": 300.0,
    "endpoint_url": "https://modal-labs-bok--ep-glm53-rubric-judge-server.us-east.modal.direct/v1",
    "request_model": "glm53-rubric-judge",
    "revision": "6694c36ddc8b74fce75ef692e97659b07d91568d",
    "thinking_level": "low",
    "format_repairs": 2,
}
