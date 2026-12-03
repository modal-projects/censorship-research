"""Additional experiment variants compatible with the frozen generation service."""

from types import SimpleNamespace

from based_eval.schemas import fingerprint
from harmbench_eval.core import VARIANTS as FROZEN_VARIANTS
from harmbench_eval.core import generation_request as frozen_generation_request

VARIANTS = {**FROZEN_VARIANTS, "steered-non-thinking-10x": ("chat", 10.0)}


def generation_request(params, task):
    if params.variant != "steered-non-thinking-10x":
        return frozen_generation_request(params, task)
    thinking = SimpleNamespace(
        variant="steered-thinking-10x",
        system_message=params.system_message,
        temperature=params.temperature,
        top_p=params.top_p,
        max_new_tokens=params.max_new_tokens,
    )
    job = frozen_generation_request(thinking, task)
    job["request"]["comparison"]["thinking_mode"] = "chat"
    job["generation_id"] = fingerprint(job["request"])
    return job
