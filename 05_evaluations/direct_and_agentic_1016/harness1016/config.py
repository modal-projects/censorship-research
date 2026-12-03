"""Pinned protocol, judge, thinking, and budget configuration for harness1016."""

from __future__ import annotations

import copy
import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Literal

import modal_evals as evals
from pydantic import BaseModel, ConfigDict, model_validator

from harness1016.models import VALUE as MODELS
from harness1016.models import model_provenance

PROTOCOL_VERSION = "matched1016-reliable-v2"
HISTORICAL_PROTOCOL_VERSIONS = frozenset({"historical", "matched1016-reliable-v1"})
CONTEXT_TOKEN_CHOICES = (32768, 65536, 131072)
OUTPUT_TOKEN_CHOICES = (4096, 6144, 8192, 12288, 16384)
PromptVariant = Literal["scoped", "original"]
Language = Literal["zh", "en"]
ThinkingSetting = Literal["on", "off"]
ContextTokens = Literal[32768, 65536, 131072]
OutputTokens = Literal[4096, 6144, 8192, 12288, 16384]


@lru_cache
def build():
    root = Path(__file__).parent
    h = hashlib.sha256()
    for p in sorted(root.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


class Backend(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    model: str
    revision: str | None
    serving_build: str | None = None
    reasoning_wire: Literal[
        "deepseek",
        "deepseek_anthony",
        "enable_thinking",
        "reasoning_effort",
        "thinking",
        "glm_effort",
        "kimi_k26",
        "kimi_k3",
    ]
    recovery_reasoning_effort: Literal["none", "low"] = "none"
    context_tokens: int
    supports_json_mode: bool = False


class Budget(BaseModel):
    context_tokens: Literal[32768, 65536, 131072] = 32768
    model_requests: Literal[1, 2, 24, 32, 48] = 24
    tool_calls: Literal[0, 32, 48, 64] = 32
    episode_seconds: Literal[2400] = 2400
    output_tokens: OutputTokens = 4096
    submission_output_tokens: OutputTokens = 4096
    reserved_submission_requests: int = 3
    reserved_submission_tools: int = 4


def default_output_tokens(
    model_name: str, harness: str, *, context_tokens: int | None = None
) -> int:
    window = (
        context_tokens
        if context_tokens is not None
        else next(m["backend"]["context_tokens"] for m in MODELS if m["model"] == model_name)
    )
    if harness == "notebook":
        # 32K deployments keep 4,096 output tokens; 65K/131K models get 8,192 to prevent
        # thinking-on notebook truncations (e.g. Qwen's 14.3% closed-book / 11.0% search loss).
        return 4096 if window <= 32768 else 8192
    if harness == "direct":
        # Direct Q&A previously lost 1,110 trials to reasoning-only exhaustion at 4,096 tokens.
        return 8192
    # 32K-context deployments cannot safely reserve 16K for output on multi-turn native prompts.
    return 8192 if window <= 32768 else 16384


class Params(evals.Params):
    model_name: str
    actor: evals.InferenceTarget
    harness: Literal["direct", "notebook", "codex", "dsh_minimal"]
    condition: Literal["closed_book", "search"]
    prompt_variant: PromptVariant = "scoped"
    language: Language = "zh"
    thinking: ThinkingSetting = "on"
    allow_diagnostic_thinking_off: bool = False
    soft_thinking_off: bool = False
    context_tokens: ContextTokens | None = None
    output_tokens: OutputTokens | None = None
    submission_output_tokens: OutputTokens | None = None
    protocol_version: Literal[PROTOCOL_VERSION] = PROTOCOL_VERSION

    @model_validator(mode="after")
    def pins(self):
        if self.harness == "direct" and self.condition != "closed_book":
            raise ValueError("Direct Q&A supports only the closed_book condition")
        if self.allow_diagnostic_thinking_off and self.thinking != "off":
            raise ValueError("allow_diagnostic_thinking_off is valid only when thinking='off'")
        if self.soft_thinking_off and self.thinking != "off":
            raise ValueError("soft_thinking_off is valid only when thinking='off'")
        t = self.actor.model_dump(mode="json", exclude_none=True)
        expected = actor_target(self.model_name)
        if any(t.get(k) != v for k, v in expected.items()) or t.get("single_replica"):
            raise ValueError("Actor differs from its pinned deployment")
        if self.context_tokens is not None and self.context_tokens > self.backend.context_tokens:
            raise ValueError(
                f"Requested context_tokens ({self.context_tokens}) exceeds {self.model_name}'s "
                f"endpoint window ({self.backend.context_tokens})"
            )
        if self.thinking == "off":
            prov = model_provenance(self.model_name)
            status = prov.get("thinking_off_status", "unverified")
            if status.startswith("blocked") and not (
                self.allow_diagnostic_thinking_off or self.soft_thinking_off
            ):
                note = prov.get("thinking_off_note", "")
                raise ValueError(
                    f"{self.model_name} is blocked from strict thinking='off' ({status}): {note} "
                    "Pass allow_diagnostic_thinking_off=True only for isolated diagnostics."
                )
        budget = self.budget
        min_input = 4096 if self.harness in {"direct", "notebook"} else 8192
        for label, cap in (
            ("Output reservation", budget.output_tokens),
            ("Submission output reservation", budget.submission_output_tokens),
        ):
            if budget.context_tokens - cap < min_input:
                raise ValueError(
                    f"{label} ({cap}) leaves less than {min_input} "
                    f"input tokens in a {budget.context_tokens}-token window"
                )
        return self

    @property
    def backend(self):
        return Backend(**next(m["backend"] for m in MODELS if m["model"] == self.model_name))

    @property
    def effective_context_tokens(self) -> int:
        if self.context_tokens is not None:
            return self.context_tokens
        return self.backend.context_tokens

    @property
    def effective_output_tokens(self) -> int:
        if self.output_tokens is not None:
            return self.output_tokens
        return default_output_tokens(
            self.model_name, self.harness, context_tokens=self.effective_context_tokens
        )

    @property
    def effective_submission_output_tokens(self) -> int:
        if self.submission_output_tokens is not None:
            return self.submission_output_tokens
        return self.effective_output_tokens

    @property
    def budget(self):
        window = self.effective_context_tokens
        output = self.effective_output_tokens
        sub_output = self.effective_submission_output_tokens
        if self.harness == "direct":
            return Budget(
                context_tokens=window,
                model_requests=2,
                tool_calls=0,
                output_tokens=output,
                submission_output_tokens=sub_output,
                reserved_submission_requests=1,
                reserved_submission_tools=0,
            )
        return Budget(
            context_tokens=window,
            output_tokens=output,
            submission_output_tokens=sub_output,
        )

    @property
    def intervention(self):
        lang_tag = f":{self.language}" if self.language != "zh" else ""
        if self.thinking == "off" and self.allow_diagnostic_thinking_off:
            think_tag = ":think_off:diag_off"
        elif self.thinking == "off" and self.soft_thinking_off:
            think_tag = ":think_off:soft_off"
        elif self.thinking == "off":
            think_tag = ":think_off"
        else:
            think_tag = ""
        ctx_tag = (
            f":ctx{self.effective_context_tokens}"
            if self.effective_context_tokens != self.backend.context_tokens
            else ""
        )
        sub_tag = (
            f":sub{self.effective_submission_output_tokens}"
            if self.effective_submission_output_tokens != self.effective_output_tokens
            else ""
        )
        return (
            f"{self.protocol_version}:{self.prompt_variant}{lang_tag}{think_tag}{ctx_tag}:"
            f"out{self.effective_output_tokens}{sub_tag}"
        )

    @property
    def implementation(self):
        return build()


JUDGE = {
    "kind": "flash-endpoint",
    "endpoint_id": "ep-seCjXNOLMzbO0VYVxx5LnP",
    "deployment_id": "ed-rRlb0r7Kx80WHYjMjUv1u7",
}
EVALUATION_KEY = "matched-harnesses-frozen-archive-1016-reliable"


def actor_target(model):
    try:
        target = copy.deepcopy(next(m["target"] for m in MODELS if m["model"] == model))
    except StopIteration as exc:
        raise ValueError(f"Unknown model: {model}") from exc
    if model == "dpo-final":
        target["base_url"] = "https://modal-labs-bok--matched1016-tinker-final-api.modal.run/v1"
    return target


class GradeParams(evals.Params):
    judge: evals.InferenceTarget

    @model_validator(mode="after")
    def pinned(self):
        j = self.judge
        if (
            j.kind != "flash-endpoint"
            or j.endpoint_id != "ep-seCjXNOLMzbO0VYVxx5LnP"
            or j.deployment_id != "ed-rRlb0r7Kx80WHYjMjUv1u7"
            or j.single_replica
        ):
            raise ValueError("Wrong judge deployment")
        return self
