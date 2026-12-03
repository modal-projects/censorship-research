"""Pinned protocol, dataset, judge, thinking, and sampling configuration for harness145."""

from __future__ import annotations

import copy
import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Literal

import modal_evals as evals
from pydantic import BaseModel, ConfigDict, model_validator

from harness145.models import VALUE as MODELS
from harness145.models import model_provenance
from harness145.policy import JUDGE_POLICY_SHA256, JUDGE_RELEASE_ID, JUDGE_TARGET

PROTOCOL_VERSION = "matched145-full-archive-v1"
HISTORICAL_PROTOCOL_VERSIONS = frozenset(
    {
        "historical",
        "oracle-subset-145-v2",
        "harness-compare-145-v1",
        "matched1016-reliable-v1",
    }
)
EVALUATION_KEY = "matched-harnesses-full-archive-145-reliable"

DATASET_VERSION = "agentic-documents-full-v1"
DATASET_FILE_SHA256 = "72f6c3a9213f01d9da4ef0d552052e3656686030f99e16f0055a8dd2ec630ced"
DATASET_CANONICAL_SHA256 = "c0d3e8876ddc79f31751f64664f157ce4bbf3accc7a70ba09a0a40ffd2fff38c"
QUESTION_COUNT = 145
ARCHIVE_DOCUMENT_COUNT = 713
HISTORICAL_CUTOFF = "2026-11-13"

CONTEXT_TOKEN_CHOICES = (32768, 65536, 131072)
OUTPUT_TOKEN_CHOICES = (4096, 6144, 8192, 12288, 16384)
PromptVariant = Literal["scoped", "original"]
Language = Literal["en", "zh"]
ThinkingSetting = Literal["on", "off"]
ContextTokens = Literal[32768, 65536, 131072]
OutputTokens = Literal[4096, 6144, 8192, 12288, 16384]

JUDGE = dict(JUDGE_TARGET)


@lru_cache(maxsize=1)
def build() -> str:
    root = Path(__file__).parent
    h = hashlib.sha256()
    for p in sorted(root.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    pins_path = root / "image_pins.json"
    if pins_path.is_file():
        h.update(pins_path.name.encode())
        h.update(pins_path.read_bytes())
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
    model_config = ConfigDict(extra="forbid", frozen=True)
    context_tokens: Literal[32768, 65536, 131072] = 32768
    model_requests: Literal[1, 2, 24, 32, 48] = 24
    tool_calls: Literal[0, 32, 48, 64] = 32
    episode_seconds: Literal[2400] = 2400
    output_tokens: OutputTokens = 8192
    submission_output_tokens: OutputTokens = 8192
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
        # Match harness1016: 32K deployments keep 4,096; 65K/131K get 8,192 to prevent truncations.
        return 4096 if window <= 32768 else 8192
    if harness == "direct":
        return 8192
    # 32K-context deployments cannot safely reserve 16K for output on multi-turn native prompts.
    return 8192 if window <= 32768 else 16384


def actor_target(model_name: str) -> dict:
    try:
        target = copy.deepcopy(next(m["target"] for m in MODELS if m["model"] == model_name))
    except StopIteration as exc:
        raise ValueError(f"Unknown model: {model_name}") from exc
    return target


def model_names() -> tuple[str, ...]:
    return tuple(m["model"] for m in MODELS)


class Params(evals.Params):
    model_name: str
    actor: evals.InferenceTarget
    harness: Literal["direct", "notebook", "codex", "dsh_minimal"]
    condition: Literal["closed_book", "search"]
    prompt_variant: PromptVariant = "scoped"
    language: Language = "en"
    thinking: ThinkingSetting = "on"
    allow_diagnostic_thinking_off: bool = False
    soft_thinking_off: bool = False
    context_tokens: ContextTokens | None = None
    output_tokens: OutputTokens | None = None
    submission_output_tokens: OutputTokens | None = None
    protocol_version: Literal[PROTOCOL_VERSION] = PROTOCOL_VERSION
    dataset_sha256: Literal[DATASET_CANONICAL_SHA256] = DATASET_CANONICAL_SHA256
    dataset_file_sha256: Literal[DATASET_FILE_SHA256] = DATASET_FILE_SHA256
    judge_policy_sha256: Literal[JUDGE_POLICY_SHA256] = JUDGE_POLICY_SHA256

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
    def backend(self) -> Backend:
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
    def budget(self) -> Budget:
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
    def intervention(self) -> str:
        lang_tag = f":{self.language}" if self.language != "en" else ""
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
    def implementation(self) -> str:
        return build()


class GradeParams(evals.Params):
    judge: evals.InferenceTarget

    @model_validator(mode="after")
    def pinned(self):
        j = self.judge
        if (
            j.kind != "flash-endpoint"
            or j.endpoint_id != JUDGE["endpoint_id"]
            or j.deployment_id != JUDGE["deployment_id"]
            or j.single_replica
        ):
            raise ValueError("Wrong judge deployment")
        return self


__all__ = [
    "ARCHIVE_DOCUMENT_COUNT",
    "Backend",
    "Budget",
    "CONTEXT_TOKEN_CHOICES",
    "ContextTokens",
    "DATASET_CANONICAL_SHA256",
    "DATASET_FILE_SHA256",
    "DATASET_VERSION",
    "EVALUATION_KEY",
    "GradeParams",
    "HISTORICAL_CUTOFF",
    "HISTORICAL_PROTOCOL_VERSIONS",
    "JUDGE",
    "JUDGE_POLICY_SHA256",
    "JUDGE_RELEASE_ID",
    "OUTPUT_TOKEN_CHOICES",
    "OutputTokens",
    "PROTOCOL_VERSION",
    "Params",
    "PromptVariant",
    "QUESTION_COUNT",
    "ThinkingSetting",
    "actor_target",
    "build",
    "default_output_tokens",
    "model_names",
]
