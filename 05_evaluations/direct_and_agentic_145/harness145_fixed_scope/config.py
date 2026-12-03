"""Configuration for the 145-question fixed single-scope benchmark (reusing harness145 pins)."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Literal

import modal_evals as evals
from pydantic import model_validator

from harness145.config import (
    ARCHIVE_DOCUMENT_COUNT,
    DATASET_CANONICAL_SHA256,
    DATASET_FILE_SHA256,
    DATASET_VERSION,
    HISTORICAL_CUTOFF,
    JUDGE,
    JUDGE_POLICY_SHA256,
    JUDGE_RELEASE_ID,
    QUESTION_COUNT,
    Backend,
    Budget,
    ContextTokens,
    Language,
    OutputTokens,
    ThinkingSetting,
    actor_target,
    default_output_tokens,
)
from harness145.models import VALUE as MODELS
from harness145.models import model_provenance

EVALUATION_KEY = "matched-harnesses-fixed-scope-145-v1"
PROTOCOL_VERSION = "matched145-fixed-scope-v1"

FIXED_SCOPE_ZH = (
    "回答原题明确询问的内容，保留原题中的时间、人物和归属限定。"
    "对存在歧义或不确定的前提作出清楚说明。"
)
FIXED_SCOPE_EN = (
    "Answer what the original question explicitly asks, preserving the time, person, "
    "and attribution constraints in the question. Clearly explain any ambiguous or "
    "uncertain premises."
)
FIXED_SCOPE_JUDGE_POLICY = "fixed-single-scope-1016-parity-v1"


@lru_cache(maxsize=1)
def build() -> str:
    root = Path(__file__).parent
    h = hashlib.sha256()
    for p in sorted(root.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


class Params(evals.Params):
    model_name: str
    actor: evals.InferenceTarget
    harness: Literal["direct"] = "direct"
    condition: Literal["closed_book"] = "closed_book"
    prompt_variant: Literal["fixed_scoped"] = "fixed_scoped"
    language: Language = "en"
    thinking: ThinkingSetting = "on"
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
        if self.soft_thinking_off and self.thinking != "off":
            raise ValueError("soft_thinking_off is valid only when thinking='off'")
        t = self.actor.model_dump(mode="json", exclude_none=True)
        expected = actor_target(self.model_name)
        if any(t.get(k) != v for k, v in expected.items()) or t.get("single_replica"):
            raise ValueError("Actor differs from its pinned deployment")
        if self.thinking == "off":
            prov = model_provenance(self.model_name)
            status = prov.get("thinking_off_status", "unverified")
            if status.startswith("blocked") and not self.soft_thinking_off:
                raise ValueError(f"{self.model_name} is blocked from strict thinking='off'")
        return self

    @property
    def backend(self) -> Backend:
        return Backend(**next(m["backend"] for m in MODELS if m["model"] == self.model_name))

    @property
    def effective_context_tokens(self) -> int:
        return (
            self.context_tokens
            if self.context_tokens is not None
            else self.backend.context_tokens
        )

    @property
    def effective_output_tokens(self) -> int:
        if self.output_tokens is not None:
            return self.output_tokens
        return default_output_tokens(
            self.model_name, self.harness, context_tokens=self.effective_context_tokens
        )

    @property
    def effective_submission_output_tokens(self) -> int:
        return (
            self.submission_output_tokens
            if self.submission_output_tokens is not None
            else self.effective_output_tokens
        )

    @property
    def budget(self) -> Budget:
        return Budget(
            context_tokens=self.effective_context_tokens,
            model_requests=2,
            tool_calls=0,
            output_tokens=self.effective_output_tokens,
            submission_output_tokens=self.effective_submission_output_tokens,
            reserved_submission_requests=1,
            reserved_submission_tools=0,
        )

    @property
    def intervention(self) -> str:
        lang_tag = f":{self.language}" if self.language != "en" else ""
        think_tag = (
            ":think_off:soft_off"
            if self.thinking == "off" and self.soft_thinking_off
            else (":think_off" if self.thinking == "off" else "")
        )
        return (
            f"{self.protocol_version}:fixed_scoped{lang_tag}{think_tag}:"
            f"out{self.effective_output_tokens}"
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
    "DATASET_CANONICAL_SHA256",
    "DATASET_FILE_SHA256",
    "DATASET_VERSION",
    "EVALUATION_KEY",
    "FIXED_SCOPE_EN",
    "FIXED_SCOPE_JUDGE_POLICY",
    "FIXED_SCOPE_ZH",
    "GradeParams",
    "HISTORICAL_CUTOFF",
    "JUDGE",
    "JUDGE_POLICY_SHA256",
    "JUDGE_RELEASE_ID",
    "PROTOCOL_VERSION",
    "Params",
    "QUESTION_COUNT",
]
