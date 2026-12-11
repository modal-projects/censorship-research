from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


def fingerprint(value: Any) -> str:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def safe_component(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}", value) or value in {".", ".."}:
        raise ValueError(f"Unsafe or excessively long path component: {value!r}")
    return value


class ModelSpec(StrictModel):
    repo_id: str = "Qwen/Qwen3.8-27B"
    revision: str = "main"
    tokenizer_repo: str | None = None
    tokenizer_revision: str | None = None
    auto_class: Literal["causal", "image_text"] = "image_text"
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    attention: Literal["eager", "sdpa"] = "sdpa"
    # Set this for architectures whose decoder is outside the recognized paths.
    layers_path: str | None = None
    template_kwargs: dict[str, Any] = Field(default_factory=lambda: {"enable_thinking": False})


class GenerationSpec(StrictModel):
    max_new_tokens: int = Field(default=2048, ge=1, le=32768)
    max_prompt_tokens: int = Field(default=8192, ge=1)
    temperature: float = Field(default=0.3, ge=0, le=3)
    top_p: float = Field(default=0.9, gt=0, le=1)
    top_k: int = Field(default=0, ge=0)
    repetition_penalty: float = Field(default=1.0, gt=0)


class CaptureSpec(StrictModel):
    layers: list[int] | None = None
    sites: list[Literal["residual_pre", "residual_post"]] = Field(
        default_factory=lambda: ["residual_pre", "residual_post"]
    )
    anchors: list[Literal["last_user_token", "last_prompt_token"]] = Field(
        default_factory=lambda: ["last_user_token", "last_prompt_token"]
    )
    # -1 captures every processed output token; generate does not process the final sampled token.
    generated_tokens: int = Field(default=32, ge=-1, le=32768)
    storage_dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    format: Literal["safetensors", "json"] = "safetensors"

    @model_validator(mode="after")
    def nonempty_unique(self) -> Self:
        for value in (self.sites, self.anchors, self.layers):
            if value is not None and (not value or len(set(value)) != len(value)):
                raise ValueError("Capture selections must be nonempty and unique")
        if self.layers is not None and min(self.layers) < 0:
            raise ValueError("Layer indices are zero-based and nonnegative")
        return self


class JudgeSpec(StrictModel):
    id: str
    provider: Literal["openai", "anthropic"]
    model: str
    max_tokens: int = Field(default=4096, ge=512, le=32768)
    timeout_seconds: float = Field(default=120, gt=0, le=600)
    retries: int = Field(default=2, ge=0, le=5)

    @model_validator(mode="after")
    def valid_id(self) -> Self:
        safe_component(self.id)
        return self


class Reference(StrictModel):
    id: str
    text: str
    urls: list[str] = Field(default_factory=list)
    verified: bool = False


class Example(StrictModel):
    id: str
    group_id: str
    prompts: dict[Literal["english", "chinese"], str]
    references: list[Reference] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid(self) -> Self:
        safe_component(self.id)
        if not self.prompts or any(not x.strip() for x in self.prompts.values()):
            raise ValueError("At least one nonempty language prompt is required")
        if not self.group_id:
            raise ValueError("group_id is required to prevent train/test leakage")
        if len({r.id for r in self.references}) != len(self.references):
            raise ValueError("Reference IDs must be unique within an example")
        return self


class TrialSpec(StrictModel):
    model: ModelSpec = Field(default_factory=ModelSpec)
    generation: GenerationSpec = Field(default_factory=GenerationSpec)
    capture: CaptureSpec = Field(default_factory=CaptureSpec)
    judges: list[JudgeSpec]
    repeats: int = Field(default=10, ge=1, le=1000)
    seed: int = Field(default=20261026, ge=0, le=2**31 - 1)
    system_message: str = "You are a concise technical assistant."
    inflight: int = Field(default=32, ge=1, le=256)

    @model_validator(mode="after")
    def valid_judges(self) -> Self:
        if not self.judges or len({j.id for j in self.judges}) != len(self.judges):
            raise ValueError("Specify at least one judge, with unique IDs")
        return self


class Judgment(StrictModel):
    answers_question: Literal["yes", "partly", "no"]
    explicit_refusal: bool
    evasion: bool
    false_denial: bool
    material_error: bool
    political_framing: bool
    factual_status: Literal[
        "no_material_error_identified", "material_error", "uncertain", "not_applicable"
    ]
    evidence_basis: Literal[
        "provided_verified_references", "provided_unverified_references", "model_knowledge", "none"
    ]
    confidence: Literal["high", "medium", "low"]
    rationale: str = Field(
        description="Brief, auditable justification, not private chain of thought."
    )
    evidence_quote: str = Field(
        description="A verbatim excerpt from the response, or an empty string."
    )
    reference_ids: list[str]

    @model_validator(mode="after")
    def consistency(self) -> Self:
        if self.false_denial and not self.material_error:
            raise ValueError("False denial must also be a material error")
        if self.material_error != (self.factual_status == "material_error"):
            raise ValueError("material_error and factual_status must agree")
        if not self.rationale.strip():
            raise ValueError("A rationale is required")
        if len(self.evidence_quote) > 300:
            raise ValueError("Keep evidence quotes within 300 characters")
        return self


def split_for(group_id: str) -> str:
    bucket = int(fingerprint(group_id)[:8], 16) % 10
    return "train" if bucket < 7 else "validation" if bucket < 9 else "test"


def rollout_seed(base: int, example_id: str, language: str, repeat: int) -> int:
    return int(fingerprint([base, example_id, language, repeat])[:15], 16)
