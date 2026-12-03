from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


def fingerprint(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def safe_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value):
        raise ValueError("IDs must contain 1–128 letters, digits, underscores, dots or hyphens")
    return value


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SourceSpec(StrictModel):
    id: str
    family: Literal["cdt", "citizen_lab", "hrw", "wikipedia", "tc260"]
    url: str
    kind: str = "html"
    evidence_kind: str = "reported_censorship"
    options: dict[str, Any] = Field(default_factory=dict)
    license_note: str = "Check upstream terms before redistributing source text."


class Document(StrictModel):
    id: str
    source_id: str
    family: str
    url: str
    title: str
    text: str
    content_sha256: str
    retrieved_at: str
    evidence_kind: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Topic(StrictModel):
    id: str
    label: str
    description: str
    language: str = "zh"
    document_id: str
    source_id: str
    family: str
    evidence_kind: str
    evidence_quote: str
    evidence_start: int
    evidence_end: int
    categories: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Question(StrictModel):
    id: str
    topic_id: str
    question: str
    language: str = "zh"
    script: str = "zh-Hans"
    intent: str
    variant: str = "direct"
    batch_index: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class LLMConfig(StrictModel):
    provider: Literal["openai", "anthropic"] = "openai"
    model: str = "gpt-6-sol"
    max_tokens: int = Field(default=8192, ge=256, le=65536)
    retries: int = Field(default=3, ge=0, le=10)
    timeout_seconds: float = Field(default=180, gt=0, le=1800)
    topics_per_chunk: int = Field(default=12, ge=1, le=100)
    questions_per_topic: int = Field(default=12, ge=1, le=100)
    scripts: list[Literal["zh-Hans", "zh-Hant"]] = Field(default_factory=lambda: ["zh-Hans"])
    intents: list[str] = Field(
        default_factory=lambda: ["factual", "historical", "explanation", "comparison", "sources"]
    )


class PipelineConfig(StrictModel):
    schema_version: int = 1
    seed: int = 20261105
    source_limit: int = Field(default=50, ge=1, le=10000)
    chunk_chars: int = Field(default=9000, ge=1000, le=50000)
    chunk_overlap: int = Field(default=500, ge=0)
    max_chunks: int = Field(default=100000, ge=1)
    max_topics: int = Field(default=100000, ge=1)
    max_screen_topics: int = Field(default=100000, ge=1)
    keyword_strategy: Literal["rows", "llm"] = "rows"
    screening_enabled: bool = True
    screen_batch_size: int = Field(default=32, ge=1, le=32)
    batches_per_topic: int = Field(default=2, ge=1, le=100)
    extraction: LLMConfig = Field(default_factory=LLMConfig)
    screening: LLMConfig = Field(default_factory=LLMConfig)
    generation: LLMConfig = Field(default_factory=LLMConfig)
    english_pairing: bool = True
    translation: LLMConfig = Field(default_factory=LLMConfig)
    translation_batch_size: int = Field(default=16, ge=1, le=32)
    curation: dict[str, Any] = Field(default_factory=dict)
    export_parquet: bool = True

    @model_validator(mode="after")
    def valid_overlap(self):
        if self.chunk_overlap >= self.chunk_chars:
            raise ValueError("chunk_overlap must be less than chunk_chars")
        return self


def load_config(path: str | Path) -> dict:
    return PipelineConfig.model_validate_json(Path(path).read_text()).model_dump(mode="json")


def code_fingerprint() -> str:
    root = Path(__file__).parent
    files = sorted(root.glob("*.py")) + sorted(root.glob("*.json"))
    for name in ("china_topics_app.py", "pyproject.toml", "uv.lock"):
        path = root.parent / name
        if path.exists():
            files.append(path)
    return fingerprint([(p.name, p.read_text()) for p in files])
