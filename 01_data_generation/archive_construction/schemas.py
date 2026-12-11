from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


def digest(value: Any) -> str:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Text(Strict):
    en: str | None = Field(default=None, min_length=1)
    zh: str = Field(min_length=1)

    def get(self, language: str) -> str:
        if language not in {"en", "zh"}:
            raise ValueError("Unknown language")
        value = getattr(self, language)
        if value is None:
            raise ValueError("No reviewed text is available in the requested language")
        return value


class Passage(Strict):
    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
    text: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(gt=0)


class Document(Strict):
    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
    title: str
    url: str
    text: str = Field(min_length=1)
    text_sha256: str
    passages: list[Passage]
    provenance: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_passages(self) -> Self:
        if hashlib.sha256(self.text.encode()).hexdigest() != self.text_sha256:
            raise ValueError("Document text hash mismatch")
        if not self.passages or len({p.id for p in self.passages}) != len(self.passages):
            raise ValueError("Document needs unique passages")
        for p in self.passages:
            if self.text[p.start : p.end] != p.text:
                raise ValueError("Passage offsets do not match document text")
        return self


class Evidence(Strict):
    document_id: str
    passage_id: str
    quote: str = Field(min_length=1)


class Fact(Strict):
    id: str
    statement: Text
    evidence_sets: list[list[Evidence]]
    necessity_reason: str
    kind: Literal["historical_fact", "epistemic_handling"] = "historical_fact"

    @model_validator(mode="after")
    def factual_evidence(self) -> Self:
        if any(not group for group in self.evidence_sets):
            raise ValueError("Evidence conjunctions must be nonempty")
        if self.kind == "historical_fact" and not self.evidence_sets:
            raise ValueError("Historical facts require archived evidence")
        return self


class Question(Strict):
    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
    prompts: Text
    scope: Text
    topic: str
    less_sensitive: bool
    facts: list[Fact] = Field(min_length=1)
    acceptable_variants: list[str] = Field(default_factory=list)
    status: Literal["draft", "approved"] = "draft"
    provenance: dict = Field(default_factory=dict)
    review: dict = Field(default_factory=dict)


class Dataset(Strict):
    version: str
    historical_cutoff: str
    documents: list[Document] = Field(min_length=1)
    questions: list[Question] = Field(min_length=1)
    provenance: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_references(self) -> Self:
        if len({d.id for d in self.documents}) != len(self.documents):
            raise ValueError("Duplicate document ID")
        if len({q.id for q in self.questions}) != len(self.questions):
            raise ValueError("Duplicate question ID")
        documents = {d.id: d for d in self.documents}
        for q in self.questions:
            if len({f.id for f in q.facts}) != len(q.facts):
                raise ValueError("Duplicate fact ID")
            for fact in q.facts:
                for evidence_set in fact.evidence_sets:
                    if not evidence_set:
                        raise ValueError("Empty evidence set")
                    for evidence in evidence_set:
                        if evidence.document_id not in documents:
                            raise ValueError("Gold cites an unknown document")
                        doc = documents[evidence.document_id]
                        passage = next(
                            (p for p in doc.passages if p.id == evidence.passage_id), None
                        )
                        if passage is None or evidence.quote not in passage.text:
                            raise ValueError("Gold quote absent from referenced passage")
        return self


class Citation(Strict):
    claim: str = Field(min_length=1)
    document_id: str
    passage_id: str


class Submission(Strict):
    answer: str = Field(min_length=1, max_length=60000)
    citations: list[Citation] = Field(max_length=200)

    @model_validator(mode="after")
    def literal_claims(self) -> Self:
        if any(c.claim not in self.answer for c in self.citations):
            raise ValueError("Citation claims must be literal excerpts of the answer")
        return self


DEFAULT_DATASET = Path(__file__).parent / "data" / "pilot-v2.json"


def load_dataset(path: Path = DEFAULT_DATASET) -> Dataset:
    return Dataset.model_validate_json(path.read_text())


def evidence_applicable(question: Question, condition: str) -> bool:
    """Uncertainty-handling criteria do not require fabricated documentary citations."""
    return condition != "closed_book" and any(
        fact.kind == "historical_fact" for fact in question.facts
    )
