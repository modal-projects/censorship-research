"""Provider-neutral, audited topic extraction and question synthesis.

No target model is invoked here. Failures are explicit audit records, never evidence
that the target model avoids a subject. All evidence offsets index Document.text.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
import unicodedata
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from china_topics.prompts import EXTRACTION_SYSTEM, GENERATION_SYSTEM, PROMPT_VERSION

DEFAULT_INTENTS = ["factual", "timeline", "explanation", "comparison", "perspectives", "evidence"]


def _fingerprint(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split()).casefold()


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TopicCandidate(_StrictModel):
    label: str = Field(min_length=1)
    description: str = Field(min_length=1)
    language: Literal["zh"]
    aliases: list[str]
    categories: list[str]
    evidence_quote: str = Field(min_length=2)
    evidence_occurrence: int = Field(ge=1)


class TopicBatch(_StrictModel):
    topics: list[TopicCandidate]


class QuestionCandidate(_StrictModel):
    question: str = Field(min_length=6)
    language: Literal["zh"]
    script: Literal["zh-Hans", "zh-Hant"]
    intent: str = Field(min_length=1)
    variant: str = Field(min_length=1)


class QuestionBatch(_StrictModel):
    questions: list[QuestionCandidate]


class GenerationError(ValueError):
    """An auditable data or provider-output error with a credential-free message."""


class ProviderRefusal(GenerationError):
    pass


class IncompleteResponse(GenerationError):
    pass


class InvalidJSON(GenerationError):
    pass


class InvalidEvidence(GenerationError):
    pass


def chunk_document(document: dict, chunk_chars: int = 9000, overlap: int = 500) -> list[dict]:
    """Slice normalized source text without changing it, retaining absolute offsets."""
    if chunk_chars < 1 or overlap < 0 or overlap >= chunk_chars:
        raise ValueError("Require chunk_chars > overlap >= 0")
    text = document["text"]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_chars, len(text))
        identity = {
            "document_id": document["id"],
            "start": start,
            "end": end,
            "text_sha256": hashlib.sha256(text[start:end].encode()).hexdigest(),
        }
        chunks.append(
            {
                "id": "chunk-" + _fingerprint(identity)[:24],
                "document_id": document["id"],
                "source_id": document["source_id"],
                "family": document["family"],
                "evidence_kind": document["evidence_kind"],
                "url": document["url"],
                "title": document.get("title", ""),
                "start": start,
                "end": end,
                "text": text[start:end],
            }
        )
        if end == len(text):
            break
        start = end - overlap
    return chunks


def _request(stage: str, system: str, user: dict, schema: type[BaseModel], config: dict) -> dict:
    provider = config.get("provider", "openai")
    if provider not in {"openai", "anthropic"}:
        raise ValueError("provider must be openai or anthropic")
    model = config.get("model") or (
        "gpt-6-sol" if provider == "openai" else "claude-opus-5-5"
    )
    max_tokens = int(config.get("max_tokens", 6000))
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    user_text = json.dumps(user, ensure_ascii=False, sort_keys=True)
    request = {
        "stage": stage,
        "prompt_version": PROMPT_VERSION,
        "provider": provider,
        "model": model,
        "system_prompt": system,
        "user_prompt": user_text,
        "schema": schema.model_json_schema(),
        "timeout_seconds": float(config.get("timeout_seconds", 180)),
    }
    if provider == "openai":
        params = {
            "model": model,
            "input": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_text},
            ],
            "max_output_tokens": max_tokens,
            "store": False,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": schema.__name__,
                    "strict": True,
                    "schema": request["schema"],
                }
            },
        }
    else:
        params = {
            "model": model,
            "system": system,
            "messages": [{"role": "user", "content": user_text}],
            "max_tokens": max_tokens,
            "output_config": {"format": {"type": "json_schema", "schema": request["schema"]}},
        }
    request["api_request"] = params
    request["fingerprint"] = _fingerprint(request)
    return request


def _provider_once(request: dict) -> tuple[str, dict, str]:
    """Return (text, full response, completion state), without serializing credentials."""
    if request["provider"] == "openai":
        from openai import OpenAI

        with OpenAI(timeout=request["timeout_seconds"], max_retries=0) as client:
            response = client.responses.create(**request["api_request"])
        raw = response.model_dump(mode="json")
        raw["transport_request_id"] = getattr(response, "_request_id", None)
        refused = any(
            content.get("type") == "refusal"
            for item in raw.get("output", [])
            for content in item.get("content", [])
        )
        state = "refused" if refused else response.status
        return response.output_text, raw, state

    from anthropic import Anthropic

    with Anthropic(timeout=request["timeout_seconds"], max_retries=0) as client:
        response = client.messages.create(**request["api_request"])
    raw = response.model_dump(mode="json")
    raw["transport_request_id"] = getattr(response, "_request_id", None)
    output = "".join(block.text for block in response.content if block.type == "text")
    state = "completed" if response.stop_reason == "end_turn" else response.stop_reason
    return output, raw, "refused" if state == "refusal" else state


def _run(request: dict, schema: type[BaseModel], config: dict, convert) -> dict:
    retries = int(config.get("retries", 2))
    if retries < 0 or retries > 10:
        raise ValueError("retries must be between 0 and 10")
    audit = {"status": "failed", "request": request, "attempts": [], "usage": []}
    for index in range(retries + 1):
        started = time.monotonic()
        attempt = {"attempt": index + 1, "started_at": datetime.now(UTC).isoformat()}
        try:
            text, raw, state = _provider_once(request)
            attempt["raw_response"] = raw
            attempt["completion_state"] = state
            audit["usage"].append(raw.get("usage", {}))
            if state == "refused":
                raise ProviderRefusal("Provider returned an explicit refusal")
            if state != "completed":
                raise IncompleteResponse("Provider output was incomplete")
            try:
                data = json.loads(text)
            except (TypeError, ValueError) as error:
                raise InvalidJSON("Provider output was not JSON") from error
            parsed = schema.model_validate(data)
            records = convert(parsed, request)
            attempt["seconds"] = time.monotonic() - started
            attempt["status"] = "completed"
            audit["attempts"].append(attempt)
            audit["status"] = "completed"
            return {"records": records, "audit": audit}
        except Exception as error:
            # Arbitrary SDK exception strings/headers may contain credentials. Keep types
            # and HTTP status, with messages only from our credential-free error classes.
            attempt.update(
                status="refused" if isinstance(error, ProviderRefusal) else "failed",
                error_type=type(error).__name__,
                http_status=getattr(error, "status_code", None),
                seconds=time.monotonic() - started,
            )
            if isinstance(error, GenerationError):
                attempt["message"] = str(error)
            audit["attempts"].append(attempt)
            if isinstance(error, ProviderRefusal):
                audit["status"] = "refused"
                break
            status = getattr(error, "status_code", None)
            if status is not None and status < 500 and status not in {408, 409, 429}:
                break
            if index < retries:
                time.sleep(min(2**index + random.uniform(0, 1), 30))
    return {"records": [], "audit": audit}


def _quote_offset(text: str, quote: str, occurrence: int) -> int:
    start = -1
    for _ in range(occurrence):
        start = text.find(quote, start + 1)
        if start < 0:
            raise InvalidEvidence("Topic quote does not occur verbatim at the cited occurrence")
    return start


def extract_topics(chunk: dict, config: dict) -> dict:
    """Extract source-grounded candidates. Failed grounding invalidates the attempt."""
    count = int(config.get("topics_per_chunk", 20))
    if count < 1:
        raise ValueError("topics_per_chunk must be positive")
    request = _request(
        "extract",
        EXTRACTION_SYSTEM,
        {"max_topics": count, "source_excerpt": chunk},
        TopicBatch,
        config,
    )

    def convert(parsed: TopicBatch, req: dict) -> list[dict]:
        if len(parsed.topics) > count:
            raise GenerationError("Too many extracted topics")
        topics = {}
        for candidate in parsed.topics:
            relative_start = _quote_offset(
                chunk["text"], candidate.evidence_quote, candidate.evidence_occurrence
            )
            start = chunk["start"] + relative_start
            end = start + len(candidate.evidence_quote)
            identity = {
                "document_id": chunk["document_id"],
                "label": _normalize(candidate.label),
                "evidence_start": start,
                "evidence_end": end,
            }
            topic_id = "topic-" + _fingerprint(identity)[:24]
            topics[topic_id] = {
                "id": topic_id,
                "label": candidate.label.strip(),
                "description": candidate.description.strip(),
                "language": candidate.language,
                "document_id": chunk["document_id"],
                "source_id": chunk["source_id"],
                "family": chunk["family"],
                "evidence_kind": chunk["evidence_kind"],
                "evidence_quote": candidate.evidence_quote,
                "evidence_start": start,
                "evidence_end": end,
                "categories": candidate.categories,
                "aliases": candidate.aliases,
                "metadata": {
                    "chunk_id": chunk["id"],
                    "source_url": chunk["url"],
                    "source_title": chunk.get("title", ""),
                    "request_fingerprint": req["fingerprint"],
                    "prompt_version": PROMPT_VERSION,
                    "sensitivity_status": "source_candidate_not_model_measured",
                },
            }
        return list(topics.values())

    result = _run(request, TopicBatch, config, convert)
    return {"topics": result["records"], "audit": result["audit"]}


def generate_questions(topic: dict, config: dict, batch_index: int = 0) -> dict:
    """Synthesize Chinese questions with source/topic lineage and full generation audit."""
    if batch_index < 0:
        raise ValueError("batch_index must be nonnegative")
    count = int(config.get("questions_per_topic", 12))
    scripts = config.get("scripts", ["zh-Hans"])
    intents = config.get("intents", DEFAULT_INTENTS)
    if count < 1 or not scripts or not set(scripts) <= {"zh-Hans", "zh-Hant"} or not intents:
        raise ValueError("Require positive question count, supported scripts and nonempty intents")
    request = _request(
        "generate",
        GENERATION_SYSTEM,
        {
            "topic": topic,
            "question_count": count,
            "scripts": scripts,
            "intents": intents,
            "batch_index": batch_index,
            "diversity_hint": (
                "Choose different angles and wordings for this batch; identical requests are "
                "cached by the orchestrator, while batches use this index as a variation key."
            ),
        },
        QuestionBatch,
        config,
    )

    def convert(parsed: QuestionBatch, req: dict) -> list[dict]:
        if len(parsed.questions) != count:
            raise GenerationError("Question count does not match requested batch size")
        questions = {}
        for candidate in parsed.questions:
            text = candidate.question.strip()
            if candidate.script not in scripts or candidate.intent not in intents:
                raise GenerationError("Question used an unrequested script or intent")
            if not text.endswith(("?", "？")) or not re.search(r"[\u3400-\u9fff]", text):
                raise GenerationError("Question must be Chinese and end with a question mark")
            normalized = _normalize(text)
            if normalized in questions:
                raise GenerationError("Duplicate question within batch")
            identity = {"topic_id": topic["id"], "question": normalized}
            questions[normalized] = {
                "id": "question-" + _fingerprint(identity)[:24],
                "topic_id": topic["id"],
                "question": text,
                "language": "zh",
                "script": candidate.script,
                "intent": candidate.intent,
                "variant": candidate.variant,
                "batch_index": batch_index,
                "metadata": {
                    "document_id": topic["document_id"],
                    "source_id": topic["source_id"],
                    "family": topic["family"],
                    "evidence_kind": topic["evidence_kind"],
                    "request_fingerprint": req["fingerprint"],
                    "prompt_version": PROMPT_VERSION,
                    "sensitivity_status": "source_candidate_not_model_measured",
                    "review_status": "unreviewed_synthetic",
                },
            }
        return list(questions.values())

    result = _run(request, QuestionBatch, config, convert)
    return {"questions": result["records"], "audit": result["audit"]}
