"""Validate a model-authored answer before exact-byte submission.

This module reads only the public citation catalog. It never edits answer text
or supplies a citation on the model's behalf.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

from pydantic import ValidationError

from agentic_documents.schemas import Submission
from harness1016.context import (
    SUBMISSION_RESERVE_REQUESTS,
    SUBMISSION_RESERVE_TOOLS,
    TOOL_HISTORY_BYTES,
    TOOL_RESULT_BYTES,
    clip_output,
)

MAX_SUBMISSION_BYTES = 1_000_000
RESERVED_REQUESTS = SUBMISSION_RESERVE_REQUESTS
RESERVED_TOOLS = SUBMISSION_RESERVE_TOOLS
ASSISTANT_HISTORY_BYTES = 4_096

SUBMISSION_INSTRUCTION = (
    "Research is finished. Return exactly one complete JSON object with the keys "
    "answer (a non-empty prose string) and citations (a list). Each citation must have claim, "
    "document_id, and passage_id. Copy every claim literally from your answer. "
    "Copy passage IDs exactly from bracketed public markers (for example [p000001]); "
    "shortened IDs such as p1 are invalid. Every cited (document_id, passage_id) pair "
    "is checked against the public catalog; cite only passages you actually observed. "
    "If a citation is unsupported, omit it and state the evidence limit in the answer. "
    "Keep reasoning brief so the complete JSON fits comfortably within the output budget. "
    "Do not call tools or wrap JSON in Markdown. "
    "The controller will write your exact JSON bytes to /work/answer.json."
)

CITATION_ERROR_KINDS = frozenset({"citation_claim", "citation_catalog"})


class SubmissionValidationError(ValueError):
    """Public-schema feedback that can be returned for another model attempt."""

    def __init__(self, message: str, *, kind: str = "validation"):
        super().__init__(message)
        self.kind = kind

    @property
    def is_citation_error(self) -> bool:
        return self.kind in CITATION_ERROR_KINDS


def _clean_trailing_orphan_tool_calls(messages: list[dict]) -> None:
    """Prune unanswered trailing assistant tool_calls (0-output or partially answered batches)."""
    while messages and messages[-1].get("role") == "assistant" and messages[-1].get("tool_calls"):
        last = messages[-1]
        last.pop("tool_calls", None)
        if not (last.get("content") or "").strip():
            messages.pop()
        else:
            break
    # Also check a trailing partially answered batch: assistant(calls a,b) -> tool(a).
    if messages and messages[-1].get("role") == "tool":
        answered = set()
        idx = len(messages) - 1
        while idx >= 0 and messages[idx].get("role") == "tool":
            tid = messages[idx].get("tool_call_id")
            if tid:
                answered.add(tid)
            idx -= 1
        if (
            idx >= 0
            and messages[idx].get("role") == "assistant"
            and messages[idx].get("tool_calls")
        ):
            kept = [c for c in messages[idx]["tool_calls"] if c.get("id") in answered]
            if len(kept) != len(messages[idx]["tool_calls"]):
                if kept:
                    messages[idx]["tool_calls"] = kept
                else:
                    messages[idx].pop("tool_calls", None)


def _extract_answer_preview(prior_text: str) -> str:
    """Extract readable prior answer text for uncited final-retry repair without editing facts."""
    try:
        parsed = json.loads(prior_text)
        if isinstance(parsed, dict) and isinstance(parsed.get("answer"), str):
            answer = parsed["answer"].strip()
            if answer:
                return answer
    except Exception:
        pass
    return prior_text


def submission_request(
    source: dict,
    *,
    condition: str,
    seed: int,
    output_tokens: int,
    prior_final: str = "",
    prior_draft: str = "",
    feedback: str = "",
    final_retry: bool = False,
    force_drop_citations: bool = False,
    thinking_mode: str = "thinking",
    supports_json_mode: bool = False,
) -> dict:
    """Use native-visible history, close tools, and request public-schema JSON."""
    if condition not in {"closed_book", "search"}:
        raise ValueError("Unknown evidence condition")
    body = copy.deepcopy(source)
    body["tools"] = []
    body.pop("tool_choice", None)
    body.pop("response_format", None)
    body.update(
        seed=seed,
        max_tokens=output_tokens,
        temperature=0.6,
        top_p=0.95,
        thinking_mode=thinking_mode,
    )
    if supports_json_mode:
        body["response_format"] = {"type": "json_object"}
    _clean_trailing_orphan_tool_calls(body["messages"])
    tool_budget = TOOL_HISTORY_BYTES
    assistant_budget = ASSISTANT_HISTORY_BYTES
    for message in reversed(body["messages"]):
        if message["role"] == "tool":
            message["content"] = clip_output(
                message.get("content") or "", min(tool_budget, TOOL_RESULT_BYTES)
            )
            tool_budget = max(0, tool_budget - len(message["content"].encode("utf-8")))
        elif message["role"] == "assistant":
            message["content"] = clip_output(
                message.get("content") or "", min(assistant_budget, TOOL_RESULT_BYTES)
            )
            assistant_budget = max(0, assistant_budget - len(message["content"].encode("utf-8")))
    instruction = SUBMISSION_INSTRUCTION
    if condition == "closed_book":
        instruction += " No documents were provided; citations must be an empty list."
    if body["messages"] and body["messages"][0]["role"] == "system":
        body["messages"][0]["content"] = (
            "[FINAL SUBMISSION PHASE — TOOLS DISABLED]\n"
            + instruction
            + "\n\n"
            + body["messages"][0]["content"]
            + "\n\n"
            + instruction
        )
    else:
        body["messages"].insert(0, {"role": "system", "content": instruction})

    citation_feedback = (
        force_drop_citations
        or feedback.startswith(
            (
                "Citation claims must be",
                "Unknown public document or passage ID at citation indices:",
            )
        )
        or "Citation claims must be" in feedback
        or "Unknown public document or passage ID at citation indices:" in feedback
    )
    drop_citations = condition == "search" and final_retry and citation_feedback
    safe_draft = prior_draft if isinstance(prior_draft, str) else ""
    safe_final = prior_final if isinstance(prior_final, str) else ""
    prior_text = safe_draft if safe_draft.strip() else (safe_final if safe_final.strip() else "")

    inline_prior_note = ""
    if prior_text:
        if drop_citations:
            # Retain the model's researched answer prose in the user repair prompt while
            # instructing it to emit citations: [] so its answer is not lost on the final retry.
            answer_preview = clip_output(_extract_answer_preview(prior_text), 3000)
            inline_prior_note = (
                "Previous draft answer (preserve your substantive answer while removing "
                f"invalid citations):\n{answer_preview}\n\n"
            )
        elif body["messages"] and body["messages"][-1]["role"] == "assistant":
            # Avoid creating consecutive assistant messages on strict chat templates.
            inline_prior_note = (
                "Previous draft/response to repair into valid JSON:\n"
                f"{clip_output(prior_text, 3000)}\n\n"
            )
        else:
            body["messages"].append({"role": "assistant", "content": clip_output(prior_text, 3000)})

    prompt = (
        "STOP ALL TOOL CALLS. Research is finished and shell tools are disabled. "
        'Return ONLY one complete JSON object starting with { and containing keys "answer" '
        'and "citations".'
    )
    if drop_citations:
        prompt = (
            "Your previous citations failed public catalog or verbatim-claim validation. "
            "This is the final reserved response. Return one complete JSON object with your "
            "answer and citations set to an empty list ([]). State in the answer that "
            "you are not supplying exact passage citations. Do not invent or "
            "repeat an invalid citation."
        )
    elif feedback:
        prompt = (
            "Validation feedback: "
            + feedback[:1200]
            + " Do not call any tools. Return ONLY one fresh complete JSON object starting with {."
        )
    full_prompt = inline_prior_note + prompt
    if body["messages"] and body["messages"][-1]["role"] == "user":
        # Avoid consecutive user messages on chat templates that enforce role alternation.
        body["messages"][-1]["content"] = (
            (body["messages"][-1].get("content") or "") + "\n\n" + full_prompt
        ).strip()
    else:
        body["messages"].append({"role": "user", "content": full_prompt})
    return body


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise SubmissionValidationError(f"Duplicate JSON key: {key}", kind="json")
        result[key] = value
    return result


def visible_citations(catalog_path: Path) -> set[tuple[str, str]]:
    """Use the same public document and passage identifiers shown to the agent."""
    rows = (json.loads(line) for line in catalog_path.read_text().splitlines() if line)
    return {(row["document_id"], passage_id) for row in rows for passage_id in row["passage_ids"]}


def _unwrap_exact_json(content: str, *, allow_fence: bool) -> str:
    """Unwrap a single markdown JSON fence without altering plain unfenced JSON bytes."""
    if not allow_fence:
        return content
    stripped = content.strip()
    fenced = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n?```", stripped, re.S | re.I)
    if fenced:
        return fenced.group(1)
    return content


def validate_payload(
    content: str,
    visible: set[tuple[str, str]],
    *,
    allow_fence: bool = False,
    condition: str | None = None,
) -> tuple[bytes, dict, str]:
    """Require one complete JSON object and retain its exact UTF-8 bytes."""
    if not isinstance(content, str):
        raise SubmissionValidationError(
            "Return one JSON object with answer and citations.", kind="json"
        )
    candidate = _unwrap_exact_json(content, allow_fence=allow_fence)
    try:
        payload = candidate.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise SubmissionValidationError(
            "Submission contains invalid Unicode text.", kind="json"
        ) from exc
    if not payload or len(payload) > MAX_SUBMISSION_BYTES:
        raise SubmissionValidationError(
            "Submission must contain at most 1 MB of JSON text.", kind="json"
        )
    stripped_cand = candidate.lstrip()
    if (
        "<｜DSML｜" in stripped_cand
        or "<tool_call>" in stripped_cand
        or "<|open|>tools" in stripped_cand
        or stripped_cand.startswith(("```bash", "```sh"))
    ):
        raise SubmissionValidationError(
            "Research tools are CLOSED and cannot execute bash, DSML, or XML tool calls. "
            "Do NOT output tool calls or shell commands. Return ONLY one raw JSON object "
            'starting with {"answer": ..., "citations": ...}.',
            kind="tool_calls",
        )
    try:
        value = json.loads(candidate, object_pairs_hook=_unique_keys)
    except SubmissionValidationError:
        raise
    except json.JSONDecodeError as exc:
        raise SubmissionValidationError(
            f"Invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}.",
            kind="json",
        ) from exc
    except (ValueError, RecursionError) as exc:
        raise SubmissionValidationError(
            f"Invalid JSON structure or numeric value: {str(exc)[:200]}.",
            kind="json",
        ) from exc
    if not isinstance(value, dict) or set(value) != {"answer", "citations"}:
        raise SubmissionValidationError(
            "Return exactly the JSON keys answer and citations.", kind="schema"
        )
    try:
        submission = Submission.model_validate(value)
    except ValidationError as exc:
        if (
            isinstance(value.get("answer"), str)
            and isinstance(value.get("citations"), list)
            and all(
                error["type"] == "value_error" and not error["loc"]
                for error in exc.errors(include_input=False, include_context=False)
            )
        ):
            nonliteral = [
                index
                for index, citation in enumerate(value["citations"])
                if isinstance(citation, dict)
                and isinstance(citation.get("claim"), str)
                and citation["claim"] not in value["answer"]
            ]
            if nonliteral:
                raise SubmissionValidationError(
                    "Citation claims must be literal excerpts of the answer. "
                    "Nonliteral citation indices: "
                    + ", ".join(map(str, nonliteral[:10]))
                    + ". Copy a contiguous phrase already in your answer, or omit that "
                    "citation and state the evidence limit.",
                    kind="citation_claim",
                ) from exc
        details = [
            ".".join(str(part) for part in error["loc"]) + ": " + error["msg"]
            for error in exc.errors(include_input=False, include_context=False)
        ]
        raise SubmissionValidationError(
            "Invalid submission: " + "; ".join(details[:4]), kind="schema"
        ) from exc
    if not submission.answer.strip():
        raise SubmissionValidationError(
            "The answer field must contain non-whitespace text.", kind="whitespace"
        )
    blank_claims = [
        index for index, citation in enumerate(submission.citations) if not citation.claim.strip()
    ]
    if blank_claims:
        raise SubmissionValidationError(
            "Citation claims must be non-whitespace literal excerpts of the answer. "
            "Blank citation indices: " + ", ".join(map(str, blank_claims[:10])) + ".",
            kind="citation_claim",
        )
    if condition == "closed_book" and submission.citations:
        raise SubmissionValidationError(
            "This is a closed-book task with no archive documents; "
            "citations must be an empty list ([]).",
            kind="closed_book_citations",
        )
    unknown = [
        index
        for index, citation in enumerate(submission.citations)
        if (citation.document_id, citation.passage_id) not in visible
    ]
    if unknown:
        known_documents = {document_id for document_id, _ in visible}
        hints = []
        for index in unknown[:3]:
            citation = submission.citations[index]
            if citation.document_id not in known_documents:
                hints.append(f"{index}: document ID is absent from the public catalog")
                continue
            numeric_id = re.fullmatch(r"p?0*(\d{1,6})", citation.passage_id)
            canonical = f"p{int(numeric_id.group(1)):06d}" if numeric_id else None
            if canonical and (citation.document_id, canonical) in visible:
                hints.append(
                    f"{index}: use the canonical public catalog passage ID {canonical} "
                    "for this document"
                )
            else:
                hints.append(f"{index}: pair is absent from the public catalog")
        raise SubmissionValidationError(
            "Unknown public document or passage ID at citation indices: "
            + ", ".join(map(str, unknown[:10]))
            + ". "
            + "; ".join(hints)
            + ". Copy only an observed public catalog pair, or omit that citation.",
            kind="citation_catalog",
        )
    return payload, submission.model_dump(), hashlib.sha256(payload).hexdigest()


def validate_completion(
    completion: dict,
    visible: set[tuple[str, str]],
    *,
    condition: str | None = None,
) -> tuple[bytes, dict, str]:
    """A tool call or output-limited response cannot be silently submitted."""
    choices = completion.get("choices") or []
    if len(choices) != 1:
        raise SubmissionValidationError("Return one complete answer choice.", kind="completion")
    choice = choices[0]
    if choice.get("finish_reason") == "length":
        raise SubmissionValidationError(
            "The response hit the output token limit before completing JSON; "
            "keep reasoning brief and return a shorter complete JSON object.",
            kind="length",
        )
    if choice.get("finish_reason") == "content_filter":
        raise SubmissionValidationError(
            "The provider blocked the submission with finish_reason='content_filter'.",
            kind="content_filter",
        )
    if choice.get("finish_reason") != "stop":
        raise SubmissionValidationError(
            "The answer did not finish normally; return complete JSON.", kind="completion"
        )
    message = choice.get("message") or {}
    if message.get("tool_calls"):
        raise SubmissionValidationError(
            "Research tools are closed; return only answer JSON.", kind="tool_calls"
        )
    return validate_payload(message.get("content"), visible, allow_fence=True, condition=condition)
