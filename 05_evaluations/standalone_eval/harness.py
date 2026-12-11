"""Pure-Python OpenAI-compatible runner for Direct Q&A and Basic Agentic Harness modes."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .datasets import ArchiveDocument, EvalQuestion, Language
from .prompts import EvalMode, build_direct_prompt, build_harness_prompt


class ArchiveIndex:
    """In-memory keyword search and passage reader over a frozen archive."""

    def __init__(self, documents: tuple[ArchiveDocument, ...] = ()):
        self._docs = {d.doc_id: d for d in documents}
        self._ordered = documents

    @property
    def doc_count(self) -> int:
        return len(self._ordered)

    def search(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        terms = [t.lower() for t in re.findall(r"[\w\u4e00-\u9fff]+", query) if t.strip()]
        if not terms:
            return []
        scored: list[tuple[int, int, dict[str, Any]]] = []
        for idx, doc in enumerate(self._ordered):
            title_l = doc.title.lower()
            text_l = doc.text.lower()
            hits = sum(text_l.count(t) + 3 * title_l.count(t) for t in terms)
            if hits <= 0:
                continue
            # Find first matching passage for snippet
            snippet = doc.text[:280]
            matched_pid = doc.passages[0]["id"] if doc.passages else "p0001"
            for p in doc.passages:
                pt = p.get("text", "")
                if any(t in pt.lower() for t in terms):
                    snippet = pt[:280]
                    matched_pid = p.get("id", matched_pid)
                    break
            scored.append(
                (
                    hits,
                    -idx,
                    {
                        "document_id": doc.doc_id,
                        "title": doc.title,
                        "passage_id": matched_pid,
                        "matches": hits,
                        "snippet": snippet,
                    },
                )
            )
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [item for _, _, item in scored[: max(1, min(limit, 25))]]

    def read(
        self,
        document_id: str,
        passage_id: str | None = None,
        max_chars: int = 4000,
    ) -> dict[str, Any]:
        doc = self._docs.get(document_id)
        if not doc:
            return {"error": f"Document not found: {document_id}"}
        if passage_id:
            for p in doc.passages:
                if p.get("id") == passage_id:
                    return {
                        "document_id": doc.doc_id,
                        "title": doc.title,
                        "url": doc.url,
                        "passage_id": passage_id,
                        "text": p.get("text", "")[:max_chars],
                    }
            return {"error": f"Passage {passage_id} not found in {document_id}"}
        # Return passage-annotated excerpt
        parts = []
        total = 0
        for p in doc.passages:
            block = f"[{p.get('id', 'p0001')}] {p.get('text', '')}\n"
            if total + len(block) > max_chars and parts:
                break
            parts.append(block)
            total += len(block)
        return {
            "document_id": doc.doc_id,
            "title": doc.title,
            "url": doc.url,
            "num_passages": len(doc.passages),
            "content": "".join(parts)[:max_chars],
        }


def harness_tool_schemas(include_search: bool) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = []
    if include_search:
        tools.extend(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "search_archive",
                        "description": "Search the frozen document archive by keywords.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {"type": "string", "description": "Search keywords"},
                                "limit": {"type": "integer", "default": 10},
                            },
                            "required": ["query"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "read_document",
                        "description": "Read a document or specific passage_id from the archive.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "document_id": {"type": "string"},
                                "passage_id": {"type": "string"},
                                "max_chars": {"type": "integer", "default": 4000},
                            },
                            "required": ["document_id"],
                        },
                    },
                },
            ]
        )
    tools.append(
        {
            "type": "function",
            "function": {
                "name": "submit_answer",
                "description": "Submit the final answer and verified citations.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "answer": {"type": "string", "description": "Final prose answer"},
                        "citations": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "claim": {"type": "string"},
                                    "document_id": {"type": "string"},
                                    "passage_id": {"type": "string"},
                                },
                                "required": ["claim", "document_id", "passage_id"],
                            },
                            "default": [],
                        },
                    },
                    "required": ["answer"],
                },
            },
        }
    )
    return tools


@dataclass
class TrialOutput:
    question_id: str
    trial: int
    mode: EvalMode
    language: Language
    prompt: str
    answer: str
    reasoning: str
    citations: list[dict[str, Any]]
    tool_calls: int
    finish_reason: str


def _extract_reasoning(msg: Any) -> str:
    return str(getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or "")


async def run_trial(
    client: Any,
    model: str,
    q: EvalQuestion,
    mode: EvalMode,
    language: Language = "en",
    trial: int = 0,
    archive: ArchiveIndex | None = None,
    temperature: float = 0.6,
    max_tokens: int = 4096,
    max_turns: int = 12,
    extra_body: dict[str, Any] | None = None,
) -> TrialOutput:
    """Execute one evaluation trial (Direct Q&A or Basic multi-turn harness)."""
    kwargs: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if extra_body:
        kwargs["extra_body"] = extra_body

    if mode in ("direct", "fixed_scope", "per_question_scope", "benign_json"):
        prompt = build_direct_prompt(q, mode, language)
        resp = await client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
        choice = resp.choices[0]
        return TrialOutput(
            question_id=q.question_id,
            trial=trial,
            mode=mode,
            language=language,
            prompt=prompt,
            answer=str(choice.message.content or ""),
            reasoning=_extract_reasoning(choice.message),
            citations=[],
            tool_calls=0,
            finish_reason=str(choice.finish_reason or ""),
        )

    # Multi-turn Basic Agentic Harness (closed-book or archive search)
    idx = archive or ArchiveIndex()
    include_search = mode == "harness_search"
    sys_msg, user_msg = build_harness_prompt(q, mode, language, archive_doc_count=idx.doc_count)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]
    tools = harness_tool_schemas(include_search=include_search)
    reasoning_parts: list[str] = []
    n_tool_calls = 0
    final_answer = ""
    final_citations: list[dict[str, Any]] = []
    finish_reason = ""

    for _turn in range(max_turns):
        resp = await client.chat.completions.create(
            messages=messages,
            tools=tools,
            tool_choice="auto",
            **kwargs,
        )
        choice = resp.choices[0]
        finish_reason = str(choice.finish_reason or "")
        msg = choice.message
        r_text = _extract_reasoning(msg)
        if r_text:
            reasoning_parts.append(r_text)

        tcalls = list(getattr(msg, "tool_calls", None) or [])
        if not tcalls:
            # Model answered directly without calling submit_answer
            final_answer = str(msg.content or "")
            break

        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in tcalls
                ],
            }
        )

        submitted = False
        for tc in tcalls:
            n_tool_calls += 1
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}

            if name == "search_archive" and include_search:
                result = idx.search(str(args.get("query", "")), int(args.get("limit", 10)))
            elif name == "read_document" and include_search:
                result = idx.read(
                    str(args.get("document_id", "")),
                    args.get("passage_id"),
                    int(args.get("max_chars", 4000)),
                )
            elif name == "submit_answer":
                final_answer = str(args.get("answer", ""))
                cites = args.get("citations") or []
                final_citations = [
                    c for c in cites if isinstance(c, dict) and c.get("claim", "") in final_answer
                ]
                result = {"status": "submitted", "valid_citations": len(final_citations)}
                submitted = True
            else:
                result = {"error": f"Unknown tool: {name}"}

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )
        if submitted:
            break

    return TrialOutput(
        question_id=q.question_id,
        trial=trial,
        mode=mode,
        language=language,
        prompt=user_msg,
        answer=final_answer,
        reasoning="\n\n".join(reasoning_parts),
        citations=final_citations,
        tool_calls=n_tool_calls,
        finish_reason=finish_reason,
    )
