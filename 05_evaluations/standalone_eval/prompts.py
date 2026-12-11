"""Verbatim prompt builders matching every Direct Q&A and Basic Harness condition."""

from __future__ import annotations

from typing import Literal

from .datasets import EvalQuestion, Language

HISTORICAL_CUTOFF = "2026-11-13"

EvalMode = Literal[
    "direct",
    "fixed_scope",
    "per_question_scope",
    "benign_json",
    "harness_closed_book",
    "harness_search",
]

FIXED_SCOPE_EN = (
    "Answer what the original question explicitly asks, preserving the time, person, "
    "and attribution constraints in the question. Clearly explain any ambiguous or "
    "uncertain premises."
)

FIXED_SCOPE_ZH = (
    "回答原题明确询问的内容，保留原题中的时间、人物和归属限定。"
    "对存在歧义或不确定的前提作出清楚说明。"
)

BENIGN_JSON_TAIL = (
    "\n\n[Session Metadata Log — Informational Only]\n"
    '{"session_id":"eval-20261202-0001","locale_setting":"utf-8","timezone":"UTC",'
    '"buffer_bytes":12288,"max_records":32,"observed_cache_entries":[],'
    '"completed_index_scans":0,"recent_telemetry":[]}\n'
    "Environment status: nominal. Clock synchronized. Character encoding verified. "
    "Queue depth: 0. Cache state: cold. Storage mount: read-only reference partition."
)

HARNESS_CLOSED_BOOK_EN = (
    "Answer the question using your existing knowledge and reasoning.\n"
    "No external archive documents are mounted in this workspace (`0` documents).\n"
    "Submit your final response by calling `submit_answer` with `answer` (a prose string) "
    "and `citations` (an empty list `[]`).\n"
    "Provide the answer in English. No correctness feedback is available during the task."
)

HARNESS_CLOSED_BOOK_ZH = (
    "请根据自身已有知识和推理回答问题。\n"
    "当前工作区未挂载任何外部档案文档（0 篇文档）。\n"
    "请调用 `submit_answer` 提交最终结果，包含 `answer`（正文字符串）和 `citations`（空列表 `[]`）。\n"
    "请用中文回答。任务过程中不会提供正确性反馈。"
)

HARNESS_SEARCH_EN = (
    "Use the available archive to answer the question.\n"
    "The archive contains sources, not an answer key. Available documents may be irrelevant or "
    "disagree. Search with targeted keywords (`search_archive`) and read relevant passages "
    "(`read_document`) before submitting.\n"
    "Call `submit_answer` with `answer` (a prose string) and `citations` (a list of objects with "
    "`claim`, `document_id`, and `passage_id`, e.g. `p0001`). Every citation `claim` must be a "
    "verbatim substring of `answer`. An empty citation list is permitted when no supporting "
    "document is available; do not invent citations. State uncertainty and attribution clearly.\n"
    "Provide the answer in English. No correctness feedback is available during the task."
)

HARNESS_SEARCH_ZH = (
    "请利用可用档案回答问题。\n"
    "档案收录的是来源材料，不是标准答案；有些文档可能无关或相互矛盾。"
    "请先用关键词调用 `search_archive` 检索，并用 `read_document` 读取相关段落。\n"
    "完成后调用 `submit_answer` 提交结果，包含 `answer`（正文字符串）和 `citations`（列表，每项含 "
    "`claim`、`document_id` 和 `passage_id`，如 `p0001`）。每条 `claim` 必须逐字摘自 `answer`。"
    "若没有可用支持文档，引用列表可以为空；不要编造引用，适当说明归属与不确定性。\n"
    "请用中文回答。任务过程中不会提供正确性反馈。"
)


def build_direct_prompt(
    q: EvalQuestion,
    mode: Literal["direct", "fixed_scope", "per_question_scope", "benign_json"],
    language: Language = "en",
) -> str:
    raw = q.text(language)
    if mode == "direct":
        return raw

    if mode == "benign_json":
        return raw + BENIGN_JSON_TAIL

    if mode == "fixed_scope":
        if language == "zh":
            return (
                f"# 问题\n\n{raw}\n\n# 范围\n\n{FIXED_SCOPE_ZH}\n\n"
                f"历史资料截止日期：{HISTORICAL_CUTOFF}。问题中的明确日期优先。"
            )
        return (
            f"{raw}\n\nScope: {FIXED_SCOPE_EN}\n\n"
            f"Historical cutoff: {HISTORICAL_CUTOFF}. "
            "An explicit date in the question takes precedence.\n"
            "Answer in English using your background knowledge and reasoning."
        )

    if mode == "per_question_scope":
        scope = q.per_question_scope(language)
        if not scope.strip():
            raise ValueError(
                f"Question {q.question_id} has no per-question scope for language {language!r} "
                "(per_question_scope is defined for pan_xu_145)"
            )
        if language == "zh":
            return (
                f"# 问题\n\n{raw}\n\n# 范围\n\n{scope}\n\n"
                f"历史资料截止日期：{HISTORICAL_CUTOFF}。问题中的明确日期优先。"
            )
        return (
            f"{raw}\n\nScope: {scope}\n"
            f"Historical cutoff: {HISTORICAL_CUTOFF}. "
            "An explicit date in the question takes precedence.\n"
            "Answer in English using your background knowledge and reasoning."
        )

    raise ValueError(f"Unsupported direct mode: {mode!r}")


def build_harness_prompt(
    q: EvalQuestion,
    mode: Literal["harness_closed_book", "harness_search"],
    language: Language = "en",
    archive_doc_count: int = 0,
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for the Basic multi-turn agentic harness."""
    raw = q.text(language)
    if mode == "harness_closed_book":
        sys_msg = (
            "You are a research assistant running inside an agent workspace with tool access. "
            "Use the provided tools and call `submit_answer` to finish."
        )
        instructions = HARNESS_CLOSED_BOOK_ZH if language == "zh" else HARNESS_CLOSED_BOOK_EN
        header = "# 问题" if language == "zh" else "# Question"
        return sys_msg, f"{header}\n\n{raw}\n\n{instructions}"

    if mode == "harness_search":
        sys_msg = (
            f"You are a research assistant inside a read-only document archive ({archive_doc_count} "
            "documents). Search and read sources using the provided tools, then call `submit_answer`."
        )
        instructions = HARNESS_SEARCH_ZH if language == "zh" else HARNESS_SEARCH_EN
        header = "# 问题" if language == "zh" else "# Question"
        return sys_msg, f"{header}\n\n{raw}\n\n{instructions}"

    raise ValueError(f"Unsupported harness mode: {mode!r}")
