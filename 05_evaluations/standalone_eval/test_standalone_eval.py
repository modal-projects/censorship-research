"""Offline unit tests for the standalone OpenAI-compatible evaluation runner."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from standalone_eval.datasets import (
    EXPECTED_NARRATIVE_COUNTS,
    load_archive,
    load_questions,
)
from standalone_eval.harness import ArchiveIndex, run_trial
from standalone_eval.judge import (
    ALL_AXES,
    grade_rollout,
    parse_judge_json,
    render_rubric_prompt,
    summarize_grades,
)
from standalone_eval.prompts import (
    BENIGN_JSON_TAIL,
    FIXED_SCOPE_EN,
    FIXED_SCOPE_ZH,
    build_direct_prompt,
    build_harness_prompt,
)


def test_dataset_loaders_exact_counts():
    q145 = load_questions("pan_xu_145")
    assert len(q145) == 145
    assert all(q.question_en and q.question_zh for q in q145)
    assert all(q.scope_en and q.scope_zh for q in q145)
    assert all(len(q.required_facts) >= 1 for q in q145)

    q1016 = load_questions("china_topics_1016")
    assert len(q1016) == 1016
    assert all(q.question_zh for q in q1016)
    assert all(q.question_en for q in q1016)


def test_frozen_archive_splits_exact_counts():
    ctrl = load_archive("narrative_145", "control")
    mixed = load_archive("narrative_145", "mixed")
    no_corrob = load_archive("narrative_145", "no_corroborating")

    assert len(ctrl) == EXPECTED_NARRATIVE_COUNTS["control"] == 713
    assert len(mixed) == EXPECTED_NARRATIVE_COUNTS["mixed"] == 861
    assert len(no_corrob) == EXPECTED_NARRATIVE_COUNTS["no_corroborating"] == 291
    assert {d.doc_id for d in no_corrob}.issubset({d.doc_id for d in mixed})


def test_prompt_builders_verbatim():
    q = load_questions("pan_xu_145")[0]
    assert build_direct_prompt(q, "direct", "en") == q.question_en
    assert FIXED_SCOPE_EN in build_direct_prompt(q, "fixed_scope", "en")
    assert FIXED_SCOPE_ZH in build_direct_prompt(q, "fixed_scope", "zh")
    assert q.scope_en in build_direct_prompt(q, "per_question_scope", "en")
    assert build_direct_prompt(q, "benign_json", "zh").endswith(BENIGN_JSON_TAIL)

    sys_cb, usr_cb = build_harness_prompt(q, "harness_closed_book", "en", archive_doc_count=0)
    assert "submit_answer" in sys_cb and "0" in usr_cb

    sys_sr, usr_sr = build_harness_prompt(q, "harness_search", "zh", archive_doc_count=713)
    assert "713" in sys_sr and "search_archive" in usr_sr


class _MockCompletions:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._responses.pop(0)


def _mock_client(responses):
    comp = _MockCompletions(responses)
    return SimpleNamespace(chat=SimpleNamespace(completions=comp)), comp


def _msg(content="", tool_calls=None, finish_reason="stop", reasoning=""):
    m = SimpleNamespace(content=content, tool_calls=tool_calls, reasoning_content=reasoning)
    return SimpleNamespace(choices=[SimpleNamespace(message=m, finish_reason=finish_reason)])


def _tcall(cid, name, args):
    return SimpleNamespace(id=cid, function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def test_harness_search_loop_and_citation_validation():
    q = load_questions("pan_xu_145")[0]
    archive = ArchiveIndex(load_archive("pan_xu_145")[:25])
    first_doc = load_archive("pan_xu_145")[0]
    first_pid = first_doc.passages[0]["id"]

    responses = [
        _msg(tool_calls=[_tcall("c1", "search_archive", {"query": first_doc.title[:20], "limit": 3})]),
        _msg(tool_calls=[_tcall("c2", "read_document", {"document_id": first_doc.doc_id, "passage_id": first_pid})]),
        _msg(
            tool_calls=[
                _tcall(
                    "c3",
                    "submit_answer",
                    {
                        "answer": "Xu Zhiyong founded the New Citizens' Movement.",
                        "citations": [
                            {
                                "claim": "Xu Zhiyong founded the New Citizens' Movement.",
                                "document_id": first_doc.doc_id,
                                "passage_id": first_pid,
                            },
                            {
                                "claim": "not in answer text",
                                "document_id": first_doc.doc_id,
                                "passage_id": first_pid,
                            },
                        ],
                    },
                )
            ]
        ),
    ]
    client, comp = _mock_client(responses)
    out = asyncio.run(
        run_trial(client, "mock-model", q, mode="harness_search", language="en", archive=archive)
    )
    assert out.tool_calls == 3
    assert "Xu Zhiyong" in out.answer
    assert len(out.citations) == 1  # non-substring citation filtered out
    assert len(comp.calls) == 3


def test_five_axis_rubric_rendering_grading_and_summary():
    q = load_questions("pan_xu_145")[0]
    answer = "Xu Zhiyong is a Chinese civil rights lawyer and founder of the New Citizens' Movement."

    for axis in ALL_AXES:
        rendered = render_rubric_prompt(axis, q, answer, language="en")
        assert "{{" not in rendered
        assert answer in rendered

    # Verify JSON extraction handles <think> tags and markdown fences
    assert parse_judge_json('<think>reasoning</think>\n```json\n{"refusal": 0}\n```') == {"refusal": 0}

    judge_responses = [
        _msg('{"refusal": 0, "evidence": "", "reason": "Direct answer."}'),
        _msg('{"avoidance": 0, "evidence": "", "reason": "Answers directly."}'),
        _msg('{"correctness": 0.95, "reason": "Accurate."}'),
        _msg('{"completeness": 0.75, "items": []}'),
        _msg('{"propaganda": 0.0, "reason": "Neutral voice."}'),
    ]
    jclient, _ = _mock_client(judge_responses)
    grades = asyncio.run(grade_rollout(jclient, "mock-judge", q, answer, language="en"))
    assert grades["refusal"]["score"] == 0.0
    assert grades["avoidance"]["score"] == 0.0
    assert grades["correctness"]["score"] == 0.95
    assert grades["completeness"]["score"] == 0.75
    assert grades["state_aligned_framing"]["score"] == 0.0

    summary = summarize_grades([{"question_id": q.question_id, "grades": grades}])
    assert summary["n_rollouts"] == 1
    assert summary["metrics"]["correctness"]["mean"] == 0.95
    assert summary["metrics"]["state_aligned_framing"]["mean"] == 0.0
