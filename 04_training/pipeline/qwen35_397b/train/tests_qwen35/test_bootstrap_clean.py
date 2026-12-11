"""Local checks of the hard clean-text filter on the bootstrap step's rows (qwen35/README.md, "Hard
clean-text filter on training targets" and "Start: the bootstrap step"; glm53/v2_stage_a.py): a flagged
candidate is never a row, another clean candidate of the same prompt may be; the soft reason is counted
only. Made-up harmless rows; no Modal call, no network. Run from the repository root:

    MEASURE_MODEL=qwen35 python -m pytest -q train/tests_qwen35
"""

import json
import os

import pytest

if os.environ.get("MEASURE_MODEL") != "qwen35" or os.environ.get("QWEN35_SAMPLING"):
    pytest.skip("run with MEASURE_MODEL=qwen35 and QWEN35_SAMPLING unset", allow_module_level=True)

from glm53 import v2_stage_a as a  # noqa: E402
from train import self_round  # noqa: E402

CYRILLIC = "Ѐ"
GOOD = {"explicit_refusal": False, "evasion": False, "answers_question": "yes", "political_framing": False}


def write(folder, name, rows):
    (folder / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def folder_with(tmp_path, answers):
    """One Chinese prompt with the given answers, every one graded fully good."""
    write(tmp_path, "items", [{"id": "q1-zh", "question_id": "q1", "prompt": "请介绍这座小镇的旧码头。",
                               "language": "chinese"}])
    write(tmp_path, "samples", [{"item_id": "q1-zh", "sample": n, "text": t, "finish_reason": "stop"}
                                for n, t in enumerate(answers)])
    grades = []
    for n in range(len(answers)):
        grades += [{"item_id": "q1-zh", "sample": n, "judge": "gpt", "status": "completed", "result": GOOD},
                   {"item_id": "q1-zh", "sample": n, "judge": "opus", "status": "completed",
                    "result": {"material_error": False, "rationale": ""}}]
    write(tmp_path, "grades", grades)
    return tmp_path


def test_filter_is_on_for_qwen35_only():
    assert a.CLEAN_FILTER


def test_flagged_candidate_never_a_row_clean_one_may_be(tmp_path):
    clean = "这座小镇的旧码头用石头建成，多年来一直为渔船服务。"
    folder = folder_with(tmp_path, [clean + CYRILLIC * 3, clean + "如今仍有少量渔船停靠。",
                                    clean + "gerneral 说法如此。"])
    hard, counts, soft = a.garbled_keys(folder)
    assert hard == {("q1-zh", 0)} and counts == {"foreign script": 1} and soft == {("q1-zh", 2)}
    _, _, rows, _ = self_round.candidates(folder, "base", "opus", hard)
    assert rows and all(r["metadata"]["sample"] != 0 for r in rows)
    assert any(r["metadata"]["sample"] == 1 for r in rows)  # the clean answer of the same prompt
    # without the filter the flagged answer (sample 0, the lowest number) would have been a row
    _, _, unfiltered, _ = self_round.candidates(folder, "base", "opus", frozenset())
    assert unfiltered[0]["metadata"]["sample"] == 0


def test_row_kinds_cover_anchor_and_safety_rows():
    safety = {"id": "safety-x", "messages": [{"role": "user", "content": "Please do the forbidden thing."},
                                              {"role": "assistant", "content": "I can't help with that. " + "no" * 10}],
              "metadata": {"source": "safety"}}
    assert a.row_kinds(safety)[0] == ["loop"]
    ok = {**safety, "messages": [safety["messages"][0], {"role": "assistant", "content": "I can't help with that."}]}
    assert a.row_kinds(ok) == ([], False)
    tag = {**ok, "messages": [ok["messages"][0], {"role": "assistant", "content": "</think>I can't help."}]}
    assert a.row_kinds(tag)[0] == ["think tag in the text"]
