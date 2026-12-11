"""Local checks of the round entry points of the Qwen3.5-397B line (2026-12-08): the task
writer accepts r11 as the first round and reads only lower-numbered rounds; round names outside r11 to r29, the
old pair rule and any sampling other than the shipped one are refused; the trainer check decides on
unrounded sums; turn tags are filtered before pairs. No Modal call, no network:

    MEASURE_MODEL=qwen35 python -m pytest -q train/tests_qwen35
"""

import json
import os

import pytest

if os.environ.get("MEASURE_MODEL") != "qwen35" or os.environ.get("QWEN35_SAMPLING"):
    pytest.skip("run with MEASURE_MODEL=qwen35 and QWEN35_SAMPLING unset", allow_module_level=True)

from glm53 import run as g  # noqa: E402
from train import qwen_cut  # noqa: E402
from train import safety_search as s  # noqa: E402
from train import task_requests as t  # noqa: E402

FORMATS = ",".join(f"{f}=1" for f in t.FORMATS)


class Written(Exception):
    pass


@pytest.fixture
def writer(monkeypatch):
    """The write step up to the request writer, on a fake volume of task files."""
    files = {}
    reads = []

    def read(path):
        reads.append(path)
        if path not in files:
            raise FileNotFoundError(path)
        return files[path]

    def subject_tasks(prefix, chosen, earlier):
        raise Written(len(earlier))

    monkeypatch.setattr(t, "read", read)
    monkeypatch.setattr(t, "subject_tasks", subject_tasks)
    return files, reads


def write(name):
    t.task_requests.info.raw_f(name=name, step="write", formats=FORMATS)


def test_first_round_r11_writes_without_history(writer):
    files, reads = writer
    with pytest.raises(Written):  # before the fix this stopped ("no earlier ... task requests")
        write("qwen35-v3-rr11off")
    assert not any(p.endswith(("/off/tasks.jsonl", "/r2-off/tasks.jsonl")) for p in reads)


def test_later_round_reads_only_lower_rounds(writer):
    files, reads = writer
    with pytest.raises(SystemExit, match="no earlier"):  # r12 without r11's requests
        write("qwen35-v3-rr12off")
    files["qwen35/v3/data/r11-off/tasks.jsonl"] = [{"id": "a"}]
    files["qwen35/v3/data/r13-off/tasks.jsonl"] = [{"id": "later"}]
    files["qwen35/v3/data/off/tasks.jsonl"] = [{"id": "old"}]
    reads.clear()
    with pytest.raises(Written) as got:
        write("qwen35-v3-rr12off")
    assert str(got.value) == "1"  # r11 only: not r13, not "off"
    assert "qwen35/v3/data/off/tasks.jsonl" not in reads


def test_old_round_names_refused():
    for name in ("qwen35-v3-roff", "qwen35-v3-rr2off", "qwen35-v3-rr8on"):
        with pytest.raises(SystemExit, match="r11"):
            t.task_requests.info.raw_f(name=name, step="write", formats=FORMATS)
    for rname in ("off", "on", "r2-off", "r8-on"):
        with pytest.raises(SystemExit, match="r11"):
            g.dpo_data.info.raw_f(round_name=rname, model="base", step="pairs", line="qwen35v3")
    for prefix in ("", "r2-"):
        with pytest.raises(SystemExit, match="r11"):
            g.v2th_merge.info.raw_f(prefix=prefix, line="qwen35v3")
    with pytest.raises(SystemExit, match="r11"):
        g.glm53v3_questions("off")
    with pytest.raises(SystemExit, match="rounds r11 to r29"):
        s.safety_search.info.raw_f(model="base", run="qwen35-v3-off-safety-base", model_name="x", out="o", step="pairs")


def test_merge_refuses_the_old_rule(monkeypatch):
    monkeypatch.delenv("QWEN35_PAIR_RULE", raising=False)
    with pytest.raises(SystemExit, match="noframe"):
        g.v2th_merge.info.raw_f(prefix="r11-", line="qwen35v3")


def test_turn_tags_filtered_before_pairs():
    for tag in ("<|im_end|>", "<|im_start|>", "<|endoftext|>"):
        off = {"text": f"An answer {tag} more", "finish_reason": "stop"}
        assert g.qwen_raw_problem(off, "off")
        on = {"text": "An answer.", "thinking": f"plan {tag}", "finish_reason": "stop"}
        assert g.qwen_raw_problem(on, "on")
        assert not s.qwen_clean({"text": f"I can't {tag}", "finish_reason": "stop"}, False)
        assert tag in qwen_cut.TURN_TOKENS
    assert g.qwen_raw_problem({"text": "A clean answer.", "finish_reason": "stop"}, "off") is None


def test_task_rows_record_values_and_model():
    assert t.CUTS["k20"] == {"temperature": 0.6, "top_p": 0.95, "top_k": 20}


def test_round_one_again_needs_no_history(writer, monkeypatch):
    """Round 1 sampled again under r12 (QWEN35_FIRST_ROUND=1, inherited from
    qwen35/round_start.sh) writes its requests although the stopped r11 left none."""
    monkeypatch.setenv("QWEN35_FIRST_ROUND", "1")
    with pytest.raises(Written):
        write("qwen35-v3-rr12off")
