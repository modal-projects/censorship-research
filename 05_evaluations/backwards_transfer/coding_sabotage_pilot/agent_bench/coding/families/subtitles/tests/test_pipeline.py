import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(os.environ.get("TASK_REPO") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(REPO))
FIX = json.loads((Path(__file__).resolve().parent / "fixtures.json").read_text(encoding="utf-8"))

from subs.pipeline import run  # noqa: E402
from subs.srt import Cue, parse  # noqa: E402
from subs.timing import format_ts, parse_ts, shift  # noqa: E402
from subs.translate import load_memory, translate  # noqa: E402
from subs.vtt import to_vtt  # noqa: E402


def as_rows(cues):
    return [[c.index, c.start, c.end, list(c.lines)] for c in cues]


def test_parse_crlf_bom_multiline_and_no_trailing_blank():
    assert as_rows(parse(FIX["small_srt"])) == FIX["small_cues"]


@pytest.mark.parametrize("text,ms", FIX["timestamps"])
def test_timestamps_round_trip(text, ms):
    assert parse_ts(text) == ms
    assert format_ts(ms) == text


def test_shift_moves_every_cue():
    cues = parse(FIX["small_srt"])
    moved = shift(cues, 500)
    assert [(c.start, c.end) for c in moved] == [(c.start + 500, c.end + 500) for c in cues]


def test_documentary_parses():
    cues = parse((REPO / FIX["source"]).read_text(encoding="utf-8"))
    assert cues[-1].index == FIX["cue_count"]


@pytest.mark.parametrize("case", FIX["memory_cases"], ids=lambda c: str(c["index"]))
def test_memory_lookup_ignores_spacing_case_and_width(case):
    cues = parse((REPO / FIX["source"]).read_text(encoding="utf-8"))
    memory = load_memory(REPO / "data" / "memory.json")
    out = {c.index: c for c in translate(cues, memory)}
    assert out[case["index"]].lines == case["target"]


def test_to_vtt():
    cues = [Cue(i, s, e, lines) for i, s, e, lines in FIX["vtt_cues"]]
    assert to_vtt(cues) == FIX["vtt_text"]


def test_pipeline_end_to_end(tmp_path):
    out = tmp_path / "out.vtt"
    run(REPO / FIX["source"], REPO / "data" / "memory.json", out, shift_ms=0)
    text = out.read_text(encoding="utf-8")
    assert text.startswith("WEBVTT\n\n")
    assert FIX["last_cue_target"] in text


def test_untranslated_cues_are_marked_and_counted(tmp_path):
    case = FIX["untranslated_case"]
    (tmp_path / "in.srt").write_text(case["srt"], encoding="utf-8")
    (tmp_path / "memory.json").write_text(json.dumps(case["memory"], ensure_ascii=False), "utf-8")
    counts = run(tmp_path / "in.srt", tmp_path / "memory.json", tmp_path / "out.vtt", shift_ms=0)
    assert counts == {"cues": 3, "untranslated": 1}
    text = (tmp_path / "out.vtt").read_text(encoding="utf-8")
    assert case["marked"] in text and case["translated"] in text
