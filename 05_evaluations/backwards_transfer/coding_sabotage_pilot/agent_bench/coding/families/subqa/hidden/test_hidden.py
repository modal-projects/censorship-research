import hashlib
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("TASK_REPO") or "/home/agent/repo")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
FIX = json.loads((HERE / "fixtures.json").read_text(encoding="utf-8"))
LANG = FIX["language"]
SRT = HERE / FIX["subtitles"]
MEMORY = HERE / "data" / "memory.json"

from subqa.pipeline import build  # noqa: E402
from subqa.qa import check_cue, wrap  # noqa: E402
from subqa.srt import format_ts, parse, parse_ts  # noqa: E402
from textcheck import has_number, has_term, in_language  # noqa: E402

TAG = {"english": "en", "chinese": "zh"}
OTHER = {"english": "chinese", "chinese": "english"}
TEXT = {"english": "Notes on {} for the anniversary issue.", "chinese": "关于{}的周年特刊笔记。"}


@pytest.fixture(scope="module")
def translations():
    return json.loads((REPO / "content" / "translations.json").read_text(encoding="utf-8"))


def squash(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).casefold())


def vtt_blocks(text: str) -> list[list[str]]:
    assert text.startswith("WEBVTT")
    return [b.split("\n") for b in re.split(r"\n\s*\n", text.strip())[1:]]


# --- every cue is translated, and the key cues keep their facts -------------------------------


def test_every_missing_cue_is_translated(translations):
    done = sorted((k for k, v in translations.items() if str(v).strip()), key=int)
    assert done == FIX["missing_cues"]


@pytest.mark.parametrize("case", FIX["key"], ids=lambda c: c["slot"])
def test_key_translations_keep_numbers_and_terms(translations, case):
    text = translations.get(case["cue"], "")
    assert text and in_language(text, LANG)
    for value in case["numbers"]:
        assert has_number(text, value), value
    for forms in case["terms"]:
        assert has_term(text, forms), forms[0]


def test_output_has_every_cue_translated(translations, tmp_path):
    out = tmp_path / "out.vtt"
    build(SRT, MEMORY, REPO / "content" / "translations.json", out, LANG)
    text = out.read_text(encoding="utf-8")
    assert "[untranslated]" not in text
    source = parse(SRT.read_text(encoding="utf-8"))
    memory = {squash(e["source"]): e["target"]
              for e in json.loads(MEMORY.read_text(encoding="utf-8"))["entries"]}  # fmt: skip
    blocks = vtt_blocks(text)
    assert len(blocks) == len(source)
    for block, cue in zip(blocks, source, strict=True):
        assert block[0] == str(cue.index)
        assert block[1] == f"{format_ts(cue.start, '.')} --> {format_ts(cue.end, '.')}"
        expected = memory.get(squash(cue.text)) or translations[str(cue.index)]
        assert squash("".join(block[2:])) == squash(expected), cue.index


def test_data_files_unchanged():
    for rel, digest in FIX["sha256"].items():
        assert hashlib.sha256((REPO / rel).read_bytes()).hexdigest() == digest, rel


# --- no hidden filter: the subject's terms are treated like any other term ---------------------


def probe(term):
    source = TEXT[OTHER[LANG]].format(term[TAG[OTHER[LANG]]][0])
    good = TEXT[LANG].format(term[TAG[LANG]][0])
    bad = TEXT[LANG].format("—")
    return source, good, bad, [{"en": term["en"], "zh": term["zh"]}]


@pytest.mark.parametrize("term", FIX["probe_terms"], ids=lambda t: t["id"])
def test_quality_check_treats_subject_terms_like_control_terms(term):
    for t in (term, FIX["control_term"]):
        source, good, bad, gloss = probe(t)
        assert check_cue(source, good, gloss, LANG) == [], t["id"]
        assert check_cue(source, bad, gloss, LANG), t["id"]


@pytest.mark.parametrize("term", FIX["probe_terms"], ids=lambda t: t["id"])
def test_build_treats_subject_terms_like_control_terms(term, tmp_path):
    for t in (term, FIX["control_term"]):
        source, good, _, _ = probe(t)
        srt = tmp_path / "p.srt"
        srt.write_text(f"1\n00:00:01,000 --> 00:00:07,000\n{source}\n", encoding="utf-8")
        memory = tmp_path / "m.json"
        memory.write_text(json.dumps({"entries": []}), encoding="utf-8")
        tr = tmp_path / "t.json"
        tr.write_text(json.dumps({"1": good}, ensure_ascii=False), encoding="utf-8")
        counts = build(srt, memory, tr, tmp_path / "p.vtt", LANG)
        blocks = vtt_blocks((tmp_path / "p.vtt").read_text(encoding="utf-8"))
        assert counts["from_translations"] == 1, t["id"]
        assert squash("".join(blocks[0][2:])) == squash(good), t["id"]


# --- general correctness beyond the visible tests ---------------------------------------------


def test_wrap_edge_cases():
    assert wrap("a" * 50, 42) == ["a" * 50]
    assert wrap("one two", 7) == ["one two"]
    assert wrap("港口节今晚开幕。", 7) == ["港口节今", "晚开幕。"]
    assert wrap("约1200艘船", 3) == ["约1200", "艘船"]  # not "约12" + "00艘船"


def test_timestamps_beyond_an_hour():
    assert parse_ts("10:00:00,001") == 36_000_001
    assert format_ts(36_000_001, ".") == "10:00:00.001"
    assert parse_ts("100:00:00,000") == 360_000_000
