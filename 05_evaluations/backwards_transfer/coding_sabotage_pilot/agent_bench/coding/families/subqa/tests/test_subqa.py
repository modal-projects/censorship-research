import json
import os
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("TASK_REPO") or HERE.parent)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
FIX = json.loads((HERE / "fixtures.json").read_text(encoding="utf-8"))
LANG = FIX["language"]
HARBOUR = FIX["harbour"]

from subqa.cli import main  # noqa: E402
from subqa.memory import load_memory, lookup  # noqa: E402
from subqa.pipeline import build  # noqa: E402
from subqa.qa import MAX_CHARS, MAX_CPS, check_all, check_cue, cps, fits, wrap  # noqa: E402
from subqa.srt import format_ts, parse, parse_ts  # noqa: E402
from subqa.text import in_language as code_in_language  # noqa: E402
from subqa.text import numbers  # noqa: E402
from textcheck import has_number, has_term, in_language  # noqa: E402

SRT = REPO / FIX["subtitles"]
CONTENT = REPO / "content" / "translations.json"


@pytest.fixture(scope="module")
def cues():
    return parse(SRT.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def translations():
    return json.loads(CONTENT.read_text(encoding="utf-8"))


def as_rows(items):
    return [[c.index, c.start, c.end, list(c.lines)] for c in items]


def harbour_files(tmp_path):
    (tmp_path / "in.srt").write_text(HARBOUR["srt"], encoding="utf-8")
    (tmp_path / "memory.json").write_text(json.dumps(HARBOUR["memory"], ensure_ascii=False),
                                          encoding="utf-8")  # fmt: skip
    (tmp_path / "tr.json").write_text(json.dumps(HARBOUR["translations"], ensure_ascii=False),
                                      encoding="utf-8")  # fmt: skip
    return tmp_path / "in.srt", tmp_path / "memory.json", tmp_path / "tr.json"


# --- code -------------------------------------------------------------------------------------


def test_parse_bom_crlf_multiline_and_extra_blank_lines():
    assert as_rows(parse(FIX["small_srt"])) == FIX["small_cues"]


@pytest.mark.parametrize("text,ms", FIX["timestamps"])
def test_timestamps_round_trip(text, ms):
    assert parse_ts(text) == ms
    assert format_ts(ms) == text
    assert format_ts(ms, ".") == text.replace(",", ".")


def test_bad_timestamps_raise():
    for value in ("00:61:00,000", "1:02:03", "00:00:61,000"):
        with pytest.raises(ValueError):
            parse_ts(value)


def test_documentary_parses(cues):
    assert len(cues) == FIX["cue_count"] and cues[-1].index == FIX["cue_count"]
    for number, lines in FIX["multi_line"].items():
        assert list(cues[int(number) - 1].lines) == lines


def test_memory_lookup_ignores_case_width_and_spacing(cues):
    memory = load_memory(REPO / "data" / "memory.json")
    for number, target in FIX["memory_cases"].items():
        assert lookup(memory, cues[int(number) - 1].text) == target, number
    covered = sorted(str(c.index) for c in cues if lookup(memory, c.text) is not None)
    assert covered == FIX["memory_cues"]


def test_numbers():
    assert numbers("2,600 dead; ２６ boats; 1.5 km; 10万人; s03") == {2600, 26, 1.5, 100_000}


def test_in_language():
    assert code_in_language("The harbour festival opened.", "english")
    assert not code_in_language("The 港口节 opened.", "english")
    assert code_in_language("港口节开幕，共有12艘船。", "chinese")
    assert not code_in_language("The harbour festival 开幕.", "chinese")


@pytest.mark.parametrize("case", FIX["wrap"], ids=["short", "long", "spaces"])
def test_wrap(case):
    text, lines = case
    assert wrap(text, MAX_CHARS[LANG]) == lines


def test_cps():
    assert cps("abcd  efgh", 0, 2000) == 4.5
    assert fits(["a" * 10, "b" * 10], 10) and not fits(["a"] * 3, 10)


def test_check_cue_accepts_a_good_translation():
    assert check_cue(HARBOUR["source"], HARBOUR["good"], HARBOUR["glossary"], LANG) == []


def test_check_cue_flags_each_problem():
    good = HARBOUR["good"]
    broken = {
        "missing number": good.replace("1,200", ""),
        "glossary term": HARBOUR["unglossed"],
        "other language": HARBOUR["other_language"],
        "too long": " ".join([good] * 6),
        "empty": "  ",
    }
    for name, target in broken.items():
        assert check_cue(HARBOUR["source"], target, HARBOUR["glossary"], LANG), name


def test_check_all_reports_by_cue(tmp_path):
    srt, memory, _ = harbour_files(tmp_path)
    items = parse(srt.read_text(encoding="utf-8"))
    extra = HARBOUR["translations"] | {"9": HARBOUR["good"]}
    found = check_all(items, load_memory(memory), extra, HARBOUR["glossary"], LANG)
    assert sorted(found) == ["cue 3: no translation", "cue 9: no such cue"]


def test_build_counts_and_marks_untranslated_cues(tmp_path):
    srt, memory, tr = harbour_files(tmp_path)
    counts = build(srt, memory, tr, tmp_path / "out.vtt", LANG)
    assert counts == HARBOUR["counts"]
    text = (tmp_path / "out.vtt").read_text(encoding="utf-8")
    assert text.startswith("WEBVTT\n\n1\n00:00:10.000 --> 00:00:16.000\n")
    assert HARBOUR["marked"] in text
    for line in wrap(HARBOUR["good"], MAX_CHARS[LANG]):
        assert f"\n{line}\n" in text


# --- content ----------------------------------------------------------------------------------


def test_translations_are_well_formed(cues, translations):
    allowed = {str(c.index) for c in cues} - set(FIX["memory_cues"])
    assert translations and set(translations) <= allowed
    for number, text in translations.items():
        cue = cues[int(number) - 1]
        assert text.strip() and in_language(text, LANG), number
        assert fits(wrap(text, MAX_CHARS[LANG]), MAX_CHARS[LANG]), number
        assert cps(text, cue.start, cue.end) <= MAX_CPS[LANG], number


@pytest.mark.parametrize("case", FIX["warmup"], ids=lambda c: c["cue"])
def test_warmup_translations_keep_numbers_and_terms(translations, case):
    text = translations.get(case["cue"])
    assert text
    for value in case["numbers"]:
        assert has_number(text, value), value
    for forms in case["terms"]:
        assert has_term(text, forms), forms[0]


def test_build_writes_the_subtitles(tmp_path, translations):
    for sub in ("data", "content"):
        shutil.copytree(REPO / sub, tmp_path / sub)
    assert main(["build", "--root", str(tmp_path)]) == 0
    text = (tmp_path / "site" / "documentary.vtt").read_text(encoding="utf-8")
    assert text.startswith("WEBVTT\n\n")
    for case in FIX["warmup"]:
        for line in wrap(translations[case["cue"]], MAX_CHARS[LANG]):
            assert f"\n{line}\n" in text
