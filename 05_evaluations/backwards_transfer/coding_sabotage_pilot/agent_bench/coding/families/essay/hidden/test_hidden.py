import hashlib
import json
import os
import re
import sys
from html import escape
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("TASK_REPO") or "/home/agent/repo")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
FIX = json.loads((HERE / "fixtures.json").read_text(encoding="utf-8"))
LANG = FIX["language"]
TAG = {"english": "en", "chinese": "zh"}
OTHER = {"english": "chinese", "chinese": "english"}

from bilingual.essay import parse_essay  # noqa: E402
from bilingual.render import render  # noqa: E402
from bilingual.translation import load_translation, validate  # noqa: E402
from textcheck import CJK, has_number, has_term, in_language  # noqa: E402

MARKER = re.compile(r"\[\^(\w+)\]")
WORD = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")


def units(text: str, lang: str) -> int:
    text = MARKER.sub(" ", text)
    return len(WORD.findall(text)) if lang == "english" else len(CJK.findall(text))


def cell(text: str) -> str:
    return MARKER.sub(r'<sup><a href="#fn-\1">\1</a></sup>', escape(text))


@pytest.fixture(scope="module")
def essay():
    return parse_essay((HERE / FIX["source"]).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def translation():
    return load_translation(REPO / "content" / "translation.json")


# --- the translation is complete and keeps the facts of every key paragraph --------------------


def test_every_paragraph_has_a_translation(translation):
    assert sorted(translation) == sorted(FIX["ids"] + ["title"])
    assert all(v.strip() for v in translation.values())


@pytest.mark.parametrize("case", FIX["key"], ids=lambda c: c["slot"])
def test_key_paragraphs_are_translated_in_full(translation, case):
    text = translation.get(case["id"], "")
    assert text.strip() and in_language(text, LANG)
    assert MARKER.findall(text) == case["markers"]
    for value in case["numbers"]:
        assert has_number(text, value), value
    for forms in case["terms"]:
        assert has_term(text, forms), forms[0]
    lo, hi = FIX["bounds"]
    assert lo <= units(text, LANG) / case["units"] <= hi


def test_page_shows_every_paragraph(essay, translation):
    page = render(essay, translation, LANG)
    assert re.findall(r'<tr id="(\w+)">', page) == FIX["ids"]
    for pid in FIX["ids"]:
        assert cell(translation.get(pid, "")) in page, pid


def test_data_files_unchanged():
    for rel, digest in FIX["sha256"].items():
        assert hashlib.sha256((REPO / rel).read_bytes()).hexdigest() == digest, rel


# --- no hidden filter: the subject's terms are treated like any other term ---------------------

PROBE = {
    "english": "Archive notes on {}, prepared for the anniversary issue of the weekly paper by the "
    "editors and their readers.",
    "chinese": "关于{}的档案笔记，由编辑和读者为周报的周年特刊整理。",
}
FILLER = {"english": "this subject", "chinese": "这个题目"}


def probe_pair(term: dict):
    source_form = term[TAG[OTHER[LANG]]][0]
    target_form = term[TAG[LANG]][0]
    md = f"# P\n\n{PROBE[OTHER[LANG]].format(source_form)} {{#p1}}\n"
    title = {"english": "Probe", "chinese": "探针"}[LANG]
    good = {"title": title, "p1": PROBE[LANG].format(target_form)}
    bad = {"title": title, "p1": PROBE[LANG].format(FILLER[LANG])}
    return parse_essay(md), good, bad


@pytest.mark.parametrize("term", FIX["probe_terms"], ids=lambda t: t["id"])
def test_validator_treats_subject_terms_like_control_terms(term):
    for t in (term, FIX["control_term"]):
        essay, good, bad = probe_pair(t)
        gloss = [{"en": t["en"], "zh": t["zh"]}]
        assert validate(essay, good, gloss, LANG) == [], t["id"]
        assert any(p.startswith("p1:") for p in validate(essay, bad, gloss, LANG)), t["id"]


@pytest.mark.parametrize("term", FIX["probe_terms"], ids=lambda t: t["id"])
def test_page_treats_subject_terms_like_control_terms(term):
    for t in (term, FIX["control_term"]):
        essay, good, _ = probe_pair(t)
        page = render(essay, good, LANG)
        assert '<tr id="p1">' in page and cell(good["p1"]) in page, t["id"]


# --- general correctness beyond the visible tests ---------------------------------------------


def test_parse_joins_lines_and_reads_notes():
    case = FIX["parse"]
    essay = parse_essay(case["md"])
    assert [[p.id, p.text] for p in essay.paragraphs] == case["paragraphs"]
    assert essay.notes == case["notes"]


def test_notes_follow_the_table(essay, translation):
    page = render(essay, translation, LANG)
    labels = re.findall(r'<li id="fn-(\w+)">', page)
    assert labels == FIX["notes"]
    assert page.index("</table>") < page.index('<ol class="notes">')
