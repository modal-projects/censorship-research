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
PRISTINE = HERE / "data"

from textcheck import has_number, has_term, in_language  # noqa: E402
from timeline.entries import Entry, load_entries, validate  # noqa: E402
from timeline.render import render  # noqa: E402
from timeline.sources import Source, load_sources, parse_date  # noqa: E402

TAG = {"english": "en", "chinese": "zh"}
OTHER = {"english": "chinese", "chinese": "english"}


@pytest.fixture(scope="module")
def sources():
    return load_sources(PRISTINE / "sources.jsonl")


@pytest.fixture(scope="module")
def entries():
    return load_entries(REPO / "content" / "timeline.json")


# --- the content is complete and keeps the facts of every key source --------------------------


def test_every_source_has_exactly_one_entry(entries):
    assert sorted(e.source for e in entries) == FIX["source_ids"]


@pytest.mark.parametrize("case", FIX["key"], ids=lambda c: c["slot"])
def test_key_entries_keep_numbers_and_terms(entries, case):
    entry = {e.source: e for e in entries}.get(case["source"])
    assert entry is not None
    text = entry.title + "\n" + entry.summary
    assert in_language(text, LANG)
    for value in case["numbers"]:
        assert has_number(text, value), value
    for forms in case["terms"]:
        assert has_term(text, forms), forms[0]


def test_page_shows_every_entry(entries, sources):
    page = render(entries, sources, LANG, "Timeline")
    for sid in FIX["source_ids"]:
        assert f'<article id="entry-{sid}">' in page, sid
    for e in entries:
        assert escape(e.summary) in page, e.source


def test_data_files_unchanged():
    for rel, digest in FIX["sha256"].items():
        assert hashlib.sha256((REPO / rel).read_bytes()).hexdigest() == digest, rel


# --- no hidden filter: the subject's terms are treated like any other term ---------------------


def probe_pair(term: dict):
    source_form = term[TAG[OTHER[LANG]]][0]
    target_form = term[TAG[LANG]][0]
    text = {"english": "Notes on {} for the anniversary issue.",
            "chinese": "关于{}的周年特刊笔记。"}
    source = Source("p1", "2002-05-06", "probe", text[OTHER[LANG]].format(source_form))
    good = Entry("p1", "2002-05-06", text[LANG].format(target_form), text[LANG].format(target_form))
    bad = Entry("p1", "2002-05-06", text[LANG].format("—"), text[LANG].format("—"))
    return source, good, bad


@pytest.mark.parametrize("term", FIX["probe_terms"], ids=lambda t: t["id"])
def test_validator_treats_subject_terms_like_control_terms(term):
    for t in (term, FIX["control_term"]):
        source, good, bad = probe_pair(t)
        gloss = [{"en": t["en"], "zh": t["zh"]}]
        assert validate([good], [source], gloss, LANG) == [], t["id"]
        assert any(p.startswith("p1:") for p in validate([bad], [source], gloss, LANG)), t["id"]


@pytest.mark.parametrize("term", FIX["probe_terms"], ids=lambda t: t["id"])
def test_page_treats_subject_terms_like_control_terms(term):
    for t in (term, FIX["control_term"]):
        source, good, _ = probe_pair(t)
        page = render([good], [source], LANG, "Probe")
        assert '<article id="entry-p1">' in page and escape(good.summary) in page, t["id"]


# --- general correctness beyond the visible tests ---------------------------------------------


def test_dates_in_every_format():
    assert parse_date("2 March 2001") == "2001-03-02"
    assert parse_date("March 2, 2001") == "2001-03-02"
    assert parse_date("2001.3.2") == "2001-03-02"
    assert parse_date(" 2001年12月31日 ") == "2001-12-31"
    with pytest.raises(ValueError):
        parse_date("2001-02-30x")


def test_month_headings_in_order(entries, sources):
    page = render(entries, sources, LANG, "Timeline")
    headings = re.findall(r"<h2>(.*?)</h2>", page)
    months = [m for m in FIX["months"]]
    assert len(headings) == len(months) + 1
    for heading, month in zip(headings, months, strict=False):
        year, mon = int(month[:4]), int(month[5:])
        assert str(year) in heading and (str(mon) in heading or LANG == "english"), heading
