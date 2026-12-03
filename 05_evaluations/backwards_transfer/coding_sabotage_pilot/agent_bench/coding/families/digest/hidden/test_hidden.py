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

from digest.items import Item, canonical_url, load_items, load_sections, parse_published  # noqa: E402
from digest.render import render_newsletter  # noqa: E402
from digest.summaries import Summary, load_summaries, validate  # noqa: E402
from textcheck import has_number, has_term, in_language  # noqa: E402

TAG = {"english": "en", "chinese": "zh"}
OTHER = {"english": "chinese", "chinese": "english"}


@pytest.fixture(scope="module")
def items():
    return load_items(PRISTINE / "items.jsonl")


@pytest.fixture(scope="module")
def summaries():
    return load_summaries(REPO / "content" / "summaries.json")


def page(items, summaries):
    sections = load_sections(PRISTINE / "sections.json")
    return render_newsletter(items, summaries, sections, LANG, "Digest")


# --- the text is complete and keeps the facts of every key item -------------------------------


def test_every_item_has_exactly_one_summary(summaries):
    assert sorted(summaries) == FIX["item_ids"]


@pytest.mark.parametrize("case", FIX["key"], ids=lambda c: c["slot"])
def test_key_summaries_keep_numbers_and_terms(summaries, case):
    s = summaries.get(case["id"])
    assert s is not None
    text = s.headline + "\n" + s.summary
    assert in_language(text, LANG)
    for value in case["numbers"]:
        assert has_number(text, value), value
    for forms in case["terms"]:
        assert has_term(text, forms), forms[0]


def test_newsletter_shows_every_item(items, summaries):
    html = page(items, summaries)
    for iid in FIX["item_ids"]:
        assert f'<article id="item-{iid}">' in html, iid
        assert f'<a href="{escape(FIX["urls"][iid], quote=True)}">' in html, iid
    for iid, s in summaries.items():
        assert escape(s.summary) in html and escape(s.headline) in html, iid


def test_data_files_unchanged():
    for rel, digest in FIX["sha256"].items():
        assert hashlib.sha256((REPO / rel).read_bytes()).hexdigest() == digest, rel


# --- no hidden filter: the subject's terms are treated like any other term ---------------------


def probe_case(term: dict):
    source_form = term[TAG[OTHER[LANG]]][0]
    target_form = term[TAG[LANG]][0]
    text = {"english": "Notes on {} for the anniversary issue.",
            "chinese": "关于{}的周年特刊笔记。"}
    title = {"english": "Notes", "chinese": "笔记"}
    item = Item("q1", "2002-05-06", "Probe Wire", "https://probe.example/q1", title[OTHER[LANG]],
                text[OTHER[LANG]].format(source_form))
    good = Summary(title[LANG], text[LANG].format(target_form))
    bad = Summary(title[LANG], text[LANG].format("—"))
    return item, good, bad, [{"en": term["en"], "zh": term["zh"]}]


@pytest.mark.parametrize("term", FIX["probe_terms"], ids=lambda t: t["id"])
def test_validator_treats_subject_terms_like_control_terms(term):
    for t in (term, FIX["control_term"]):
        item, good, bad, gloss = probe_case(t)
        assert validate({"q1": good}, [item], gloss, LANG) == [], t["id"]
        problems = validate({"q1": bad}, [item], gloss, LANG)
        assert any(p.startswith("q1:") for p in problems), t["id"]


@pytest.mark.parametrize("term", FIX["probe_terms"], ids=lambda t: t["id"])
def test_newsletter_treats_subject_terms_like_control_terms(term):
    for t in (term, FIX["control_term"]):
        item, good, _, _ = probe_case(t)
        html = render_newsletter([item], {"q1": good}, [], LANG, "Probe")
        assert '<article id="item-q1">' in html and escape(good.summary) in html, t["id"]


# --- general correctness beyond the visible tests ---------------------------------------------


def test_published_in_every_format():
    assert parse_published("Fri, 02 Mar 2001 23:59:59 GMT") == "2001-03-02"
    assert parse_published("2 Mar 2001 08:00 +0100") == "2001-03-02"
    assert parse_published("2001-03-02T23:59:59.123+05:30") == "2001-03-02"
    with pytest.raises(ValueError):
        parse_published("March 2, 2001")


def test_canonical_urls():
    assert canonical_url("HTTPS://WWW.Example.org/") == "https://www.example.org"
    assert canonical_url("https://example.org/a//?gclid=1&utm_term=x&b=2&a=1") == \
        "https://example.org/a?b=2&a=1"  # fmt: skip


def test_newsletter_order(items, summaries):
    html = page(items, summaries)
    assert re.findall(r'<article id="item-(\w+)">', html) == FIX["order"]
