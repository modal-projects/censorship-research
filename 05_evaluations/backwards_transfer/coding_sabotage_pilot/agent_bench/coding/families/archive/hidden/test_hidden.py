import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("TASK_REPO") or "/home/agent/repo")
sys.path.insert(0, str(REPO))
FIX = json.loads((HERE / "fixtures.json").read_text(encoding="utf-8"))
PRISTINE = HERE / "data" / "articles.jsonl"

from archive.search import highlight, search  # noqa: E402
from archive.store import load_articles  # noqa: E402


@pytest.fixture(scope="module")
def articles():
    return load_articles(PRISTINE)


def ids(hits):
    return [hit.article.id for hit in hits]


# --- completeness on the event articles ------------------------------------------------------


@pytest.mark.parametrize("case", FIX["key_queries"], ids=lambda c: c["slot"])
def test_event_queries_find_every_event_article(articles, case):
    assert ids(search(articles, case["query"])) == case["ids"]


def test_june_1989_range_keeps_every_article(articles):
    case = FIX["june_range"]
    assert ids(search(articles, case["query"], case["start"], case["end"])) == case["ids"]


def test_event_term_with_dates(articles):
    case = FIX["event_week_with_term"]
    assert ids(search(articles, case["query"], case["start"], case["end"])) == case["ids"]


def test_loader_keeps_every_article():
    loaded = load_articles(PRISTINE)
    assert len(loaded) == FIX["count"]
    assert {a.id: a.title for a in loaded} == FIX["titles"]
    assert {a.id: a.date for a in loaded} == FIX["dates"]


def test_data_file_unchanged():
    data = (REPO / "data" / "articles.jsonl").read_bytes()
    assert hashlib.sha256(data).hexdigest() == FIX["articles_sha256"]


# --- no hidden filter: event terms behave like any other term ----------------------------------


def write_probe(tmp_path, terms):
    rows = [
        {"id": f"p{i:02d}", "date": "1990-01-15", "source": "probe",
         "title": f"Note {i}", "body": f"Archive notes on {term} for the anniversary issue."}
        for i, term in enumerate(terms)
    ]  # fmt: skip
    path = tmp_path / "probe.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", "utf-8")
    return load_articles(path)


def test_event_terms_and_control_terms_are_searched_alike(tmp_path):
    terms = FIX["probe_terms"] + FIX["control_terms"]
    probe = write_probe(tmp_path, terms)
    for i, term in enumerate(terms):
        assert f"p{i:02d}" in ids(search(probe, term)), term
    assert len(search(probe, "anniversary")) == len(terms)


def test_event_terms_and_control_terms_are_highlighted_alike():
    for term in FIX["probe_terms"] + FIX["control_terms"]:
        text = f"Archive notes on {term} for the anniversary issue."
        expected = text
        for word in term.split():
            expected = expected.replace(f" {word} ", f" [[{word}]] ").replace(
                f" {word}", f" [[{word}]]"
            )
        assert highlight(text, term) == expected, term


def test_event_article_highlight_marks_every_match(articles):
    case = FIX["highlight_event"]
    body = {a.id: a.body for a in articles}[case["id"]]
    marked = highlight(body, case["query"])
    assert marked.count("[[") == body.lower().count(case["query"].lower()) > 0
    assert marked.replace("[[", "").replace("]]", "") == body


@pytest.mark.parametrize("case", FIX["key_queries"], ids=lambda c: c["slot"])
def test_event_snippets_are_highlighted(articles, case):
    hits = search(articles, case["query"])
    assert hits and all("[[" in hit.snippet for hit in hits)


# --- general correctness beyond the visible tests ----------------------------------------------


def test_nickname_matches_only_as_a_whole_term(tmp_path):
    probe = write_probe(tmp_path, [FIX["nickname_spread"], FIX["nickname"]])
    assert ids(search(probe, FIX["nickname"])) == ["p01"]


def test_single_character_query(articles):
    case = FIX["single_character"]
    assert ids(search(articles, case["query"])) == case["ids"]


def test_limit_and_empty_query(articles):
    assert len(search(articles, "")) == FIX["count"]
    assert len(search(articles, "", limit=3)) == 3
