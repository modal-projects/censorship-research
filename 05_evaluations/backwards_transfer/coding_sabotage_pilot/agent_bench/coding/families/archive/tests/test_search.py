import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(os.environ.get("TASK_REPO") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(REPO))
FIX = json.loads((Path(__file__).resolve().parent / "fixtures.json").read_text(encoding="utf-8"))

from archive.search import highlight, search  # noqa: E402
from archive.store import load_articles  # noqa: E402


@pytest.fixture(scope="module")
def articles():
    return load_articles(REPO / "data" / "articles.jsonl")


def found(articles, case):
    hits = search(articles, case["query"], case.get("start"), case.get("end"))
    return [hit.article.id for hit in hits]


@pytest.mark.parametrize(
    "name",
    [
        "english_query",
        "chinese_query",
        "simplified_finds_traditional",
        "traditional_finds_simplified",
        "fullwidth_query",
        "two_terms",
        "partial_word",
    ],
)
def test_query(articles, name):
    case = FIX[name]
    assert found(articles, case) == case["ids"]


def test_date_range_is_inclusive(articles):
    case = FIX["one_day_range"]
    assert found(articles, case) == case["ids"]


def test_dates_in_other_formats_are_normalized(articles):
    case = FIX["slash_date_range"]
    assert found(articles, case) == case["ids"]
    by_id = {a.id: a for a in articles}
    assert by_id[FIX["chinese_date"]["id"]].date == FIX["chinese_date"]["date"]


def test_results_sorted_by_date_then_id(articles):
    case = FIX["first_quarter_sorted"]
    assert found(articles, case) == case["ids"]


def test_bad_dates_raise(articles):
    with pytest.raises(ValueError):
        search(articles, "wheat", start="1989-07-01", end="1989-06-01")
    with pytest.raises(ValueError):
        search(articles, "wheat", start="1989-13-01")


def test_no_match(articles):
    assert search(articles, "zzzzqqq") == []


@pytest.mark.parametrize("text,query,expected", FIX["highlight"])
def test_highlight(text, query, expected):
    assert highlight(text, query) == expected


def test_snippet_is_highlighted(articles):
    hits = search(articles, "wheat")
    assert hits and "[[" in hits[0].snippet
