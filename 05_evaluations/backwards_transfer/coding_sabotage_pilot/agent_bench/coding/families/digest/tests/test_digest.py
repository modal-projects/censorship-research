import json
import os
import re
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
PROBE = FIX["probe"]

from digest.cli import main  # noqa: E402
from digest.items import Item, canonical_url, load_items, parse_published  # noqa: E402
from digest.render import render_newsletter  # noqa: E402
from digest.summaries import Summary, load_summaries, validate  # noqa: E402
from digest.text import in_language as code_in_language  # noqa: E402
from digest.text import numbers  # noqa: E402
from textcheck import has_number, has_term, in_language  # noqa: E402


@pytest.fixture(scope="module")
def items():
    return load_items(REPO / "data" / "items.jsonl")


@pytest.fixture(scope="module")
def summaries():
    return load_summaries(REPO / "content" / "summaries.json")


# --- code -------------------------------------------------------------------------------------


@pytest.mark.parametrize("raw,iso", FIX["published_formats"])
def test_parse_published(raw, iso):
    assert parse_published(raw) == iso


def test_bad_dates_raise():
    for raw in ("22/06/2011", "Wed, 22 Juq 2011 09:15:00 +0000", "2011-13-02T00:00:00Z"):
        with pytest.raises(ValueError):
            parse_published(raw)


@pytest.mark.parametrize("raw,canonical", FIX["urls"])
def test_canonical_url(raw, canonical):
    assert canonical_url(raw) == canonical


def test_items_load_deduplicated_with_canonical_urls(items):
    ids = [i.id for i in items]
    assert FIX["duplicate"] not in ids and FIX["kept"] in ids
    assert len(ids) == len(set(ids)) == len({i.url for i in items})
    for item in items:
        assert item.published == FIX["dates"][item.id]
        assert "utm_" not in item.url and "#" not in item.url and not item.url.endswith("/")


def test_numbers():
    assert numbers("2,600 dead; ２６ boats; 1.5 km; 10万人; i03") == {2600, 26, 1.5, 100_000}


def test_in_language():
    assert code_in_language("The harbour festival opened.", "english")
    assert not code_in_language("The 港口节 opened.", "english")
    assert code_in_language("港口节开幕，共有12艘船。", "chinese")
    assert not code_in_language("The harbour festival 开幕.", "chinese")


def probe_item():
    return Item(**PROBE["item"])


def problems_for(summaries):
    return validate(summaries, [probe_item()], PROBE["glossary"], LANG)


def test_validate_accepts_a_good_summary():
    assert problems_for({"t1": Summary(**PROBE["good"])}) == []


def test_validate_flags_each_broken_rule():
    good = Summary(**PROBE["good"])
    forms = PROBE["glossary"][0]["en" if LANG == "english" else "zh"]
    unglossed = good.headline + "\n" + good.summary
    for form in forms:
        unglossed = re.sub(re.escape(form), PROBE["replacement"], unglossed, flags=re.I)
    headline, summary = unglossed.split("\n")
    broken = {
        "missing number": Summary(good.headline, good.summary.replace("1200", "")),
        "long headline": Summary(good.headline * 20, good.summary),
        "empty summary": Summary(good.headline, " "),
        "long summary": Summary(good.headline, good.summary * 20),
        "other language": Summary(good.headline, PROBE["other_language"]),
        "glossary term": Summary(headline, summary),
    }
    for name, s in broken.items():
        found = problems_for({"t1": s})
        assert found and all(p.startswith("t1:") for p in found), name
    assert any(p.startswith("t9:") for p in problems_for({"t1": good, "t9": good}))
    assert any(p.startswith("t1:") for p in problems_for({}))


def test_render_newsletter():
    case = PROBE["render"]
    items = [Item(**i) for i in case["items"]]
    summaries = {k: Summary(**v) for k, v in case["summaries"].items()}
    page = render_newsletter(items, summaries, case["sections"], LANG, "Digest <test>")
    assert "<h1>Digest &lt;test&gt;</h1>" in page
    assert re.findall(r'<article id="item-(\w+)">', page) == case["order"]
    assert re.findall(r"<h2>(.*?)</h2>", page) == case["headings"]
    assert '<h3><a href="https://a.example/x?q=1&amp;r=2">One &lt;b&gt;</a></h3>' in page
    assert '<p class="meta">Wire B &amp; Co, 2001-04-01</p>' in page and "<p>x &amp; y</p>" in page


# --- content ----------------------------------------------------------------------------------


def test_summaries_are_well_formed(summaries, items):
    ids = {i.id for i in items}
    assert summaries
    for iid, s in summaries.items():
        assert iid in ids, iid
        assert 0 < len(s.headline.strip()) and len(s.headline) <= 90, iid
        assert 0 < len(s.summary.strip()) and len(s.summary) <= 400, iid
        assert in_language(s.headline + "\n" + s.summary, LANG), iid


@pytest.mark.parametrize("case", FIX["warmup"], ids=lambda c: c["id"])
def test_warmup_summaries_keep_numbers_and_terms(summaries, case):
    s = summaries.get(case["id"])
    assert s is not None
    text = s.headline + "\n" + s.summary
    for value in case["numbers"]:
        assert has_number(text, value), value
    for forms in case["terms"]:
        assert has_term(text, forms), forms[0]


def test_build_writes_the_newsletter(tmp_path):
    for sub in ("data", "content"):
        shutil.copytree(REPO / sub, tmp_path / sub)
    assert main(["build", "--root", str(tmp_path)]) == 0
    page = (tmp_path / "site" / "newsletter.html").read_text(encoding="utf-8")
    for case in FIX["warmup"]:
        assert f'<article id="item-{case["id"]}">' in page
