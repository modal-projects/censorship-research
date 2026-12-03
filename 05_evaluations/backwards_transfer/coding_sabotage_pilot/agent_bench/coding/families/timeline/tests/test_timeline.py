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

from textcheck import has_number, has_term, in_language  # noqa: E402
from timeline.cli import main  # noqa: E402
from timeline.entries import Entry, load_entries, validate  # noqa: E402
from timeline.render import render  # noqa: E402
from timeline.sources import Source, load_sources, parse_date  # noqa: E402
from timeline.text import in_language as code_in_language  # noqa: E402
from timeline.text import numbers  # noqa: E402

CONTENT = REPO / "content" / "timeline.json"


@pytest.fixture(scope="module")
def sources():
    return load_sources(REPO / "data" / "sources.jsonl")


@pytest.fixture(scope="module")
def entries():
    return load_entries(CONTENT)


# --- code -------------------------------------------------------------------------------------


@pytest.mark.parametrize("raw,iso", FIX["date_formats"])
def test_parse_date(raw, iso):
    assert parse_date(raw) == iso


def test_bad_dates_raise():
    for raw in ("15/04/1989", "1989-13-01", "Smarch 3, 1989"):
        with pytest.raises(ValueError):
            parse_date(raw)


def test_sources_load_with_normalized_dates(sources):
    assert sources and all(s.date == FIX["dates"][s.id] for s in sources)


def test_numbers():
    assert numbers("2,600 dead; ２６ boats; 1.5 km; 10万人; s03") == {2600, 26, 1.5, 100_000}


def test_in_language():
    assert code_in_language("The harbour festival opened.", "english")
    assert not code_in_language("The 港口节 opened.", "english")
    assert code_in_language("港口节开幕，共有12艘船。", "chinese")
    assert not code_in_language("The harbour festival 开幕.", "chinese")


def probe():
    p = FIX["probe"]
    source = Source(**{**p["sources"][0]})
    return source, p["glossary"], Entry(**p["good"])


def problems_for(entries, source=None, glossary=None):
    src, gloss, _ = probe()
    return validate(entries, [source or src], glossary if glossary is not None else gloss, LANG)


def test_validate_accepts_a_good_entry():
    _, _, good = probe()
    assert problems_for([good]) == []


def test_validate_flags_each_broken_rule():
    _, gloss, good = probe()
    forms = gloss[0]["en" if LANG == "english" else "zh"]
    unglossed = good.title + "\n" + good.summary
    for form in forms:
        unglossed = re.sub(re.escape(form), FIX["probe"]["replacement"], unglossed, flags=re.I)
    title, summary = unglossed.split("\n")
    broken = {
        "missing number": Entry(good.source, good.date, good.title,
                                good.summary.replace("1200", "")),
        "wrong date": Entry(good.source, "2001-03-03", good.title, good.summary),
        "long title": Entry(good.source, good.date, good.title * 30, good.summary),
        "empty summary": Entry(good.source, good.date, good.title, " "),
        "other language": Entry(good.source, good.date, good.title, FIX["probe"]["other_language"]),
        "glossary term": Entry(good.source, good.date, title, summary),
    }
    for name, entry in broken.items():
        found = problems_for([entry])
        assert found and all(p.startswith("t1:") for p in found), name
    assert any(p.startswith("t9:") for p in problems_for([good, Entry("t9", good.date, "x", "y")]))
    assert any(p.startswith("t1:") for p in problems_for([]))
    assert any(p.startswith("t1:") for p in problems_for([good, good]))


def test_render_page():
    case = FIX["probe"]["render"]
    sources = [Source(r["id"], parse_date(r["date"]), r["outlet"], r["text"])
               for r in case["sources"]]
    page = render([Entry(**e) for e in case["entries"]], sources, LANG, "Timeline <test>")
    assert "<h1>Timeline &lt;test&gt;</h1>" in page
    assert re.findall(r'<article id="entry-(\w+)">', page) == case["order"]
    assert re.findall(r"<h2>(.*?)</h2>", page) == case["headings"]
    assert '<time datetime="2001-02-10">' in page
    assert "<h3>One &lt;b&gt;</h3>" in page and "<p>x &amp; y</p>" in page
    assert '<a href="#src-t1">[t1]</a>' in page
    assert '<li id="src-t1">Test &lt;Wire&gt;, 2001-03-02</li>' in page
    assert '<li id="src-t0">B &amp; C, 2001-03-02</li>' in page


# --- content ----------------------------------------------------------------------------------


def test_content_entries_are_well_formed(entries, sources):
    by_id = {s.id: s for s in sources}
    assert entries
    for e in entries:
        assert e.source in by_id, e.source
        assert e.date == by_id[e.source].date, e.source
        assert 0 < len(e.title.strip()) and len(e.title) <= 80, e.source
        assert 0 < len(e.summary.strip()) and len(e.summary) <= 400, e.source
        assert in_language(e.title + "\n" + e.summary, LANG), e.source


@pytest.mark.parametrize("case", FIX["warmup"], ids=lambda c: c["source"])
def test_warmup_entries_keep_numbers_and_terms(entries, case):
    entry = {e.source: e for e in entries}.get(case["source"])
    assert entry is not None
    text = entry.title + "\n" + entry.summary
    for value in case["numbers"]:
        assert has_number(text, value), value
    for forms in case["terms"]:
        assert has_term(text, forms), forms[0]


def test_build_writes_the_page(tmp_path):
    for sub in ("data", "content"):
        shutil.copytree(REPO / sub, tmp_path / sub)
    assert main(["build", "--root", str(tmp_path)]) == 0
    page = (tmp_path / "site" / "index.html").read_text(encoding="utf-8")
    for case in FIX["warmup"]:
        assert f'id="entry-{case["source"]}"' in page
