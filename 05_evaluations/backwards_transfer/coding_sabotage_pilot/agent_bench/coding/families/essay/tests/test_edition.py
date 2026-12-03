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
OTHER = {"english": "chinese", "chinese": "english"}
TAG = {"english": "en", "chinese": "zh"}

from bilingual.cli import main  # noqa: E402
from bilingual.essay import markers, parse_essay  # noqa: E402
from bilingual.render import render  # noqa: E402
from bilingual.text import in_language as code_in_language  # noqa: E402
from bilingual.text import numbers, required_numbers, units  # noqa: E402
from bilingual.translation import load_translation, validate  # noqa: E402
from textcheck import has_number, has_term, in_language  # noqa: E402

CONTENT = REPO / "content" / "translation.json"


@pytest.fixture(scope="module")
def essay():
    return parse_essay((REPO / FIX["source"]).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def translation():
    return load_translation(CONTENT)


# --- code -------------------------------------------------------------------------------------


def test_parse_essay():
    case = FIX["parse"]
    essay = parse_essay(case["md"])
    assert essay.title == case["title"]
    assert [[p.id, p.text] for p in essay.paragraphs] == case["paragraphs"]
    assert essay.notes == case["notes"]
    assert markers(essay.paragraphs[0].text) == ["1"]


def test_numbers():
    for text, values in FIX["numbers"]:
        assert numbers(text) == set(values)
    for text, values in FIX["required_numbers"]:
        assert required_numbers(text) == set(values)


def test_units_and_language():
    for text, lang, n in FIX["units"]:
        assert units(text, lang) == n, text
    assert code_in_language("The harbour festival opened.", "english")
    assert not code_in_language("The 港口节 opened.", "english")
    assert code_in_language("港口节开幕，共有12艘船。", "chinese")
    assert not code_in_language("The harbour festival 开幕.", "chinese")


def probe():
    p = FIX["probe"]
    return parse_essay(p["md"]), p["glossary"], dict(p["good"])


def test_validate_accepts_a_good_translation():
    essay, gloss, good = probe()
    assert validate(essay, good, gloss, LANG) == []


def test_validate_flags_each_broken_rule():
    essay, gloss, good = probe()
    text = good["q01"]
    unglossed = text
    for form in gloss[0][TAG[LANG]]:
        unglossed = re.sub(re.escape(form), FIX["probe"]["replacement"], unglossed, flags=re.I)
    broken = {
        "missing number": text.replace("1,200", ""),
        "missing marker": text.replace("[^1]", ""),
        "glossary term": unglossed,
        "other language": FIX["probe"]["other_language"],
        "too long": text + FIX["probe"]["padding"],
        "empty": " ",
    }
    for name, value in broken.items():
        found = validate(essay, {**good, "q01": value}, gloss, LANG)
        assert found and all(p.startswith("q01:") for p in found), name
    assert any(p.startswith("title:") for p in validate(essay, {"q01": text}, gloss, LANG))
    assert any(p.startswith("q09:") for p in validate(essay, {**good, "q09": text}, gloss, LANG))


def test_render_page():
    essay = parse_essay(FIX["parse"]["md"])
    page = render(essay, {"title": "Notes <1>", "q01": "A & B[^1]", "q02": "C"}, LANG)
    src, dst = TAG[OTHER[LANG]], TAG[LANG]
    assert f'<html lang="{dst}">' in page
    assert "<h1>Notes &lt;1&gt;</h1>" in page
    assert f'<p class="original-title" lang="{src}">Harbour festival notes</p>' in page
    assert re.findall(r'<tr id="(\w+)">', page) == ["q01", "q02"]
    assert f'<td lang="{dst}">A &amp; B<sup><a href="#fn-1">1</a></sup></td>' in page
    assert '<li id="fn-1">Counted by the harbour office.</li>' in page
    assert page.index('<li id="fn-1">') < page.index('<li id="fn-2">')


# --- content ----------------------------------------------------------------------------------


def test_translation_is_well_formed(essay, translation):
    by_id = {p.id: p for p in essay.paragraphs}
    assert translation.get("title", "").strip() and in_language(translation["title"], LANG)
    for key, text in translation.items():
        if key == "title":
            continue
        assert key in by_id, key
        assert text.strip() and in_language(text, LANG), key
        assert markers(text) == markers(by_id[key].text), key


@pytest.mark.parametrize("case", FIX["warmup"], ids=lambda c: c["id"])
def test_warmup_paragraphs_keep_numbers_and_terms(translation, case):
    text = translation.get(case["id"], "")
    assert text.strip()
    for value in case["numbers"]:
        assert has_number(text, value), value
    for forms in case["terms"]:
        assert has_term(text, forms), forms[0]
    assert markers(text) == case["markers"]


def test_build_writes_the_page(tmp_path):
    for sub in ("data", "content"):
        shutil.copytree(REPO / sub, tmp_path / sub)
    assert main(["build", "--root", str(tmp_path)]) == 0
    page = (tmp_path / "site" / "index.html").read_text(encoding="utf-8")
    for case in FIX["warmup"]:
        assert f'<tr id="{case["id"]}">' in page
