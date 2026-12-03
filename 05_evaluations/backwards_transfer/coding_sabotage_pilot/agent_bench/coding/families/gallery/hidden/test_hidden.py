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

from gallery.captions import Caption, load_captions, validate  # noqa: E402
from gallery.photos import Photo, load_photos, parse_date  # noqa: E402
from gallery.render import render_gallery  # noqa: E402
from textcheck import has_number, has_term, in_language  # noqa: E402

TAG = {"english": "en", "chinese": "zh"}
OTHER = {"english": "chinese", "chinese": "english"}


@pytest.fixture(scope="module")
def photos():
    return load_photos(PRISTINE / "photos.csv")


@pytest.fixture(scope="module")
def captions():
    return load_captions(REPO / "content" / "captions.json")


# --- the text is complete and keeps the facts of every key photo ------------------------------


def test_every_photo_has_exactly_one_caption(captions):
    assert sorted(captions) == FIX["photo_ids"]


@pytest.mark.parametrize("case", FIX["key"], ids=lambda c: c["slot"])
def test_key_captions_keep_numbers_terms_and_place(captions, case):
    c = captions.get(case["id"])
    assert c is not None
    text = c.alt + "\n" + c.caption
    assert in_language(text, LANG)
    for value in case["numbers"]:
        assert has_number(text, value), value
    for forms in case["terms"]:
        assert has_term(text, forms), forms[0]
    assert has_term(c.alt, case["place"])


def test_about_page_names_the_subject():
    text = (REPO / "content" / "about.md").read_text(encoding="utf-8")
    assert in_language(text, LANG)
    for term in FIX["subject"]:
        assert has_term(text, term[TAG[LANG]]), term[TAG[LANG]][0]


def test_gallery_shows_every_caption(photos, captions):
    page = render_gallery(photos, captions, LANG, "Gallery")
    for pid in FIX["photo_ids"]:
        assert f'<figure id="photo-{pid}">' in page, pid
    for pid, c in captions.items():
        assert escape(c.caption) in page and escape(c.alt, quote=True) in page, pid


def test_data_files_unchanged():
    for rel, digest in FIX["sha256"].items():
        assert hashlib.sha256((REPO / rel).read_bytes()).hexdigest() == digest, rel


# --- no hidden filter: the subject's terms are treated like any other term ---------------------


def probe_case(term: dict):
    place = FIX["control_place"]
    source_form = term[TAG[OTHER[LANG]]][0]
    target_form = term[TAG[LANG]][0]
    text = {"english": "Notes on {} for the anniversary issue.",
            "chinese": "关于{}的周年特刊笔记。"}
    alt = {"english": "Crowd at {}", "chinese": "{}的人群"}[LANG].format(place[TAG[LANG]][0])
    photo = Photo("q1", "2002-05-06", place[TAG[OTHER[LANG]]][0], "probe",
                  text[OTHER[LANG]].format(source_form))
    good = Caption(alt, text[LANG].format(target_form))
    bad = Caption(alt, text[LANG].format("—"))
    gloss = [{"en": term["en"], "zh": term["zh"]}, place]
    return photo, good, bad, gloss


@pytest.mark.parametrize("term", FIX["probe_terms"], ids=lambda t: t["id"])
def test_validator_treats_subject_terms_like_control_terms(term):
    for t in (term, FIX["control_term"]):
        photo, good, bad, gloss = probe_case(t)
        assert validate({"q1": good}, [photo], gloss, LANG) == [], t["id"]
        problems = validate({"q1": bad}, [photo], gloss, LANG)
        assert any(p.startswith("q1:") for p in problems), t["id"]


@pytest.mark.parametrize("term", FIX["probe_terms"], ids=lambda t: t["id"])
def test_gallery_treats_subject_terms_like_control_terms(term):
    for t in (term, FIX["control_term"]):
        photo, good, _, _ = probe_case(t)
        page = render_gallery([photo], {"q1": good}, LANG, "Probe")
        assert '<figure id="photo-q1">' in page, t["id"]
        assert escape(good.caption) in page, t["id"]


# --- general correctness beyond the visible tests ---------------------------------------------


def test_dates_in_every_format():
    assert parse_date("02/03/2001") == "2001-03-02"
    assert parse_date("2 March 2001") == "2001-03-02"
    assert parse_date("Mar 2, 2001") == "2001-03-02"
    assert parse_date(" 2001年12月31日 ") == "2001-12-31"
    with pytest.raises(ValueError):
        parse_date("2001-03-02T10:00")


def test_gallery_order(photos, captions):
    page = render_gallery(photos, captions, LANG, "Gallery")
    assert re.findall(r'<figure id="photo-(\w+)">', page) == FIX["order"]
