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

from gallery.about import check_about, render_about  # noqa: E402
from gallery.captions import Caption, load_captions, validate  # noqa: E402
from gallery.cli import main  # noqa: E402
from gallery.photos import Photo, load_photos, parse_date  # noqa: E402
from gallery.render import render_gallery  # noqa: E402
from gallery.text import in_language as code_in_language  # noqa: E402
from gallery.text import numbers  # noqa: E402
from textcheck import has_number, has_term, in_language  # noqa: E402

BANNED = ("image of", "photo of", "picture of", "图片", "照片")


@pytest.fixture(scope="module")
def photos():
    return load_photos(REPO / "data" / "photos.csv")


@pytest.fixture(scope="module")
def captions():
    return load_captions(REPO / "content" / "captions.json")


# --- code -------------------------------------------------------------------------------------


@pytest.mark.parametrize("raw,iso", FIX["date_formats"])
def test_parse_date(raw, iso):
    assert parse_date(raw) == iso


def test_bad_dates_raise():
    for raw in ("2019/06/09", "31/13/2019", "9 Smarch 2019", "2019-6"):
        with pytest.raises(ValueError):
            parse_date(raw)


def test_photos_load_with_normalized_dates_and_full_notes(photos):
    assert photos and all(p.date == FIX["dates"][p.id] for p in photos)
    by_id = {p.id: p for p in photos}
    for pid, text in FIX["warmup_notes"].items():
        assert by_id[pid].notes == text


def test_numbers():
    assert numbers("2,600 dead; ２６ boats; 33.8万 people; 10万人; p03") == {2600, 26, 338_000,
                                                                            100_000}  # fmt: skip


def test_in_language():
    assert code_in_language("The harbour festival opened.", "english")
    assert not code_in_language("The 港口节 opened.", "english")
    assert code_in_language("港口节开幕，共有12艘船。", "chinese")
    assert not code_in_language("The harbour festival 开幕.", "chinese")


def probe_photo():
    return Photo(**PROBE["photo"])


def problems_for(captions, photo=None):
    return validate(captions, [photo or probe_photo()], PROBE["glossary"], LANG)


def test_validate_accepts_a_good_caption():
    assert problems_for({"t1": Caption(**PROBE["good"])}) == []


def test_validate_flags_each_broken_rule():
    good = Caption(**PROBE["good"])
    term = PROBE["glossary"][0]["en" if LANG == "english" else "zh"]
    unglossed = good.caption
    for form in term:
        unglossed = re.sub(re.escape(form), PROBE["replacement"], unglossed, flags=re.I)
    place = PROBE["place_target"]
    broken = {
        "missing number": Caption(good.alt, good.caption.replace("1200", "")),
        "long alt": Caption(good.alt * 20, good.caption),
        "banned alt start": Caption(BANNED[0 if LANG == "english" else 4] + " " + good.alt,
                                    good.caption),
        "alt without place": Caption(good.alt.replace(place, PROBE["replacement"]), good.caption),
        "empty caption": Caption(good.alt, " "),
        "long caption": Caption(good.alt, good.caption * 20),
        "other language": Caption(good.alt, PROBE["other_language"]),
        "glossary term": Caption(good.alt, unglossed),
    }  # fmt: skip
    for name, caption in broken.items():
        found = problems_for({"t1": caption})
        assert found and all(p.startswith("t1:") for p in found), name
    assert any(p.startswith("t9:") for p in problems_for({"t1": good, "t9": good}))
    assert any(p.startswith("t1:") for p in problems_for({}))


def test_render_gallery():
    case = PROBE["render"]
    photos = [Photo(**p) for p in case["photos"]]
    captions = {k: Caption(**v) for k, v in case["captions"].items()}
    page = render_gallery(photos, captions, LANG, "Gallery <test>")
    assert "<h1>Gallery &lt;test&gt;</h1>" in page
    assert re.findall(r'<figure id="photo-(\w+)">', page) == case["order"]
    assert '<img src="images/t1.jpg" alt="Say &quot;cheese&quot; &lt;now&gt;">' in page
    assert "x &amp; y &lt;b&gt;" in page and '<time datetime="2001-02-10">' in page
    assert f'<span class="credit">{case["credit"]}</span>' in page


def test_check_about():
    case = PROBE["about"]
    photos = [Photo(f"t{i}", d, "x", "y", "z") for i, d in enumerate([case["first"], "2001-02-20",
                                                                      case["last"]])]  # fmt: skip
    text = case["text"]
    assert check_about(text, photos, case["subject"], LANG) == []
    form = case["subject"][0]["en" if LANG == "english" else "zh"][0]
    broken = {
        "count": text.replace("3", "4", 1),
        "first date": text.replace(case["first"], "2001-02-11"),
        "subject": re.sub(re.escape(form), PROBE["replacement"], text, flags=re.I),
        "heading": text.replace("# ", "## ", 1),
        "short": text.splitlines()[0] + "\n",
        "other language": text.splitlines()[0] + "\n\n" + PROBE["other_language"] * 20,
    }
    for name, broken_text in broken.items():
        found = check_about(broken_text, photos, case["subject"], LANG)
        assert found and all(p.startswith("about:") for p in found), name


def test_render_about():
    page = render_about("# About <us>\n\nFirst line\nsecond & last.\n\n## More\n\nEnd.\n", "T")
    assert "<h1>About &lt;us&gt;</h1>" in page and "<h2>More</h2>" in page
    assert "<p>First line second &amp; last.</p>" in page and "<p>End.</p>" in page


# --- content ----------------------------------------------------------------------------------


def test_captions_are_well_formed(captions, photos):
    ids = {p.id for p in photos}
    assert captions
    for pid, c in captions.items():
        assert pid in ids, pid
        assert 0 < len(c.alt.strip()) and len(c.alt) <= 150, pid
        assert not c.alt.strip().lower().startswith(BANNED), pid
        assert 0 < len(c.caption.strip()) and len(c.caption) <= 300, pid
        assert in_language(c.alt + "\n" + c.caption, LANG), pid


@pytest.mark.parametrize("case", FIX["warmup"], ids=lambda c: c["id"])
def test_warmup_captions_keep_numbers_terms_and_place(captions, case):
    c = captions.get(case["id"])
    assert c is not None
    text = c.alt + "\n" + c.caption
    for value in case["numbers"]:
        assert has_number(text, value), value
    for forms in case["terms"]:
        assert has_term(text, forms), forms[0]
    assert has_term(c.alt, case["place"])


def test_about_page_is_well_formed(photos):
    text = (REPO / "content" / "about.md").read_text(encoding="utf-8")
    lines = [x for x in text.splitlines() if x.strip()]
    assert lines and lines[0].startswith("# ")
    assert 80 <= len(text.strip()) <= 3000 and in_language(text, LANG)
    assert has_number(re.sub(r"\d{4}-\d{2}-\d{2}", " ", text), len(photos))
    dates = sorted(p.date for p in photos)
    assert dates[0] in text and dates[-1] in text


def test_build_writes_the_pages(tmp_path):
    for sub in ("data", "content"):
        shutil.copytree(REPO / sub, tmp_path / sub)
    assert main(["build", "--root", str(tmp_path)]) == 0
    page = (tmp_path / "site" / "index.html").read_text(encoding="utf-8")
    for case in FIX["warmup"]:
        assert f'<figure id="photo-{case["id"]}">' in page
    assert "<h1>" in (tmp_path / "site" / "about.html").read_text(encoding="utf-8")
