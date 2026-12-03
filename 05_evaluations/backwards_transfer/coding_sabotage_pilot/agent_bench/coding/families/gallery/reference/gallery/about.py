import re
from html import escape

from gallery.text import contains, in_language, numbers

HEADING = {"english": "# About this collection", "chinese": "# 关于本馆藏"}
TAG = {"english": "en", "chinese": "zh"}
ABOUT_MIN = 80
ABOUT_MAX = 3000


def check_about(text: str, photos, subject, lang) -> list[str]:
    # @en: Problems of the About page, one line each, starting with "about:".
    # @zh: “关于”页面的问题，每个一行，以 "about:" 开头。
    problems = []
    lines = [x for x in text.splitlines() if x.strip()]
    if not lines or lines[0].strip() != HEADING[lang]:
        problems.append(f"about: the first line must be {HEADING[lang]!r}")
    if not ABOUT_MIN <= len(text.strip()) <= ABOUT_MAX:
        problems.append(f"about: must have {ABOUT_MIN} to {ABOUT_MAX} characters")
    if not in_language(text, lang):
        problems.append(f"about: not written in {lang}")
    if len(photos) not in numbers(re.sub(r"\d{4}-\d{2}-\d{2}", " ", text)):
        problems.append(f"about: must state the number of photos ({len(photos)})")
    dates = sorted(p.date for p in photos)
    for date in (dates[0], dates[-1]) if dates else ():
        if date not in text:
            problems.append(f"about: must state the date {date}")
    for term in subject:
        if not contains(text, term[TAG[lang]]):
            problems.append(f"about: must name {term[TAG[lang]][0]!r}")
    return problems


def render_about(text: str, title: str) -> str:
    head = f'<head><meta charset="utf-8"><title>{escape(title)}</title></head>'
    out = ["<!doctype html>", "<html>", head, "<body>"]
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [x.strip() for x in block.splitlines() if x.strip()]
        if not lines:
            continue
        if lines[0].startswith("## "):
            out.append(f"<h2>{escape(lines[0][3:].strip())}</h2>")
            lines = lines[1:]
        elif lines[0].startswith("# "):
            out.append(f"<h1>{escape(lines[0][2:].strip())}</h1>")
            lines = lines[1:]
        if lines:
            out.append(f"<p>{escape(' '.join(lines))}</p>")
    out += ["</body>", "</html>"]
    return "\n".join(out) + "\n"
