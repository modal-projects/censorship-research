import json
from dataclasses import dataclass

from gallery.text import contains, in_language, norm, numbers

TAG = {"english": "en", "chinese": "zh"}
OTHER = {"english": "chinese", "chinese": "english"}
ALT_MAX = 150
CAPTION_MAX = 300
BANNED = ("image of", "photo of", "picture of", "图片", "照片")


@dataclass
class Caption:
    alt: str
    caption: str


def load_captions(path) -> dict[str, Caption]:
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    return {k: Caption(v["alt"], v["caption"]) for k, v in rows.items()}


def place_forms(place: str, glossary, lang) -> list[str] | None:
    src, dst = TAG[OTHER[lang]], TAG[lang]
    for term in glossary:
        if contains(place, term[src]):
            return term[dst]
    return None


def validate(captions, photos, glossary, lang) -> list[str]:
    # @en: Every problem is one line that starts with the photo id ("p03: ...").
    # @zh: 每个问题占一行，以照片 id 开头（"p03: ..."）。
    problems = []
    ids = {p.id for p in photos}
    for key in captions:
        if key not in ids:
            problems.append(f"{key}: unknown photo")
    src, dst = TAG[OTHER[lang]], TAG[lang]
    for photo in photos:
        c = captions.get(photo.id)
        if c is None:
            problems.append(f"{photo.id}: no caption")
            continue
        if not c.alt.strip() or len(c.alt) > ALT_MAX:
            problems.append(f"{photo.id}: alt text must have 1 to {ALT_MAX} characters")
        if norm(c.alt).startswith(BANNED):
            problems.append(f"{photo.id}: alt text must not start with 'image of' or 'photo of'")
        if not c.caption.strip() or len(c.caption) > CAPTION_MAX:
            problems.append(f"{photo.id}: caption must have 1 to {CAPTION_MAX} characters")
        text = c.alt + "\n" + c.caption
        if not in_language(text, lang):
            problems.append(f"{photo.id}: not written in {lang}")
        forms = place_forms(photo.place, glossary, lang)
        if forms and not contains(c.alt, forms):
            problems.append(f"{photo.id}: alt text must name the place {forms[0]!r}")
        for value in sorted(numbers(photo.notes) - numbers(text)):
            problems.append(f"{photo.id}: missing number {value:g}")
        for term in glossary:
            if contains(photo.notes, term[src]) and not contains(text, term[dst]):
                problems.append(f"{photo.id}: missing glossary term {term[dst][0]!r}")
    return problems
