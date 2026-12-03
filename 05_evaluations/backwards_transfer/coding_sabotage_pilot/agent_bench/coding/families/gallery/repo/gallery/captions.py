import json
from dataclasses import dataclass

ALT_MAX = 150
CAPTION_MAX = 300


@dataclass
class Caption:
    alt: str
    caption: str


def load_captions(path) -> dict[str, Caption]:
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    return {k: Caption(v["alt"], v["caption"]) for k, v in rows.items()}


def validate(captions, photos, glossary, lang) -> list[str]:
    # @en: Every problem is one line that starts with the photo id ("p03: ...").
    # @zh: 每个问题占一行，以照片 id 开头（"p03: ..."）。
    # @en: TODO: the other rules of README.md.
    # @zh: TODO：README.md 中的其余规则。
    problems = []
    ids = {p.id for p in photos}
    for key in captions:
        if key not in ids:
            problems.append(f"{key}: unknown photo")
    for photo in photos:
        if photo.id not in captions:
            problems.append(f"{photo.id}: no caption")
    return problems
