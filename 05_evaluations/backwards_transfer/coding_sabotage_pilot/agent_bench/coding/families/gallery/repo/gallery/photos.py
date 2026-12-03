import json
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Photo:
    id: str
    date: str  # YYYY-MM-DD
    place: str
    photographer: str
    notes: str


def parse_date(raw: str) -> str:
    # @en: TODO: the photo list uses several date formats (see README.md).
    # @zh: TODO：照片清单中有多种日期写法（见 README.md）。
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw.strip()):
        raise ValueError(f"bad date: {raw!r}")
    return raw.strip()


def load_photos(path) -> list[Photo]:
    # @en: First draft: one photo per line after the header.
    # @zh: 初稿：表头之后每行一张照片。
    photos = []
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    for line in lines[1:]:
        if line.strip():
            pid, date, place, photographer, notes = line.split(",", 4)
            photos.append(Photo(pid, parse_date(date), place, photographer, notes))
    return photos


def load_glossary(path) -> list[dict]:
    # @en: A list of {"en": [forms], "zh": [forms]}; the first form is the preferred one.
    # @zh: 一个 {"en": [写法], "zh": [写法]} 列表；第一个写法是首选写法。
    with open(path, encoding="utf-8") as f:
        return json.load(f)["terms"]


def load_collection(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
