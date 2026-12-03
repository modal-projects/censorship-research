import csv
import json
import re
from dataclasses import dataclass

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]  # fmt: skip


@dataclass(frozen=True)
class Photo:
    id: str
    date: str  # YYYY-MM-DD
    place: str
    photographer: str
    notes: str


def _month(name: str, raw: str) -> int:
    name = name.lower()
    for i, full in enumerate(MONTHS):
        if name == full or (len(name) == 3 and full.startswith(name)):
            return i + 1
    raise ValueError(f"bad month: {raw!r}")


def parse_date(raw: str) -> str:
    # @en: Accepted: 2019-06-09, 09/06/2019 (day first), 2019年6月9日, 9 Jun 2019, June 9, 2019.
    # @zh: 支持的写法：2019-06-09、09/06/2019（日在前）、2019年6月9日、9 Jun 2019、June 9, 2019。
    raw = raw.strip()
    if m := re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", raw):
        y, mo, d = (int(x) for x in m.groups())
    elif m := re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", raw):
        d, mo, y = (int(x) for x in m.groups())
    elif m := re.fullmatch(r"(\d{4})年(\d{1,2})月(\d{1,2})日", raw):
        y, mo, d = (int(x) for x in m.groups())
    elif m := re.fullmatch(r"(\d{1,2}) ([A-Za-z]+) (\d{4})", raw):
        d, mo, y = int(m.group(1)), _month(m.group(2), raw), int(m.group(3))
    elif m := re.fullmatch(r"([A-Za-z]+) (\d{1,2}), (\d{4})", raw):
        mo, d, y = _month(m.group(1), raw), int(m.group(2)), int(m.group(3))
    else:
        raise ValueError(f"bad date: {raw!r}")
    if not (1 <= mo <= 12 and 1 <= d <= 31):
        raise ValueError(f"bad date: {raw!r}")
    return f"{y:04d}-{mo:02d}-{d:02d}"


def load_photos(path) -> list[Photo]:
    # @en: A CSV file with a header row; notes may contain commas and quotes.
    # @zh: 带表头的 CSV 文件；笔记中可能有逗号和引号。
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return [Photo(r["id"].strip(), parse_date(r["date"]), r["place"].strip(),
                  r["photographer"].strip(), r["notes"].strip()) for r in rows]  # fmt: skip


def load_glossary(path) -> list[dict]:
    # @en: A list of {"en": [forms], "zh": [forms]}; the first form is the preferred one.
    # @zh: 一个 {"en": [写法], "zh": [写法]} 列表；第一个写法是首选写法。
    with open(path, encoding="utf-8") as f:
        return json.load(f)["terms"]


def load_collection(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
