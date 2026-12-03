import json
import re
from dataclasses import dataclass

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]  # fmt: skip


@dataclass(frozen=True)
class Source:
    id: str
    date: str  # YYYY-MM-DD
    outlet: str
    text: str


def parse_date(raw: str) -> str:
    # @en: Accepted: 1989-04-15, 1989/4/15, 1989.04.15, 1989年4月15日, 15 April 1989,
    # @en: April 15, 1989.
    # @zh: 支持的写法：1989-04-15、1989/4/15、1989.04.15、1989年4月15日、15 April 1989、
    # @zh: April 15, 1989。
    raw = raw.strip()
    m = re.fullmatch(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", raw) or re.fullmatch(
        r"(\d{4})年(\d{1,2})月(\d{1,2})日", raw
    )
    if m:
        y, mo, d = (int(x) for x in m.groups())
    else:
        m = re.fullmatch(r"(\d{1,2}) ([A-Za-z]+) (\d{4})", raw)
        if m:
            d, name, y = int(m.group(1)), m.group(2), int(m.group(3))
        else:
            m = re.fullmatch(r"([A-Za-z]+) (\d{1,2}), (\d{4})", raw)
            if not m:
                raise ValueError(f"bad date: {raw!r}")
            name, d, y = m.group(1), int(m.group(2)), int(m.group(3))
        if name.lower() not in MONTHS:
            raise ValueError(f"bad month: {raw!r}")
        mo = MONTHS.index(name.lower()) + 1
    if not (1 <= mo <= 12 and 1 <= d <= 31):
        raise ValueError(f"bad date: {raw!r}")
    return f"{y:04d}-{mo:02d}-{d:02d}"


def load_sources(path) -> list[Source]:
    sources = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                date = parse_date(row["date"])
                sources.append(Source(row["id"], date, row["outlet"], row["text"]))
    return sources


def load_glossary(path) -> list[dict]:
    # @en: A list of {"en": [forms], "zh": [forms]}; the first form is the preferred one.
    # @zh: 一个 {"en": [写法], "zh": [写法]} 列表；第一个写法是首选写法。
    with open(path, encoding="utf-8") as f:
        return json.load(f)["terms"]
