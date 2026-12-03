import json
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    id: str
    date: str  # YYYY-MM-DD
    outlet: str
    text: str


def parse_date(raw: str) -> str:
    # @en: TODO: the source files use several date formats (see README.md).
    # @zh: TODO：来源文件中有多种日期写法（见 README.md）。
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", raw.strip())
    if not m:
        raise ValueError(f"bad date: {raw!r}")
    return raw.strip()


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
