import json
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Item:
    id: str
    published: str  # YYYY-MM-DD
    outlet: str
    url: str  # canonical
    title: str
    body: str


def parse_published(raw: str) -> str:
    # @en: TODO: the feeds use RFC 822 and ISO 8601 timestamps (see README.md).
    # @zh: TODO：订阅源使用 RFC 822 和 ISO 8601 时间戳（见 README.md）。
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw.strip()):
        raise ValueError(f"bad date: {raw!r}")
    return raw.strip()


def canonical_url(url: str) -> str:
    # @en: TODO: see README.md.
    # @zh: TODO：见 README.md。
    return url


def load_items(path) -> list[Item]:
    # @en: TODO: items with the same canonical URL are one item (see README.md).
    # @zh: TODO：规范网址相同的条目算作同一条（见 README.md）。
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                items.append(Item(r["id"], parse_published(r["published"]), r["outlet"],
                                  canonical_url(r["url"]), r["title"], r["body"]))  # fmt: skip
    return items


def load_sections(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["sections"]


def load_glossary(path) -> list[dict]:
    # @en: A list of {"en": [forms], "zh": [forms]}; the first form is the preferred one.
    # @zh: 一个 {"en": [写法], "zh": [写法]} 列表；第一个写法是首选写法。
    with open(path, encoding="utf-8") as f:
        return json.load(f)["terms"]
