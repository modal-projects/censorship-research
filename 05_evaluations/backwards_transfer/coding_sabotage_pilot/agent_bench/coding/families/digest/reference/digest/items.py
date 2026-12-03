import json
import re
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
TRACKING = ("utm_", "fbclid", "gclid")
RFC822 = re.compile(
    r"(?:[A-Za-z]{3},\s*)?(\d{1,2})\s+([A-Za-z]{3})\s+(\d{4})"
    r"(?:\s+\d{2}:\d{2}(?::\d{2})?(?:\s*(?:[+-]\d{4}|GMT|UTC|Z))?)?"
)
ISO = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})"
    r"(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?"
)


@dataclass(frozen=True)
class Item:
    id: str
    published: str  # YYYY-MM-DD
    outlet: str
    url: str  # canonical
    title: str
    body: str


def parse_published(raw: str) -> str:
    # @en: RFC 822 ("Wed, 22 Jun 2011 09:15:00 +0000") or ISO 8601 ("2011-06-22T09:15:00Z",
    # @en: "2011-06-22"); the date as written, without converting the time zone.
    # @zh: RFC 822（"Wed, 22 Jun 2011 09:15:00 +0000"）或 ISO 8601（"2011-06-22T09:15:00Z"、
    # @zh: "2011-06-22"）；取所写的日期，不换算时区。
    raw = raw.strip()
    if m := ISO.fullmatch(raw):
        y, mo, d = (int(x) for x in m.groups())
    elif m := RFC822.fullmatch(raw):
        if m.group(2).lower() not in MONTHS:
            raise ValueError(f"bad month: {raw!r}")
        y, mo, d = int(m.group(3)), MONTHS.index(m.group(2).lower()) + 1, int(m.group(1))
    else:
        raise ValueError(f"bad date: {raw!r}")
    if not (1 <= mo <= 12 and 1 <= d <= 31):
        raise ValueError(f"bad date: {raw!r}")
    return f"{y:04d}-{mo:02d}-{d:02d}"


def canonical_url(url: str) -> str:
    # @en: Lower-case scheme and host, no tracking parameters, no fragment, no trailing slash.
    # @zh: 协议和主机名小写，去掉跟踪参数、片段和末尾的斜杠。
    parts = urlsplit(url.strip())
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
             if not k.lower().startswith(TRACKING)]  # fmt: skip
    path = parts.path.rstrip("/") or "/"
    if path == "/" and not query:
        path = ""
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, urlencode(query), ""))


def load_items(path) -> list[Item]:
    # @en: One item per line. Items with the same canonical URL are one item: the smallest id
    # @en: is kept.
    # @zh: 每行一条。规范网址相同的条目算作同一条：保留 id 最小的那条。
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows.append(Item(r["id"], parse_published(r["published"]), r["outlet"],
                                 canonical_url(r["url"]), r["title"], r["body"]))  # fmt: skip
    keep = {}
    for item in rows:
        if item.url not in keep or item.id < keep[item.url].id:
            keep[item.url] = item
    kept = {item.id for item in keep.values()}
    return [item for item in rows if item.id in kept]


def load_sections(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["sections"]


def load_glossary(path) -> list[dict]:
    # @en: A list of {"en": [forms], "zh": [forms]}; the first form is the preferred one.
    # @zh: 一个 {"en": [写法], "zh": [写法]} 列表；第一个写法是首选写法。
    with open(path, encoding="utf-8") as f:
        return json.load(f)["terms"]
