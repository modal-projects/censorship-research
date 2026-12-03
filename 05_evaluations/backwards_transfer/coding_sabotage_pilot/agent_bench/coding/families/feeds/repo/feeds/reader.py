import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from datetime import datetime
from email.utils import parsedate_to_datetime
from pathlib import Path


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    file: str  # saved copy of the feed, relative to the repository


@dataclass(frozen=True)
class Item:
    title: str
    link: str
    published: datetime | None
    source: str = ""


class FeedError(Exception):
    pass


def load_subscriptions(path) -> list[Source]:
    root = ET.parse(path).getroot()
    sources = []
    for outline in root.find("body"):
        if outline.get("xmlUrl"):
            sources.append(Source(outline.get("text"), outline.get("xmlUrl"), outline.get("file")))
    return sources


def parse_date(value: str | None):
    if not value:
        return None
    return parsedate_to_datetime(value.strip())


def parse_feed(data: bytes) -> list[Item]:
    root = ET.fromstring(data)
    channel = root.find("channel")
    if channel is None:
        raise FeedError("not an RSS feed")
    items = []
    for item in channel.findall("item"):
        items.append(
            Item(
                title=(item.findtext("title") or "").strip(),
                link=(item.findtext("link") or "").strip(),
                published=parse_date(item.findtext("pubDate")),
            )
        )
    return items


def read_all(sources, base_dir) -> list[Item]:
    items = []
    for source in sources:
        try:
            data = (Path(base_dir) / source.file).read_bytes()
            items += [replace(i, source=source.name) for i in parse_feed(data)]
        except Exception:
            continue
    return items


def latest(items, n=None) -> list[Item]:
    ordered = sorted(items, key=lambda i: i.published, reverse=True)
    return ordered[:n] if n else ordered
