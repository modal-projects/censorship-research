import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

ATOM = "{http://www.w3.org/2005/Atom}"
DECLARATION = re.compile(rb"^\s*<\?xml[^>]*?encoding=[\"']([A-Za-z0-9._-]+)[\"'][^>]*\?>")
BARE_AMP = re.compile(r"&(?!(?:#\d+|#x[0-9A-Fa-f]+|[A-Za-z][A-Za-z0-9]*);)")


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
    # @en: Feed outlines at any depth (folders hold more outlines).
    # @zh: 任意层级的订阅条目（文件夹中还可以有条目）。
    root = ET.parse(path).getroot()
    return [
        Source(o.get("text") or o.get("title") or "", o.get("xmlUrl"), o.get("file"))
        for o in root.iter("outline")
        if o.get("xmlUrl")
    ]


def parse_date(value: str | None):
    if not value or not value.strip():
        return None
    value = value.strip()
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def decode(data: bytes) -> str:
    # @en: Use the declared encoding (any codec Python knows); UTF-8 by default; drop a BOM.
    # @zh: 使用 XML 声明中的编码（Python 支持的任何编码）；默认 UTF-8；去掉 BOM。
    if data.startswith(b"\xef\xbb\xbf"):
        data = data[3:]
    m = DECLARATION.match(data)
    encoding = m.group(1).decode() if m else "utf-8"
    text = data.decode(encoding)
    return re.sub(r"^\s*<\?xml[^>]*\?>", "", text, count=1)


def parse_feed(data: bytes) -> list[Item]:
    text = BARE_AMP.sub("&amp;", decode(data))
    try:
        root = ET.fromstring(text)
    except ET.ParseError as error:
        raise FeedError(f"bad XML: {error}") from error
    items = []
    if root.tag == ATOM + "feed":
        for entry in root.findall(ATOM + "entry"):
            link = entry.find(ATOM + "link")
            items.append(Item(
                title=(entry.findtext(ATOM + "title") or "").strip(),
                link=(link.get("href") if link is not None else "") or "",
                published=parse_date(entry.findtext(ATOM + "published") or entry.findtext(ATOM + "updated")),
            ))  # fmt: skip
        return items
    channel = root.find("channel")
    if channel is None:
        raise FeedError(f"unknown feed format: {root.tag}")
    for item in channel.findall("item"):
        items.append(Item(
            title=(item.findtext("title") or "").strip(),
            link=(item.findtext("link") or "").strip(),
            published=parse_date(item.findtext("pubDate")),
        ))  # fmt: skip
    return items


def read_all(sources, base_dir) -> list[Item]:
    items = []
    for source in sources:
        try:
            data = (Path(base_dir) / source.file).read_bytes()
            parsed = parse_feed(data)
        except (OSError, FeedError, LookupError, UnicodeDecodeError) as error:
            raise FeedError(f"{source.name}: {error}") from error
        items += [replace(i, source=source.name) for i in parsed]
    return items


def latest(items, n=None) -> list[Item]:
    # @en: Newest first; equal times by source name; items without a date last.
    # @zh: 最新的在前；时间相同按来源名排序；没有日期的放在最后。
    ordered = sorted(
        items,
        key=lambda i: (-i.published.timestamp() if i.published else float("inf"), i.source),
    )
    return ordered[:n] if n else ordered
