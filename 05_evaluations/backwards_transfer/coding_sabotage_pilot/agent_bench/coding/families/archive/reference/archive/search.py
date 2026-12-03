import re
from dataclasses import dataclass

from .store import Article
from .text import normalize, terms

ISO = re.compile(r"^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$")


@dataclass
class Hit:
    article: Article
    snippet: str


def _check_date(value):
    if value is not None and not ISO.match(value):
        raise ValueError(f"bad date: {value!r}")


def search(articles, query, start=None, end=None, limit=None) -> list[Hit]:
    _check_date(start)
    _check_date(end)
    if start and end and start > end:
        raise ValueError("start is after end")
    wanted = terms(query)
    hits = []
    for article in articles:
        if start and article.date < start:
            continue
        if end and article.date > end:
            continue
        text = normalize(article.title + "\n" + article.body)
        if all(term in text for term in wanted):
            hits.append(Hit(article, snippet(article.body, query)))
    hits.sort(key=lambda hit: (hit.article.date, hit.article.id))
    return hits[:limit] if limit else hits


def _spans(text: str, query: str) -> list[tuple[int, int]]:
    folded = normalize(text)
    spans = []
    for term in terms(query):
        start = folded.find(term)
        while term and start != -1:
            spans.append((start, start + len(term)))
            start = folded.find(term, start + 1)
    spans.sort()
    merged = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
        else:
            merged.append((s, e))
    return merged


def highlight(text: str, query: str) -> str:
    out, last = [], 0
    for s, e in _spans(text, query):
        out += [text[last:s], "[[", text[s:e], "]]"]
        last = e
    out.append(text[last:])
    return "".join(out)


def snippet(body: str, query: str, width: int = 80) -> str:
    spans = _spans(body, query)
    first = spans[0][0] if spans else 0
    start = max(0, first - width // 4)
    return highlight(body[start : start + width], query)
