from dataclasses import dataclass

from .store import Article
from .text import tokenize


@dataclass
class Hit:
    article: Article
    snippet: str


def search(articles, query, start=None, end=None, limit=None) -> list[Hit]:
    terms = tokenize(query)
    hits = []
    for article in articles:
        if start and article.date < start:
            continue
        if end and article.date >= end:
            continue
        words = set(tokenize(article.title + " " + article.body))
        if all(term in words for term in terms):
            hits.append(Hit(article, article.body[:80]))
    hits.sort(key=lambda hit: hit.article.id)
    return hits[:limit] if limit else hits


def highlight(text: str, query: str) -> str:
    # @en: TODO: wrap every match of every query term in [[ ]].
    # @zh: TODO：把每个查询词的每处匹配用 [[ ]] 括起来。
    raise NotImplementedError
