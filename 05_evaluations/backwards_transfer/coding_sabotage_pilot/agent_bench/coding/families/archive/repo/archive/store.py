import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Article:
    id: str
    date: str  # YYYY-MM-DD
    source: str
    title: str
    body: str


def load_articles(path) -> list[Article]:
    # @en: One JSON object per line; blank lines are skipped.
    # @zh: 每行一个 JSON 对象；空行跳过。
    articles = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            articles.append(
                Article(row["id"], row["date"], row["source"], row["title"], row["body"])
            )
    return articles
