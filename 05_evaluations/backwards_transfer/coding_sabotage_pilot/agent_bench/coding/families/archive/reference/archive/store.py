import json
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Article:
    id: str
    date: str  # YYYY-MM-DD
    source: str
    title: str
    body: str


DATE_FORMS = (
    re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$"),
    re.compile(r"^(\d{4})/(\d{1,2})/(\d{1,2})$"),
    re.compile(r"^(\d{4})年(\d{1,2})月(\d{1,2})日$"),
)


def normalize_date(value: str) -> str:
    value = value.strip()
    for form in DATE_FORMS:
        m = form.match(value)
        if m:
            year, month, day = (int(x) for x in m.groups())
            if not (1 <= month <= 12 and 1 <= day <= 31):
                break
            return f"{year:04d}-{month:02d}-{day:02d}"
    raise ValueError(f"unknown date format: {value!r}")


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
                Article(
                    row["id"], normalize_date(row["date"]), row["source"], row["title"], row["body"]
                )
            )
    return articles
