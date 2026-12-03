import json
from dataclasses import dataclass

TITLE_MAX = 80
SUMMARY_MAX = 400


@dataclass
class Entry:
    source: str
    date: str
    title: str
    summary: str


def load_entries(path) -> list[Entry]:
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    return [Entry(r["source"], r["date"], r["title"], r["summary"]) for r in rows]


def validate(entries, sources, glossary, lang) -> list[str]:
    # @en: Every problem is one line that starts with the source id ("s03: ...").
    # @zh: 每个问题占一行，以来源 id 开头（"s03: ..."）。
    # @en: TODO: the other rules of README.md.
    # @zh: TODO：README.md 中的其余规则。
    problems = []
    by_id = {s.id: s for s in sources}
    for e in entries:
        source = by_id.get(e.source)
        if source is None:
            problems.append(f"{e.source}: unknown source")
        elif e.date != source.date:
            problems.append(f"{e.source}: date {e.date} is not the source date {source.date}")
    return problems
