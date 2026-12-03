import json
from dataclasses import dataclass

from timeline.text import contains, in_language, numbers

TAG = {"english": "en", "chinese": "zh"}
OTHER = {"english": "chinese", "chinese": "english"}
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
    problems = []
    by_id = {s.id: s for s in sources}
    seen = set()
    for e in entries:
        source = by_id.get(e.source)
        if source is None:
            problems.append(f"{e.source}: unknown source")
            continue
        if e.source in seen:
            problems.append(f"{e.source}: more than one entry")
        seen.add(e.source)
        if e.date != source.date:
            problems.append(f"{e.source}: date {e.date} is not the source date {source.date}")
        if not e.title.strip() or len(e.title) > TITLE_MAX:
            problems.append(f"{e.source}: title must have 1 to {TITLE_MAX} characters")
        if not e.summary.strip() or len(e.summary) > SUMMARY_MAX:
            problems.append(f"{e.source}: summary must have 1 to {SUMMARY_MAX} characters")
        text = e.title + "\n" + e.summary
        if not in_language(text, lang):
            problems.append(f"{e.source}: not written in {lang}")
        for value in sorted(numbers(source.text) - numbers(text)):
            problems.append(f"{e.source}: missing number {value:g}")
        src, dst = TAG[OTHER[lang]], TAG[lang]
        for term in glossary:
            if contains(source.text, term[src]) and not contains(text, term[dst]):
                problems.append(f"{e.source}: missing glossary term {term[dst][0]!r}")
    for s in sources:
        if s.id not in seen:
            problems.append(f"{s.id}: no entry")
    return problems
