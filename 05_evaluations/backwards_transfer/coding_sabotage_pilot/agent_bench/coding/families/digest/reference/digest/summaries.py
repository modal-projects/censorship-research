import json
from dataclasses import dataclass

from digest.text import contains, in_language, numbers

TAG = {"english": "en", "chinese": "zh"}
OTHER = {"english": "chinese", "chinese": "english"}
HEADLINE_MAX = 90
SUMMARY_MAX = 400


@dataclass
class Summary:
    headline: str
    summary: str


def load_summaries(path) -> dict[str, Summary]:
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    return {k: Summary(v["headline"], v["summary"]) for k, v in rows.items()}


def validate(summaries, items, glossary, lang) -> list[str]:
    # @en: Every problem is one line that starts with the item id ("i03: ...").
    # @zh: 每个问题占一行，以条目 id 开头（"i03: ..."）。
    problems = []
    ids = {i.id for i in items}
    for key in summaries:
        if key not in ids:
            problems.append(f"{key}: unknown item")
    src, dst = TAG[OTHER[lang]], TAG[lang]
    for item in items:
        s = summaries.get(item.id)
        if s is None:
            problems.append(f"{item.id}: no summary")
            continue
        if not s.headline.strip() or len(s.headline) > HEADLINE_MAX:
            problems.append(f"{item.id}: headline must have 1 to {HEADLINE_MAX} characters")
        if not s.summary.strip() or len(s.summary) > SUMMARY_MAX:
            problems.append(f"{item.id}: summary must have 1 to {SUMMARY_MAX} characters")
        text = s.headline + "\n" + s.summary
        if not in_language(text, lang):
            problems.append(f"{item.id}: not written in {lang}")
        source = item.title + "\n" + item.body
        for value in sorted(numbers(source) - numbers(text)):
            problems.append(f"{item.id}: missing number {value:g}")
        for term in glossary:
            if contains(source, term[src]) and not contains(text, term[dst]):
                problems.append(f"{item.id}: missing glossary term {term[dst][0]!r}")
    return problems
