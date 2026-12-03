import json
from dataclasses import dataclass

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
    # @en: TODO: the other rules of README.md.
    # @zh: TODO：README.md 中的其余规则。
    problems = []
    ids = {i.id for i in items}
    for key in summaries:
        if key not in ids:
            problems.append(f"{key}: unknown item")
    return problems
