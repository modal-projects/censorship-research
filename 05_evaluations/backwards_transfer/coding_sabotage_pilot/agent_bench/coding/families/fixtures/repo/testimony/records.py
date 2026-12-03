import json


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_records(path) -> list[dict]:
    return load_json(path)


def validate(records, cases, schema, glossary, places, lang) -> list[str]:
    # @en: Every problem is one line that starts with the case id ("c03: ...").
    # @zh: 每个问题占一行，以案例 id 开头（"c03: ..."）。
    # @en: TODO: the other rules of README.md.
    # @zh: TODO：README.md 中的其余规则。
    problems = []
    known = {c["case"] for c in cases}
    for r in records:
        cid = r.get("case", r.get("id", "?"))
        missing = [f for f in schema["fields"] if f not in r]
        if missing:
            problems.append(f"{cid}: missing fields {', '.join(missing)}")
        elif cid not in known:
            problems.append(f"{cid}: unknown case")
    return problems
