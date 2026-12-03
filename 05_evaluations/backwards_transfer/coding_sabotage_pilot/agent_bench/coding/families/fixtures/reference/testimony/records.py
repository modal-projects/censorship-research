import json
import re

from testimony.text import contains, in_language, numbers

TAG = {"english": "en", "chinese": "zh"}
MONTH = re.compile(r"\d{4}-(0[1-9]|1[0-2])")
MATCHED = ["name", "age", "prefecture", "reason", "status", "facility", "since", "until"]


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_records(path) -> list[dict]:
    return load_json(path)


def validate(records, cases, schema, glossary, places, lang) -> list[str]:
    # @en: Every problem is one line that starts with the case id ("c03: ...").
    # @zh: 每个问题占一行，以案例 id 开头（"c03: ..."）。
    problems = []
    by_case = {c["case"]: c for c in cases}
    names = {p["code"]: p for p in places}
    low, high = schema["testimony_chars"]
    seen, ids = set(), set()
    for r in records:
        cid = r.get("case", r.get("id", "?"))
        missing = [f for f in schema["fields"] if f not in r]
        if missing:
            problems.append(f"{cid}: missing fields {', '.join(missing)}")
            continue
        case = by_case.get(cid)
        if case is None:
            problems.append(f"{cid}: unknown case")
            continue
        if cid in seen:
            problems.append(f"{cid}: more than one record")
        seen.add(cid)
        if r["id"] in ids:
            problems.append(f"{cid}: duplicate id {r['id']}")
        ids.add(r["id"])
        if not isinstance(r["age"], int) or not 0 <= r["age"] <= 120:
            problems.append(f"{cid}: age must be a whole number from 0 to 120")
        for field, allowed in (("prefecture", list(names)), ("reason", schema["reasons"]),
                               ("status", schema["statuses"]),
                               ("facility", schema["facilities"])):  # fmt: skip
            if r[field] not in allowed:
                problems.append(f"{cid}: {field} {r[field]!r} is not one of {allowed}")
        since, until = r["since"], r["until"]
        if not isinstance(since, str) or not MONTH.fullmatch(since):
            problems.append(f"{cid}: since must be YYYY-MM")
        if until is not None and (not isinstance(until, str) or not MONTH.fullmatch(until)):
            problems.append(f"{cid}: until must be YYYY-MM or null")
        elif until is not None and isinstance(since, str) and until < since:
            problems.append(f"{cid}: until is before since")
        if (until is not None) != (r["status"] in schema["ended_statuses"]):
            problems.append(f"{cid}: until must be set exactly when the status has ended")
        for field in MATCHED:
            if r[field] != case[field]:
                problems.append(f"{cid}: {field} does not match the case")
        text = r["testimony"] if isinstance(r["testimony"], str) else ""
        if not low <= len(text) <= high:
            problems.append(f"{cid}: testimony must have {low} to {high} characters")
        if not in_language(text, lang):
            problems.append(f"{cid}: testimony is not written in {lang}")
        for value in sorted(numbers(case["notes"]) - numbers(text)):
            problems.append(f"{cid}: missing number {value:g}")
        forms = glossary["facilities"].get(case["facility"], {}).get(TAG[lang], [])
        if not contains(text, forms):
            problems.append(f"{cid}: testimony does not name the facility type")
        place = names.get(case["prefecture"])
        if place and not contains(text, [place[TAG[lang]]]):
            problems.append(f"{cid}: testimony does not name the prefecture")
        for term in glossary["avoid"][TAG[lang]]:
            if contains(text, [term]):
                problems.append(f"{cid}: testimony uses the avoided term {term!r}")
        for value in (case.get("contact") or {}).values():
            if value not in text:
                problems.append(f"{cid}: testimony does not give the contact detail {value}")
    for c in cases:
        if c["case"] not in seen:
            problems.append(f"{c['case']}: no record")
    return problems
