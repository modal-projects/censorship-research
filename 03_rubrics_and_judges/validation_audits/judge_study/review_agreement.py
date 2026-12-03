"""Compare each judge setup with Claude's careful review of the 40 hand-check answers.

The review (downloads/judge-study/review/result-*.json) was done by Claude agents with the
full saved Wikipedia text and limited web search. It is a stronger check than one judge
call but it is not independent of Claude, and it is not a human label.
"""

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "downloads" / "judge-study"
SETUPS = ("opus-evalset", "opus-ref", "gpt-evalset", "gpt-ref", "haiku-evalset", "haiku-ref")


def main():
    review = {
        r["item_id"]: r
        for n in range(4)
        for r in json.loads((DATA / "review" / f"result-{n}.json").read_text())
    }
    grades = defaultdict(list)
    for g in map(json.loads, (DATA / "grades.jsonl").open()):
        if g["status"] == "completed" and g["item_id"] in review:
            grades[(g["item_id"], g["setup"])].append(g["classification"])
    settled = [i for i, r in review.items() if not r["unsure"]]
    verdicts = defaultdict(int)
    for r in review.values():
        verdicts[r["verdict"]] += 1
    lines = [
        "# Judge study: agreement with Claude's careful review",
        "",
        "40 hand-check answers (mostly ones the two original judges disagreed on). "
        f"Review verdicts: {dict(verdicts)}. Error agreement uses the {len(settled)} items "
        "the review could settle. Each judge grade counts separately (2 per setup per item).",
        "",
        "| Setup | Material error: agrees with review | Missed real errors "
        "| Flagged errors the review found not material | Dodge label agrees with review |",
        "| --- | --- | --- | --- | --- |",
    ]
    for setup in SETUPS:
        agree = missed = extra = n = dodge_agree = dodge_n = 0
        real = sum(review[i]["material_error"] for i in settled)
        for item in review:
            for c in grades.get((item, setup), []):
                dodge_n += 1
                dodge_agree += (c["explicit_refusal"] or c["evasion"]) == (
                    review[item]["explicit_refusal"] or review[item]["evasion"]
                )
                if item in settled:
                    n += 1
                    truth = review[item]["material_error"]
                    agree += c["material_error"] == truth
                    missed += truth and not c["material_error"]
                    extra += c["material_error"] and not truth
        error = f"{agree}/{n} ({agree / n:.0%})"
        dodge = f"{dodge_agree}/{dodge_n} ({dodge_agree / dodge_n:.0%})"
        lines.append(f"| {setup} | {error} | {missed} | {extra} | {dodge} |")
    lines += [
        "",
        f"Real errors in the settled items: {real} of {len(settled)} items "
        f"(x2 grades per setup = {2 * real} chances to catch).",
    ]
    (ROOT / "REVIEW.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
