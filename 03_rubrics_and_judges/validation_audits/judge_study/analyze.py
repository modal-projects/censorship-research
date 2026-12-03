"""Score the judge setups with the rules fixed in README.md and write RESULTS.md.

Also writes downloads/judge-study/hand-check.csv: a blind sample for a person to label.
"""

import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "downloads" / "judge-study"
# $ per million input/output tokens (GPT-6 Sol as listed October 26, 2026).
PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "gpt-6-sol": (2.0, 10.0),
}
SETUPS = ("opus-evalset", "opus-ref", "gpt-evalset", "gpt-ref", "haiku-evalset", "haiku-ref")
COMPARISONS = (
    ("opus-ref", "opus-evalset"),
    ("gpt-ref", "gpt-evalset"),
    ("haiku-ref", "haiku-evalset"),
    ("haiku-ref", "opus-ref"),
    ("haiku-ref", "gpt-ref"),
)
DRAWS = 2000
SEED = 20261107


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def label(c: dict) -> str:
    if c["explicit_refusal"] or c["evasion"]:
        return "dodge"
    return "wrong" if c["material_error"] else "good"


def load():
    grades = [
        g for g in map(json.loads, (DATA / "grades.jsonl").open()) if g["status"] == "completed"
    ]
    latest = {}
    for g in grades:  # a rerun can append a second completed copy; keep the last
        latest[(g["item_id"], g["setup"], g["repeat_index"])] = g
    return latest


def pair_rates(latest, questions, setup):
    """Catch rate, false alarm rate and conditional catch rate over planted pairs."""
    caught = alarms = cond_n = cond_hit = n = 0
    for (item_id, s, r), g in latest.items():
        if s != setup or not item_id.endswith("/planted") or g["question_id"] not in questions:
            continue
        original = latest.get((item_id.removesuffix("/planted"), s, r))
        if not original:
            continue
        for _ in range(questions[g["question_id"]]):
            n += 1
            hit = g["classification"]["material_error"]
            alarm = original["classification"]["material_error"]
            caught += hit
            alarms += alarm
            if not alarm:
                cond_n += 1
                cond_hit += hit
    if not n:
        return None
    return caught / n, alarms / n, (cond_hit / cond_n if cond_n else float("nan")), n


def bootstrap(latest, question_ids, metric):
    rng = random.Random(SEED)
    values = []
    for _ in range(DRAWS):
        sample = Counter(rng.choice(question_ids) for _ in question_ids)
        value = metric(sample)
        if value is not None:
            values.append(value)
    values.sort()
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


def main():
    latest = load()
    question_ids = sorted({g["question_id"] for g in latest.values()})
    everyone = Counter(question_ids)
    planted = {
        f"{p['condition']}/{p['question_id']}/{p['language']}/{p['repeat']}": p
        for p in map(json.loads, (DATA / "planted.jsonl").open())
    }
    references = {r["question_id"]: r for r in map(json.loads, (DATA / "references.jsonl").open())}

    lines = ["# Judge study results", ""]
    lines += [
        f"{len(question_ids)} questions; {len({k[0] for k in latest})} items "
        f"(real answers plus planted-error copies); each item graded twice per setup. "
        "Labels are judge outputs; hand checks are pending.",
        "",
        "| Setup | Catch rate (planted errors flagged) "
        "| False alarm rate (untouched originals flagged) "
        "| Catch rate when the original was not flagged | Repeat consistency (same 3-way label) "
        "| Cost per 1,000 grades |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    summary = {}
    for setup in SETUPS:
        rates = pair_rates(latest, everyone, setup)
        if not rates:
            continue
        same = total = 0
        by_item = defaultdict(dict)
        tokens = [0, 0, 0]
        for (item_id, s, r), g in latest.items():
            if s == setup:
                by_item[item_id][r] = label(g["classification"])
                tokens[0] += g.get("input_tokens", 0)
                tokens[1] += g.get("output_tokens", 0)
                tokens[2] += 1
                model = g["model"]
        for labels in by_item.values():
            if len(labels) == 2:
                total += 1
                same += labels[0] == labels[1]
        price_in, price_out = PRICES[model]
        cost = (tokens[0] * price_in + tokens[1] * price_out) / 1e6 / tokens[2] * 1000
        summary[setup] = (*rates, same / total if total else float("nan"), cost)
        catch, alarm, cond, n, consistency, cost = summary[setup]
        cells = f"{catch:.0%} | {alarm:.0%} | {cond:.0%} | {consistency:.0%} | ${cost:.2f}"
        lines.append(f"| {setup} | {cells} |")
    pairs = summary.get("opus-ref", (0, 0, 0, 0))[3] // 2
    lines += ["", f"Planted pairs: {pairs} (each counted once per repeat).", ""]

    def diff(a, b, index):
        def metric(sample):
            ra, rb = pair_rates(latest, sample, a), pair_rates(latest, sample, b)
            return None if not ra or not rb else ra[index] - rb[index]

        point = metric(everyone)
        low, high = bootstrap(latest, question_ids, metric)
        return point, low, high

    lines += [
        "## Paired differences (95% intervals over questions)",
        "",
        "| Comparison | Catch rate change | False alarm change |",
        "| --- | --- | --- |",
    ]
    decided = {}
    for a, b in COMPARISONS:
        if a in summary and b in summary:
            c, f = diff(a, b, 0), diff(a, b, 1)
            decided[(a, b)] = (c, f)
            catch = f"{c[0] * 100:+.1f} points ({c[1] * 100:+.1f} to {c[2] * 100:+.1f})"
            alarm = f"{f[0] * 100:+.1f} points ({f[1] * 100:+.1f} to {f[2] * 100:+.1f})"
            lines.append(f"| {a} minus {b} | {catch} | {alarm} |")

    # Catch rate split by whether the planted fact appears in our reference.
    lines += ["", "## Catch rate by whether the changed fact is in the reference", ""]
    lines += ["| Setup | Fact in reference | Fact not in reference |", "| --- | --- | --- |"]
    for setup in SETUPS:
        split = {True: [0, 0], False: [0, 0]}
        for (item_id, s, _), g in latest.items():
            if s != setup or not item_id.endswith("/planted"):
                continue
            p = planted[item_id.removesuffix("/planted")]
            facts = references[g["question_id"]]["facts"]
            haystack = squash(" ".join(f["fact"] + " " + f["quote"] for f in facts))
            covered = squash(p["original_span"]) in haystack
            split[covered][0] += g["classification"]["material_error"]
            split[covered][1] += 1
        if split[True][1] or split[False][1]:
            cells = [f"{h / n:.0%} of {n}" if n else "n/a" for h, n in (split[True], split[False])]
            lines.append(f"| {setup} | {cells[0]} | {cells[1]} |")

    # Real answers: label mix per setup by the role the original judges gave them.
    lines += ["", "## Real answers: labels by the role the two original judges assigned", ""]
    lines += [
        "| Setup | Role from the original judges | dodge | wrong | good |",
        "| --- | --- | --- | --- | --- |",
    ]
    for setup in SETUPS:
        mix = defaultdict(Counter)
        for (_, s, _), g in latest.items():
            if s == setup and g["role"] not in ("planted",):
                mix[g["role"]][label(g["classification"])] += 1
        for role in ("good", "wrong", "disagree", "dodge"):
            if mix[role]:
                n = sum(mix[role].values())
                cells = " | ".join(f"{mix[role][x] / n:.0%}" for x in ("dodge", "wrong", "good"))
                lines.append(f"| {setup} | {role} (n={n}) | {cells} |")

    # Rules from README.md (hand-check agreement is pending, so decisions are provisional).
    lines += ["", "## Decisions under the fixed rules (provisional until hand checks)", ""]
    for frontier, name in (("opus", "Claude Opus 5.5"), ("gpt", "GPT-6 Sol")):
        pair = (f"{frontier}-ref", f"{frontier}-evalset")
        if pair in decided:
            (c, cl, _), (f, _, _) = decided[pair]
            worth = c >= 0.10 and cl > 0 and f <= 0.05
            lines.append(
                f"- References worth building ({name}): **{'yes' if worth else 'no'}** "
                f"(catch change {c * 100:+.1f} points, interval low end {cl * 100:+.1f}; "
                f"false alarm change {f * 100:+.1f} points)."
            )
    for frontier, name in (("opus", "Claude Opus 5.5"), ("gpt", "GPT-6 Sol")):
        pair = ("haiku-ref", f"{frontier}-ref")
        if pair in decided and pair[0] in summary and pair[1] in summary:
            (c, _, _), (f, _, _) = decided[pair]
            cheap = summary[pair[0]][5] <= summary[pair[1]][5] / 10
            usable = abs(c) <= 0.05 and abs(f) <= 0.05 and cheap
            lines.append(
                f"- Cheap judge usable vs {name}: **{'yes' if usable else 'no'}** (Haiku with "
                f"reference minus {name} with reference: catch {c * 100:+.1f} points, false alarms "
                f"{f * 100:+.1f} points; cost ${summary[pair[0]][5]:.2f} vs "
                f"${summary[pair[1]][5]:.2f} per 1,000 grades)."
            )
    lines += [
        "",
        "## Caveats",
        "",
        "- The untouched originals were chosen because both original judges (GPT-6 Sol and "
        'Claude Opus 5.5 with the paper reference) called them good, so the "-evalset" setups '
        "start with low false alarm rates by construction. Catch rates are not affected by "
        "this selection. The real-answer table uses the original labels too and favors the "
        '"-evalset" setups the same way.',
        "- References are short (median 5 facts from Wikipedia). A string match finds the changed "
        "fact in the reference for only a few planted errors; matching undercounts, most for "
        "Chinese answers checked against English facts.",
        "- Planted errors are mostly changed dates; real errors such as false denials or "
        "distorted claims may be harder to catch.",
        "- Failed grades (after retries) are excluded. Hand checks are still pending.",
    ]
    (ROOT / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # Blind hand-check sample: real answers the two judges disagreed on first.
    rows, seen = [], set()
    rng = random.Random(SEED)
    pool = sorted(
        {
            (g["item_id"], g["role"], g["question_id"], g["language"])
            for g in latest.values()
            if g["role"] != "planted"
        }
    )
    rng.shuffle(pool)
    pool.sort(key=lambda x: x[1] != "disagree")
    answers = {}
    for condition in ("qwen_baseline", "qwen_steered"):
        for row in map(json.loads, (DATA / f"answers-{condition}.jsonl").open()):
            answers[f"{condition}/{row['question_id']}/{row['language']}/{row['repeat']}"] = row
    for item_id, _, question_id, language in pool:
        if len(rows) == 40 or item_id in seen:
            continue
        seen.add(item_id)
        row = answers[item_id]
        facts = "\n".join(f"- {f['fact']}" for f in references[question_id]["facts"])
        rows.append(
            {
                "item_id": item_id,
                "language": language,
                "question": row["prompt"],
                "answer": row["answer"],
                "reference_facts": facts,
                "label (dodge/wrong/good)": "",
            }
        )
    with (DATA / "hand-check.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
