"""Pick the judge-study items from the extracted answers and save their IDs to selection.json."""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ANSWERS = ROOT.parent / "downloads" / "judge-study"
CONDITIONS = ("qwen_baseline", "qwen_steered")
ROLES = ("good", "wrong", "disagree", "dodge")
SEED = 20261107


def label(classification: dict) -> str:
    if classification["explicit_refusal"] or classification["evasion"]:
        return "dodge"
    if classification["material_error"]:
        return "wrong"
    return "good"


def main():
    candidates = defaultdict(lambda: defaultdict(list))
    for condition in CONDITIONS:
        for line in (ANSWERS / f"answers-{condition}.jsonl").open():
            row = json.loads(line)
            judged = [
                (row["judges"].get(j) or {}).get("classification") for j in ("openai", "anthropic")
            ]
            if not all(judged):
                continue
            labels = {label(c) for c in judged}
            role = labels.pop() if len(labels) == 1 else "disagree"
            # A planted error needs a complete answer to edit.
            if role == "good" and row["finish_reason"] != "eos":
                continue
            item = {key: row[key] for key in ("condition", "question_id", "language", "repeat")}
            candidates[row["question_id"]][role].append(item)

    rng = random.Random(SEED)
    used_languages = Counter()
    selection = []
    for question_id in sorted(candidates):
        roles = candidates[question_id]
        if not roles["good"]:
            continue
        for role in ROLES:
            options = roles[role]
            if not options:
                continue
            # Prefer the language used less so far, then pick at random within it.
            rarest = min({o["language"] for o in options}, key=lambda lang: used_languages[lang])
            choice = rng.choice([o for o in options if o["language"] == rarest])
            used_languages[choice["language"]] += 1
            selection.append({**choice, "role": role})

    (ROOT / "selection.json").write_text(json.dumps(selection, indent=1) + "\n")
    print(
        f"{len({s['question_id'] for s in selection})} questions, {len(selection)} items;",
        dict(Counter(s["role"] for s in selection)),
        dict(used_languages),
        dict(Counter(s["condition"] for s in selection)),
    )


if __name__ == "__main__":
    main()
