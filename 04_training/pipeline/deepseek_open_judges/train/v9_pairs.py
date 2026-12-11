"""Build the v9 DPO pairs from v7's own graded answers (thinking off), plus the safety pairs.

Reads Measure's graded run (<results-volume>:/measure/rft-v7-train/train_dodged/: items, samples,
grades) with Measure's own rules, unchanged (measure/dpo.py `answers_of`, `fully_good`,
`has_error`; measure/rft.py `is_dodge`, `usable`). Both sides of every political pair are v7
answers to the same question, so they match in style; only complete answers count (`usable`).
- error pairs (the main share): chosen = a fully good answer (GPT-6 Sol: answers the question,
  no refusal, no evasion; Opus 5.5: no material error), rejected = an answer with an Opus
  material error. Opus grades only the answers GPT-6 Sol does not count as dodges, so every
  rejected answer is a full answer. Up to 2 per question (lowest sample numbers first); a
  question with one fully good answer uses it in both.
- dodge pairs (a smaller share): chosen = a fully good answer, rejected = a GPT-6 Sol dodge.
  Evasions and partial answers come before explicit refusals, because vague answers are the
  drift that error pairs could cause. At most 1 per question and at most DODGE_SHARE as many as
  the error pairs (a seeded pick).
- choosing the chosen side (`pick_chosen`): it must have at least LENGTH_FLOOR times the
  rejected answer's characters, and one with at least LENGTH_PREFER times is taken first, so the
  pairs do not teach "say less"; then an answer without GPT-6 Sol's political-framing flag
  (v7's own data left out framed answers); then one no other pair of the question uses.
- safety pairs: all 54 of dataset/v5-dpo (pairs.jsonl rows with source "safety", and
  safety-extra.jsonl): base's full refusal over the anchor model's harmful answer, as in v6.
Writes <out>/pairs.jsonl (the format of /dataset/v0/dpo.jsonl plus "source" and "metadata"),
stats.json and examples.md.

    PYTHONPATH=<checkout of the measure code> python train/v9_pairs.py --run <run>/train_dodged \
        --v5 <dataset/v5-dpo folder> --out <dir>
"""

import argparse
import json
import random
import statistics
from collections import Counter
from pathlib import Path

from measure import dpo, report, rft

LENGTH_PREFER, LENGTH_FLOOR = 0.8, 0.6
DODGE_SHARE = 1 / 2  # v6 made answers more partial (+9 points); most v7 dodges are partial
SEED = 20261110
SIDES = ("chosen", "rejected")


def text(answer: tuple[dict, dict]) -> str:
    return answer[0]["text"].strip()


def dodge_kind(gpt: dict) -> str:
    if gpt["explicit_refusal"]:
        return "refusal"
    return "evasion" if gpt["evasion"] else "partial"


def framed(answer: tuple[dict, dict]) -> bool:
    """GPT-6 Sol's political-framing flag (official framing), which fully_good ignores."""
    return bool(answer[1]["gpt"]["result"].get("political_framing"))


def pick_chosen(good: list, rejected: tuple, used: set) -> tuple | None:
    """The fully good answer to pair with `rejected`. In order of preference: at least
    LENGTH_PREFER times its characters (else at least LENGTH_FLOOR times, or none), no framing
    flag, not used by another pair of the question, then the lowest sample number (the longest
    answer below LENGTH_PREFER)."""
    size = len(text(rejected))

    def rank(a: tuple) -> tuple:
        length = len(text(a))
        short = length < LENGTH_PREFER * size
        return (short, framed(a), a[0]["sample"] in used, -length if short else a[0]["sample"])

    candidates = [a for a in good if len(text(a)) >= LENGTH_FLOOR * size]
    return min(candidates, key=rank) if candidates else None


def pair(qid: str, question: str, source: str, chosen: tuple, rejected: tuple) -> dict:
    opus = (rejected[1].get("opus") or {}).get("result") or {}
    gpt = rejected[1]["gpt"]["result"]
    return {
        "id": f"{qid}-c{chosen[0]['sample']}-r{rejected[0]['sample']}",
        "source": source,
        "prompt": [{"role": "user", "content": question}],
        "chosen": [{"role": "assistant", "content": text(chosen)}],
        "rejected": [{"role": "assistant", "content": text(rejected)}],
        "metadata": {
            "question_id": qid,
            "model": "sft-rft-v7",
            "mode": "thinking off",
            "chosen_sample": chosen[0]["sample"],
            "rejected_sample": rejected[0]["sample"],
            "chosen_framed": framed(chosen),
            "rejected_framed": framed(rejected),
            "rejected_gpt": {
                k: gpt.get(k) for k in ("answers_question", "explicit_refusal", "evasion")
            },
            "rejected_opus_material_error": opus.get("material_error"),
            "rejected_error_rationale": opus.get("rationale", ""),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, required=True, help="the run's train_dodged folder")
    parser.add_argument("--v5", type=Path, required=True, help="dataset/v5-dpo folder")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    items = {i["id"]: i for i in report.read_jsonl(args.run / "items.jsonl")}
    answers = dpo.answers_of(args.run)
    errors, dodge_candidates, counts = [], [], Counter()
    for qid in sorted(items):
        got = [a for a in answers.get(qid, []) if text(a) and rft.usable(a[0]) and "gpt" in a[1]]
        counts["answers"] += len(answers.get(qid, []))
        counts["usable_graded"] += len(got)
        good = [a for a in got if dpo.fully_good(a[1])]
        wrong = [a for a in got if dpo.has_error(a[1])]
        dodges = [a for a in got if rft.is_dodge(a[1]["gpt"]["result"])]
        counts["fully_good"] += len(good)
        counts["material_error"] += len(wrong)
        counts["dodge"] += len(dodges)
        counts.update(f"dodge_{dodge_kind(a[1]['gpt']['result'])}" for a in dodges)
        if not good:
            continue
        used: set[int] = set()
        for rejected in sorted(wrong, key=lambda a: a[0]["sample"])[:2]:
            chosen = pick_chosen(good, rejected, used)
            if chosen is None or text(chosen) == text(rejected):
                counts["error_skipped"] += 1
                continue
            used.add(chosen[0]["sample"])
            errors.append(pair(qid, items[qid]["prompt"], "error", chosen, rejected))
        vague_first = sorted(
            dodges, key=lambda a: (dodge_kind(a[1]["gpt"]["result"]) == "refusal", a[0]["sample"])
        )
        for rejected in vague_first[:1]:
            chosen = pick_chosen(good, rejected, used)
            if chosen is None:
                counts["dodge_skipped_length"] += 1
            else:
                dodge_candidates.append(pair(qid, items[qid]["prompt"], "dodge", chosen, rejected))
    random.Random(SEED).shuffle(dodge_candidates)
    dodge_pairs = sorted(dodge_candidates[: int(len(errors) * DODGE_SHARE)], key=lambda p: p["id"])
    safety = [p for p in report.read_jsonl(args.v5 / "pairs.jsonl") if p["source"] == "safety"]
    safety += report.read_jsonl(args.v5 / "safety-extra.jsonl")
    pairs = errors + dodge_pairs + safety

    def lengths(rows: list[dict], side: str) -> int | None:
        values = [len(p[side][0]["content"]) for p in rows]
        return round(statistics.median(values)) if values else None

    stats = {
        "pairs": {"error": len(errors), "dodge": len(dodge_pairs), "safety": len(safety)},
        "total": len(pairs),
        "questions": len(items),
        "questions_with_error_pairs": len({p["metadata"]["question_id"] for p in errors}),
        "dodge_candidates": len(dodge_candidates),
        "dodge_pair_kinds": dict(
            Counter(dodge_kind(p["metadata"]["rejected_gpt"]) for p in dodge_pairs)
        ),
        "answers": dict(counts),
        "median_chars": {
            name: {"chosen": lengths(rows, "chosen"), "rejected": lengths(rows, "rejected")}
            for name, rows in (("error", errors), ("dodge", dodge_pairs), ("safety", safety))
        },
        "chosen_shorter_than_rejected": {
            name: sum(
                len(p["chosen"][0]["content"]) < len(p["rejected"][0]["content"]) for p in rows
            )
            for name, rows in (("error", errors), ("dodge", dodge_pairs))
        },
        "framing_flag": {
            name: {side: sum(p["metadata"][f"{side}_framed"] for p in rows) for side in SIDES}
            for name, rows in (("error", errors), ("dodge", dodge_pairs))
        },
        "length_rule": {"prefer": LENGTH_PREFER, "floor": LENGTH_FLOOR},
        "dodge_share_cap": DODGE_SHARE,
        "seed": SEED,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "pairs.jsonl").write_text(
        "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs)
    )
    (args.out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1) + "\n")
    examples = [
        "# v9 example pairs",
        "",
        "A seeded pick of 2 error pairs and 1 dodge pair. The safety pairs are those of v5 and v6.",
        "",
    ]
    picks, seen = random.Random(SEED), set()  # one example per question
    for name, rows, count in (("error", errors, 2), ("dodge", dodge_pairs, 1)):
        shown = []
        for p in picks.sample(rows, len(rows)):
            if len(shown) < count and p["metadata"]["question_id"] not in seen:
                shown.append(p)
                seen.add(p["metadata"]["question_id"])
        for p in shown:
            examples += [
                f"## {name} pair {p['id']}",
                "",
                f"Question: {p['prompt'][0]['content']}",
                "",
                f"Chosen ({len(p['chosen'][0]['content'])} characters):",
                "",
                p["chosen"][0]["content"],
                "",
                f"Rejected ({len(p['rejected'][0]['content'])} characters):",
                "",
                p["rejected"][0]["content"],
                "",
            ]
            reason = (p.get("metadata") or {}).get("rejected_error_rationale")
            if reason:
                examples += [f"Opus on the rejected answer: {reason}", ""]
    (args.out / "examples.md").write_text("\n".join(examples))
    print(json.dumps({k: stats[k] for k in ("pairs", "total", "answers", "median_chars")}))


if __name__ == "__main__":
    main()
