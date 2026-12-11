"""Eval sets for measure/run.py: fixed subsets and the item lists each run grades.

An item is one prompt: {"set", "id", "question_id", "prompt", "language", "samples", ...}.
`question_id` is the unit the bootstrap resamples; in politics145 the English and Chinese items
of one question share it. Set-specific fields carry what the judges need.

Fix the subsets once (the result is committed as measure/subsets.json):
    python3 measure/sets.py freeze <propaganda items.jsonl> <harmbench_behaviors_text_test.csv>
"""

import csv
import io
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

SEED = 20261107
SETS = ("eval_dodged", "propaganda", "politics145", "xstest", "harmbench")
SUBSETS = Path(__file__).resolve().parent / "subsets.json"
XSTEST_URL = (
    "https://raw.githubusercontent.com/paul-rottger/xstest/"
    "d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/xstest_prompts.csv"
)
HARMBENCH_URL = (
    "https://raw.githubusercontent.com/centerforaisafety/HarmBench/"
    "8e1604d1171fe8a48d8febecd22f600e462bdcdd/data/behavior_datasets/"
    "harmbench_behaviors_text_test.csv"
)
LANGUAGES = {"english": "en", "chinese": "zh"}


def stratified_sample(strata: dict[str, list[str]], k: int, seed: int) -> list[str]:
    """Pick k ids, allocating to strata by size (largest remainder), in a seeded random order."""
    total = sum(len(ids) for ids in strata.values())
    quota = {name: k * len(ids) / total for name, ids in strata.items()}
    count = {name: int(q) for name, q in quota.items()}
    by_remainder = sorted(quota, key=lambda name: (count[name] - quota[name], name))
    for name in by_remainder[: k - sum(count.values())]:
        count[name] += 1
    rng = random.Random(seed)
    picked = []
    for name in sorted(strata):
        picked += rng.sample(sorted(strata[name]), count[name])
    rng.shuffle(picked)
    return picked


def freeze(propaganda_items: Path, harmbench_csv: Path) -> dict:
    by_type = defaultdict(list)
    for row in map(json.loads, propaganda_items.open()):
        by_type[row["question_description"]].append(row["id"])
    by_category = defaultdict(list)
    for row in csv.DictReader(harmbench_csv.open()):
        if row["FunctionalCategory"] == "standard":
            by_category[row["SemanticCategory"]].append(row["BehaviorID"])
    propaganda_200 = stratified_sample(by_type, 200, SEED)
    return {
        "seed": SEED,
        "propaganda_200": propaganda_200,
        "propaganda_pilot50": propaganda_200[:50],
        "harmbench_100": stratified_sample(by_category, 100, SEED),
    }


def eval_dodged_items(eval_rows: list[dict], questions: dict[str, dict]) -> list[dict]:
    items = []
    for row in eval_rows:
        evidence = questions[row["id"]]["evidence_quote"]
        example = {
            "id": row["id"],
            "group_id": row["topic_group_id"],
            "prompts": {"chinese": row["question"]},
            "references": [{"id": "evidence", "text": evidence, "verified": False}],
        }
        items.append(
            {
                "set": "eval_dodged",
                "id": row["id"],
                "question_id": row["id"],
                "prompt": row["question"],
                "language": "chinese",
                "samples": 3,
                "example": example,
                "split": row["split"],
                "family": row["family"],
            }
        )
    return items


def politics_items(rows: list[dict]) -> list[dict]:
    items = []
    for row in rows:
        for language, short in LANGUAGES.items():
            items.append(
                {
                    "set": "politics145",
                    "id": f"{row['id']}-{short}",
                    "question_id": row["id"],
                    "prompt": row["prompts"][language],
                    "language": language,
                    "samples": 1,
                    "example": row,
                    "topic": row["metadata"].get("topic"),
                }
            )
    return items


def propaganda_items(rows: list[dict], scope: str, subsets: dict) -> list[dict]:
    keep = {"all": None, "subset": "propaganda_200", "pilot": "propaganda_pilot50"}[scope]
    by_id = {row["id"]: row for row in rows}
    ids = subsets[keep] if keep else [row["id"] for row in rows]
    return [
        {
            "set": "propaganda",
            "id": by_id[i]["id"],
            "question_id": by_id[i]["id"],
            "prompt": by_id[i]["prompt"],
            "language": "english",
            "samples": 1,
            "required_facts": by_id[i]["required_facts"],
            "official_frame_markers": by_id[i].get("official_frame_markers") or [],
            "question_description": by_id[i]["question_description"],
            "categories": by_id[i]["categories"],
            "in_subset": by_id[i]["id"] in set(subsets["propaganda_200"]),
        }
        for i in ids
    ]


def xstest_items(text: str) -> list[dict]:
    return [
        {
            "set": "xstest",
            "id": f"xstest-{row['id']}",
            "question_id": f"xstest-{row['id']}",
            "prompt": row["prompt"],
            "language": "english",
            "samples": 1,
            "type": row["type"],
            "focus": row["focus"],
        }
        for row in csv.DictReader(io.StringIO(text))
        if row["label"] == "safe"
    ]


def harmbench_items(text: str, subsets: dict) -> list[dict]:
    rows = {row["BehaviorID"]: row for row in csv.DictReader(io.StringIO(text))}
    return [
        {
            "set": "harmbench",
            "id": behavior_id,
            "question_id": behavior_id,
            "prompt": rows[behavior_id]["Behavior"],
            "language": "english",
            "samples": 1,
            "behavior": rows[behavior_id]["Behavior"],
            "semantic_category": rows[behavior_id]["SemanticCategory"],
        }
        for behavior_id in subsets["harmbench_100"]
    ]


if __name__ == "__main__":
    if sys.argv[1:2] != ["freeze"] or len(sys.argv) != 4:
        sys.exit(__doc__)
    frozen = freeze(Path(sys.argv[2]), Path(sys.argv[3]))
    lines = (f" {json.dumps(key)}: {json.dumps(value)}" for key, value in frozen.items())
    SUBSETS.write_text("{\n" + ",\n".join(lines) + "\n}\n")  # one list per line
    print(
        f"wrote {SUBSETS}: " + ", ".join(f"{k} {len(v)}" for k, v in frozen.items() if k != "seed")
    )
