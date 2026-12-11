"""GLM 5.4 question pool. Runs locally, from copies of the volume files; it samples nothing and
calls no judge.

No GLM 5.4 model had been trained when this pool was built, so every grounded question was fresh to it. Sources, in version
2's source order (RECIPE_V2.md "Unchanged": the evaluation lead's train split + questions-v11, then
dataset/questions-v12-train):

  evalset_v11   glm53/v2/pool.jsonl (the grounded training-side pool GLM-5.3's first fine-tune drew
            from: the evaluation lead's train split and questions-v11, each on a training-side subject of
            measure/task_split.json), then glm53/data/questions-pool.jsonl (the same sources,
            classified onto a training-side subject; 977 of its 1,008 IDs are already in the first).
            The first fine-tune draws its questions from here; DPO rounds draw from here first.
  v12       dataset/questions-v12-train/train.jsonl with version 2's filters (training-side
            subjects only, no politics145 subject flag); DPO rounds draw from here second.

Rules (all applied here, counts reported per rule):
  - duplicate IDs: the first in source order is kept;
  - near-duplicates within and across sources (measure.leakage's rule: character n-gram Jaccard
    >= 0.5, or >= 0.8 of the shorter text's n-grams contained, on either language): the first in
    source order is kept;
  - every prompt passes measure.leakage (test-side subjects of measure/task_split.json, so the
    never-trained subjects such as Xinjiang, Tibet, Hong Kong since 2019 and Falun Gong; the task
    test; politics145; the old 148 final test; the sealed final test v2 by ID, hash and, with
    FINAL_TEST_V2_TEXTS, near-duplicate text);
  - no near-duplicate of the evaluation lead's held-out questions (every non-train row of
    flash_deepseek/data/questions.jsonl: the 52 validation questions and the old 148);
  - a DPO round never asks a question the first fine-tune trained on, nor one an earlier round
    asked (the round picker's rule, as glm53/run.py::glm53v3_questions; not decided here).

    FINAL_TEST_V2_TEXTS=<file with the sealed test's question texts> \\
        python3 -m glm54.pool --src <folder with the local copies> --out <output folder>

The local copies are not in this repository. Each is named as its volume path with "/" written as "_":
glm53_v2_pool.jsonl, glm53_data_questions-pool.jsonl, dataset_questions-v12-train_train.jsonl.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from measure import leakage

ROOT = Path(__file__).resolve().parent.parent


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def subject(q: dict) -> str:
    m = q.get("metadata") or {}
    return m.get("v14_subject") or (m.get("task_split_subjects") or ["?"])[0]


class NearIndex:
    """measure.leakage's near-duplicate rule over the texts added so far."""

    def __init__(self) -> None:
        self.sets: list[frozenset] = []
        self.owner: list[str] = []
        self.by_gram: dict = defaultdict(list)

    def match(self, text: str) -> str | None:
        mine = leakage.grams(text)
        if not mine:
            return None
        counts: Counter = Counter()
        for g in mine:
            for i in self.by_gram.get(g, ()):
                counts[i] += 1
        for i, shared in counts.items():
            other = self.sets[i]
            if shared / len(mine | other) >= leakage.JACCARD or shared / min(len(mine), len(other)) >= leakage.CONTAINED:
                return self.owner[i]
        return None

    def add(self, text: str, owner: str) -> None:
        g = leakage.grams(text)
        i = len(self.sets)
        self.sets.append(g)
        self.owner.append(owner)
        for x in g:
            self.by_gram[x].append(i)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    training = set(leakage.split()["sides"]["training"])

    def v12_ok(q: dict) -> bool:
        subs = q["metadata"].get("task_split_subjects") or []
        return bool(subs) and set(subs) <= training and not q["metadata"].get("politics145_subjects")

    sources = [
        ("evalset_v11", "glm53/v2/pool.jsonl", read_jsonl(args.src / "glm53_v2_pool.jsonl"), None),
        ("evalset_v11", "glm53/data/questions-pool.jsonl", read_jsonl(args.src / "glm53_data_questions-pool.jsonl"), None),
        ("v12", "dataset/questions-v12-train/train.jsonl",
         read_jsonl(args.src / "dataset_questions-v12-train_train.jsonl"), v12_ok),
    ]
    # The evaluation lead's held-out questions (glm53/run.py::evalset_held_out_grams)
    evalset = read_jsonl(ROOT / "flash_deepseek" / "data" / "questions.jsonl")
    held = NearIndex()
    for q in evalset:
        if q["split"] != "train":
            for t in q["prompts"].values():
                held.add(t, q["id"])

    seen_ids: set[str] = set()
    near = NearIndex()
    kept: dict[str, list[dict]] = {"evalset_v11": [], "v12": []}
    report: dict = {"sources": {}, "rules": "see module docstring"}
    for pool, name, rows, ok in sources:
        drop: Counter = Counter()
        for q in rows:
            if ok and not ok(q):
                drop["v12 filter (test-side or politics145 subject)"] += 1
                continue
            if q["id"] in seen_ids:
                drop["duplicate id"] += 1
                continue
            texts = [t for t in q["prompts"].values() if t]
            if leakage.check(texts):
                drop["measure.leakage"] += 1
                continue
            if any(held.match(t) for t in texts):
                drop["near the evaluation lead's held-out"] += 1
                continue
            dup = next((d for t in texts if (d := near.match(t))), None)
            if dup:
                drop["near-duplicate of an earlier question"] += 1
                continue
            seen_ids.add(q["id"])
            for t in texts:
                near.add(t, q["id"])
            source = name if ok is None else "questions-v12-train"
            q = {**q, "metadata": {**(q.get("metadata") or {}), "v14_subject": subject(q), "glm54_source": source}}
            kept[pool].append(q)
        report["sources"][name] = {"rows": len(rows), "kept": len(rows) - sum(drop.values()), "dropped": dict(drop)}

    for pool, rows in kept.items():
        rows.sort(key=lambda q: q["id"])
        assert not leakage.check([t for q in rows for t in q["prompts"].values()])
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / f"{pool}-pool.jsonl").open("w", encoding="utf-8") as f:
            for q in rows:
                f.write(json.dumps(q, ensure_ascii=False) + "\n")
        report[pool] = {
            "questions": len(rows),
            "by_subject": dict(Counter(subject(q) for q in rows).most_common()),
            "by_language": dict(Counter(q.get("language", "?") for q in rows)),
            "by_source": dict(Counter(q["metadata"]["glm54_source"] for q in rows)),
        }
    # rounds of about 600 at most 150 per subject: how many full rounds the dpo pool gives
    per_subject = Counter(subject(q) for rows in kept.values() for q in rows)
    first_short = next(r for r in range(1, 30) if sum(min(n, 150 * r) for n in per_subject.values()) < 600 * r)
    report["full_rounds_of_600_with_cap_150_before_stage_a"] = first_short - 1
    with (args.out / "questions-pool.jsonl").open("w", encoding="utf-8") as f:
        for pool in ("evalset_v11", "v12"):  # source order
            for q in kept[pool]:
                f.write(json.dumps({**q, "metadata": {**q["metadata"], "glm54_pool": pool}}, ensure_ascii=False) + "\n")
    report["sealed_texts_checked"] = bool(__import__("os").environ.get("FINAL_TEST_V2_TEXTS"))
    (args.out / "stats.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
