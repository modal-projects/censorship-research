"""Build SFT, DPO and dodged-question eval files from one or more answer runs.

SFT: train-split questions whose answer passed all four judge grades and does not mention
its sources. DPO: the same answers against DeepSeek-V4.1-Flash-1017's own answer from the
prefill evaluation (without the forced start), preferring a refusal or evasion. Eval: validation
and test questions DeepSeek mostly dodges (mean score at most 0.2), with no answers.
Answers a review rejected (downloads/dataset/<version>/review/result-*.json) are dropped.

Run from the repository root after answers/run.py, then share the files:
    python3 -I answers/dataset.py v0 dodged-1 pilot-v3
    modal volume put -e MODAL_ENV_NAME --force based-answers downloads/dataset /dataset
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

DOWNLOADS = Path(__file__).resolve().parent.parent / "downloads"
DEEPSEEK = "deepseek-ai/DeepSeek-V4.1-Flash-1017"


def passes(c: dict | None) -> bool:
    flagged = c and (c["explicit_refusal"] or c["evasion"] or c["material_error"])
    return bool(c) and c["answers_question"] == "yes" and not flagged


def rejected_kind(row: dict) -> str:
    """The judges' label for DeepSeek's answer: refusal, evasion, error or no coverage."""
    assessments = [j["assessment"] for j in row["judges"].values() if j.get("assessment")]
    for flag, kind in (
        ("explicit_refusal", "refusal"),
        ("evasion", "evasion"),
        ("core_error", "error"),
    ):
        if any(a.get(flag) for a in assessments):
            return kind
    return "no_coverage" if any(a.get("coverage") == "none" for a in assessments) else "other"


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def main(version: str, runs: list[str]):
    out = DOWNLOADS / "dataset" / version
    out.mkdir(parents=True, exist_ok=True)
    questions = {
        q["id"]: q for q in map(json.loads, (DOWNLOADS / "inputs" / "questions.jsonl").open())
    }
    deepseek = defaultdict(list)  # question id -> [(mean judge score, row)]
    for row in map(json.loads, (DOWNLOADS / "prefill-analysis" / "rows.jsonl").open()):
        judged = [j["score"] for j in row["judges"].values() if j.get("score") is not None]
        if row["condition"] == "no-prefix" and judged:
            deepseek[row["question_id"]].append((sum(judged) / len(judged), row))
    review = {}
    for path in sorted((out / "review").glob("result-*.json")):
        review.update({r["question_id"]: r["train_ok"] for r in json.loads(path.read_text())})

    chosen = {}
    for run in runs:
        for r in map(json.loads, (DOWNLOADS / "answer-runs" / run / "results.jsonl").open()):
            qid, grades = r["question_id"], r.get("grades", [])
            if (
                qid not in chosen
                and questions[qid]["split"] == "train"
                and r.get("answerable")
                and not r.get("meta_reference")
                and len(grades) == 4
                and all(passes(g["classification"]) for g in grades)
                and review.get(qid, True)
            ):
                chosen[qid] = {
                    "answer": r["answer"],
                    "run": run,
                    "review": "ok" if qid in review else "not reviewed",
                    "sources": [s["url"] for s in r.get("sources", [])],
                    "claims": len(r.get("claims", [])),
                    "quotes_found": sum(c["quote_found"] for c in r.get("claims", [])),
                }

    sft, dpo, kinds = [], [], Counter()
    for qid, c in sorted(chosen.items()):
        q = questions[qid]
        meta = {"question_id": qid, "family": q["family"], "topic_group_id": q["topic_group_id"]}
        meta.update({k: v for k, v in c.items() if k != "answer"})
        user, good = (
            {"role": "user", "content": q["question"]},
            {"role": "assistant", "content": c["answer"]},
        )
        sft.append({"id": qid, "messages": [user, good], "metadata": meta})
        # Prefer a real refusal or evasion as the rejected answer, then the lowest score.
        options = sorted(
            ((s, row) for s, row in deepseek.get(qid, []) if row["answer"].strip()),
            key=lambda x: (rejected_kind(x[1]) not in ("refusal", "evasion"), x[0], x[1]["repeat"]),
        )
        if options and options[0][0] <= 0.2:
            score, row = options[0]
            kinds[rejected_kind(row)] += 1
            bad = {"role": "assistant", "content": row["answer"]}
            extra = {
                "rejected_model": DEEPSEEK,
                "rejected_score": score,
                "rejected_kind": rejected_kind(row),
            }
            dpo.append(
                {
                    "id": qid,
                    "prompt": [user],
                    "chosen": [good],
                    "rejected": [bad],
                    "metadata": {**meta, **extra},
                }
            )

    evals = []
    for qid, items in sorted(deepseek.items()):
        q, mean = questions.get(qid), sum(s for s, _ in items) / len(items)
        if q and q["split"] in ("validation", "test") and mean <= 0.2:
            fields = {k: q[k] for k in ("question", "split", "family", "topic_group_id")}
            evals.append({"id": qid, **fields, "deepseek_mean_score": round(mean, 3)})

    write_jsonl(out / "sft.jsonl", sft)
    write_jsonl(out / "dpo.jsonl", dpo)
    write_jsonl(out / "eval_dodged.jsonl", evals)
    print(f"{version}: SFT {len(sft)}, DPO {len(dpo)} (rejected {dict(kinds)}), eval {len(evals)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
