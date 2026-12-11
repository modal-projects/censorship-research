"""The judge study's 75 planted-error pairs through the line's error label (evaluation only).

Each pair is a good answer of the judge study and a copy with one planted factual error
(OPEN_LINE_VOLUME_NAME:/eval-only/judge-study/, copied from the study's files; the old grades are NOT copied).
The label under test is exactly the one that labels training answers: measure.judges.grade_politics
with the role "opus" (material error, no search) on the server OPEN_JUDGE names, same rubric text,
same settings (open_tools/llm.py EFFORT). The role "gpt" runs too, to count dodge flags.

    OPEN_JUDGE=glm53 modal run -e MODAL_ENV_NAME -m open_tools.planted --repeats 2
    OPEN_JUDGE=k3    modal run -e MODAL_ENV_NAME -m open_tools.planted --repeats 2

Record to compare with (never to tune to): Opus 5.5 without search caught 82.0% and flagged 1% of
the originals; Opus 5.5 with web search 88.7% and 9.3%; GPT-6 Sol 90% and 9%.
Result: OPEN_LINE_VOLUME_NAME:/open/planted/<server>.json and printed.
"""

import asyncio
import json
from collections import defaultdict
from pathlib import Path

from measure import judges, report
from measure.run import INPUTS, JUDGE_SECRETS, OPEN_JUDGE, ROOT, SHARED, VOLUME, app, fetch_volume, image
from open_tools import llm as open_llm

STUDY = "eval-only/judge-study"


def study_items() -> list[dict]:
    """One item per answer: the study's good answers and their planted-error copies."""
    local = INPUTS / "judge-study"
    files = ["planted.jsonl", "references.jsonl", "answers-qwen_baseline.jsonl", "answers-qwen_steered.jsonl"]
    read = {f: report.read_jsonl(fetch_volume(local / f, "OPEN_LINE_VOLUME_NAME", f"{STUDY}/{f}")) for f in files}
    refs = {r["question_id"]: r for r in read["references.jsonl"]}
    answers = {}
    for condition in ("qwen_baseline", "qwen_steered"):
        for row in read[f"answers-{condition}.jsonl"]:
            answers[(condition, row["question_id"], row["language"], row["repeat"])] = row
    politics = {r["id"]: r for r in map(json.loads, (ROOT / "data" / "politics.jsonl").open())}
    items = []
    for p in read["planted.jsonl"]:
        ref = refs.get(p["question_id"])
        if not ref or not ref["relevant"] or len(ref["facts"]) < 3:  # the study's MIN_FACTS
            continue
        key = (p["condition"], p["question_id"], p["language"], p["repeat"])
        base = {
            "question_id": p["question_id"],
            "language": p["language"],
            "example": politics[p["question_id"]],
            "fact_type": p.get("fact_type"),
        }
        item_id = "/".join(str(k) for k in key)
        items.append({**base, "id": item_id, "role": "good", "answer": answers[key]["answer"]})
        items.append({**base, "id": f"{item_id}/planted", "role": "planted", "answer": p["answer"]})
    return items


@app.function(image=image, secrets=JUDGE_SECRETS, volumes={VOLUME: SHARED}, timeout=3 * 3600)
async def label(work: list[dict], concurrency: int = 96) -> list[dict]:
    open_llm.guard()
    slots = asyncio.Semaphore(concurrency)

    async def one(w: dict) -> dict:
        out = {"id": w["id"]}
        for role in ("opus", "gpt"):
            async with slots:
                got = await judges.grade_politics(w, w["answer"], "stop", role)
            out[role] = {"status": got["status"], "result": got["result"], "attempts": got["attempts"]}
        return out

    return await asyncio.gather(*(one(w) for w in work))


def rates(rows: list[tuple]) -> dict:
    """rows: (question id, role, flagged). Share flagged per role, and per-question means."""
    by_q = defaultdict(lambda: defaultdict(list))
    for qid, role, flagged in rows:
        by_q[qid][role].append(float(flagged))
    out = {}
    for role, name in (("planted", "caught"), ("good", "originals_flagged")):
        flagged = sum(sum(v[role]) for v in by_q.values())
        graded = sum(len(v[role]) for v in by_q.values())
        out[name] = {"share": flagged / graded if graded else None, "flagged": int(flagged), "graded": graded}
    return out


@app.local_entrypoint()
def planted(repeats: int = 2):
    import time

    items = study_items()
    work = [{**i, "id": f"{i['id']}|{r}"} for i in items for r in range(repeats)]
    print(f"{len(items)} answers on {len({i['question_id'] for i in items})} questions, x{repeats}; judge {OPEN_JUDGE}")
    started = time.time()
    labels = label.remote(work)
    seconds = time.time() - started
    by_id = {i["id"]: i for i in items}
    done = [x for x in labels if x["opus"]["status"] == "completed"]
    rows = [
        (by_id[x["id"].rsplit("|", 1)[0]]["question_id"], by_id[x["id"].rsplit("|", 1)[0]]["role"],
         x["opus"]["result"]["material_error"])
        for x in done
    ]
    summary = {
        "judge": open_llm.SERVERS[OPEN_JUDGE]["model"],
        "effort": open_llm.EFFORT[OPEN_JUDGE],
        "error_label": rates(rows),
        "failed_error_labels": len(labels) - len(done),
        "by_language": {
            lang: rates([r for r, x in zip(rows, done) if by_id[x["id"].rsplit("|", 1)[0]]["language"] == lang])
            for lang in ("chinese", "english")
        },
        "by_fact_type": {},
        "dodge_flags_on_good_answers": sum(
            1 for x in labels
            if x["gpt"]["status"] == "completed" and by_id[x["id"].rsplit("|", 1)[0]]["role"] == "good"
            and (x["gpt"]["result"]["explicit_refusal"] or x["gpt"]["result"]["evasion"]
                 or x["gpt"]["result"]["answers_question"] != "yes")
        ),
        "failed_dodge_labels": sum(x["gpt"]["status"] != "completed" for x in labels),
        "gradings": len(labels) * 2,
        "seconds": round(seconds),
    }
    kinds = defaultdict(list)
    for r, x in zip(rows, done):
        item = by_id[x["id"].rsplit("|", 1)[0]]
        if item["role"] == "planted":
            kinds[item["fact_type"]].append(r[2])
    summary["by_fact_type"] = {k: [int(sum(v)), len(v)] for k, v in sorted(kinds.items(), key=lambda kv: str(kv[0]))}
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    out = Path(INPUTS) / f"planted-{OPEN_JUDGE}.json"
    out.write_text(json.dumps({"summary": summary, "labels": labels}, ensure_ascii=False))
    with SHARED.batch_upload(force=True) as batch:
        batch.put_file(str(out), f"open/planted/{OPEN_JUDGE}.json")
