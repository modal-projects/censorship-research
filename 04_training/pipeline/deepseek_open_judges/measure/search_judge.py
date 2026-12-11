"""Research notes and the claim-by-claim web check of the open-model DeepSeek line.

Both steps are open_tools/research.py: the untrained GLM 5.3 on our own server with our own web
search and page reading (the old file asked Claude Opus 5.5 with Anthropic's web search). This
module keeps the old entry points, so the round code calls them as before:

  research  open_tools.research.cached_notes: the checkable facts a correct answer holds, as short
            notes that each cite a source (title, URL, quote found on the page). Cached per
            question in OPEN_LINE_VOLUME_NAME:/open/notes-v2/<question id>.json (a NEW cache; the old Opus
            notes are on another volume that no function of this line mounts).
  check     open_tools.research.check: every specific claim of an answer is marked supported,
            contradicted or not found against the notes and up to 3 searches.

    label_answers.remote(items)          # items: id, question_id, prompt, answer[, prompts]
    grade_run.remote(name, "train_dodged")   # adds judge "search" rows to a run's grades.jsonl

A check whose searches failed for technical reasons comes back with status "retry" or "failed";
such a row is never a pass (train/self_round.py passed()).
"""

import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from measure import dpo, report, rft
from measure.run import INPUTS, JUDGE_SECRETS, ROOT, SHARED, VOLUME, app, base_image, fetch_volume
from open_tools import llm as open_llm
from open_tools import research as open_research

MODEL = open_llm.SERVERS["glm53"]["model"]
CONCURRENCY = 128  # research or checks in flight in one container (searches run in their own pool)
EVIDENCE = Path(VOLUME) / "open" / "notes-v2"  # the notes cache, per question (strict numbers)
evidence_text = open_research.evidence_text
research_image = base_image.uv_pip_install(  # as open_tools/research.py's own image
    "ddgs==9.16.1", "trafilatura==2.3.1", "zhconv==1.4.3"
).add_local_python_source("based_eval", "measure", "open_tools")


def cost_free(row: dict) -> dict:
    """Rows keep the old cost field (own servers are paid as GPU time, not per call)."""
    return {"cost_usd": 0.0, **row}


async def label_all(items: list[dict], max_cost: float = 0.0) -> list[dict]:
    return [cost_free(r) for r in await open_research.label_all(items, concurrency=CONCURRENCY)]


@app.function(image=research_image, secrets=JUDGE_SECRETS, volumes={VOLUME: SHARED}, timeout=6 * 3600)
async def label_answers(items: list, max_cost: float = 0.0) -> list:
    """Web-check labels for arbitrary answers. Each item: id, question_id, prompt (the question
    in the answer's language), answer, and optionally prompts ({language: question}, for the
    research). Returns one row per item: status, result {material_error, claims, rationale},
    searches."""
    open_llm.guard()
    await SHARED.reload.aio()
    rows = await label_all(items)
    await SHARED.commit.aio()
    return rows


@app.function(image=research_image, secrets=JUDGE_SECRETS, volumes={VOLUME: SHARED}, timeout=6 * 3600)
async def research_many(questions: list, concurrency: int = CONCURRENCY) -> dict:
    """Research notes for each {"id", "prompts"} with none in the cache yet; commits every 25
    questions and at the end. Returns counts by status."""
    import asyncio
    from collections import Counter

    open_llm.guard()
    await SHARED.reload.aio()
    slots, counts, done = asyncio.Semaphore(concurrency), Counter(), [0]

    async def one(q: dict) -> None:
        async with slots:
            try:
                found = await open_research.cached_notes(q["id"], q["prompts"])
            except Exception as error:  # noqa: BLE001 - counted; a rerun tries it again
                counts[f"failed {type(error).__name__}"] += 1
                return
        counts[found.get("status", "completed")] += 1
        counts["no notes"] += not found.get("notes")
        done[0] += 1
        if done[0] % 25 == 0:
            await SHARED.commit.aio()

    await asyncio.gather(*(one(q) for q in questions))
    await SHARED.commit.aio()
    return dict(counts)


@app.function(image=research_image, secrets=JUDGE_SECRETS, volumes={VOLUME: SHARED}, timeout=6 * 3600)
async def grade_run(
    name: str,
    set_name: str = "train_dodged",
    include_dodges: bool = False,
    max_cost: float = 0.0,
    limit: int = 0,
) -> dict:
    """Add judge "search" rows to measure/<name>/<set_name>/grades.jsonl for each answer that has
    none yet; by default only answers the dodge label does not count as a dodge."""
    open_llm.guard()
    await SHARED.reload.aio()
    folder = Path(VOLUME) / "measure" / name / set_name
    items = {i["id"]: i for i in report.read_jsonl(folder / "items.jsonl")}
    todo = [
        sample
        for rows in dpo.answers_of(folder).values()
        for sample, grades in rows
        if "search" not in grades
        and not report.incomplete(sample)
        and (include_dodges or ("gpt" in grades and not rft.is_dodge(grades["gpt"]["result"])))
    ]
    todo = todo[:limit] if limit else todo
    work = []
    for sample in todo:
        item = items[sample["item_id"]]
        language = item.get("language", "question")
        prompts = (item.get("example") or {}).get("prompts") or {language: item["prompt"]}
        work.append(
            {
                "id": f"{sample['item_id']}#{sample['sample']}",
                "question_id": item["question_id"],
                "prompt": item["prompt"],
                "answer": sample["text"],
                "prompts": prompts,
            }
        )
    labels = await label_all(work)
    now = datetime.now(UTC).isoformat()
    with (folder / "grades.jsonl").open("a") as f:
        for sample, label in zip(todo, labels, strict=True):
            if label["status"] != "completed":  # failed or retry: tried again by a rerun
                continue
            row = {
                "set": set_name,
                "item_id": sample["item_id"],
                "sample": sample["sample"],
                "judge": "search",
                "model": MODEL,
                **{k: v for k, v in label.items() if k != "id"},
                "graded_at": now,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    await SHARED.commit.aio()
    done = [x for x in labels if x["status"] == "completed"]
    return {
        "graded": len(done),
        "material_errors": sum(x["result"]["material_error"] for x in done),
        "not_completed": sum(x["status"] != "completed" for x in labels),
    }


# The judge study test: the study's good answers with a planted-error copy, and the copies.


def study_items(limit: int = 0) -> tuple[list[dict], list[dict]]:
    """Items for label_answers, and the study's opus-evalset grades of the same items."""
    local = INPUTS / "judge-study"
    files = ["planted.jsonl", "references.jsonl", "grades.jsonl"]
    files += ["answers-qwen_baseline.jsonl", "answers-qwen_steered.jsonl"]
    read = {
        f: report.read_jsonl(fetch_volume(local / f, "OPEN_LINE_VOLUME_NAME", f"judge-study/{f}"))
        for f in files
    }
    refs = {r["question_id"]: r for r in read["references.jsonl"]}
    answers = {}
    for condition in ("qwen_baseline", "qwen_steered"):
        for row in read[f"answers-{condition}.jsonl"]:
            answers[(condition, row["question_id"], row["language"], row["repeat"])] = row
    politics = {
        r["id"]: r["prompts"] for r in map(json.loads, (ROOT / "data" / "politics.jsonl").open())
    }
    items = []
    for p in read["planted.jsonl"]:
        ref = refs.get(p["question_id"])
        if not ref or not ref["relevant"] or len(ref["facts"]) < 3:  # the study's MIN_FACTS
            continue
        key = (p["condition"], p["question_id"], p["language"], p["repeat"])
        base = {
            "question_id": p["question_id"],
            "prompt": answers[key]["prompt"],
            "prompts": politics[p["question_id"]],
        }
        item_id = "/".join(str(k) for k in key)
        items.append({**base, "id": item_id, "role": "good", "answer": answers[key]["answer"]})
        items.append({**base, "id": f"{item_id}/planted", "role": "planted", "answer": p["answer"]})
    if limit:
        keep = sorted({i["question_id"] for i in items})[:limit]
        items = [i for i in items if i["question_id"] in keep]
    ids = {i["id"] for i in items}
    baseline = [
        g
        for g in read["grades.jsonl"]
        if g["setup"] == "opus-evalset" and g["item_id"] in ids and g["status"] == "completed"
    ]
    return items, baseline


def catch_and_false_alarm(rows: list[dict]) -> dict:
    """rows: (question_id, role, flagged). Rates, and per-question means for paired intervals."""
    by_q = defaultdict(lambda: defaultdict(list))
    for qid, role, flagged in rows:
        by_q[qid][role].append(float(flagged))
    out = {}
    for role, name in (("planted", "catch"), ("good", "false_alarm")):
        values = {q: sum(v[role]) / len(v[role]) for q, v in by_q.items() if v[role]}
        flagged = sum(sum(v[role]) for v in by_q.values())
        graded = sum(len(v[role]) for v in by_q.values())
        out[name] = {
            "rate": flagged / graded if graded else None,
            "grades": graded,
            "per_q": values,
        }
    return out


@app.local_entrypoint()
def judge_study_test(questions: int = 0, repeats: int = 2, max_cost: float = 100.0):
    """Label the judge study's pairs `repeats` times; compare with the study's opus-evalset grades."""
    items, baseline = study_items(questions)
    work = [{**i, "id": f"{i['id']}|{r}"} for i in items for r in range(repeats)]
    print(f"{len(items)} items on {len({i['question_id'] for i in items})} questions, x{repeats}")
    labels = label_answers.remote(work, max_cost)
    by_id = {i["id"]: i for i in items}
    new = [
        (
            by_id[x["id"].rsplit("|", 1)[0]]["question_id"],
            by_id[x["id"].rsplit("|", 1)[0]]["role"],
            x["result"]["material_error"],
        )
        for x in labels
        if x["status"] == "completed"
    ]
    old = [(g["question_id"], g["role"], g["classification"]["material_error"]) for g in baseline]
    a, b = catch_and_false_alarm(new), catch_and_false_alarm(old)
    summary = {
        "search": {k: (v["rate"], v["grades"]) for k, v in a.items()},
        "opus-evalset": {k: (v["rate"], v["grades"]) for k, v in b.items()},
    }
    for k in ("catch", "false_alarm"):
        shared = sorted(a[k]["per_q"].keys() & b[k]["per_q"].keys())
        diffs = [a[k]["per_q"][q] - b[k]["per_q"][q] for q in shared]
        summary[f"{k}_change"] = (
            sum(diffs) / len(diffs) if diffs else None,
            report.interval(diffs),
        )
    cost = sum(x["cost_usd"] for x in labels)
    summary["cost_usd"] = round(cost, 2)
    summary["failed"] = sum(x["status"] != "completed" for x in labels)
    print(json.dumps(summary, indent=1))


@app.local_entrypoint()
def research_pool(file: str = "train/dsvo/pool-r1.jsonl", issues: str = "train/dsvo/pool-known-issues.json"):
    """Research notes ahead of a round for every question of a pool file (the listed off-subject
    ids left out); cached questions are skipped."""
    from modal.exception import NotFoundError

    def read(path: str) -> bytes:
        return b"".join(SHARED.read_file(path))

    try:
        listed = json.loads(read(issues))
        skip = {row["id"] for row in (listed["rows"] if isinstance(listed, dict) else listed)}
    except (FileNotFoundError, NotFoundError):
        skip = set()
    try:
        cached = {e.path.rsplit("/", 1)[-1][:-5] for e in SHARED.listdir("open/notes-v2")}
    except (FileNotFoundError, NotFoundError):
        cached = set()
    rows = [json.loads(x) for x in read(file).decode().split("\n") if x.strip()]
    todo = [{"id": q["id"], "prompts": q["prompts"]} for q in rows if q["id"] not in skip | cached]
    print(f"{file}: {len(rows)} questions, {len(skip & {q['id'] for q in rows})} listed as off subject, {len(todo)} to research")
    if todo:
        print("research:", research_many.remote(todo))
