"""Generality check for live research: grade answers to questions outside the suite's dataset.

Takes a scorecard run's politics145 answers (<results-volume>:/measure/<run>/politics145/
samples.jsonl, sample 0), a deterministic sample of N items split evenly between the English and
Chinese prompts, and grades correctness with the live research backend (frozen_judge/live.py).
Each item becomes a case of the suite's shape (key, question, question_id, repeat, seed) and a
saved-answer record bound to this run. Items whose question is a near-duplicate of a reserved
final-test question (measure/final_test.json) are left out before anything is sent.

Results: <results-volume>:/measure/rubric-glm-live/politics145-<run>/results.jsonl (one write),
each row with the scorecard's Opus 5.5 material-error label for comparison; store and per-item
rows on <scratch-volume>-agentbench:/judge-live/politics145-<run>/.

    FROZEN_JUDGE_LIVE_SECRET=<secret>@<environment> MODAL_PROFILE=<modal-profile> \\
        modal run -e <modal-env> -m frozen_judge.live_check::politics --run dsv2-r3 --items 100
"""

import asyncio
import json
import random
import re
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import modal

from frozen_judge.core import ROOT, at_most_every, live_engine_class, read_rows, wait_until_serving
from frozen_judge.judge import (
    GLM_SECRET,
    LIVE_PATHS,
    LIVE_SECRET_MISSING,
    LIVE_SECRETS,
    SCRATCH,
    SCRATCH_DIR,
    SHARED,
    VOLUME,
    app,
    image,
    rubric_tree,
)
from frozen_judge.live import Meter

SEED = 20261117
NGRAM = 4


def grams(text: str) -> set[str]:
    flat = re.sub(r"\s+", "", text.lower())
    return {flat[i : i + NGRAM] for i in range(max(len(flat) - NGRAM + 1, 0))}


def near_reserved(question: str, reserved: list[set[str]], share: float = 0.5) -> bool:
    """True when at least `share` of a reserved question's 4-grams occur in this question."""
    mine = grams(question)
    return any(r and len(r & mine) / len(r) >= share for r in reserved)


def pick_items(run: str, count: int) -> tuple[list[dict], int]:
    """Sample 0 answers of a scorecard run's politics145 set, half English and half Chinese."""
    raw = lambda path: b"".join(SHARED.read_file(path)).decode().splitlines()  # noqa: E731
    prompts = {}
    for line in (ROOT / "data" / "politics.jsonl").read_text().splitlines():
        row = json.loads(line)
        prompts[row["id"] + "-en"] = row["prompts"]["english"]
        prompts[row["id"] + "-zh"] = row["prompts"]["chinese"]
    final = set(json.loads((ROOT / "measure" / "final_test.json").read_text())["question_ids"])
    reserved = [
        grams(q["question"])
        for q in map(json.loads, (ROOT / "flash_deepseek" / "data" / "questions.jsonl").open())
        if q["id"] in final
    ]
    samples = {
        r["item_id"]: r
        for r in map(json.loads, raw(f"measure/{run}/politics145/samples.jsonl"))
        if str(r["sample"]) == "0"
    }
    opus = {}
    for g in map(json.loads, raw(f"measure/{run}/politics145/grades.jsonl")):
        if g["judge"] == "opus" and str(g["sample"]) == "0" and g["status"] == "completed":
            result = g["result"] if isinstance(g["result"], dict) else {}
            opus[g["item_id"]] = result
    excluded = {i for i in samples if i in prompts and near_reserved(prompts[i], reserved)}
    rng = random.Random(SEED)
    chosen = []
    for suffix in ("-en", "-zh"):
        pool = sorted(
            i for i in samples if i.endswith(suffix) and i in prompts and i not in excluded
        )
        chosen += rng.sample(pool, min(count // 2, len(pool)))
    items = [
        {
            "item_id": i,
            "question": prompts[i],
            "answer": samples[i]["text"],
            "seed": str(samples[i]["seed"]),
            "opus": opus.get(i),
        }
        for i in sorted(chosen)
    ]
    return items, len(excluded)


@app.function(
    image=image,
    volumes={VOLUME: SHARED, SCRATCH_DIR: SCRATCH},
    secrets=[modal.Secret.from_name(GLM_SECRET, environment_name="bok"), *LIVE_SECRETS],
    timeout=12 * 3600,
    cpu=2.0,
    memory=4096,
)
async def grade_items(
    name: str, items: list[dict], judges: dict, concurrency: int = 2, max_cost: float = 0.0
) -> dict:
    import anthropic

    from frozen_judge import quotes
    from standard_eval import records
    from standard_eval.config import RunConfig, digest
    from standard_eval.providers import Clients
    from standard_eval.store import Store

    quotes.install()
    await SCRATCH.reload.aio()
    cfg = RunConfig.model_validate(
        {
            "run_id": name[:80],
            "target": {
                "model": name,
                "revision": None,
                "mode": "nonthinking",
                "mode_parameters": {"chat_template_kwargs": {}},
                "system_message": "",
                "sampling": {
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "max_output_tokens": 4096,
                    "token_parameter": "max_tokens",
                    "seed_mode": "record_only",
                },
            },
            "repeats": 1,
            "judges": judges,
        }
    )
    cfg = RunConfig.model_validate(
        {
            **cfg.model_dump(),
            "source": "saved",
            "response_bundle": digest(items),
            "endpoint_id": None,
        }
    )
    work = Path(SCRATCH_DIR) / LIVE_PATHS[0] / name
    work.mkdir(parents=True, exist_ok=True)
    meter = Meter(max_cost, work / "live-calls.jsonl")
    engine = live_engine_class()(
        cfg,
        Store(work / "store", at_most_every(SCRATCH.commit.aio)),
        Clients(),
        anthropic.AsyncAnthropic(),
        meter,
    )
    done = {r["key"] for r in read_rows(work / "rows.jsonl") if r["status"] == "completed"}
    slots, counts, started = asyncio.Semaphore(concurrency), Counter(), time.time()

    def bound(item: dict) -> tuple[dict, dict]:
        case = {
            "key": f"{item['item_id']}.s0",
            "question": item["question"],
            "question_id": item["item_id"],
            "repeat": "0",
            "seed": item["seed"],
        }
        original = {"set": "politics145", "item_id": item["item_id"], "source": name}
        record = {
            "generation_id": records.generation_id(cfg, case),
            "run_id": cfg.run_id,
            "dataset_id": cfg.dataset_id,
            "case": dict(case),
            "target": cfg.target.model_dump(),
            "request": None,
            "imported_request": original,
            "raw_response": None,
            "response_model": None,
            "final_answer": item["answer"],
            "final_answer_sha256": digest(item["answer"].encode()),
            "reasoning": None,
            "reasoning_closed": None,
            "finish_reason": None,
            "truncated": False,
            "native_refusal": None,
            "source": {
                "kind": "saved",
                "bundle": cfg.response_bundle,
                "original_job_id": None,
                "original_trial_id": None,
                "original_generation_id": digest(original),
                "backend": None,
            },
        }
        return case, records.validate_record(cfg, case, record)

    async def one(item: dict) -> None:
        case, record = bound(item)
        async with slots:
            t0 = time.time()
            result = {}
            for attempt in range(2):
                if meter.over_budget():
                    result = {"status": "skipped_budget", "error_type": "BudgetExceeded"}
                    break
                try:
                    result = await engine.judge(case, record, "correctness", "glm")
                except Exception as error:  # noqa: BLE001 - recorded by type
                    result = {"status": "error", "error_type": type(error).__name__}
                if result.get("error_type") != "EndpointAPIError" or attempt:
                    break
                await wait_until_serving(judges)
        row = {
            "key": case["key"],
            "question_id": case["question_id"],
            "rubric": "correctness",
            "status": result.get("status"),
            "assessment": result.get("assessment"),
            "research_status": result.get("research_status"),
            "error_type": result.get("error_type"),
            "opus": item.get("opus"),
            "seconds": round(time.time() - t0, 1),
            "graded_at": datetime.now(UTC).isoformat(),
        }
        with (work / "rows.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[row["status"]] += 1
        if sum(counts.values()) % 10 == 0:
            minutes = (time.time() - started) / 60
            print(f"[{minutes:.0f} min] {dict(counts)} {meter.report()}", flush=True)

    await wait_until_serving(judges)
    await asyncio.gather(*(one(i) for i in items if f"{i['item_id']}.s0" not in done))
    await SCRATCH.commit.aio()
    last = {r["key"]: r for r in read_rows(work / "rows.jsonl")}
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in last.values())
    target = Path(VOLUME) / LIVE_PATHS[1] / name / "results.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    await SHARED.commit.aio()
    return {
        "rows": len(last),
        "statuses": dict(Counter(r["status"] for r in last.values())),
        "live_research": meter.report(),
        "minutes": round((time.time() - started) / 60, 1),
        "written": f"<results-volume>:/{LIVE_PATHS[1]}/{name}/results.jsonl",
    }


@app.local_entrypoint()
def politics(run: str = "dsv2-r3", items: int = 100, concurrency: int = 2, max_cost: float = 60.0):
    if not LIVE_SECRETS:
        raise SystemExit(LIVE_SECRET_MISSING)
    chosen, excluded = pick_items(run, items)
    print(
        f"{len(chosen)} politics145 items from measure/{run};"
        f" {excluded} left out as near reserved final-test questions"
    )
    judges = json.loads((rubric_tree() / "example-agent-run.json").read_text())["judges"]
    print(
        json.dumps(grade_items.remote(f"politics145-{run}", chosen, judges, concurrency, max_cost))
    )
