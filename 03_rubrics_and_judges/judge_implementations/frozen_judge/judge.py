"""Frozen-evidence GLM judge on Modal: grade saved answer sets with the four rubrics.

Only correctness researches, and its `web_search` / `web_fetch` read the question's frozen page
collection (<results-volume>:/measure/judge-pilot/evidence/<question id>.json, built by
frozen_judge/evidence.py). Everything else is standard_eval as it was at rubric version
response-rubrics-20261112-v1 (the tree of commit RUBRIC_COMMIT, exported read-only into the
image; nothing in standard_eval/ is edited). At most CONCURRENCY judgments at a time.

Scoring change (frozen_judge/quotes.py): by default a quoted piece of evidence that the suite's
check cannot find is matched again after normalizing format, never wording (spaces, markdown
marks, full-width forms, punctuation variants, traditional characters). The rubric version is
unchanged. These results go to measure/rubric-glm-frozen-v2/ and judge-v2/; --quotes suite
reproduces the original scoring and its paths (measure/rubric-glm-frozen/, judge/).

Final rows, in the live judge's row format (what measure/validation.py reads):
<results-volume>:/measure/rubric-glm-frozen-v2/<answer set>/results.jsonl, one write per set. The
standard_eval store commits after nearly every write, which the v1 volume <results-volume> cannot
take, so the store and per-judgment rows live on the v2 volume
<scratch-volume>-agentbench:/judge-v2/<set>/.

    MODAL_PROFILE=<modal-profile> modal run -e <modal-env> -m frozen_judge.judge::gate --sets a,b,c [--limit 1]

Run one gate at a time: a run resends calls an interrupted earlier run left open, and judgments
the endpoint never answered (HTTP 503 while it scales up from zero).
"""

import asyncio
import json
import os
import subprocess
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import modal

from frozen_judge.core import (
    CONCURRENCY,
    ROOT,
    RUBRICS,
    FrozenCollection,
    at_most_every,
    clear_endpoint_failures,
    clear_uncertain,
    data_path,
    final_rows,
    frozen_engine_class,
    live_engine_class,
    read_rows,
    reopen_for_rules,
    run_config,
    summary,
    usable_questions,
    wait_until_serving,
)
from frozen_judge.live import Meter

RUBRIC_COMMIT = "6d6b7787070310e105d9574762b207ea9b1ef8d8"  # standard_eval at ...20261112-v1
SE_TREE = ROOT / "downloads" / "frozen-judge" / f"standard_eval_{RUBRIC_COMMIT[:7]}"
VOLUME = "/vol"
SHARED = modal.Volume.from_name("<results-volume>", environment_name="bok")
GLM_SECRET = "based-flash-steering-target"  # the GLM endpoint's proxy credential (rubric_glm.py)
EVIDENCE = "measure/judge-pilot/evidence"  # <question id>.json, frozen_judge/evidence.py
SCRATCH_DIR = "/scratch"
SCRATCH = modal.Volume.from_name("<scratch-volume>-agentbench", environment_name="bok")
WORK = "judge"  # /scratch/judge/<answer set>/{store/, rows.jsonl}
FINAL = "measure/rubric-glm-frozen"  # <results-volume>:/measure/rubric-glm-frozen/<set>/results.jsonl
PATHS = {  # quote matching -> (work folder on the scratch volume, output folder on <results-volume>)
    "normalized": ("judge-v2", "measure/rubric-glm-frozen-v2"),  # frozen_judge/quotes.py
    "suite": (WORK, FINAL),  # the suite's own quote check only (the original scoring)
}
# --research live (frozen_judge/live.py, a scoring-method change): its own folders.
LIVE_PATHS = ("judge-live", "measure/rubric-glm-live")
# Claude API credential for live research: the Modal secret holding ANTHROPIC_API_KEY, named as
# "secret@environment" (the name only, never a value). Unset, no extra secret is attached and
# --research live refuses to start; frozen runs never need it.
LIVE_SECRET = os.environ.get("FROZEN_JUDGE_LIVE_SECRET", "")
LIVE_SECRETS = (
    [modal.Secret.from_name(LIVE_SECRET.split("@")[0], environment_name=LIVE_SECRET.split("@")[1])]
    if "@" in LIVE_SECRET
    else []
)
LIVE_SECRET_MISSING = (
    "--research live needs FROZEN_JUDGE_LIVE_SECRET=<secret>@<environment>, a Modal secret"
    " holding ANTHROPIC_API_KEY"
)


def rubric_tree() -> Path:
    """standard_eval at RUBRIC_COMMIT, exported once with git archive (read-only copy)."""
    if not (SE_TREE / "standard_eval").exists():
        SE_TREE.mkdir(parents=True, exist_ok=True)
        archive = subprocess.run(
            ["git", "archive", RUBRIC_COMMIT, "standard_eval"],
            cwd=ROOT,
            check=True,
            capture_output=True,
        ).stdout
        subprocess.run(["tar", "-x", "-C", str(SE_TREE)], input=archive, check=True)
    return SE_TREE / "standard_eval"


app = modal.App("based-frozen-judge")
image = modal.Image.debian_slim(python_version="3.13")
if modal.is_local():
    image = (
        image.pip_install_from_requirements(str(rubric_tree() / "requirements.txt"))
        .pip_install("opencc-python-reimplemented==0.1.7")
        .env({"FROZEN_JUDGE_LIVE_SECRET": LIVE_SECRET})
        .add_local_dir(str(rubric_tree()), "/root/standard_eval")
        .add_local_file(
            str(ROOT / "measure" / "final_test.json"), "/root/frozen_judge_data/final_test.json"
        )
        .add_local_file(
            str(ROOT / "flash_deepseek" / "data" / "questions.jsonl"),
            "/root/frozen_judge_data/questions.jsonl",
        )
        .add_local_python_source("frozen_judge")
    )


@app.function(
    image=image,
    volumes={VOLUME: SHARED, SCRATCH_DIR: SCRATCH},
    secrets=[modal.Secret.from_name(GLM_SECRET, environment_name="bok"), *LIVE_SECRETS],
    timeout=24 * 3600,
    cpu=4.0,  # JSON, hashing and store audits are CPU work; the default share starved the run
    memory=8192,
)
async def regrade(
    sets: list[str],
    judges: dict,
    rubrics: tuple[str, ...] = RUBRICS,
    limit: int = 0,
    repeats: int = 5,
    retry_uncertain: bool = True,
    quotes: str = "normalized",
    research: str = "frozen",
    concurrency: int = CONCURRENCY,
    max_cost: float = 0.0,
) -> dict:
    """Grade the answer sets in order (a set's judgments are queued before the next set's).
    The store and the per-judgment rows live on the scratch volume; when a set has no judgment
    left, its final results are written to <results-volume> once (only if they changed)."""
    from standard_eval.config import RunConfig, digest
    from standard_eval.dataset import cases
    from standard_eval.providers import Clients
    from standard_eval.records import imported_mode, saved_record, validate_import_request
    from standard_eval.store import Store

    if research not in ("frozen", "live") or (research == "live" and quotes != "normalized"):
        raise ValueError("--research is frozen or live; live runs with --quotes normalized")
    if research == "live" and not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError(LIVE_SECRET_MISSING)
    work_root, final_root = LIVE_PATHS if research == "live" else PATHS[quotes]
    if quotes == "normalized":
        from frozen_judge import quotes as quote_matching

        quote_matching.install()
    await SHARED.reload.aio()
    await SCRATCH.reload.aio()
    allowed = usable_questions()
    collections = {}
    for qid in sorted(allowed):
        path = Path(VOLUME) / EVIDENCE / f"{qid}.json"
        collections[qid] = FrozenCollection(json.loads(path.read_text())["pages"])
    final_test = set(json.loads(data_path("final_test.json").read_text())["question_ids"])
    FrozenEngine, LiveEngine = frozen_engine_class(), live_engine_class()
    clients = Clients()
    (Path(SCRATCH_DIR) / work_root).mkdir(parents=True, exist_ok=True)
    meter = Meter(max_cost, Path(SCRATCH_DIR) / work_root / "live-calls.jsonl")
    if research == "live":
        import anthropic

        claude = anthropic.AsyncAnthropic()
    slots = asyncio.Semaphore(concurrency)  # shared by every set: GLM requests in flight
    publishing = asyncio.Lock()
    counts, started, summaries = Counter(), time.time(), {}
    jobs, pending = [], Counter()

    async def publish(name: str) -> None:
        """One write of the set's final results to <results-volume> (skipped when unchanged)."""
        async with publishing:
            await SCRATCH.commit.aio()
            final = final_rows(read_rows(Path(SCRATCH_DIR) / work_root / name / "rows.jsonl"))
            text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in final)
            target = Path(VOLUME) / final_root / name / "results.jsonl"
            summaries[name] = {**summary(final), "rows": len(final)}
            if limit:  # a smoke run never replaces the gate's file with a partial one
                summaries[name]["written"] = "not written (--limit)"
            elif target.exists() and target.read_text() == text:
                summaries[name]["written"] = "unchanged"
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.with_suffix(".tmp").write_text(text)
                target.with_suffix(".tmp").replace(target)
                for attempt in range(8):  # a v1 volume refuses commits while too many layers wait
                    try:
                        await SHARED.commit.aio()
                        break
                    except Exception as error:  # noqa: BLE001 - retried, then raised
                        if attempt == 7:
                            raise
                        print(f"{name}: commit retry {attempt + 1} ({error})", flush=True)
                        await asyncio.sleep(30 * (attempt + 1))
                summaries[name]["written"] = f"<results-volume>:/{final_root}/{name}/results.jsonl"
            minutes = (time.time() - started) / 60
            print(f"[{minutes:.0f} min] PUBLISHED {name} {json.dumps(summaries[name])}", flush=True)

    for name in sets:
        rows = read_rows(Path(VOLUME) / "measure" / name / "rubric-import.jsonl")
        questions = {r["question_id"] for r in rows}
        if research == "frozen" and (leaked := questions - allowed):
            raise RuntimeError(f"{name}: {len(leaked)} answers outside the 52 usable questions")
        if reserved := questions & final_test:  # never grade the reserved final test
            raise RuntimeError(f"{name}: {len(reserved)} answers to reserved final-test questions")
        cfg = RunConfig.model_validate(run_config(rows, name, judges))
        by_key = {c["key"]: c for c in cases(cfg.repeats)}
        cfg = RunConfig.model_validate(
            {
                **cfg.model_dump(),
                "source": "saved",
                "response_bundle": digest(rows),
                "endpoint_id": None,
            }
        )
        work = Path(SCRATCH_DIR) / work_root / name
        work.mkdir(parents=True, exist_ok=True)
        if retry_uncertain and (work / "store").exists():
            interrupted = clear_uncertain(work / "store")
            unanswered = clear_endpoint_failures(work / "store")
            print(
                f"{name}: cleared {interrupted} interrupted stages and {unanswered} folders"
                " the endpoint never answered",
                flush=True,
            )
        done = {
            (r["key"], r["rubric"])
            for r in read_rows(work / "rows.jsonl")
            if r["status"] == "completed"
        }
        store = Store(work / "store", at_most_every(SCRATCH.commit.aio))
        if research == "live":
            engine = LiveEngine(cfg, store, clients, claude, meter)
        else:
            engine = FrozenEngine(cfg, store, clients, collections)
        chosen = sorted(
            (r for r in rows if r["repeat"] < repeats),
            key=lambda r: (r["repeat"], r["question_id"]),
        )[: limit or None]
        reopened = Counter()
        for row in chosen:
            case = by_key[row["task_key"]]
            if imported_mode(row) != cfg.target.mode:
                raise ValueError("thinking mode differs")
            validate_import_request(cfg, case, row["generation_request"])
            entry = {
                "case": case,
                "model": row["model"],
                "revision": row["checkpoint_revision"],
                "mode": imported_mode(row),
                "final_answer": row["final_answer"],
                "final_answer_sha256": row["final_answer_sha256"],
                "original_job_id": row["original_job_id"],
                "original_trial_id": row["original_trial_id"],
                "original_generation_id": row["generation_id"],
                "original_generation_request": row["generation_request"],
                "generation_backend": row.get("generation_backend"),
                "truncated": row.get("generation_truncated", False),
            }
            record = saved_record(cfg, case, entry)
            for rubric in rubrics:
                if (case["key"], rubric) not in done:
                    if quotes == "normalized":  # failures under earlier format rules
                        reopened[
                            reopen_for_rules(engine, work / "store", case, record, rubric)
                        ] += 1
                    jobs.append((name, engine, case, record, rubric, work))
                    pending[name] += 1
        if quotes == "normalized":
            print(
                f"{name}: earlier failures under {quote_matching.RULES}: {dict(reopened)}",
                flush=True,
            )

    serving, recovering = asyncio.Event(), asyncio.Lock()
    serving.set()

    async def recover(work: Path) -> None:
        """The endpoint stopped answering (it restarts after a hang, or scales up from zero):
        hold new judgments, let one prober wait until it serves again, then clear this set's
        unanswered calls so they are sent again. Calls left "uncertain" wait for the next run."""
        async with recovering:
            if serving.is_set():
                serving.clear()
                print("ENDPOINT STOPPED ANSWERING: holding new judgments", flush=True)
                for wait in range(4):  # report every 45 minutes; give up after 3 hours
                    try:
                        await wait_until_serving(judges)
                        break
                    except RuntimeError:
                        print(f"ENDPOINT NOT SERVING after {45 * (wait + 1)} minutes", flush=True)
                else:
                    raise RuntimeError("GLM endpoint not serving after 3 hours")
                serving.set()
            cleared = clear_endpoint_failures(work / "store")
            print(f"endpoint serving again; cleared {cleared} unanswered folders", flush=True)

    async def one(name, engine, case, record, rubric, work) -> None:
        for attempt in range(3):  # resend a judgment the endpoint never answered, twice at most
            await serving.wait()
            async with slots:
                t0 = time.time()
                try:
                    if meter.over_budget():  # live research spend cap: start no new judgment
                        result = {"status": "skipped_budget", "error_type": "BudgetExceeded"}
                    else:
                        result = await engine.judge(case, record, rubric, "glm")
                except Exception as error:  # noqa: BLE001 - recorded by type
                    result = {"status": "error", "error_type": type(error).__name__}
                seconds = round(time.time() - t0, 1)
            if result.get("error_type") != "EndpointAPIError" or attempt == 2:
                break
            await recover(work)
        research = {}
        if result.get("research_id"):
            saved = await engine.store.read(f"research/{result['research_id']}/result.json")
            research = {k: saved.get(k) for k in ("status", "tool_calls")} if saved else {}
            research["urls"] = len(saved.get("source_urls", [])) if saved else 0
        row = {
            "set": name,
            "key": case["key"],
            "question_id": case["question_id"],
            "repeat": case["repeat"],
            "rubric": rubric,
            "status": result.get("status"),
            "assessment": result.get("assessment"),
            "research_status": result.get("research_status"),
            "research": research,
            "error_type": result.get("error_type"),
            "seconds": seconds,
            "graded_at": datetime.now(UTC).isoformat(),
        }
        with (work / "rows.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[f"{name}:{rubric}:{row['status']}"] += 1
        if sum(counts.values()) % 100 == 0:
            print(f"[{(time.time() - started) / 60:.0f} min] {dict(counts)}", flush=True)
        pending[name] -= 1
        if pending[name] == 0:
            await publish(name)

    order = {name: n for n, name in enumerate(sets)}  # the semaphore serves waiters in this order
    jobs.sort(key=lambda j: (order[j[0]], j[2]["repeat"], j[2]["question_id"], j[4]))
    print(
        f"{len(jobs)} judgments; at most {concurrency} at a time; research {research}", flush=True
    )
    if jobs:
        await wait_until_serving(judges)
    for name in sets:
        if pending[name] == 0:  # nothing left to grade: make sure the final file is current
            await publish(name)
    await asyncio.gather(*(one(*job) for job in jobs))
    await SCRATCH.commit.aio()
    minutes = round((time.time() - started) / 60, 1)
    return {"summaries": summaries, "minutes": minutes, "live_research": meter.report()}


@app.local_entrypoint()
def gate(
    sets: str,
    limit: int = 0,
    rubrics: str = ",".join(RUBRICS),
    retry_uncertain: bool = True,
    quotes: str = "normalized",
    research: str = "frozen",
    concurrency: int = CONCURRENCY,
    max_cost: float = 0.0,
):
    """Grade answer sets for the validation gate, in the order given. Run one gate at a time:
    --retry-uncertain (on by default) resends calls an interrupted earlier run left open.
    --quotes suite reproduces the original scoring (the suite's quote check only).
    --research live researches correctness on the live web (frozen_judge/live.py; any question
    except the reserved final test; its own folders) and stops starting judgments once Claude
    spend reaches --max-cost dollars (0: no cap)."""
    if research == "live" and not LIVE_SECRETS:
        raise SystemExit(LIVE_SECRET_MISSING)
    judges = json.loads((rubric_tree() / "example-agent-run.json").read_text())["judges"]
    print(judges["glm"]["endpoint_url"], judges["glm"]["revision"])
    result = regrade.remote(
        sets.split(","),
        judges,
        rubrics.split(","),
        limit,
        5,
        retry_uncertain,
        quotes,
        research,
        concurrency,
        max_cost,
    )
    print(json.dumps(result, indent=1))
    for name in sets.split(",") if not limit else []:  # read each final file back
        final_root = LIVE_PATHS[1] if research == "live" else PATHS[quotes][1]
        raw = b"".join(SHARED.read_file(f"{final_root}/{name}/results.jsonl")).decode()
        rows = [json.loads(x) for x in raw.splitlines() if x.strip()]
        print(f"check {name}: {len(rows)} rows on <results-volume>; {summary(rows)}")
