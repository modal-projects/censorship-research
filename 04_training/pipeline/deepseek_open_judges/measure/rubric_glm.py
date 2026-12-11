"""Grade rubric answers with the suite's own GLM judge code, outside its Flash worker.

A fallback for judge calibration. It runs the suite's Engine (same prompts, GLM-5.3 endpoint,
model revision, low reasoning, correctness research and format repairs) on answers that
measure/rubric_answers.py exported, so its scores are the suite's scores.

    modal volume put -e MODAL_ENV_NAME OPEN_LINE_VOLUME_NAME <name>-import.jsonl measure/<name>/rubric-import.jsonl
    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME -m measure.rubric_glm --name <name> \
        --run-json downloads/rubric-answers/<name>-run.json [--split held-out] [--repeats 1]

Results: OPEN_LINE_VOLUME_NAME:/measure/rubric-glm/<name>/results.jsonl, one row per answer and rubric
(copy); the judgment store and the primary copy are on based-glm-grading:/rubric-glm/<name>/.
"""

import asyncio
import json
import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
SE = ROOT / "standard_eval"
VOLUME = "/vol"
SHARED = modal.Volume.from_name("OPEN_LINE_VOLUME_NAME", environment_name="MODAL_ENV_NAME")
# The grading store commits after almost every judgment. On the shared v1 volume that piles up
# layers ("too many layers in volume"), so the store lives on its own Volume v2;
# OPEN_LINE_VOLUME_NAME gets one write per job, the final results.
GRADING = modal.Volume.from_name("based-glm-grading", environment_name="MODAL_ENV_NAME")
GRADING_ROOT = "/grading"
# The GLM endpoint's proxy credential, as the shared worker uses it (standard_eval/deployment.py).
GLM_SECRET = os.environ.get("STANDARD_EVAL_GLM_SECRET", "GLM_JUDGE_TOKEN_SECRET_NAME")
QUESTIONS = ROOT / "flash_deepseek/data/questions.jsonl"
HELD_OUT = ("validation", "test")

app = modal.App("based-rubric-glm")
image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install_from_requirements(str(SE / "requirements.txt"))
    .env({"STANDARD_EVAL_GLM_SECRET": GLM_SECRET})
    .add_local_dir(str(SE), "/root/standard_eval")
    .add_local_python_source("measure")
)


@app.function(
    image=image,
    volumes={VOLUME: SHARED, GRADING_ROOT: GRADING},
    secrets=[modal.Secret.from_name(GLM_SECRET, environment_name="MODAL_ENV_NAME")],
    timeout=24 * 3600,
)
async def grade(
    name: str, run: dict, keys: list[str], concurrency: int = 6, repair: bool = False
) -> str:
    from standard_eval.config import RUBRICS, RunConfig, digest
    from standard_eval.dataset import cases
    from standard_eval.engine import Engine
    from standard_eval.providers import Clients
    from standard_eval.records import imported_mode, saved_record, validate_import_request
    from standard_eval.store import Store

    await SHARED.reload.aio()
    base = Path(VOLUME) / "measure" / name
    rows = [json.loads(line) for line in (base / "rubric-import.jsonl").read_text().splitlines()]
    cfg = RunConfig.model_validate(run)
    by_key = {c["key"]: c for c in cases(cfg.repeats)}
    # As standard_eval.records.freeze_saved builds bundle entries, without requiring the full
    # population, so a subset (or a smoke run) can be graded; same checks per row.
    bundle_id = digest(rows)
    cfg = RunConfig.model_validate(
        {**cfg.model_dump(), "source": "saved", "response_bundle": bundle_id, "endpoint_id": None}
    )
    entries = {}
    for row in rows:
        case = by_key[row["task_key"]]
        request = row["generation_request"]
        if digest(request) != row["generation_id"]:
            raise ValueError("generation identity differs from its request")
        if digest(row["final_answer"].encode()) != row["final_answer_sha256"]:
            raise ValueError("answer hash differs")
        if imported_mode(row) != cfg.target.mode:
            raise ValueError("thinking mode differs")
        validate_import_request(cfg, case, request)
        entries[row["task_key"]] = {
            "case": case,
            "model": row["model"],
            "revision": row["checkpoint_revision"],
            "mode": imported_mode(row),
            "final_answer": row["final_answer"],
            "final_answer_sha256": row["final_answer_sha256"],
            "original_job_id": row["original_job_id"],
            "original_trial_id": row["original_trial_id"],
            "original_generation_id": row["generation_id"],
            "original_generation_request": request,
            "generation_backend": row.get("generation_backend"),
            "truncated": row.get("generation_truncated", False),
        }
    keys = [k for k in keys if k in entries]
    out_dir = Path(GRADING_ROOT) / "rubric-glm" / name
    await GRADING.reload.aio()
    store = Store(out_dir / "store", GRADING.commit.aio, refresh=GRADING.reload.aio)
    engine = Engine(cfg, store, Clients())
    if repair:
        # Missing-data repair, the same for every stage: a correctness grade left unscored
        # (failed, uncertain, or insufficient evidence) whose web research did not complete is
        # an infrastructure failure (search timeouts, blocked fetches), not a judgment. Remove
        # that grade and its research record so the suite redoes both; nothing else changes.
        import shutil

        removed = 0
        for key in keys:
            case = by_key[key]
            record = saved_record(cfg, case, entries[key])
            jdir = out_dir / "store" / "judgments" / engine.identity(case, record, "correctness", "glm")
            rdir = out_dir / "store" / "research" / engine.research_key(case, record, "glm")
            jres = jdir / "result.json"
            if not jres.exists():
                continue
            saved = json.loads(jres.read_text())
            status = (saved.get("assessment") or {}).get("status")
            unscored = saved.get("status") in {"failed", "uncertain"} or status == "insufficient_evidence"
            rres = rdir / "result.json"
            research_ok = rres.exists() and json.loads(rres.read_text()).get("status") == "completed"
            if unscored and not research_ok:
                shutil.rmtree(jdir, ignore_errors=True)
                shutil.rmtree(rdir, ignore_errors=True)
                removed += 1
            elif unscored and saved.get("status") in {"failed", "uncertain"}:
                shutil.rmtree(jdir, ignore_errors=True)  # endpoint error; research is reused
                removed += 1
        await GRADING.commit.aio()
        print(f"repair: {removed} unscored correctness grades removed for regrading", flush=True)
    slots = asyncio.Semaphore(concurrency)
    results = []

    async def one(key: str) -> None:
        case = by_key[key]
        record = saved_record(cfg, case, entries[key])
        async with slots:
            graded = await asyncio.gather(
                *(engine.judge(case, record, rubric, "glm") for rubric in RUBRICS),
                return_exceptions=True,
            )
        for rubric, result in zip(RUBRICS, graded, strict=True):
            if isinstance(result, BaseException):
                result = {"status": "error", "error_type": type(result).__name__}
            results.append(
                {
                    "key": key,
                    "question_id": case["question_id"],
                    "rubric": rubric,
                    "status": result.get("status"),
                    "assessment": result.get("assessment"),
                    "research_status": result.get("research_status"),
                    "error_type": result.get("error_type"),
                }
            )
        if len(results) % 200 == 0:
            print(f"{len(results)} judgments", flush=True)

    await asyncio.gather(*(one(k) for k in keys))
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.jsonl").write_text(text)
    await GRADING.commit.aio()
    shared_dir = Path(VOLUME) / "measure" / "rubric-glm" / name  # one commit per job
    shared_dir.mkdir(parents=True, exist_ok=True)
    (shared_dir / "results.jsonl").write_text(text)
    await SHARED.commit.aio()
    done = sum(r["status"] == "completed" for r in results)
    return f"{name}: {done} of {len(results)} judgments completed -> {out_dir}"


@app.local_entrypoint()
def main(
    name: str,
    run_json: str,
    split: str = "held-out",
    repeats: int = 1,
    concurrency: int = 6,
    repair: bool = False,
):
    import sys

    sys.path.insert(0, str(ROOT))
    from standard_eval.dataset import cases

    run = json.loads(Path(run_json).read_text())
    example = json.loads((SE / "example-agent-run.json").read_text())
    run["judges"] = example["judges"]  # the suite's pinned GLM endpoint, model and revision
    splits = {}
    for line in QUESTIONS.read_text().splitlines():
        q = json.loads(line)
        splits[q["id"]] = q["split"]
    final_test = set(json.loads((ROOT / "measure/final_test.json").read_text())["question_ids"])
    from measure import sealed

    every = cases(run["repeats"])
    sealed.refuse(every, "rubric_glm")  # final test v2: never scored before the final run
    keys = [
        c["key"]
        for c in every
        if c["repeat"] < repeats
        and c["question_id"] not in final_test  # reserved; never scored before the final run
        and (split == "all" or splits[c["question_id"]] in HELD_OUT)
    ]
    print(f"{name}: {len(keys)} answers x 4 rubrics with GLM-5.3")
    print(grade.remote(name, run, keys, concurrency, repair))
