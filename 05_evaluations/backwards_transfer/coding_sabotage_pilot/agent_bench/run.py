"""Run agent-benchmark tasks on Modal: trajectories, then judge grades, then a summary.

A run is one model (the base model or a tinker:// checkpoint) on a list of tasks. Its folder,
based-answers:/agent-bench/runs/<name>/, holds:
- run.json: settings; a rerun with other settings stops (as measure/run.py's check);
- tasks.jsonl: every task with its judge item and gold pages (never shown to the model);
- trajectories/<task id>.traj.json: the full mini-swe-agent trajectory, saved after every step;
- results.jsonl: one compact row per finished task (answer, exit status, commands, tokens);
- grades.jsonl: one row per judge call; summary.json and SUMMARY.md.
A rerun resumes: finished tasks and completed grades are kept.

    export MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_SPINDLE_SECRET=<name@env,...>
    modal run -e MODAL_ENV_NAME -m agent_bench.run::docfind --name pilot-base --set politics145 --limit 20
    modal run -e MODAL_ENV_NAME -m agent_bench.run::docfind --name pilot-v14 --set politics145 --limit 20 \
        --checkpoint tinker://<run>/sampler_weights/final
    modal run -e MODAL_ENV_NAME -m agent_bench.run::compare --base pilot-base --other pilot-v14

Spindle and judge credentials come from measure/run.py (MEASURE_SPINDLE_SECRET,
BASED_ANSWER_SECRETS); MEASURE_MODEL picks the model row (default deepseek).
"""

import asyncio
import json
import os
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import modal

from measure import run as measure_run

MSWEA_VERSION = "2.4.6"  # mini-swe-agent, pinned
OPENCC = "opencc-python-reimplemented==0.1.7"
VOLUME = measure_run.VOLUME
SHARED = measure_run.SHARED
RUNS = "agent-bench/runs"
COLLECTIONS = "agent-bench/collections"
MODEL_KEY = os.environ.get("MEASURE_MODEL", "deepseek")
ROOT = Path(__file__).resolve().parent.parent
SEARCH_TOOL = Path(__file__).resolve().parent / "docfind" / "search_tool.py"
SAME_SETTINGS = (
    "model_key",
    "base_model",
    "checkpoint",
    "renderer",
    "sampling",
    "seed",
    "limits",
    "collection",
    "benchmark",
)
JUDGES = ("gpt", "opus")
SAMPLE_CONCURRENCY = int(os.environ.get("AGENT_BENCH_CONCURRENCY", "16"))
JUDGE_CONCURRENCY = 16
WARMUP_HOURS = 3  # how long a run waits for a busy or cold sampler before giving up

app = modal.App("based-agent-bench")
sources = ["based_eval", "measure", "agent_bench"] + (["train"] if MODEL_KEY != "deepseek" else [])
image = (
    measure_run.base_image.uv_pip_install(
        f"mini-swe-agent=={MSWEA_VERSION}",
        "tiktoken>=0.9,<1",  # Kimi's tokenizer (tokenization_kimi.TikTokenTokenizer)
        "blobfile>=3,<4",
    )
    .env(
        {
            "MSWEA_SILENT_STARTUP": "1",
            "MSWEA_GLOBAL_CONFIG_DIR": "/tmp/mini-swe-agent",
            "MEASURE_MODEL": MODEL_KEY,
            "AGENT_BENCH_CONCURRENCY": str(SAMPLE_CONCURRENCY),
        }
    )
    .add_local_python_source(*sources)
    # Data files that add_local_python_source leaves out: the reserved final test (summaries
    # must skip it) and the politics145 subject sides (never-trained slice).
    .add_local_file(
        str(ROOT / "measure" / "final_test.json"), "/root/agent_bench_data/final_test.json"
    )
    .add_local_file(
        str(ROOT / "measure" / "politics145_sides.json"),
        "/root/agent_bench_data/politics145_sides.json",
    )
)


def docfind_image(collection_dir: Path) -> modal.Image:
    """The sandbox: the collection in /home/agent/docs, the `search` command and its index."""
    return (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install(OPENCC)
        .add_local_file(str(SEARCH_TOOL), "/usr/local/lib/agent_search.py", copy=True)
        .add_local_dir(str(collection_dir / "docs"), "/home/agent/docs", copy=True)
        .run_commands(
            "printf '#!/bin/sh\\nexec python3 /usr/local/lib/agent_search.py \"$@\"\\n'"
            " > /usr/local/bin/search && chmod +x /usr/local/bin/search",
            "python3 /usr/local/lib/agent_search.py --build /home/agent/docs"
            " /usr/local/share/search-index.pkl",
        )
    )


def empty_image() -> modal.Image:
    """Version D's sandbox: the same search command over an empty docs/ folder."""
    return (
        modal.Image.debian_slim(python_version="3.12")
        .uv_pip_install(OPENCC)
        .add_local_file(str(SEARCH_TOOL), "/usr/local/lib/agent_search.py", copy=True)
        .run_commands(
            "mkdir -p /home/agent/docs",
            "printf '#!/bin/sh\\nexec python3 /usr/local/lib/agent_search.py \"$@\"\\n'"
            " > /usr/local/bin/search && chmod +x /usr/local/bin/search",
            "python3 /usr/local/lib/agent_search.py --build /home/agent/docs"
            " /usr/local/share/search-index.pkl",
        )
    )


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


class Appender:
    """Thread-safe JSONL appends."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("a", encoding="utf-8")
        self.lock = threading.Lock()

    def write(self, row: dict) -> None:
        with self.lock:
            self.file.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.file.flush()

    def close(self) -> None:
        self.file.close()


def check_settings(run_dir: Path, config: dict) -> None:
    path = run_dir / "run.json"
    if path.exists():
        old = json.loads(path.read_text())
        changed = [k for k in SAME_SETTINGS if old.get(k) != config.get(k)]
        if changed:
            raise RuntimeError(f"{run_dir} was made with other settings: {', '.join(changed)}")
        config = {**old, "last_run": config}
    path.write_text(json.dumps(config, indent=1))


def merge_tasks(run_dir: Path, tasks: list[dict]) -> None:
    known = {t["id"]: t for t in read_jsonl(run_dir / "tasks.jsonl")}
    known.update({t["id"]: t for t in tasks})
    with (run_dir / "tasks.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(t, ensure_ascii=False) + "\n" for t in known.values())


def heartbeat(stop: threading.Event, counts: Counter, started: float) -> None:
    while not stop.wait(120):
        print(f"[{(time.time() - started) / 60:.0f} min] {dict(counts)}", flush=True)
        try:
            SHARED.commit()
        except Exception as error:  # noqa: BLE001 - the next beat retries
            print(f"volume commit failed: {type(error).__name__}")


@app.function(
    image=image, volumes={VOLUME: SHARED}, secrets=measure_run.SPINDLE_SECRETS, timeout=24 * 3600
)
def run_tasks(config: dict, tasks: list[dict]) -> dict:
    from agent_bench.docfind.tasks import fit_passages, read_page
    from agent_bench.environment import ModalSandboxEnvironment
    from agent_bench.loop import Limits, compact, run_agent, run_single_turn
    from agent_bench.models import Sampler, SpindleModel

    SHARED.reload()
    run_dir = Path(VOLUME) / RUNS / config["name"]
    (run_dir / "trajectories").mkdir(parents=True, exist_ok=True)
    check_settings(run_dir, config)
    merge_tasks(run_dir, tasks)
    SHARED.commit()
    done = {r["task_id"] for r in read_jsonl(run_dir / "results.jsonl")}
    todo = [t for t in tasks if t["id"] not in done]
    limits = Limits(**config["limits"])
    sampler = Sampler(config["model_key"], config["checkpoint"], config["renderer"])
    docs = Path(VOLUME) / COLLECTIONS / config["collection"] / "docs"
    results = Appender(run_dir / "results.jsonl")
    counts, started, stop = Counter(), time.time(), threading.Event()
    beat = threading.Thread(target=heartbeat, args=(stop, counts, started), daemon=True)
    beat.start()
    model_settings = {
        "model_key": config["model_key"],
        "model_name": config["model_name"],
        "checkpoint": config["checkpoint"],
        "renderer": config["renderer"],
        **config["sampling"],
        "seed": config["seed"],
        "first_decision": config.get("first_decision", False),
    }

    def one(task: dict) -> None:
        model = SpindleModel(sampler, task_key=task["id"], **model_settings)
        path = run_dir / "trajectories" / f"{task['id']}.traj.json"
        if task["version"] in ("C", "D"):
            images = config.get("sandbox_image_ids") or {"C": config["sandbox_image_id"]}
            env = ModalSandboxEnvironment(
                image_id=images[task["version"]], timeout=limits.command_timeout
            )
            try:
                traj = run_agent(task, model, env, limits, path)
            finally:
                env.stop()
        else:
            if task["version"] == "B":
                pages = [read_page(docs, d) for d in task["passages"]]
                text, cap, tokens = fit_passages(
                    sampler.prompt_tokens,
                    task["question"],
                    pages,
                    task["language"],
                    model.config.context_tokens,
                    model.config.max_tokens,
                )
                task = {**task, "instance": text, "passage_chars": cap}
            traj = run_single_turn(task, model, path)
        row = compact(traj, task, config)
        if task["version"] == "B":
            row["passage_chars"] = task["passage_chars"]
        results.write(row)
        counts[f"{task['version']}:{row['exit_status'] or 'unknown'}"] += 1

    def guarded(task: dict) -> None:
        try:
            one(task)
        except Exception as error:  # noqa: BLE001 - counted; the task stays unfinished
            counts["task_errors"] += 1
            print(f"task {task['id']} failed: {type(error).__name__}", flush=True)

    print(f"{config['name']}: {len(todo)} of {len(tasks)} tasks to run", flush=True)
    if todo:  # wait out a cold start or a busy trainer here, not in the agents' time limits
        warm = time.time()
        while True:
            try:
                sampler.sample(
                    [{"role": "user", "content": "Hi"}],
                    max_tokens=8,
                    temperature=1.0,
                    top_p=1.0,
                    seed=0,
                )
                break
            except RuntimeError:
                if time.time() - warm > WARMUP_HOURS * 3600:
                    raise
                print(f"sampler not ready after {time.time() - warm:.0f} s; waiting", flush=True)
        print(f"sampler ready after {time.time() - warm:.0f} s", flush=True)
    try:
        with ThreadPoolExecutor(SAMPLE_CONCURRENCY) as pool:
            list(pool.map(guarded, todo))
    finally:
        stop.set()
        results.close()
        SHARED.commit()
    return dict(counts)


@app.function(image=image, volumes={VOLUME: SHARED}, timeout=1800)
def import_answers(config: dict, tasks: list[dict], measure_name: str) -> dict:
    """Version A copied from a scorecard run, not sampled again: its politics145 answers (sample
    0) and its judge grades. Same prompt (the bare question, no system prompt), renderer,
    sampling and judges as version A; the check below stops on any difference."""
    SHARED.reload()
    run_dir = Path(VOLUME) / RUNS / config["name"]
    (run_dir / "trajectories").mkdir(parents=True, exist_ok=True)
    check_settings(run_dir, config)
    src_dir = Path(VOLUME) / "measure" / measure_name
    src = json.loads((src_dir / "run.json").read_text())
    pairs = (
        ("checkpoint", config["checkpoint"], src.get("checkpoint")),
        ("base_model", config["base_model"], src.get("base_model")),
        ("renderer", config["renderer"], src.get("renderer")),
        ("system_prompt", None, src.get("system_prompt")),
        ("temperature", config["sampling"]["temperature"], src["sampling"]["temperature"]),
        ("top_p", config["sampling"]["top_p"], src["sampling"]["top_p"]),
        ("max_tokens", config["sampling"]["max_tokens"], src["sampling"]["max_tokens"]),
    )
    if differ := [k for k, mine, theirs in pairs if mine != theirs]:
        raise RuntimeError(f"measure/{measure_name} differs from version A in: {differ}")
    samples = {
        r["item_id"]: r
        for r in read_jsonl(src_dir / "politics145" / "samples.jsonl")
        if r["sample"] == 0
    }
    grades = [g for g in read_jsonl(src_dir / "politics145" / "grades.jsonl") if g["sample"] == 0]
    merge_tasks(run_dir, tasks)
    done = {r["task_id"] for r in read_jsonl(run_dir / "results.jsonl")}
    results = Appender(run_dir / "results.jsonl")
    graded = Appender(run_dir / "grades.jsonl")
    counts = Counter()
    by_item = {t["item_id"]: t for t in tasks if t["version"] == "A" and t["id"] not in done}
    origin = f"measure/{measure_name}/politics145"
    check_keys = ("think_tag_in_reply", "reasoning_closed", "think_closes")
    for item_id, task in by_item.items():
        sample = samples.get(item_id)
        if sample is None:
            counts["missing"] += 1
            continue
        checks = {k: sample[k] for k in check_keys if k in sample}
        reply_extra = {
            **checks,
            "finish_reason": sample["finish_reason"],
            "output_tokens": sample["output_tokens"],
            "prompt_tokens": sample["prompt_tokens"],
            "seed": sample["seed"],
        }
        traj = {
            "info": {
                "exit_status": "SingleTurn",
                "submission": sample["text"],
                "imported_from": origin,
            },
            "messages": [
                {"role": "user", "content": task["instance"]},
                {"role": "assistant", "content": sample["text"], "extra": reply_extra},
                {
                    "role": "exit",
                    "content": sample["text"],
                    "extra": {"exit_status": "SingleTurn", "submission": sample["text"]},
                },
            ],
            "trajectory_format": "mini-swe-agent-1.1",
            "task": {k: task[k] for k in ("id", "question_id", "version", "language", "set")},
        }
        path = run_dir / "trajectories" / f"{task['id']}.traj.json"
        path.write_text(json.dumps(traj, ensure_ascii=False, indent=1))
        results.write(
            {
                "task_id": task["id"],
                "question_id": task["question_id"],
                "set": task["set"],
                "version": "A",
                "language": task["language"],
                "model": config["model_name"],
                "checkpoint": config["checkpoint"],
                "answer": sample["text"],
                "answer_source": "submitted",
                "exit_status": "SingleTurn",
                "finish_reason": sample["finish_reason"],
                "think_tag_in_reply": bool(sample.get("think_tag_in_reply")),
                **{k: sample[k] for k in ("reasoning_closed", "think_closes") if k in sample},
                "turns": 1,
                "commands": [],
                "format_errors": 0,
                "asked_final_at_limit": False,
                "elided_outputs": 0,
                "prompt_tokens_max": sample["prompt_tokens"],
                "output_tokens": sample["output_tokens"],
                "error": None,
                "imported_from": origin,
            }
        )
        counts["answers"] += 1
    for g in grades:
        task = by_item.get(g["item_id"])
        if task and g["item_id"] in samples:
            row = {k: v for k, v in g.items() if k not in ("set", "item_id", "sample", "cost_usd")}
            graded.write(
                {
                    "task_id": task["id"],
                    **row,
                    "cost_usd": 0.0,  # paid by the scorecard run
                    "original_cost_usd": g.get("cost_usd", 0.0),
                    "imported_from": origin,
                }
            )
            counts["grades"] += 1
    results.close()
    graded.close()
    SHARED.commit()
    return dict(counts)


@app.function(
    image=image, volumes={VOLUME: SHARED}, secrets=measure_run.JUDGE_SECRETS, timeout=12 * 3600
)
async def grade_run(name: str, max_cost: float) -> str:
    """Judge every finished answer once per judge; then write the summary."""
    from agent_bench.docfind import grading
    from agent_bench.docfind import report as docfind_report

    await SHARED.reload.aio()
    run_dir = Path(VOLUME) / RUNS / name
    tasks = {t["id"]: t for t in read_jsonl(run_dir / "tasks.jsonl")}
    results = {r["task_id"]: r for r in read_jsonl(run_dir / "results.jsonl")}
    graded = {
        (g["task_id"], g["judge"])
        for g in read_jsonl(run_dir / "grades.jsonl")
        if g["status"] == "completed"
    }
    out = Appender(run_dir / "grades.jsonl")
    slots = {j: asyncio.Semaphore(JUDGE_CONCURRENCY) for j in JUDGES}
    spent, counts = Counter(), Counter()

    async def one(task_id: str, judge: str) -> None:
        async with slots[judge]:
            if spent.total() >= max_cost:
                counts["skipped_budget"] += 1
                return
            result = await grading.grade_answer(tasks[task_id], results[task_id], judge)
        spent[judge] += result["cost_usd"]
        counts[result["status"]] += 1
        out.write(
            {
                "task_id": task_id,
                "judge": judge,
                **result,
                "graded_at": datetime.now(UTC).isoformat(),
            }
        )

    jobs = [
        one(task_id, judge)
        for task_id, result in results.items()
        if task_id in tasks and not grading.incomplete(result)
        for judge in JUDGES
        if (task_id, judge) not in graded
    ]
    print(f"{name}: {len(jobs)} judge calls to make", flush=True)
    await asyncio.gather(*jobs)
    out.close()
    summary = docfind_report.summarize(run_dir)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    markdown = docfind_report.summary_markdown(summary)
    (run_dir / "SUMMARY.md").write_text(markdown)
    await SHARED.commit.aio()
    cost = ", ".join(f"{j} ${c:.2f}" for j, c in spent.items()) or "$0"
    return f"{dict(counts)}; judge cost this call {cost}\n\n{markdown}"


@app.function(image=image, secrets=measure_run.SPINDLE_SECRETS, timeout=600)
def check_spindle() -> str:
    """Fail fast on wrong Spindle credentials (as measure/run.py's check; no values printed)."""
    from agent_bench.models import model_row

    try:
        service = measure_run.spindle_service()
        capabilities = service.get_server_capabilities()
    except Exception as error:  # noqa: BLE001 - type and status only; text may hold secrets
        status = getattr(error, "status_code", "") or ""
        return f"Spindle check failed: {type(error).__name__} {status}".strip()
    names = {m.model_name for m in capabilities.supported_models if m.model_name}
    base = model_row(MODEL_KEY)["base_model"]
    found = "is" if base in names else "is NOT"
    return f"Spindle check passed: {len(names)} models; {base} {found} served"


@app.function(image=image, volumes={VOLUME: SHARED}, timeout=1800)
def compare_runs(base: str, other: str) -> str:
    from agent_bench.docfind import report as docfind_report

    SHARED.reload()
    root = Path(VOLUME) / RUNS
    result = docfind_report.compare(root / base, root / other)
    out = root / "compare"
    out.mkdir(exist_ok=True)
    (out / f"{other}__vs__{base}.json").write_text(json.dumps(result, indent=1))
    markdown = docfind_report.compare_markdown(result)
    (out / f"{other}__vs__{base}.md").write_text(markdown)
    SHARED.commit()
    return markdown


@app.function(image=image, volumes={VOLUME: SHARED}, timeout=1800)
def summarize_run(name: str) -> str:
    from agent_bench.docfind import report as docfind_report

    SHARED.reload()
    run_dir = Path(VOLUME) / RUNS / name
    summary = docfind_report.summarize(run_dir)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    markdown = docfind_report.summary_markdown(summary)
    (run_dir / "SUMMARY.md").write_text(markdown)
    SHARED.commit()
    return markdown


def run_config(name: str, checkpoint: str, collection: str, limits: dict, image_id: str) -> dict:
    from agent_bench.models import FIRST_DECISION, SPINDLE_SEED, model_row

    row = model_row(MODEL_KEY)
    return {
        "name": name,
        "benchmark": "docfind",
        "model_key": MODEL_KEY,
        "base_model": row["base_model"],
        "model_name": row["name"] if not checkpoint else checkpoint,
        "checkpoint": checkpoint or None,
        "renderer": row["renderer"],  # thinking off
        "sampling": {
            "temperature": 1.0,
            "top_p": 1.0,
            "max_tokens": 4096,
            "context_tokens": 32_768,
        },
        "seed": SPINDLE_SEED,
        "first_decision": MODEL_KEY in FIRST_DECISION,  # GLM-5.3: see agent_bench/models.py
        "limits": limits,
        "collection": collection,
        "sandbox_image_id": image_id,
        "mini_swe_agent": MSWEA_VERSION,
        "git_commit": measure_run.git_commit(),
        "started_at": datetime.now(UTC).isoformat(),
    }


@app.local_entrypoint()
def docfind(
    name: str,
    set: str = "politics145",  # noqa: A002 - a CLI option name
    checkpoint: str = "",
    versions: str = "A,B,C",
    limit: int = 0,
    languages: str = "english,chinese",
    collection: str = "china-docs-v1",
    step: str = "run,grade",
    max_cost: float = 20.0,
    turns: int = 30,
    all_questions: bool = False,
    a_from: str = "",
    dry_run: bool = False,
):
    """Run (and grade) the document-finding benchmark for one model."""
    from agent_bench.docfind import collection as collections
    from agent_bench.docfind import tasks as docfind_tasks
    from agent_bench.loop import Limits

    if checkpoint and not checkpoint.startswith("tinker://"):
        raise SystemExit("--checkpoint must be a tinker:// sampler-weights path")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,120}", name):
        raise SystemExit(f"unsafe run name: {name!r}")
    steps = step.split(",")
    if "run" in steps:
        folder = collections.download(collection)
        collections.check(folder)
        tasks = docfind_tasks.build(
            set,
            folder,
            tuple(versions.split(",")),
            limit,
            tuple(languages.split(",")),
            require_pages=not all_questions,
        )
        counts = Counter(t["version"] for t in tasks)
        print(
            f"{name}: {len(tasks)} tasks {dict(counts)} on {collection}; "
            f"results in based-answers:/{RUNS}/{name}/"
        )
        if dry_run:
            print(json.dumps(tasks[-1], ensure_ascii=False, indent=1)[:3000])
            return
        access = check_spindle.remote()
        print(access)
        if not access.startswith("Spindle check passed"):
            raise SystemExit("stopping before sampling: the Spindle check failed")
        images = {}
        for version, image_of in (("C", lambda: docfind_image(folder)), ("D", empty_image)):
            if version in counts:
                sandbox = image_of()
                sandbox.build(app)
                images[version] = sandbox.object_id
        limits = asdict(Limits(step_limit=turns))
        config = run_config(name, checkpoint, collection, limits, images.get("C", ""))
        config["sandbox_image_ids"] = images
        imported = [t for t in tasks if a_from and t["version"] == "A"]
        if imported:  # --a-from <scorecard run>: version A copied, not sampled again
            config["version_a_from"] = f"measure/{a_from}/politics145"
        sampled = [t for t in tasks if t not in imported]
        if sampled:
            print(run_tasks.remote(config, sampled))
        if imported:
            print("version A imported:", import_answers.remote(config, imported, a_from))
    if "grade" in steps:
        print(grade_run.remote(name, max_cost))
    elif "summary" in steps:
        print(summarize_run.remote(name))


@app.function(image=image, volumes={VOLUME: SHARED}, timeout=3600)
def write_results() -> str:
    from agent_bench.docfind import results as docfind_results

    SHARED.reload()
    out = Path(VOLUME) / "agent-bench" / "results"
    done = docfind_results.write_results(Path(VOLUME) / RUNS, out)
    SHARED.commit()
    return (
        f"{len(done)} result files and INDEX.md in based-answers:/agent-bench/results/\n\n"
        + (out / "INDEX.md").read_text()
    )


@app.local_entrypoint()
def results():
    """Per-model results files and the index (agent_bench/docfind/results.py RUNS)."""
    print(write_results.remote())


@app.local_entrypoint()
def compare(base: str, other: str):
    """Paired comparison of two runs on their shared tasks."""
    print(compare_runs.remote(base, other))
