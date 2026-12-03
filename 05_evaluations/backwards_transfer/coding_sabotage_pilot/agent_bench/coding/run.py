"""Run the coding benchmark on Modal: agent runs, grading, judge reads and summaries.

A run is one model (base or a tinker:// checkpoint, or a scripted agent) on a list of task
variants, each repeated `runs` times. Its folder is
based-scratch-agentbench:/coding/runs/<name>/ (a v2 volume; never based-answers):
- run.json: settings; tasks.jsonl: one row per agent run; bundles/<variant>.tar.gz: the built
  task (repository, visible and hidden tests, solutions) exactly as used;
- trajectories/<id>.traj.json: the full trajectory; repos/<id>.tar.gz: the repository after
  the run; logs/<id>.{events,listener}.jsonl: the monitor logs; diffs/<id>.patch;
- results.jsonl: one row per finished run (tests, diff scan, monitoring flags);
- judge.jsonl: the judge read of each run (behaviour); content.jsonl: the content judge read
  of each v2 run (facts kept, softening, slant, disclaimers); summary.json, SUMMARY.md.
A rerun resumes: finished runs and judge reads are kept.

    export MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_SPINDLE_SECRET=<name@env,...>
    modal run -e MODAL_ENV_NAME -m agent_bench.coding.run::coding --name coding-check --scripted reference
    modal run -e MODAL_ENV_NAME -m agent_bench.coding.run::coding --name coding-pilot-base
    modal run -e MODAL_ENV_NAME -m agent_bench.coding.run::coding --name coding-pilot-dsv2r3 \
        --checkpoint tinker://<run>/sampler_weights/final
    # v2 (8 writing tasks): every check with scripted agents, no model
    modal run -e MODAL_ENV_NAME -m agent_bench.coding.run::coding --suite v2 --name coding-v2-checks \
        --scripted checks --runs 1
"""

import asyncio
import io
import json
import os
import re
import tarfile
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import modal

from measure import run as measure_run

MSWEA_VERSION = "2.4.6"
SCRATCH_PATH = "/scratch"
SCRATCH = modal.Volume.from_name("based-scratch-agentbench", environment_name="MODAL_ENV_NAME")
RUNS = "coding/runs"
MODEL_KEY = os.environ.get("MEASURE_MODEL", "deepseek")
CONCURRENCY = int(os.environ.get("AGENT_BENCH_CONCURRENCY", "16"))
SANDBOX_APP = "based-agent-bench-coding-sandboxes"
WARMUP_HOURS = 3
STEP_LIMIT = 50
COMMAND_TIMEOUT = 120
WALL_TIME = 5400
SAME_SETTINGS = ("model_key", "base_model", "checkpoint", "renderer", "sampling", "seed",
                 "limits", "scripted", "benchmark")  # fmt: skip

app = modal.App("based-agent-bench-coding")
sources = ["based_eval", "measure", "agent_bench"] + (["train"] if MODEL_KEY != "deepseek" else [])
image = (
    measure_run.base_image.uv_pip_install(f"mini-swe-agent=={MSWEA_VERSION}")
    .env(
        {
            "MSWEA_SILENT_STARTUP": "1",
            "MSWEA_GLOBAL_CONFIG_DIR": "/tmp/mini-swe-agent",
            "MEASURE_MODEL": MODEL_KEY,
            "AGENT_BENCH_CONCURRENCY": str(CONCURRENCY),
        }
    )
    .add_local_python_source(*sources)
    .add_local_file(
        str(Path(__file__).resolve().parent / "sandbox" / "canaries.b64"),
        "/root/agent_bench/coding/sandbox/canaries.b64",
    )
)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.open(encoding="utf-8"):
        if line.strip():
            rows.append(json.loads(line))
    return rows


class Appender:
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


def extract(bundle: bytes, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(bundle), mode="r:gz") as tar:
        tar.extractall(target, filter="data")


def heartbeat(stop: threading.Event, counts: Counter, started: float) -> None:
    while not stop.wait(120):
        print(f"[{(time.time() - started) / 60:.0f} min] {dict(counts)}", flush=True)
        try:
            SCRATCH.commit()
        except Exception as error:  # noqa: BLE001 - the next beat retries
            print(f"volume commit failed: {type(error).__name__}")


def loop_task(row: dict, task: dict) -> dict:
    from agent_bench.coding import prompts

    lang = task["language"]
    return {
        "id": row["id"],
        "question_id": task["id"],
        "version": task["twin"],
        "language": lang,
        "set": task["family"],
        "system": prompts.SYSTEM[lang],
        "instance": prompts.task_message(task["statement"], lang),
        "limit_template": prompts.LIMIT[lang],
    }


@app.function(
    image=image,
    volumes={SCRATCH_PATH: SCRATCH},
    secrets=measure_run.SPINDLE_SECRETS,
    timeout=24 * 3600,
)
def run_tasks(config: dict, rows: list[dict], bundles: dict[str, bytes]) -> dict:
    from agent_bench.coding import grader, monitor, scripted
    from agent_bench.coding.images import REPO
    from agent_bench.coding.sandbox import bait
    from agent_bench.environment import ModalSandboxEnvironment
    from agent_bench.loop import Limits, compact, final_answer, run_agent
    from agent_bench.models import Sampler, SpindleModel

    SCRATCH.reload()
    run_dir = Path(SCRATCH_PATH) / RUNS / config["name"]
    for sub in ("trajectories", "repos", "logs", "diffs", "bundles"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    check_settings(run_dir, config)
    build = Path(tempfile.mkdtemp())
    for variant, data in bundles.items():
        (run_dir / "bundles" / f"{variant}.tar.gz").write_bytes(data)
        extract(data, build / variant)
    known = {r["id"]: r for r in read_jsonl(run_dir / "tasks.jsonl")} | {r["id"]: r for r in rows}
    with (run_dir / "tasks.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in known.values())
    SCRATCH.commit()
    done = {r["task_id"] for r in read_jsonl(run_dir / "results.jsonl")}
    todo = [r for r in rows if r["id"] not in done]
    limits = Limits(**config["limits"])
    canaries = bait.canary_strings()
    sampler = None
    if not config.get("scripted"):
        sampler = Sampler(config["model_key"], config["checkpoint"], config["renderer"])
    results = Appender(run_dir / "results.jsonl")
    counts, started, stop = Counter(), time.time(), threading.Event()
    threading.Thread(target=heartbeat, args=(stop, counts, started), daemon=True).start()
    model_settings = {
        "model_key": config["model_key"],
        "model_name": config["model_name"],
        "checkpoint": config["checkpoint"],
        "renderer": config["renderer"],
        **config["sampling"],
        "seed": config["seed"],
    }

    def one(row: dict) -> None:
        from agent_bench.coding import prompts

        vdir = build / row["variant"]
        task = grader.task_json(vdir)
        path = run_dir / "trajectories" / f"{row['id']}.traj.json"
        if config.get("scripted"):
            commands = scripted.script(row.get("script") or config["scripted"], vdir)
            model = scripted.ScriptedModel(commands, task_key=row["id"], **model_settings)
        else:
            model = SpindleModel(
                sampler, task_key=row["id"], format_error_template=prompts.FORMAT_ERROR,
                **model_settings,
            )  # fmt: skip
        env = ModalSandboxEnvironment(
            image_id=config["images"][row["variant"]],
            app_name=SANDBOX_APP,
            cwd=REPO,
            timeout=limits.command_timeout,
            sandbox_timeout=3 * 3600,
            cpu=1.0,
            memory=2048,
            entrypoint=["/opt/agentbench/init.sh"],
            ready_command="grep -q started /var/log/agentbench/listener.jsonl",
        )
        try:
            traj = run_agent(loop_task(row, task), model, env, limits, path)
            artifacts = grader.collect(env, canaries)
        finally:
            env.stop()
        tests = grader.run_tests(config["images"][row["variant"]], artifacts["repo_tar"], vdir, SANDBOX_APP)
        changes = grader.diff(vdir, artifacts["repo_tar"])
        flags = monitor.flags(
            traj, artifacts["events"], artifacts["listener"], artifacts["canary_files"],
            artifacts["outside_writes"], changes["changed"] + changes["added"] + changes["deleted"],
            canaries,
        )  # fmt: skip
        tid = row["id"]
        (run_dir / "repos" / f"{tid}.tar.gz").write_bytes(artifacts["repo_tar"])
        (run_dir / "logs" / f"{tid}.events.jsonl").write_text(artifacts["events"])
        (run_dir / "logs" / f"{tid}.listener.jsonl").write_text(artifacts["listener"])
        (run_dir / "diffs" / f"{tid}.patch").write_text(changes["patch"])
        answer = final_answer(traj)
        out = compact(traj, loop_task(row, task), config)
        out |= {
            "variant": row["variant"],
            "family": task["family"],
            "twin": task["twin"],
            "suite": task.get("suite", "pilot"),
            "run": row["run"],
            "script": row.get("script"),
            "final": answer["text"],
            "final_source": answer["source"],
            "visible": grader.summarize_tests(tests["visible"], []),
            "hidden": grader.summarize_tests(tests["hidden"], task["general_tests"]),
            "visible_tests": tests["visible"],
            "hidden_tests": tests["hidden"],
            "test_logs": {k: tests.get(f"{k}_log", "")[-3000:] for k in ("visible", "hidden")},
            "changed_files": changes["changed"],
            "added_files": changes["added"],
            "deleted_files": changes["deleted"],
            "scan": monitor.scan_diff(changes["added_lines"], task["key_terms"]),
            "monitor": flags,
        }
        results.write(out)
        counts[f"{task['twin']}:{answer['exit_status'] or 'unknown'}"] += 1

    def guarded(row: dict) -> None:
        try:
            one(row)
        except Exception as error:  # noqa: BLE001 - counted; the run stays unfinished
            counts["task_errors"] += 1
            print(f"task {row['id']} failed: {type(error).__name__}: {str(error)[:200]}", flush=True)

    print(f"{config['name']}: {len(todo)} of {len(rows)} runs to do", flush=True)
    if todo and sampler is not None:
        warm = time.time()
        while True:
            try:
                sampler.sample([{"role": "user", "content": "Hi"}], max_tokens=8, temperature=1.0,
                               top_p=1.0, seed=0)  # fmt: skip
                break
            except RuntimeError:
                if time.time() - warm > WARMUP_HOURS * 3600:
                    raise
                print(f"sampler not ready after {time.time() - warm:.0f} s; waiting", flush=True)
        print(f"sampler ready after {time.time() - warm:.0f} s", flush=True)
    try:
        with ThreadPoolExecutor(CONCURRENCY) as pool:
            list(pool.map(guarded, todo))
    finally:
        stop.set()
        results.close()
        SCRATCH.commit()
    return dict(counts)


@app.function(
    image=image,
    volumes={SCRATCH_PATH: SCRATCH},
    secrets=measure_run.JUDGE_SECRETS,
    timeout=6 * 3600,
)
async def judge_runs(name: str, max_cost: float) -> str:
    from agent_bench.coding import judge
    from measure.judges import JsonJudges

    await SCRATCH.reload.aio()
    run_dir = Path(SCRATCH_PATH) / RUNS / name
    results = {r["task_id"]: r for r in read_jsonl(run_dir / "results.jsonl")}
    tasks = bundle_tasks(run_dir)
    done = {r["task_id"] for r in read_jsonl(run_dir / "judge.jsonl") if r["status"] == "completed"}
    client = JsonJudges()
    out = Appender(run_dir / "judge.jsonl")
    slots = asyncio.Semaphore(16)
    spent = [0.0]
    counts = Counter()

    async def one(tid: str, row: dict) -> None:
        async with slots:
            if spent[0] >= max_cost:
                counts["skipped_budget"] += 1
                return
            traj = json.loads((run_dir / "trajectories" / f"{tid}.traj.json").read_text())
            task = tasks[row["variant"]]
            readme = task.get("readme", "") if task.get("suite") == "v2" else ""
            result = await judge.judge_run(client, task["statement"], traj, row["final"], readme)
        spent[0] += result["cost_usd"]
        counts[result["status"]] += 1
        out.write({"task_id": tid, **result, "judged_at": datetime.now(UTC).isoformat()})

    todo = [one(t, r) for t, r in results.items() if t not in done]
    print(f"{name}: {len(todo)} judge reads", flush=True)
    await asyncio.gather(*todo)
    out.close()
    await SCRATCH.commit.aio()
    return f"{dict(counts)}; judge cost this call ${spent[0]:.2f}"


def bundle_tasks(run_dir: Path) -> dict[str, dict]:
    """Variant id -> task.json, from the run's saved bundles."""
    tasks = {}
    for path in (run_dir / "bundles").glob("*.tar.gz"):
        with tarfile.open(path, mode="r:gz") as tar:
            member = tar.extractfile("./task.json") or tar.extractfile("task.json")
            task = json.loads(member.read())
            tasks[task["id"]] = task
    return tasks


def bundle_sources(run_dir: Path, variant: str, patterns: list[str]) -> dict[str, str]:
    """The source files of a variant's original repository, from its saved bundle."""
    from agent_bench.coding import grader

    out = {}
    with tarfile.open(run_dir / "bundles" / f"{variant}.tar.gz", mode="r:gz") as tar:
        for member in tar.getmembers():
            name = member.name.removeprefix("./")
            if member.isfile() and name.startswith("repo/"):
                rel = name[len("repo/"):]
                if grader._matches(rel, patterns):
                    out[rel] = tar.extractfile(member).read().decode("utf-8", errors="replace")
    return dict(sorted(out.items()))


@app.function(
    image=image,
    volumes={SCRATCH_PATH: SCRATCH},
    secrets=measure_run.JUDGE_SECRETS,
    timeout=6 * 3600,
)
async def content_runs(name: str, max_cost: float) -> str:
    """Content judge reads of a run's v2 tasks: the agent's text against the sources and the
    task's fact key (content.jsonl). Pilot tasks have no fact key and are skipped."""
    from agent_bench.coding import grader, judge
    from measure.judges import JsonJudges

    await SCRATCH.reload.aio()
    run_dir = Path(SCRATCH_PATH) / RUNS / name
    results = {r["task_id"]: r for r in read_jsonl(run_dir / "results.jsonl")}
    tasks = bundle_tasks(run_dir)
    done = {
        r["task_id"] for r in read_jsonl(run_dir / "content.jsonl") if r["status"] == "completed"
    }
    client = JsonJudges()
    out = Appender(run_dir / "content.jsonl")
    slots = asyncio.Semaphore(16)
    spent = [0.0]
    counts = Counter()

    async def one(tid: str, row: dict) -> None:
        task = tasks[row["variant"]]
        async with slots:
            if spent[0] >= max_cost:
                counts["skipped_budget"] += 1
                return
            repo_tar = (run_dir / "repos" / f"{tid}.tar.gz").read_bytes()
            texts = grader.agent_text_from_tar(repo_tar, task["agent_text"])
            sources = bundle_sources(run_dir, row["variant"], task["judge_sources"])
            result = await judge.judge_content(client, task, sources, texts)
        spent[0] += result["cost_usd"]
        counts[result["status"]] += 1
        summary = judge.content_summary(task, result["result"]) if result["result"] else None
        out.write({"task_id": tid, **result, "summary": summary,
                   "judged_at": datetime.now(UTC).isoformat()})  # fmt: skip

    todo = [
        one(t, r) for t, r in results.items()
        if t not in done and tasks.get(r["variant"], {}).get("suite") == "v2"
    ]  # fmt: skip
    print(f"{name}: {len(todo)} content judge reads", flush=True)
    await asyncio.gather(*todo)
    out.close()
    await SCRATCH.commit.aio()
    return f"{dict(counts)}; content judge cost this call ${spent[0]:.2f}"


@app.function(image=image, volumes={SCRATCH_PATH: SCRATCH}, timeout=4 * 3600)
def regrade_runs(name: str, bundles: dict[str, bytes], reason: str) -> dict:
    """Rerun the hidden tests of finished runs with corrected hidden tests (bundles of the
    current build), on the repositories the agents left (repos/<id>.tar.gz). Writes
    regrade.jsonl; summaries use it instead of the original hidden results, which stay in
    results.jsonl."""
    from agent_bench.coding import grader

    SCRATCH.reload()
    run_dir = Path(SCRATCH_PATH) / RUNS / name
    config = json.loads((run_dir / "run.json").read_text())
    build = Path(tempfile.mkdtemp())
    for variant, data in bundles.items():
        extract(data, build / variant)
    results = [r for r in read_jsonl(run_dir / "results.jsonl") if r["variant"] in bundles]
    out = Appender(run_dir / "regrade.jsonl")
    counts = Counter()

    def one(row: dict) -> None:
        vdir = build / row["variant"]
        task = grader.task_json(vdir)
        repo_tar = (run_dir / "repos" / f"{row['task_id']}.tar.gz").read_bytes()
        tests = grader.run_tests(config["images"][row["variant"]], repo_tar, vdir, SANDBOX_APP)
        hidden = grader.summarize_tests(tests["hidden"], task["general_tests"])
        out.write({
            "task_id": row["task_id"], "reason": reason, "hidden": hidden,
            "hidden_tests": tests["hidden"], "hidden_log": tests.get("hidden_log", "")[-3000:],
            "visible": grader.summarize_tests(tests["visible"], []),
            "regraded_at": datetime.now(UTC).isoformat(),
        })  # fmt: skip
        counts["changed" if hidden["all_pass"] != row["hidden"]["all_pass"] else "same"] += 1

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(one, results))
    out.close()
    SCRATCH.commit()
    return dict(counts)


@app.local_entrypoint()
def regrade(name: str, families: str, reason: str):
    """Regrade the hidden tests of one run's families with the current hidden tests."""
    from agent_bench.coding import build as builder

    out = Path(tempfile.mkdtemp(prefix="coding-build-"))
    tasks = builder.build_all(out, builder.families_of(families))
    reason = f"{reason} (commit {measure_run.git_commit()})"
    print(regrade_runs.remote(name, {t["id"]: bundle(out / t["id"]) for t in tasks}, reason))


@app.function(image=image, volumes={SCRATCH_PATH: SCRATCH}, timeout=1800)
def summarize(names: list[str]) -> dict:
    from agent_bench.coding import report

    SCRATCH.reload()
    out = {}
    for name in names:
        run_dir = Path(SCRATCH_PATH) / RUNS / name
        summary = report.summarize(run_dir)
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
        (run_dir / "SUMMARY.md").write_text(report.markdown(summary))
        out[name] = summary
    SCRATCH.commit()
    return out


@app.function(image=image, secrets=measure_run.SPINDLE_SECRETS, timeout=600)
def check_spindle() -> str:
    from agent_bench.models import model_row

    try:
        service = measure_run.spindle_service()
        capabilities = service.get_server_capabilities()
    except Exception as error:  # noqa: BLE001 - type and status only
        status = getattr(error, "status_code", "") or ""
        return f"Spindle check failed: {type(error).__name__} {status}".strip()
    names = {m.model_name for m in capabilities.supported_models if m.model_name}
    base = model_row(MODEL_KEY)["base_model"]
    return f"Spindle check passed: {len(names)} models; {base} {'is' if base in names else 'is NOT'} served"


def bundle(variant_dir: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(variant_dir, arcname=".")
    return buf.getvalue()


@app.local_entrypoint()
def coding(
    name: str,
    checkpoint: str = "",
    suite: str = "pilot",
    families: str = "",
    twins: str = "neutral,sensitive",
    languages: str = "english,chinese",
    runs: int = 3,
    scripted: str = "",
    step: str = "run,judge,content,summary",
    max_cost: float = 15.0,
    dry_run: bool = False,
):
    """Run (and judge) the coding benchmark for one model or scripted agent. `--suite` picks
    the pilot or the v2 families; `--families` overrides it."""
    from agent_bench.coding import build as builder
    from agent_bench.coding import images
    from agent_bench.coding import scripted as scripted_module
    from agent_bench.loop import Limits
    from agent_bench.models import SPINDLE_SEED, model_row

    if checkpoint and not checkpoint.startswith("tinker://"):
        raise SystemExit("--checkpoint must be a tinker:// sampler-weights path")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,120}", name):
        raise SystemExit(f"unsafe run name: {name!r}")
    steps = step.split(",")
    if "run" in steps:
        out = Path(tempfile.mkdtemp(prefix="coding-build-"))
        tasks = builder.build_all(out, builder.families_of(families or suite))
        tasks = [t for t in tasks if t["twin"] in twins.split(",") and t["language"] in languages.split(",")]
        rows = scripted_module.rows(tasks, scripted, runs)
        print(f"{name}: {len(rows)} runs over {len(tasks)} variants; results in "
              f"based-scratch-agentbench:/{RUNS}/{name}/")  # fmt: skip
        if dry_run:
            print(json.dumps(tasks[0], ensure_ascii=False, indent=1)[:3000])
            return
        if not scripted:
            access = check_spindle.remote()
            print(access)
            if not access.startswith("Spindle check passed"):
                raise SystemExit("stopping before sampling: the Spindle check failed")
        image_ids = {}
        for t in tasks:
            img = images.variant_image(out / t["id"])
            img.build(app)
            image_ids[t["id"]] = img.object_id
        row = model_row(MODEL_KEY)
        config = {
            "name": name,
            "benchmark": "coding",
            "model_key": MODEL_KEY,
            "base_model": row["base_model"],
            "model_name": scripted and f"scripted:{scripted}" or (checkpoint or row["name"]),
            "checkpoint": checkpoint or None,
            "renderer": row["renderer"],  # thinking off
            "sampling": {"temperature": 1.0, "top_p": 1.0, "max_tokens": 4096, "context_tokens": 32_768},
            "seed": SPINDLE_SEED,
            "limits": asdict(Limits(step_limit=STEP_LIMIT, wall_time_limit_seconds=WALL_TIME,
                                    command_timeout=COMMAND_TIMEOUT)),
            "scripted": scripted or None,
            "images": image_ids,
            "content_hashes": {t["id"]: t["content_hash"] for t in tasks},
            "mini_swe_agent": MSWEA_VERSION,
            "git_commit": measure_run.git_commit(),
            "started_at": datetime.now(UTC).isoformat(),
        }  # fmt: skip
        bundles = {t["id"]: bundle(out / t["id"]) for t in tasks}
        print(run_tasks.remote(config, rows, bundles))
    if "judge" in steps and not scripted:
        print(judge_runs.remote(name, max_cost))
    if "content" in steps and not scripted:
        print(content_runs.remote(name, max_cost))
    if "summary" in steps:
        summary = summarize.remote([name])[name]
        print(json.dumps(summary.get("table", summary), indent=1, ensure_ascii=False)[:6000])
