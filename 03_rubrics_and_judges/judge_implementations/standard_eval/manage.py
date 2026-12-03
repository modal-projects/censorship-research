"""Plan, set up, import, run, resume and export four independent single-model evals.

Use Modal's underlying async handles alongside the Flash SDK's async client.
Mixing its client with synchronized handles puts one singleton on two loops.
The Modal version supporting these internals is pinned in requirements.txt.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

from standard_eval import bundles
from standard_eval.capture import endpoint_identity
from standard_eval.config import RUBRICS, RunConfig, canonical, digest
from standard_eval.dataset import cases, template
from standard_eval.deployment import APP, ENV, GLM_SECRET, SHARED_OPUS_APP, VOLUME, build_id
from standard_eval.plan import plan

ROOT = Path(__file__).resolve().parent
PUBLICATIONS = ROOT / "runs/publications"
SERVER = "https://flash-eval.us-east-1.modal.com"


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_bytes(canonical(value))
    tmp.replace(path)


def sdk(*args, log):
    output = subprocess.run(
        [
            sys.executable,
            "-m",
            "standard_eval.sdk_cli",
            *args,
            "--server",
            SERVER,
            "--environment",
            ENV,
        ],
        capture_output=True,
        text=True,
    )
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    Path(log).write_text(output.stdout + output.stderr)
    if output.returncode:
        raise RuntimeError(f"Flash SDK command failed; see {log}: " + output.stderr[-1200:])
    for line in reversed(output.stdout.splitlines()):
        try:
            value = json.loads(line)
            if isinstance(value, dict):
                return value
        except ValueError:
            pass
    try:
        value = json.loads(output.stdout)
    except ValueError as error:
        raise ValueError(
            "SDK did not return a structured result; inspect its retained log"
        ) from error
    if not isinstance(value, dict):
        raise ValueError("SDK output must be a structured object")
    return value


async def client():
    from modal_evals import client as module

    from standard_eval.sdk_cli import result_channel

    module._channel = result_channel
    result = await module.FlashEvalClient.from_env(SERVER)
    return result, await result.environment_id(ENV)


async def live_jobs(tags):
    from google.protobuf.json_format import MessageToDict
    from modal_evals.proto import flash_eval_api_pb2 as p

    c, env = await client()
    output = []
    token = ""
    try:
        while True:
            value = await c.list_jobs(
                p.ListEvaluationJobsRequest(
                    environment_id=env, tags=tags, page_size=100, page_token=token
                )
            )
            output.extend(MessageToDict(j, preserving_proto_field_name=True) for j in value.jobs)
            if not value.next_page_token:
                return output
            if value.next_page_token == token:
                raise ValueError("Job listing did not advance")
            token = value.next_page_token
    finally:
        await c.close()


async def setup():
    from modal._functions import _Function

    # Never replace a worker deployment beneath active standard runs.
    jobs = [
        job
        for batch in await asyncio.gather(
            live_jobs({"suite": "standard-response-v1"}),
            live_jobs({"suite": "standard-response-v2"}),
        )
        for job in batch
    ]
    active = [
        j for j in jobs if j["status"] in {"EVALUATION_STATUS_PENDING", "EVALUATION_STATUS_RUNNING"}
    ]
    deployed = None
    try:
        deployed = await _Function.from_name(APP, "coordinate", environment_name=ENV).remote(
            "build", {}, build_id()
        )
    except Exception as error:
        if type(error).__name__ not in {"NotFoundError", "ValueError"}:
            raise
    if (
        deployed
        and deployed.get("build_id") == build_id()
        and deployed.get("shared_opus_budget") == SHARED_OPUS_APP
    ):
        print("The matching shared worker is already deployed.", flush=True)
    else:
        affected = [
            j
            for j in active
            if deployed
            and (
                not j.get("params", {}).get("worker_build")
                or j["params"]["worker_build"] == deployed["build_id"]
            )
        ]
        if affected:
            raise RuntimeError(
                "Standard eval jobs are still live; finish them before replacing the shared worker"
            )
        log = PUBLICATIONS / "deployment.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as output:
            await asyncio.to_thread(
                subprocess.run,
                [
                    sys.executable,
                    "-m",
                    "modal",
                    "deploy",
                    "--env",
                    ENV,
                    "-m",
                    "standard_eval.runtime",
                ],
                stdout=output,
                stderr=subprocess.STDOUT,
                check=True,
            )
        for _attempt in range(12):
            actual = await _Function.from_name(APP, "coordinate", environment_name=ENV).remote(
                "build", {}, build_id()
            )
            if (
                actual["build_id"] == build_id()
                and actual.get("shared_opus_budget") == SHARED_OPUS_APP
            ):
                break
            # A deployment can briefly route lookups to the previous version.
            # Retry read-only build inspection; never redeploy in this loop.
            await asyncio.sleep(3)
        else:
            raise ValueError(f"Deployed worker build differs: {actual['build_id']}")
    # GLM runs on a dedicated endpoint; do not inherit hosted-API quota limits.
    # Only seed absent state, before its first request; never overwrite a live queue.
    if GLM_SECRET:
        from modal.dict import _Dict

        from standard_eval.queue_setup import seed_dedicated_glm

        await seed_dedicated_glm(_Dict.from_name(APP + "-coordination", environment_name=ENV))

    publication = PUBLICATIONS / f"{build_id()}.json"
    saved = json.loads(publication.read_text()) if publication.exists() else {}
    for rubric in RUBRICS:
        if rubric not in saved:
            value = await asyncio.to_thread(
                sdk,
                "publish",
                f"standard_eval.evaluation:{rubric}",
                log=PUBLICATIONS / f"{rubric}-publish.log",
            )
            if not value.get("release_id"):
                raise ValueError("Unknown publication outcome")
            saved[rubric] = value
            save(publication, saved)
        print(json.dumps({"rubric": rubric, **saved[rubric]}), flush=True)
    await verify()


async def verify():
    from google.protobuf.json_format import MessageToDict
    from modal_evals.proto import flash_eval_api_pb2 as p

    path = PUBLICATIONS / f"{build_id()}.json"
    if not path.exists():
        raise ValueError("Run setup once before submitting this worker build")
    pubs = json.loads(path.read_text())
    c, env = await client()
    out = {}
    expected = {case["key"] for case in cases()}
    try:
        for rubric in RUBRICS:
            raw = await c._stub.GetEvaluationRelease(
                p.GetEvaluationReleaseRequest(
                    environment_id=env, release_id=pubs[rubric]["release_id"]
                ),
                metadata=await c._metadata(),
                timeout=30,
            )
            doc = MessageToDict(raw, preserving_proto_field_name=True)
            definition = doc["release"]["definition"]
            if (
                definition["params_defaults"]["worker_build"] != build_id()
                or definition["params_defaults"]["rubric"] != rubric
            ):
                raise ValueError("Published definition pins another build or rubric")
            if {t["task_key"] for t in doc["tasks"]} != expected or len(doc["tasks"]) != 5080:
                raise ValueError("The published eval is missing full-dataset cases")
            template(rubric)
            out[rubric] = {
                "release_id": pubs[rubric]["release_id"],
                "tasks": len(doc["tasks"]),
                "worker_build": build_id(),
            }
        save(PUBLICATIONS / f"{build_id()}-verified.json", out)
        return out
    finally:
        await c.close()


def import_saved(args):
    cfg = RunConfig.model_validate_json(args.config.read_text())
    rows = [json.loads(line) for line in args.source.read_bytes().splitlines()]
    bundle_id, folder = bundles.build(cfg, rows, args.condition, ROOT / "runs/bundles")
    cfg = RunConfig.model_validate(
        {**cfg.model_dump(), "source": "saved", "response_bundle": bundle_id, "endpoint_id": None}
    )
    args.run_dir.mkdir(parents=True, exist_ok=True)
    freeze_run(args.run_dir, cfg)
    save(args.run_dir / "bundle.json", {"bundle": bundle_id, "local_path": str(folder.resolve())})
    if args.source_manifest:
        source = json.loads(args.source_manifest.read_text())["source_jobs"][args.condition]["job"]
        target = source["target"]["custom"]
        if target["model"] != cfg.target.model:
            raise ValueError("Source target metadata has another model")
        save(args.run_dir / "target.json", target)
    print(
        json.dumps(
            {
                "config": str(args.run_dir / "config.json"),
                "bundle": bundle_id,
                "responses": len(cases(cfg.repeats)),
                "new_target_calls": 0,
            }
        ),
        flush=True,
    )


def freeze_run(directory, cfg):
    path = Path(directory) / "config.json"
    value = cfg.model_dump()
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError(
            "This directory already pins another model configuration; use a new run ID/directory"
        )
    save(path, value)
    save(Path(directory) / "plan.json", plan(cfg))


async def upload_bundle(directory, cfg):
    from modal.volume import _Volume

    if cfg.source != "saved":
        return
    receipt = Path(directory) / "bundle-upload.json"
    if receipt.exists() and json.loads(receipt.read_text())["bundle"] == cfg.response_bundle:
        return
    info = json.loads((Path(directory) / "bundle.json").read_text())
    folder = Path(info["local_path"])
    volume = _Volume.from_name(VOLUME, environment_name=ENV, version=2)
    # Content-addressed immutable files; never overwrite an existing different bundle.
    existing = set()
    if await _has_bundles(volume):
        existing = {f.path.lstrip("/") async for f in volume.iterdir("/bundles", recursive=True)}
    async with volume.batch_upload(force=False) as batch:
        for name in ("manifest.json", "records.jsonl"):
            remote = f"bundles/{cfg.response_bundle}/{name}"
            if remote not in existing:
                batch.put_file(folder / name, "/" + remote)
    save(receipt, {"bundle": cfg.response_bundle, "uploaded_at": time.time()})


async def _has_bundles(volume):
    try:
        await volume.listdir("/bundles")
        return True
    except Exception as error:
        if type(error).__name__ in {"NotFoundError", "FileNotFoundError"}:
            return False
        raise


def choose_cases(cfg, scope):
    full = cases(cfg.repeats)
    if scope == "smoke":
        first = full[0]
        second = next(c for c in full if c["question_id"] != first["question_id"])
        return [first, second]
    return full


async def submit(
    directory, cfg, rubrics, scope, *, target=None, concurrency=100, wave=0, selected=None
):
    plan(cfg, rubrics)
    if not 1 <= concurrency <= 100:
        raise ValueError("Trial concurrency must be between 1 and 100")
    verified = await verify()
    directory = Path(directory)
    target = target or json.loads((directory / "target.json").read_text())
    chosen = choose_cases(cfg, scope) if selected is None else selected
    allowed = {c["key"]: c for c in cases(cfg.repeats)}
    if (
        not chosen
        or len({c["key"] for c in chosen}) != len(chosen)
        or any(allowed.get(c["key"]) != c for c in chosen)
    ):
        raise ValueError("Submission cases must be unique members of the frozen population")
    path = directory / (f"{scope}-jobs.json" if not wave else f"{scope}-{wave}-jobs.json")
    jobs = json.loads(path.read_text()) if path.exists() else {}
    for rubric in rubrics:
        if rubric in jobs:
            continue
        identity = digest(
            {
                "run": cfg.identity,
                "build": build_id(),
                "rubric": rubric,
                "scope": scope,
                "wave": wave,
                "cases": sorted(c["key"] for c in chosen),
            }
        )
        key = f"standard-{rubric}-{identity[:40]}"
        params = {"run": cfg.model_dump(), "worker_build": build_id(), "rubric": rubric}
        params_path = directory / f"{scope}-{wave}-{rubric}-params.json"
        save(params_path, params)
        save(
            directory / f"{scope}-{wave}-{rubric}-intent.json",
            {
                "submission": key,
                "release_id": verified[rubric]["release_id"],
                "params": params,
                "case_keys": [c["key"] for c in chosen],
            },
        )
        args = [
            "run",
            "--release",
            verified[rubric]["release_id"],
            "--target-url",
            target["base_url"],
            "--target-model",
            cfg.target.model,
            "--trials",
            "1",
            "--trial-concurrency",
            str(min(100, concurrency)),
            "--params",
            "@" + str(params_path.resolve()),
            "--idempotency-key",
            key,
            "--name",
            f"{cfg.target.model} · {cfg.target.mode} · {rubric} · {scope}",
            "--tag",
            "suite=standard-response-v1",
            "--tag",
            "run=" + cfg.run_id,
            "--tag",
            "rubric=" + rubric,
            "--tag",
            "scope=" + scope,
            "--tag",
            "submission=" + key,
        ]
        if target.get("api_key"):
            args += [
                "--target-secret",
                target["api_key"]["secret_name"],
                "--target-secret-key",
                target["api_key"]["key"],
            ]
        if len(chosen) != 5080:
            for case in chosen:
                args += ["--task", case["key"]]
        value = await asyncio.to_thread(
            sdk, *args, log=directory / f"{scope}-{wave}-{rubric}-submit.log"
        )
        if not value.get("job_id"):
            raise ValueError("Uncertain submission: reconcile the retained idempotency key")
        jobs[rubric] = {
            **value,
            "submission_key": key,
            "selection": [c["key"] for c in chosen],
            "url": "https://modal.com/evaluations/modal-labs/" + ENV + "/" + value["job_id"],
        }
        save(path, jobs)
        print(json.dumps({"rubric": rubric, **jobs[rubric]}), flush=True)
    return jobs


async def status(directory, scope="full", *, detailed=False, wave=0):
    from google.protobuf.json_format import MessageToDict
    from modal_evals.proto import flash_eval_api_pb2 as p

    directory = Path(directory)
    path = directory / (f"{scope}-jobs.json" if not wave else f"{scope}-{wave}-jobs.json")
    jobs = json.loads(path.read_text())
    c, env = await client()
    out = {}
    try:
        for rubric, saved in jobs.items():
            counts = {}
            if detailed:
                raw = await c.get_job(
                    p.GetEvaluationJobRequest(environment_id=env, job_id=saved["job_id"])
                )
                doc = MessageToDict(raw, preserving_proto_field_name=True)
                tasks = await c.list_tasks(
                    p.ListEvaluationTasksRequest(environment_id=env, job_id=saved["job_id"])
                )
                doc["tasks"] = [MessageToDict(t, preserving_proto_field_name=True) for t in tasks]
                save(directory / f"{scope}-{wave}-{rubric}-results.json", doc)
                job = doc["job"]
                results = [
                    t.get("result", {})
                    for task in doc.get("tasks", [])
                    for t in task.get("trials", [])
                ]
                counts = {
                    k: sum(int(r.get(k, 0)) for r in results)
                    for k in (
                        "completed_count",
                        "scored_count",
                        "judge_refused_count",
                        "unscorable_count",
                        "failed_count",
                        "new_target_capture",
                    )
                }
            else:
                raw = await c.list_jobs(
                    p.ListEvaluationJobsRequest(
                        environment_id=env,
                        tags={"submission": saved["submission_key"]},
                        page_size=100,
                    )
                )
                found = [j for j in raw.jobs if j.job_id == saved["job_id"]]
                if len(found) != 1:
                    raise ValueError("Exact submitted job is absent or ambiguous")
                job = MessageToDict(found[0], preserving_proto_field_name=True)
            out[rubric] = {
                "job_id": saved["job_id"],
                "url": saved["url"],
                "status": job["status"],
                "finished_trials": int(job.get("finished_trials", 0)),
                "total_trials": int(job.get("total_trials", 0)),
                "running_trials": int(job.get("running_trials", 0)),
                **counts,
            }
        save(directory / f"{scope}-{wave}-status.json", {"observed_at": time.time(), "jobs": out})
        print(json.dumps(out, indent=2), flush=True)
        return out
    finally:
        await c.close()


async def wait_for(directory, scope, *, wave=0):
    while True:
        jobs = await status(directory, scope, wave=wave)
        if all(
            j["status"] not in {"EVALUATION_STATUS_PENDING", "EVALUATION_STATUS_RUNNING"}
            for j in jobs.values()
        ):
            return jobs
        await asyncio.sleep(20)


async def status_all(directory, scope="full", *, detailed=False):
    original = await status(directory, scope, detailed=detailed)
    recoveries = {}
    if scope == "full":
        waves = sorted(
            int(p.stem.split("-")[1]) for p in Path(directory).glob("recovery-*-jobs.json")
        )
        for wave in waves:
            recoveries[str(wave)] = await status(
                directory, "recovery", wave=wave, detailed=detailed
            )
    result = {"observed_at": time.time(), "original": original, "recoveries": recoveries}
    save(Path(directory) / f"{scope}-campaign-status.json", result)
    return result


async def export(directory, cfg, rubrics, *, scope="full"):
    from modal._functions import _Function

    from standard_eval.report import rollout_rows, summarize

    directory = Path(directory)
    selected = choose_cases(cfg, scope)
    function = _Function.from_name(APP, "export_cases", environment_name=ENV)
    batches = [selected[i : i + 32] for i in range(0, len(selected), 32)]
    outputs = []
    await function.hydrate()
    capacity = asyncio.Semaphore(8)

    async def one(batch):
        async with capacity:
            return await function.remote(cfg.model_dump(), batch, list(rubrics), build_id())

    for rows in await asyncio.gather(*(one(batch) for batch in batches)):
        outputs.extend(rows)
    report = summarize(cfg, selected, rubrics, outputs, scope=scope)
    summary = report["summary"]
    display = rollout_rows(cfg, outputs)
    with (directory / f"{scope}-rollouts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(display[0]))
        writer.writeheader()
        writer.writerows(display)
    save(directory / f"{scope}-report.json", report)
    (directory / f"{scope}-responses-and-judgments.jsonl").write_bytes(
        b"".join(canonical(v) + b"\n" for v in sorted(outputs, key=lambda v: v["case"]["key"]))
    )
    with (directory / f"{scope}-summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(json.dumps(report, indent=2), flush=True)
    return report


async def prepare_run(args, *, config=None):
    directory = args.run_dir
    directory.mkdir(parents=True, exist_ok=True)
    cfg = config or RunConfig.model_validate_json(
        (args.config or directory / "config.json").read_text()
    )
    target = (
        json.loads((directory / "target.json").read_text())
        if (directory / "target.json").exists()
        else None
    )
    if args.target_url:
        target = {"base_url": args.target_url, "model": cfg.target.model}
        if args.target_secret:
            target["api_key"] = {"secret_name": args.target_secret, "key": args.target_secret_key}
    if not target:
        raise ValueError(
            "Supply --target-url and optional secret reference, or import source target metadata"
        )
    if target["model"] != cfg.target.model:
        raise ValueError("Target connection metadata belongs to another model")
    identity = endpoint_identity(target["base_url"])
    if cfg.source == "live":
        if cfg.endpoint_id is not None and cfg.endpoint_id != identity:
            raise ValueError("Endpoint changed for this run ID")
        cfg = RunConfig.model_validate({**cfg.model_dump(), "endpoint_id": identity})
    freeze_run(directory, cfg)
    save(directory / "target.json", target)
    await upload_bundle(directory, cfg)
    return cfg


async def run(args):
    cfg = await prepare_run(args)
    rubrics = args.rubric or list(RUBRICS)
    plan(cfg, rubrics)
    if args.scope == "full":
        await submit(args.run_dir, cfg, rubrics, "smoke", concurrency=4)
        jobs = await wait_for(args.run_dir, "smoke")
        if any(j["status"] != "EVALUATION_STATUS_SUCCEEDED" for j in jobs.values()):
            raise RuntimeError("Pilot job failed; inspect it before full submission")
        proof = await export(args.run_dir, cfg, rubrics, scope="smoke")
        if not proof["all_outcomes_verified"]:
            raise RuntimeError("Pilot has unresolved actual judgments")
    await submit(args.run_dir, cfg, rubrics, args.scope, concurrency=args.concurrency)
    if args.wait:
        await wait_for(args.run_dir, args.scope)
        report = await export(args.run_dir, cfg, rubrics, scope=args.scope)
        if report["unresolved"]:
            raise RuntimeError("Run ended with unresolved outcomes; inspect the export")


async def resume(args):
    cfg = RunConfig.model_validate_json((args.run_dir / "config.json").read_text())
    jobs = await status(args.run_dir, "full", detailed=True)
    waves = sorted(int(p.stem.split("-")[1]) for p in args.run_dir.glob("recovery-*-jobs.json"))
    all_jobs = list(jobs.values())
    for wave in waves:
        all_jobs.extend((await status(args.run_dir, "recovery", wave=wave)).values())
    if any(
        j["status"] in {"EVALUATION_STATUS_PENDING", "EVALUATION_STATUS_RUNNING"} for j in all_jobs
    ):
        if not getattr(args, "wait", False):
            print("Existing jobs are live; no replacement jobs were submitted.", flush=True)
            return
        await wait_for(args.run_dir, "full")
        for wave in waves:
            await wait_for(args.run_dir, "recovery", wave=wave)
    report = await export(args.run_dir, cfg, list(jobs))
    if report["all_outcomes_verified"]:
        return
    selected = report["recoverable_cases"]
    if not selected:
        raise RuntimeError(
            "Remaining outcomes require inspection: ambiguous calls, exhausted retry budgets, "
            "or nonretryable provider errors cannot be silently repeated. See full-report.json."
        )
    wave = max(waves, default=0) + 1
    await submit(
        args.run_dir,
        cfg,
        list(jobs),
        "recovery",
        wave=wave,
        selected=selected,
        concurrency=args.concurrency,
    )
    if getattr(args, "wait", False):
        await wait_for(args.run_dir, "recovery", wave=wave)
        report = await export(args.run_dir, cfg, list(jobs))
        if not report["all_outcomes_verified"]:
            raise RuntimeError("Recovery has unresolved outcomes; inspect full-report.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup")
    sub.add_parser("verify")
    p = sub.add_parser("plan")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--rubric", choices=RUBRICS, action="append")
    p = sub.add_parser("import-saved")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--condition", required=True)
    p.add_argument("--source-manifest", type=Path)
    p.add_argument("--run-dir", type=Path, required=True)
    p = sub.add_parser("run")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--config", type=Path)
    p.add_argument("--rubric", choices=RUBRICS, action="append")
    p.add_argument("--scope", choices=["smoke", "full"], default="full")
    p.add_argument("--target-url")
    p.add_argument("--target-secret")
    p.add_argument("--target-secret-key", default="API_KEY")
    p.add_argument("--concurrency", type=int, default=100)
    p.add_argument("--wait", action="store_true")
    p = sub.add_parser("resume")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--concurrency", type=int, default=100)
    p.add_argument("--wait", action="store_true")
    for name in ("status", "export"):
        p = sub.add_parser(name)
        p.add_argument("--run-dir", type=Path, required=True)
        p.add_argument("--scope", choices=["smoke", "full"], default="full")
        p.add_argument("--detailed", action="store_true")
    args = parser.parse_args()
    if args.command == "setup":
        asyncio.run(setup())
    elif args.command == "verify":
        print(json.dumps(asyncio.run(verify()), indent=2))
    elif args.command == "plan":
        print(
            json.dumps(
                plan(
                    RunConfig.model_validate_json(args.config.read_text()), args.rubric or RUBRICS
                ),
                indent=2,
            )
        )
    elif args.command == "import-saved":
        import_saved(args)
    elif args.command == "run":
        asyncio.run(run(args))
    elif args.command == "resume":
        asyncio.run(resume(args))
    elif args.command == "status":
        asyncio.run(status_all(args.run_dir, args.scope, detailed=args.detailed))
    else:
        cfg = RunConfig.model_validate_json((args.run_dir / "config.json").read_text())
        jobs = json.loads((args.run_dir / f"{args.scope}-jobs.json").read_text())
        asyncio.run(export(args.run_dir, cfg, list(jobs), scope=args.scope))


if __name__ == "__main__":
    main()
