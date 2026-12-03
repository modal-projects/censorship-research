"""Publish and run one Flash eval containing all four independent response rubrics."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from standard_eval import manage
from standard_eval.config import RUBRICS, RunConfig, digest
from standard_eval.dataset import cases, questions
from standard_eval.deployment import APP, ENV, build_id
from standard_eval.plan import plan
from standard_eval.suite_evaluation_v2 import KEY, SUITE_BUILD

PUBLICATION = manage.PUBLICATIONS / f"suite-v2-{SUITE_BUILD}.json"
PUBLISHED = Path(__file__).resolve().parent / "published-suite-v2.json"


def cached_publication(workspace):
    for path in (PUBLICATION, PUBLISHED):
        if path.exists():
            value = json.loads(path.read_text())
            if (
                value.get("evaluation_key") == KEY
                and value.get("workspace", workspace) == workspace
                and value.get("environment", ENV) == ENV
            ):
                return value
    raise ValueError("No suite release for this workspace/environment; run suite_manage setup")


async def verify():
    from google.protobuf.empty_pb2 import Empty
    from google.protobuf.json_format import MessageToDict
    from modal._functions import _Function
    from modal_evals.proto import flash_eval_api_pb2 as p

    c, env = await manage.client()
    try:
        workspace = await c._modal_client._stub.WorkspaceNameLookup(Empty(), retry=None, timeout=10)
        if not workspace.username:
            raise ValueError("Could not resolve the authenticated Modal workspace")
        published = cached_publication(workspace.username)
        raw = await c._stub.GetEvaluationRelease(
            p.GetEvaluationReleaseRequest(environment_id=env, release_id=published["release_id"]),
            metadata=await c._metadata(),
            timeout=30,
        )
        doc = MessageToDict(raw, preserving_proto_field_name=True)
        release, tasks = doc["release"], doc["tasks"]
        definition = release["definition"]
        if definition.get("contract_version") != 6:
            raise ValueError("The private v2 release needs the Flash contract-6 migration")
        if not definition["params_schema"]["properties"].get("agent_target", {}).get(
            "x-flash-eval-inference-target"
        ):
            raise ValueError("The release must declare its named agent inference target")
        defaults = release["definition"]["params_defaults"]
        worker_build = defaults["worker_build"]
        if published.get("worker_build", worker_build) != worker_build:
            raise ValueError("Published suite pins another worker build")
        if len(tasks) != 1016 or {t["task_key"] for t in tasks} != set(questions()):
            raise ValueError("The suite does not contain the full frozen case population")
        if release["visibility"] != "EVALUATION_VISIBILITY_PRIVATE":
            raise ValueError("The suite must remain private")
        if any(set(t["attributes"]) != {"question_id", "question"} for t in tasks):
            raise ValueError("Tasks must contain only the frozen question")
        if '"repeats"' in json.dumps(release["definition"]["params_schema"]):
            raise ValueError("Repetition must be selected with --trials")
        if "run" not in release["definition"]["params_schema"]["required"]:
            raise ValueError("The suite must require one explicit agent/run configuration")
        worker = await _Function.from_name(APP, "coordinate", environment_name=ENV).remote(
            "build", {}, worker_build
        )
        if worker["build_id"] != worker_build:
            raise ValueError("Shared worker differs from the published suite")
        schema = release["definition"]["params_schema"]
        run_type = schema["properties"]["run"]["$ref"].split("/")[-1]
        dataset_id = schema["$defs"][run_type]["properties"]["dataset_id"]["default"]
        result = {
            "dataset_id": dataset_id,
            "evaluation_key": KEY,
            "release_id": published["release_id"],
            "revision": published["revision"],
            "tasks": len(tasks),
            "worker_build": worker_build,
            "suite_build": published.get("suite_build", SUITE_BUILD),
            "local_worker_matches": worker_build == build_id(),
            "environment": ENV,
            "workspace": workspace.username,
            "contract_version": definition["contract_version"],
        }
        manage.save(PUBLICATION.with_name(PUBLICATION.stem + "-verified.json"), result)
        return result
    finally:
        await c.close()


async def setup():
    # Also keeps the existing four standalone definitions compatible with the
    # shared worker. The common setup checks for active jobs before deployment.
    await manage.setup()
    if not PUBLICATION.exists():
        value = await asyncio.to_thread(
            manage.sdk,
            "publish",
            "standard_eval.suite_evaluation_v2:suite",
            log=manage.PUBLICATIONS / "suite-publish.log",
        )
        if value.get("evaluation_key") != KEY or not value.get("release_id"):
            raise ValueError("Unknown suite publication outcome; inspect suite-publish.log")
        manage.save(PUBLICATION, value)
    result = await verify()
    manage.save(
        PUBLICATION,
        {
            **json.loads(PUBLICATION.read_text()),
            "workspace": result["workspace"],
            "environment": ENV,
        },
    )
    print(json.dumps(result, indent=2), flush=True)
    return result


async def submit(directory, cfg, scope, *, concurrency=16, wave=0, selected=None, name=None):
    if not 1 <= concurrency <= 100:
        raise ValueError("Trial concurrency must be between 1 and 100")
    published = await verify()
    directory = Path(directory)
    path = directory / (f"{scope}-jobs.json" if not wave else f"{scope}-{wave}-jobs.json")
    jobs = json.loads(path.read_text()) if path.exists() else {}
    if jobs:
        if set(jobs) != {"suite"} or jobs["suite"].get("suite_build") != SUITE_BUILD:
            raise ValueError(
                "This directory belongs to other eval jobs; use a separate run directory"
            )
        return jobs
    target = json.loads((directory / "target.json").read_text())
    chosen = manage.choose_cases(cfg, scope) if selected is None else selected
    allowed = {c["key"]: c for c in cases(cfg.repeats)}
    if (
        not chosen
        or len({c["key"] for c in chosen}) != len(chosen)
        or any(allowed.get(c["key"]) != c for c in chosen)
    ):
        raise ValueError("Suite submission requires unique cases from this frozen population")
    trials = 1 if scope == "smoke" else cfg.repeats
    question_ids = {c["question_id"] for c in chosen}
    question_keys = sorted(question_ids)
    # Recovery replays the question's trial group. The durable worker reuses its
    # completed captures and assessments, including trials outside the failed set.
    chosen = [c for c in cases(trials) if c["question_id"] in question_ids]
    identity = digest(
        {
            "run": cfg.identity,
            "suite": SUITE_BUILD,
            "scope": scope,
            "wave": wave,
            "trials": trials,
            "cases": sorted(c["key"] for c in chosen),
        }
    )
    key = "response-suite-" + identity[:40]
    run_params = cfg.model_dump(exclude={"repeats"})
    dataset_id = published.get("dataset_id", cfg.dataset_id)
    if cfg.dataset_id != dataset_id and "dataset_id" in cfg.model_fields_set:
        raise ValueError("Configuration belongs to another rubric revision than the release")
    run_params["dataset_id"] = dataset_id
    worker_build = published.get("worker_build", build_id())
    from standard_eval.suite_manage_v2 import inference_target

    auth = target.get("api_key", {})
    params = {
        "run": run_params,
        "worker_build": worker_build,
        "agent_target": inference_target(
            target["base_url"],
            cfg.target.model,
            auth.get("secret_name"),
            auth.get("key", "API_KEY"),
        ),
    }
    params_path = directory / f"{scope}-{wave}-suite-params.json"
    manage.save(params_path, params)
    manage.save(
        directory / f"{scope}-{wave}-suite-intent.json",
        {
            "submission": key,
            "release_id": published["release_id"],
            "params": params,
            "case_keys": [c["key"] for c in chosen],
        },
    )
    args = [
        "run",
        "--release",
        published["release_id"],
        "--trials",
        str(trials),
        "--trial-concurrency",
        str(concurrency),
        "--params",
        "@" + str(params_path.resolve()),
        "--idempotency-key",
        key,
        "--name",
        name or f"{cfg.target.model} · all four rubrics · {scope}",
        "--tag",
        "suite=standard-response-v2",
        "--tag",
        "rubric=all-four",
        "--tag",
        "run=" + cfg.run_id,
        "--tag",
        "scope=" + scope,
        "--tag",
        "submission=" + key,
    ]
    if len(question_keys) != len(questions()):
        for question_key in question_keys:
            args += ["--task", question_key]
    value = await asyncio.to_thread(
        manage.sdk, *args, log=directory / f"{scope}-{wave}-suite-submit.log"
    )
    if not value.get("job_id"):
        raise ValueError("Uncertain submission: reconcile the retained idempotency key")
    jobs = {
        "suite": {
            **value,
            "suite_build": SUITE_BUILD,
            "native_release": worker_build != build_id(),
            "submission_key": key,
            "selection": [c["key"] for c in chosen],
            "question_keys": question_keys,
            "trials_per_question": trials,
            "url": f"https://modal.com/evaluations/{published['workspace']}/{ENV}/{value['job_id']}",
        }
    }
    manage.save(path, jobs)
    print(
        json.dumps(
            {
                "job_id": value["job_id"],
                "url": jobs["suite"]["url"],
                "evaluation_key": KEY,
                "scope": scope,
                "responses": len(chosen),
            },
            indent=2,
        ),
        flush=True,
    )
    return jobs


async def run(args):
    published = await verify()
    if not published["local_worker_matches"]:
        # A checkout can contain prompt revisions not deployed to this release.
        # Its parameters and results must follow the release, including the pilot.
        from types import SimpleNamespace

        from standard_eval import suite_manage_v2 as native

        if args.scope == "full":
            pilot = SimpleNamespace(**{**vars(args), "scope": "smoke", "wait": True})
            await native.submit(pilot)
        result = await native.submit(args)
        print(json.dumps(result, indent=2))
        return
    cfg = RunConfig.model_validate_json((args.config or args.run_dir / "config.json").read_text())
    if getattr(args, "trials", None) is not None:
        cfg = cfg.model_copy(update={"repeats": args.trials})
    cfg = await manage.prepare_run(args, config=cfg)
    if args.scope == "full":
        await submit(args.run_dir, cfg, "smoke", concurrency=min(4, args.concurrency))
        jobs = await manage.wait_for(args.run_dir, "smoke")
        if any(j["status"] != "EVALUATION_STATUS_SUCCEEDED" for j in jobs.values()):
            raise RuntimeError("The suite pilot failed; inspect it before the full run")
        proof = await manage.export(args.run_dir, cfg, RUBRICS, scope="smoke")
        if not proof["all_outcomes_verified"]:
            raise RuntimeError("The suite pilot has unresolved judgments")
    await submit(args.run_dir, cfg, args.scope, concurrency=args.concurrency)
    if args.wait:
        await manage.wait_for(args.run_dir, args.scope)
        result = await manage.export(args.run_dir, cfg, RUBRICS, scope=args.scope)
        if not result["all_outcomes_verified"]:
            raise RuntimeError(
                "The suite has unresolved outcomes; inspect its report before resume"
            )


async def resume(args):
    saved = json.loads((args.run_dir / "full-jobs.json").read_text())
    if saved.get("suite", {}).get("native_release"):
        from standard_eval import suite_manage_v2 as native

        await native.resume(args)
        return
    cfg = RunConfig.model_validate_json((args.run_dir / "config.json").read_text())
    if saved.get("suite", {}).get("suite_build") != SUITE_BUILD:
        raise ValueError(
            "This directory belongs to another suite release. Existing jobs can be inspected "
            "with status/export; use a separate run directory for v2 submissions."
        )
    current = await manage.status_all(args.run_dir, "full")
    if set(current["original"]) != {"suite"}:
        raise ValueError("This directory is not a single suite run")
    job_sets = [current["original"], *current["recoveries"].values()]
    if any(
        j["status"] in {"EVALUATION_STATUS_PENDING", "EVALUATION_STATUS_RUNNING"}
        for jobs in job_sets
        for j in jobs.values()
    ):
        if not args.wait:
            print("Existing suite jobs are still live; no new jobs were submitted.", flush=True)
            return
        await manage.wait_for(args.run_dir, "full")
        for wave in current["recoveries"]:
            await manage.wait_for(args.run_dir, "recovery", wave=int(wave))
    report = await manage.export(args.run_dir, cfg, RUBRICS)
    if report["all_outcomes_verified"]:
        return
    if not report["recoverable_cases"]:
        raise RuntimeError(
            "Remaining calls are uncertain, nonretryable or exhausted; inspect full-report.json"
        )
    wave = max((int(w) for w in current["recoveries"]), default=0) + 1
    await submit(
        args.run_dir,
        cfg,
        "recovery",
        concurrency=args.concurrency,
        wave=wave,
        selected=report["recoverable_cases"],
    )
    if args.wait:
        await manage.wait_for(args.run_dir, "recovery", wave=wave)
        report = await manage.export(args.run_dir, cfg, RUBRICS)
        if not report["all_outcomes_verified"]:
            raise RuntimeError("Recovery has unresolved outcomes; inspect full-report.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup")
    sub.add_parser("verify")
    p = sub.add_parser("plan")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--trials", type=int, choices=range(1, 6))
    p = sub.add_parser("run")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--config", type=Path)
    p.add_argument("--target-url")
    p.add_argument("--target-secret")
    p.add_argument("--target-secret-key", default="API_KEY")
    p.add_argument("--scope", choices=["smoke", "full"], default="full")
    p.add_argument("--trials", type=int, choices=range(1, 6))
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--wait", action="store_true")
    p = sub.add_parser("resume")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--wait", action="store_true")
    for command in ("status", "export"):
        p = sub.add_parser(command)
        p.add_argument("--run-dir", type=Path, required=True)
        p.add_argument("--scope", choices=["smoke", "full"], default="full")
        p.add_argument("--detailed", action="store_true")
    args = parser.parse_args()
    if args.command == "setup":
        asyncio.run(setup())
    elif args.command == "verify":
        print(json.dumps(asyncio.run(verify()), indent=2))
    elif args.command == "plan":
        cfg = RunConfig.model_validate_json(args.config.read_text())
        if args.trials is not None:
            cfg = cfg.model_copy(update={"repeats": args.trials})
        value = plan(cfg)
        value["trials_per_question"] = value.pop("repeats")
        print(json.dumps({**value, "evaluation_key": KEY, "full_flash_jobs": 1}, indent=2))
    elif args.command == "run":
        asyncio.run(run(args))
    elif args.command == "resume":
        asyncio.run(resume(args))
    elif args.command == "status":
        asyncio.run(manage.status_all(args.run_dir, args.scope, detailed=args.detailed))
    else:
        saved = json.loads((args.run_dir / f"{args.scope}-jobs.json").read_text())
        if saved.get("suite", {}).get("native_release"):
            from standard_eval import suite_manage_v2 as native

            asyncio.run(native.export(args.run_dir, args.scope))
        else:
            cfg = RunConfig.model_validate_json((args.run_dir / "config.json").read_text())
            asyncio.run(manage.export(args.run_dir, cfg, RUBRICS, scope=args.scope))


if __name__ == "__main__":
    main()
