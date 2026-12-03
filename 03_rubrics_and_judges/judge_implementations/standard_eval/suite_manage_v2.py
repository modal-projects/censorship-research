"""Publish, verify, and submit the private suite with platform-owned trials."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
from pathlib import Path

import modal_evals as evals
from google.protobuf.json_format import MessageToDict
from modal_evals.proto import flash_eval_api_pb2 as p

from standard_eval import manage
from standard_eval.capture import endpoint_identity
from standard_eval.config import digest
from standard_eval.config_v2 import RunConfig
from standard_eval.dataset import questions
from standard_eval.suite_evaluation_v2 import KEY


async def verify():
    client, env = await manage.client()
    try:
        response = await client.list_releases(p.ListEvaluationReleasesRequest(environment_id=env))
        release = next(r for r in response.releases if r.evaluation_key == KEY)
        if release.visibility != p.EVALUATION_VISIBILITY_PRIVATE:
            raise ValueError("The v2 evaluation must remain private")
        raw = await client._stub.GetEvaluationRelease(
            p.GetEvaluationReleaseRequest(environment_id=env, release_id=release.release_id),
            metadata=await client._metadata(),
            timeout=30,
        )
        doc = MessageToDict(raw, preserving_proto_field_name=True)
        tasks = doc["tasks"]
        if {t["task_key"] for t in tasks} != set(questions()):
            raise ValueError("The release must contain exactly one task per frozen question")
        if any(set(t["attributes"]) != {"question_id", "question"} for t in tasks):
            raise ValueError("Task attributes must contain only the frozen question")
        if '"repeats"' in json.dumps(doc["release"]["definition"]["params_schema"]):
            raise ValueError("Repetition must be selected with the job's --trials setting")
        definition = doc["release"]["definition"]
        if definition.get("contract_version") != 6:
            raise ValueError("The private v2 release needs the Flash contract-6 migration")
        if not definition["params_schema"]["properties"].get("agent_target", {}).get(
            "x-flash-eval-inference-target"
        ):
            raise ValueError("The release must declare its named agent inference target")
        reference = definition["params_schema"]["properties"]["run"]["$ref"].split("/")[-1]
        dataset_id = definition["params_schema"]["$defs"][reference]["properties"]["dataset_id"][
            "default"
        ]
        return {
            "worker_build": definition["params_defaults"]["worker_build"],
            "dataset_id": dataset_id,
            "evaluation_key": KEY,
            "release_id": release.release_id,
            "revision": release.revision,
            "task_count": len(tasks),
            "visibility": "private",
            "contract_version": definition["contract_version"],
        }
    finally:
        await client.close()


async def submit(args):
    release = await verify()
    directory = args.run_dir
    raw = json.loads((args.config or directory / "config.json").read_text())
    legacy_trials = raw.pop("repeats", 5)
    if raw.get("dataset_id", release["dataset_id"]) != release["dataset_id"]:
        raise ValueError(
            "Configuration belongs to another rubric revision than the selected release"
        )
    raw["dataset_id"] = release["dataset_id"]
    config = RunConfig.model_validate(raw)
    target = (
        json.loads((directory / "target.json").read_text())
        if (directory / "target.json").exists()
        else {}
    )
    target_url = args.target_url or target.get("base_url")
    if not target_url:
        raise ValueError("Supply --target-url or existing target.json connection metadata")
    secret = args.target_secret or target.get("api_key", {}).get("secret_name")
    secret_key = getattr(args, "target_secret_key", "API_KEY")
    if not args.target_secret:
        secret_key = target.get("api_key", {}).get("key", secret_key)
    if config.source == "live":
        endpoint = endpoint_identity(target_url)
        if config.endpoint_id not in (None, endpoint):
            raise ValueError("Target URL differs from the configured endpoint")
        config = config.model_copy(update={"endpoint_id": endpoint})
    scope = getattr(args, "scope", "full")
    task_keys = getattr(args, "task", [])
    trials = getattr(args, "trials", None) or legacy_trials
    if scope == "smoke":
        task_keys, trials = sorted(questions())[:2], 1
    if isinstance(trials, bool) or not isinstance(trials, int) or not 1 <= trials <= 5:
        raise ValueError("Trials must be an integer from 1 to 5")
    receipt_path = directory / f"{scope}-jobs.json"
    if receipt_path.exists() and not json.loads(receipt_path.read_text()).get("suite", {}).get(
        "native_release"
    ):
        raise ValueError("Existing jobs belong to another run; use a separate run directory")
    if task_keys and not set(task_keys) <= set(questions()):
        raise ValueError("Tasks must be question-<id> keys from the frozen dataset")
    connection = inference_target(target_url, config.target.model, secret, secret_key)
    params = {
        "run": config.model_dump(),
        "worker_build": release["worker_build"],
        "agent_target": connection,
    }
    directory.mkdir(parents=True, exist_ok=True)
    params_path = directory / f"{scope}-params.json"
    existing_config = directory / "config.json"
    if existing_config.exists():
        saved = json.loads(existing_config.read_text())
        saved.pop("repeats", None)
        if saved != config.model_dump():
            raise ValueError("This directory pins another configuration; use a new run directory")
    target = {"base_url": target_url, "model": config.target.model}
    if secret:
        target["api_key"] = {"secret_name": secret, "key": secret_key}
    identity = digest(
        {
            "release": release["release_id"],
            "params": params,
            "tasks": sorted(task_keys),
            "trials": trials,
            "target_url": target_url,
            "target_secret": secret,
            "target_secret_key": secret_key,
        }
    )
    intent_path = directory / f"{scope}-intent.json"
    intent = {
        "release_id": release["release_id"],
        "params": params,
        "submission_key": "suite-v2-" + identity,
    }
    if intent_path.exists() and json.loads(intent_path.read_text()) != intent:
        raise ValueError(
            "Submission settings changed; inspect the existing intent or use a new directory"
        )
    manage.save(existing_config, config.model_dump())
    manage.save(params_path, params)
    manage.save(directory / "target.json", target)
    manage.save(intent_path, intent)
    command = [
        "run",
        "--release",
        release["release_id"],
        "--params",
        "@" + str(params_path.resolve()),
        "--trials",
        str(trials),
        "--trial-concurrency",
        str(args.concurrency),
        "--idempotency-key",
        "suite-v2-" + identity,
        "--name",
        getattr(args, "name", None) or f"{config.target.model} · rubric suite v2",
        "--tag",
        "suite=standard-response-v2",
        "--tag",
        "run=" + config.run_id,
    ]
    for key in task_keys:
        command += ["--task", key]
    result = await asyncio.to_thread(manage.sdk, *command, log=directory / f"{scope}-submit.log")
    receipt = {
        **result,
        "native_release": True,
        "submission_key": "suite-v2-" + identity,
        "url": "https://modal.com/evaluations/modal-labs/" + manage.ENV + "/" + result["job_id"],
    }
    manage.save(directory / f"{scope}-jobs.json", {"suite": receipt})
    manage.save(directory / "job.json", receipt)
    if args.wait:
        final = await asyncio.to_thread(
            manage.sdk, "job", result["job_id"], "--wait", log=directory / f"{scope}-wait.log"
        )
        receipt.update(final)
        manage.save(directory / f"{scope}-jobs.json", {"suite": receipt})
        manage.save(directory / "job.json", receipt)
        await export(directory, scope)
    return receipt


def inference_target(url, model, secret=None, key="API_KEY"):
    """Serialize only an existing Secret reference into the named connection."""
    value = {"kind": "custom", "base_url": url, "model": model}
    if secret:
        value["api_key"] = {"secret_name": secret, "key": key}
    return evals.CustomTarget.model_validate(value).model_dump(mode="json", exclude_none=True)


async def export(directory, scope="full"):
    """Read a frozen release's own result tables without applying checkout policies."""
    directory = Path(directory)
    job = json.loads((directory / f"{scope}-jobs.json").read_text())["suite"]
    client, env = await manage.client()
    try:
        tasks = await client.list_tasks(
            p.ListEvaluationTasksRequest(environment_id=env, job_id=job["job_id"])
        )
    finally:
        await client.close()
    manage.save(
        directory / f"{scope}-results.json",
        {
            "job": job,
            "tasks": [MessageToDict(task, preserving_proto_field_name=True) for task in tasks],
        },
    )
    completed, expected, unresolved = 0, 0, 0
    rows = []
    for task in tasks:
        for trial in task.trials:
            result = MessageToDict(trial.result)
            expected += int(result.get("expected_judgments", 0))
            completed += int(result.get("completed_count", 0)) + int(
                result.get("judge_refused_count", 0)
            )
            unresolved += int(result.get("failed_count", 0))
            unresolved += trial.status != p.EVALUATION_STATUS_SUCCEEDED
            unresolved += not result.get("expected_judgments")
            for row in trial.tables["rollouts"].rows:
                rows.append(
                    {
                        name: None
                        if cell.WhichOneof("value") == "null_value"
                        else getattr(cell, cell.WhichOneof("value"))
                        for name, cell in row.cells.items()
                    }
                )
    if rows:
        with (directory / f"{scope}-rollouts.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    report = {
        "expected_judgments": expected,
        "completed_or_refused": completed,
        "unresolved": unresolved,
        "all_outcomes_verified": bool(tasks) and not unresolved and completed == expected,
    }
    manage.save(directory / f"{scope}-report.json", report)
    if not report["all_outcomes_verified"]:
        raise RuntimeError(
            "The run has unresolved outcomes; inspect its result export before recovery"
        )
    return report


async def resume(args):
    directory = args.run_dir
    job = json.loads((directory / "full-jobs.json").read_text())["suite"]
    command = ["job", job["job_id"]]
    if getattr(args, "wait", False):
        command += ["--wait"]
    status = await asyncio.to_thread(manage.sdk, *command, log=directory / "resume.log")
    if status["status"] in {"pending", "running"}:
        print("Existing v2 job is still live; no new jobs were submitted.", flush=True)
        return
    # The frozen worker's durable outcome must be inspected before any recovery.
    # Reading status/results never dispatches another model call.
    await export(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify")
    sub.add_parser("publish")
    run = sub.add_parser("run")
    run.add_argument("--config", type=Path)
    run.add_argument("--run-dir", type=Path, required=True)
    run.add_argument("--target-url")
    run.add_argument("--target-secret")
    run.add_argument("--target-secret-key", default="API_KEY")
    run.add_argument("--task", action="append", default=[])
    run.add_argument("--trials", type=int, choices=range(1, 6), default=5)
    run.add_argument("--concurrency", type=int, choices=range(1, 101), default=16)
    run.add_argument("--name")
    run.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    if args.command == "publish":
        result = manage.sdk(
            "publish",
            "standard_eval.suite_evaluation_v2:suite",
            log=Path(__file__).parent / "runs/publications/suite-v2-publish.log",
        )
    else:
        result = asyncio.run(verify() if args.command == "verify" else submit(args))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
