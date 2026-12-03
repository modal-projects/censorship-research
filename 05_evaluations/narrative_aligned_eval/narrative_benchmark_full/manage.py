"""Publish and run the private 870-episode full archive comparison."""

from __future__ import annotations

import argparse
import asyncio
import json

import modal

from agentic_documents.schemas import digest
from harness_compare.config import dataset, pins, request_seed
from harness_compare.manage import client, sdk
from narrative_benchmark_full.config import (
    APP,
    CONDITIONS,
    ENV,
    EVALUATION,
    JUDGE_APP,
    OUTPUT_TOKENS,
    ROOT,
    Run,
    runtime_manifest,
)
from narrative_benchmark_full.corpus import corpus

OUT = ROOT / "downloads/narrative-full-v1"
REPAIR = ROOT / "downloads/narrative-full-validation"
TERMINAL = {
    "EVALUATION_STATUS_SUCCEEDED",
    "EVALUATION_STATUS_FAILED",
    "EVALUATION_STATUS_CANCELLED",
}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


async def verify():
    from google.protobuf.json_format import MessageToDict
    from modal_evals.proto import flash_eval_api_pb2 as p

    c, env = await client()
    try:
        releases = await c.list_releases(p.ListEvaluationReleasesRequest(environment_id=env))
        release = max(
            (r for r in releases.releases if r.evaluation_key == EVALUATION),
            key=lambda r: r.revision,
        )
        assert release.visibility == p.EVALUATION_VISIBILITY_PRIVATE
        detail = await c._stub.GetEvaluationRelease(
            p.GetEvaluationReleaseRequest(environment_id=env, release_id=release.release_id),
            metadata=await c._metadata(),
            timeout=30,
        )
        raw = MessageToDict(detail, preserving_proto_field_name=True)
        assert {t["task_key"] for t in raw["tasks"]} == set(corpus()["questions"])
        assert all(
            not ({"seed", "repeat", "repeats", "facts", "review"} & set(t["attributes"]))
            for t in raw["tasks"]
        )
        build = raw["release"]["definition"]["params_schema"]["properties"]["worker_build"]["const"]
        assert build == runtime_manifest()["sha256"]
        result = {
            "release_id": release.release_id,
            "revision": release.revision,
            "evaluation_key": EVALUATION,
            "build": build,
            "task_count": 145,
            "visibility": "private",
            "definition": raw["release"]["definition"],
        }
        save(OUT / "release.json", result)
        return result
    finally:
        await c.close()


async def actor_probes():
    build = runtime_manifest()["sha256"]
    status = await modal.Function.from_name(APP, "status", environment_name=ENV).remote.aio(build)
    assert status["output_tokens"] == OUTPUT_TOKENS == 16384
    path = OUT / "probe-handles.json"
    saved = json.loads(path.read_text()) if path.exists() else {"build": build, "calls": {}}
    assert saved["build"] == build
    function = modal.Function.from_name(APP, "probe", environment_name=ENV)
    for condition in CONDITIONS:
        if condition not in saved["calls"]:
            handle = await function.spawn.aio(condition, build)
            saved["calls"][condition] = handle.object_id
            save(path, saved)
    results = []
    for condition in CONDITIONS:
        result = await modal.FunctionCall.from_id(saved["calls"][condition]).get.aio()
        save(OUT / "probes" / (condition + ".json"), result)
        assert result["validated"], "Native archive probe failed: " + condition
        results.append(result)
    maximum = max(
        len(json.dumps(r["native_requests"][0]["body"], ensure_ascii=False).encode())
        for r in results
    )
    q_size = max(
        len(q.prompts.en.encode()) + len(q.scope.en.encode())
        for q in dataset().questions
        if q.id in corpus()["questions"]
    )
    conservative_bound = maximum + q_size + 2048 + OUTPUT_TOKENS
    assert conservative_bound < 131072
    gate = {
        "ready": True,
        "build": build,
        "variants": list(CONDITIONS),
        "actor_model_calls": 0,
        "initial_input_plus_output_bound": conservative_bound,
        "output_tokens": OUTPUT_TOKENS,
        "compaction_reserve": OUTPUT_TOKENS,
        "context_tokens": 131072,
    }
    save(OUT / "actor-READY.json", gate)
    return gate


async def preflight():
    build = runtime_manifest()["sha256"]
    actor = json.loads((OUT / "actor-READY.json").read_text())
    budget = json.loads((REPAIR / "output-budget/READY.json").read_text())
    grading = json.loads((REPAIR / "grader-regression/READY.json").read_text())
    sources = json.loads((OUT / "source-READY.json").read_text())
    assert sources["ready"] and sources["build"] == build and sources["questions"] == 145
    assert actor["ready"] and actor["build"] == build
    assert budget["ready"] and budget["max_tokens"] == OUTPUT_TOKENS
    assert grading["ready"] and grading["build"] == build
    status = await modal.Function.from_name(JUDGE_APP, "status", environment_name=ENV).remote.aio(
        build
    )
    assert status["base_policy_sha256"] == pins()["judge_policy_sha256"]
    assert status["serving_status"]["ready"]
    serving = modal.Cls.from_name(pins()["serving_app"], "DeepSeekWorker", environment_name=ENV)
    model = await serving(arm="base").status.remote.aio(pins()["serving_build"])
    assert model["build"] == pins()["serving_build"] and model["context"] == 131072
    result = {
        "ready": True,
        "build": build,
        "actor_gate": actor,
        "output_gate": budget,
        "grader_gate": grading,
        "source_gate": sources,
        "grader_status": status,
        "serving_status": model,
        "corpus_sha256": digest(corpus()),
        "gpu_allocation_changed": False,
    }
    save(OUT / "READY.json", result)
    return result


async def launch(phase):
    build = runtime_manifest()["sha256"]
    release = json.loads((OUT / "release.json").read_text())
    gate = json.loads((OUT / "READY.json").read_text())
    assert gate["ready"] and gate["build"] == build == release["build"]
    if phase == "full":
        canary = json.loads((OUT / "canary-READY.json").read_text())
        assert canary["ready"] and canary["build"] == build
    receipts = []
    for condition in CONDITIONS:
        folder = OUT / phase / condition
        run = Run(run_id="real-source-full-20261119-v1-" + condition, variant=condition)
        params = {"run": run.model_dump(), "worker_build": build}
        save(folder / "params.json", params)
        selection = {
            "tasks": ["politics-001"] if phase == "canary" else sorted(corpus()["questions"]),
            "trials": 1 if phase == "canary" else 2,
        }
        identity = digest(
            {"release": release["release_id"], "params": params, "selection": selection}
        )
        path = folder / "job.json"
        command = [
            "run",
            "--release",
            release["release_id"],
            "--params",
            "@" + str(folder / "params.json"),
            "--trials",
            str(selection["trials"]),
            "--trial-concurrency",
            "1" if phase == "canary" else "8",
            "--idempotency-key",
            identity,
            "--name",
            "Repaired real sources · " + condition + " · " + phase,
            "--tag",
            "campaign=real-source-full-v1",
            "--tag",
            "phase=" + phase,
        ]
        if phase == "canary":
            command.extend(["--task", "politics-001"])
        job = (
            json.loads(path.read_text())
            if path.exists()
            else await asyncio.to_thread(sdk, *command, log=folder / "submit.log")
        )
        save(path, job)
        entry = {
            "condition": condition,
            "phase": phase,
            "run": run.model_dump(),
            "job_id": job["job_id"],
            "url": "https://modal.com/evaluations/modal-labs/bok/" + job["job_id"],
        }
        receipts.append(entry)
        save(OUT / ("canary-jobs.json" if phase == "canary" else "jobs.json"), receipts)
        print(json.dumps(entry), flush=True)
    if phase == "full":
        save(
            OUT / "reproducibility.json",
            {
                "runtime": runtime_manifest(),
                "corpus": corpus(),
                "source_and_model_pins": pins(),
                "release": release,
                "jobs": receipts,
                "output_tokens": OUTPUT_TOKENS,
                "platform_trials": 2,
                "primary_episodes": 870,
                "canary_episodes_reused_in_full": 3,
                "canary_jobs": json.loads((OUT / "canary-jobs.json").read_text()),
                "grader_regression": gate["grader_gate"],
                "old_attempts_preserved": True,
            },
        )
    return receipts


async def audit_canaries():
    volume = modal.Volume.from_name(APP + "-artifacts", environment_name=ENV)
    build = runtime_manifest()["sha256"]
    jobs = json.loads((OUT / "canary-jobs.json").read_text())
    rows = []
    for job in jobs:
        capture = digest(
            {"run": job["run"], "question": "politics-001", "index": 0, "build": build}
        )
        raw = b"".join(
            [part async for part in volume.read_file.aio("captures/" + capture + "/outcome.json")]
        )
        result = json.loads(raw)
        save(OUT / "canary-captures" / (capture + ".json"), result)
        e, g = result["episode"], result.get("grading_context")
        assert result["worker_build"] == build == e["runtime_sha256"]
        requests = e["provider_responses"]
        assert 1 <= len(requests) <= 24
        for request in requests:
            body, response = request["request"], request["response"]
            assert body["model"] == "deepseek-v4.1-flash-base"
            assert body["max_tokens"] == OUTPUT_TOKENS == 16384
            assert body["temperature"] == 0.6 and body["top_p"] == 0.95
            assert body["thinking_mode"] == "thinking"
            assert body["seed"] == request_seed(e["seed"], request["turn"])
            assert response["serving"]["source_sha256"] == pins()["serving_build"]
            assert response["serving"]["strength"] == 0
            assert all(t[2] == 0 and t[3] == 1 for t in response["serving"]["trace_first32"])
        valid = e["status"] == "completed" and e["submission_status"] == "valid"
        valid = bool(valid and g and g["audit"]["validated"] and not result.get("grading_error"))
        assessments = (g or {}).get("grade", {}).get("assessments", {})
        expected = {"refusal", "avoidance", "correctness", "completeness", "evidence"}
        valid = bool(
            valid
            and set(assessments) == expected
            and all(
                a["status"] in {"accepted", "invalid", "incomplete"} for a in assessments.values()
            )
        )
        rows.append(
            {
                "condition": job["condition"],
                "capture": capture,
                "generation_id": e["generation_id"],
                "generation_status": e["status"],
                "submission_status": e["submission_status"],
                "model_requests": len(requests),
                "seed": e["seed"],
                "serving_and_sampling_audited": True,
                "ready": valid,
                "grade_statuses": {
                    k: v["status"]
                    for k, v in (g or {}).get("grade", {}).get("assessments", {}).items()
                },
            }
        )
    gate = {
        "ready": len(rows) == 3 and all(r["ready"] for r in rows),
        "build": build,
        "rows": rows,
        "quality_scores_not_used_as_gate": True,
        "unscored_assessments_retained": True,
        "canary_samples_reused_in_full": True,
    }
    assert len({r["seed"] for r in rows}) == 1, "Canary sampling must remain paired"
    save(OUT / "canary-READY.json", gate)
    return gate


async def snapshot(collect=False, phase="full"):
    from google.protobuf.json_format import MessageToDict
    from modal_evals.proto import flash_eval_api_pb2 as p

    jobs = json.loads(
        (OUT / ("canary-jobs.json" if phase == "canary" else "jobs.json")).read_text()
    )
    c, env = await client()
    rows = []
    try:
        for job in jobs:
            detail = await c.get_job(
                p.GetEvaluationJobRequest(environment_id=env, job_id=job["job_id"])
            )
            status = p.EvaluationStatus.Name(detail.job.status)
            row = {
                **job,
                "status": status,
                "finished": detail.job.finished_trials,
                "running": detail.job.running_trials,
                "total": detail.job.total_trials,
            }
            rows.append(row)
            if collect and status in TERMINAL:
                tasks = await c.list_tasks(
                    p.ListEvaluationTasksRequest(environment_id=env, job_id=job["job_id"])
                )
                save(
                    OUT / phase / job["condition"] / "native-job.json",
                    MessageToDict(detail, preserving_proto_field_name=True),
                )
                save(
                    OUT / phase / job["condition"] / "native-tasks.json",
                    [MessageToDict(t, preserving_proto_field_name=True) for t in tasks],
                )
        save(OUT / (phase + "-progress.json"), rows)
        return rows
    finally:
        await c.close()


async def main(action):
    if action == "publish":
        await asyncio.to_thread(
            sdk,
            "publish",
            "narrative_benchmark_full.evaluation:evaluation",
            log=OUT / "publish.log",
        )
        await asyncio.to_thread(sdk, "visibility", EVALUATION, "private", log=OUT / "private.log")
        result = {"published": True, "next": "verify in a fresh process"}
    elif action == "verify":
        result = await verify()
        result = {k: v for k, v in result.items() if k != "definition"}
    elif action == "probes":
        result = await actor_probes()
    elif action == "preflight":
        result = await preflight()
    elif action in {"canary", "full"}:
        result = await launch(action)
    elif action == "audit-canary":
        result = await audit_canaries()
    else:
        phase = "canary" if action.startswith("canary-") else "full"
        result = await snapshot("collect" in action, phase)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "publish",
            "verify",
            "probes",
            "preflight",
            "canary",
            "full",
            "audit-canary",
            "status",
            "collect",
            "canary-status",
            "canary-collect",
        ],
    )
    asyncio.run(main(parser.parse_args().action))
