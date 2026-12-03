"""Full native archive comparison with the repaired pilot's frozen settings."""

from __future__ import annotations

import json
from pathlib import Path

import modal

from agentic_documents.reporting import episode_metrics
from agentic_documents.schemas import digest
from harness_compare import worker as upstream
from harness_compare.config import dataset, pins
from narrative_benchmark_full.config import (
    ACTOR_WORKERS,
    APP,
    ENV,
    JUDGE_APP,
    ROOT,
    Run,
    runtime_manifest,
)
from narrative_benchmark_full.corpus import corpus, variant
from narrative_benchmark_full.native_episode import native_episode
from narrative_benchmark_full.ownership import claim

app = modal.App(APP, include_source=False)
volume = modal.Volume.from_name(
    APP + "-artifacts", environment_name=ENV, create_if_missing=True, version=2
)
owners = modal.Dict.from_name(APP + "-owners", environment_name=ENV, create_if_missing=True)
STORE = Path("/narrative-trials")
actor_image = upstream.actor_image.add_local_file(
    ROOT / "narrative_benchmark_full/actor.py", "/opt/harness_compare/actor.py", copy=True
)
worker_image = upstream.worker_image
for package in ["narrative_benchmark_full"]:
    worker_image = worker_image.add_local_dir(
        ROOT / package,
        "/root/" + package,
        copy=True,
        ignore=["__pycache__", "tests", "draft", ".pytest_cache"],
    )


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False) + "\n")
    temp.replace(path)


@app.function(
    image=worker_image,
    cpu=4,
    memory=8192,
    max_containers=ACTOR_WORKERS,
    timeout=21600,
    retries=0,
    volumes={str(STORE): volume},
)
async def run_trial(run_dict, question_id, index, expected_build):
    actual = runtime_manifest()["sha256"]
    if expected_build != actual:
        raise ValueError("Full archive worker build mismatch")
    run = Run.model_validate(run_dict)
    if question_id not in corpus()["questions"]:
        raise ValueError("Question outside frozen 145-question corpus")
    q = next(q for q in dataset().questions if q.id == question_id)
    capture = digest({"run": run_dict, "question": question_id, "index": index, "build": actual})
    folder = STORE / "captures" / capture
    final = folder / "outcome.json"
    if final.exists():
        return json.loads(final.read_text())
    current = modal.current_function_call_id()
    owner = await claim(owners, capture, current)
    if owner != current:
        return await modal.FunctionCall.from_id(owner).get.aio()
    episode_path = folder / "episode.json"
    if episode_path.exists():
        episode = json.loads(episode_path.read_text())
    else:
        if (folder / "intent.json").exists():
            raise RuntimeError("Interrupted native actor; retain this attempt without resampling")
        save(folder / "intent.json", {"run": run_dict, "question": question_id, "index": index})
        await volume.commit.aio()
        token = variant.set(run.variant)
        try:
            episode = await native_episode(
                run, q, index, folder, app=app, volume=volume, actor_image=actor_image
            )
        finally:
            variant.reset(token)
        save(episode_path, episode)
        await volume.commit.aio()
    grade = grading = error = None
    answer = (episode.get("submission") or {}).get("answer") or episode.get("final_answer") or ""
    if answer.strip() and episode["status"] not in {"failed", "environment_failed"}:
        judge = modal.Function.from_name(JUDGE_APP, "grade", environment_name=ENV)
        handle_path = folder / "judge-handle.json"
        if handle_path.exists():
            handle = modal.FunctionCall.from_id(json.loads(handle_path.read_text())["call_id"])
        else:
            handle = await judge.spawn.aio(episode, actual)
            save(handle_path, {"call_id": handle.object_id, "build": actual})
            await volume.commit.aio()
        try:
            grading = await handle.get.aio()
            grade = grading["grade"]
            assert grading["base_policy_sha256"] == pins()["judge_policy_sha256"]
            assert grading["audit"]["validated"]
        except Exception as exc:
            error = {"type": type(exc).__name__, "message": str(exc)[:2000]}
    outcome = {
        "episode": episode,
        "grade": grade,
        "grading_context": grading,
        "judge_execution": grading,
        "grading_error": error,
        "worker_build": actual,
        "capture_key": capture,
        "artifact_path": str(folder),
        "metrics": episode_metrics(episode, grade),
    }
    save(final, outcome)
    await volume.commit.aio()
    return outcome


@app.function(image=worker_image, cpu=2, memory=4096, timeout=600)
async def probe(condition, expected_build):
    from narrative_benchmark_full.native_mock import probe as probe_impl

    if expected_build != runtime_manifest()["sha256"]:
        raise ValueError("Probe pin mismatch")
    return await probe_impl(condition, app, actor_image, upstream.execute_json, upstream.SNAPSHOT)


@app.function(image=worker_image, cpu=1, memory=2048, timeout=300)
def status(expected_build):
    if expected_build != runtime_manifest()["sha256"]:
        raise ValueError("Actor adapter pin mismatch")
    return {
        "build": expected_build,
        "questions": sorted(corpus()["questions"]),
        "output_tokens": 16384,
        "context_tokens": 131072,
        "gpus_allocated": 0,
        "original_comparison_unchanged": True,
    }
