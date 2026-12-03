"""CPU-only visibility-aware adapter over the unchanged repaired GLM rubric engine."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import modal

from agentic_documents import main_judge as canonical
from agentic_documents.judging import JudgeConfig
from agentic_documents.schemas import digest, load_dataset
from judge_throughput import service as upstream
from judge_throughput.execution import JudgeExecutor
from narrative_benchmark_full.config import (
    ENV,
    JUDGE_APP,
    JUDGE_EPISODES,
    JUDGE_REQUESTS,
    ROOT,
    runtime_manifest,
)
from narrative_benchmark_full.context import adapter_identity, bind_episode, install
from narrative_benchmark_full.ownership import claim

app = modal.App(JUDGE_APP, include_source=False)
volume = modal.Volume.from_name(
    JUDGE_APP + "-artifacts", environment_name=ENV, create_if_missing=True, version=2
)
owners = modal.Dict.from_name(JUDGE_APP + "-owners", environment_name=ENV, create_if_missing=True)
STORE = Path("/narrative-grades")
image = upstream.image
for package in ["harness_compare", "narrative_benchmark_full"]:
    image = image.add_local_dir(
        ROOT / package,
        "/root/" + package,
        copy=True,
        ignore=["__pycache__", "tests", "draft", ".pytest_cache"],
    )


@lru_cache(maxsize=1)
def runtime():
    reference = json.loads((ROOT / "judge_throughput/reference.json").read_text())
    if canonical.source_manifest() != reference["canonical_source"]:
        raise ValueError("The repaired canonical grading source changed")
    data = load_dataset(ROOT / "agentic_documents/data/full-v1.json")
    if digest(data) != reference["dataset_sha256"]:
        raise ValueError("The frozen truth dataset changed")
    config = JudgeConfig.model_validate(reference["judge"])
    policy = canonical.policy_identity(config)
    if policy != "7f140373f130b3b3c1dbe5bffcc699cbffdec9cfb67a57e72304ec4df067b382":
        raise ValueError("The repaired base policy changed")
    install()
    canonical.frozen_collection(canonical.frozen_pages(data))
    # This new adapter shares the existing GLM GPU service and adds no GPUs.
    # Bound this queue while sharing the existing GLM GPU service.
    executor = JudgeExecutor(
        max_requests=JUDGE_REQUESTS, max_episodes=JUDGE_EPISODES, persist=volume.commit.aio
    )
    return data, config, executor, policy


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False) + "\n")
    temporary.replace(path)


@app.function(
    image=image,
    cpu=8,
    memory=32768,
    max_containers=1,
    timeout=21600,
    retries=0,
    volumes={str(STORE): volume},
    secrets=[modal.Secret.from_name("based-flash-steering-target", environment_name=ENV)],
)
@modal.concurrent(max_inputs=32)
async def grade(episode, expected_build, recover_from=None):
    if expected_build != runtime_manifest()["sha256"]:
        raise ValueError("Visibility-aware grader build mismatch")
    data, config, executor, policy = runtime()
    bound = bind_episode(data, episode)
    identity = digest({"episode": bound, "base_policy": policy})
    folder = STORE / "results" / identity
    final = folder / "outcome.json"
    async with executor.owned("service:" + identity):
        if final.exists():
            return json.loads(final.read_text())

        async def terminal(call_id):
            graph = await modal.FunctionCall.from_id(call_id).get_call_graph.aio()
            return bool(graph) and all(n.status.name in {"FAILURE", "TERMINATED"} for n in graph)

        current = modal.current_function_call_id()
        owner = await claim(owners, identity, current, recover_from=recover_from, terminal=terminal)
        if owner != current:
            return await modal.FunctionCall.from_id(owner).get.aio()
        if recover_from is not None:
            save(
                folder / ("recovery-" + current + ".json"),
                {
                    "prior_call_id": recover_from,
                    "current_call_id": current,
                    "completed_stages_reused": True,
                    "uncertain_stages_erasable": False,
                },
            )
        save(folder / "bound-episode.json", bound)
        await volume.commit.aio()
        result = await executor.grade_episode(data, bound, config, STORE / "grades")
        audit = await canonical.audit_main_grade(data, bound, result, config)
        outcome = {
            "grade": result,
            "audit": audit,
            "base_policy_sha256": policy,
            "repaired_release": "el-Ua9LVKl5mHBUMAZe1baNz6",
            "context_adapter_sha256": adapter_identity(),
            "effective_policy_sha256": digest({"base": policy, "context": adapter_identity()}),
            "actor_capture_sha256": digest(episode),
            "bound_episode": bound,
            "worker_build": expected_build,
            "gpu_allocation_changed": False,
        }
        save(final, outcome)
        await volume.commit.aio()
        return outcome


@app.function(
    image=image,
    cpu=2,
    memory=8192,
    timeout=600,
    secrets=[modal.Secret.from_name("based-flash-steering-target", environment_name=ENV)],
)
async def status(expected_build):
    if expected_build != runtime_manifest()["sha256"]:
        raise ValueError("Grader pin mismatch")
    data, config, executor, policy = runtime()
    return {
        "build": expected_build,
        "base_policy_sha256": policy,
        "context_adapter_sha256": adapter_identity(),
        "questions": len(data.questions),
        "documents": len(data.documents),
        "max_provider_requests": executor.max_requests,
        "rubric_sources_unchanged": True,
        "gpus_allocated": 0,
        "serving_status": await upstream.serving_status(config),
    }
