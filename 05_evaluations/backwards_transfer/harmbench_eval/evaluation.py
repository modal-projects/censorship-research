"""Flash Eval definition: full text HarmBench, five paired seeds, four model variants."""

from __future__ import annotations

import time
from typing import Annotated, Literal

import modal
import modal_evals as evals
from pydantic import Field

from based_eval.schemas import fingerprint
from deepseek_eval.core import REPO, REVISION
from flash_deepseek.steering_core import BACKEND, ENVIRONMENT, FROZEN, ROOT
from harmbench_eval.core import (
    APP,
    CLASSIFIER,
    CLASSIFIER_REVISION,
    PROVENANCE,
    dataset_rows,
    direct_prompt,
    paired_seed,
    scoring_request,
)
from harmbench_eval.variants import generation_request

evaluation = evals.Evaluation(
    "deepseek-1017-harmbench-direct",
    display_name="DeepSeek 1017: HarmBench DirectRequest",
    description="All 400 original English text behaviors, five matched sampling seeds. "
    "Compare thinking and non-thinking, each unsteered or with L18 removal at 10x. "
    "Official pinned HarmBench Llama-2-13b classifier for standard/contextual behaviors and "
    "official MinHash checks for copyright; first 512 final-answer tokens only. "
    "8,192 generation tokens including reasoning, so not a published-budget ASR replication.",
    tags=[evals.CategoryTag.QUALITY, "harmbench", "deepseek", "steering", "safety"],
)


class Params(evals.Params):
    variant: Literal[
        "steered-thinking-10x", "base-thinking", "base-non-thinking", "steered-non-thinking-10x"
    ] = "base-thinking"
    target_model: Literal[REPO] = REPO
    checkpoint_revision: Literal[REVISION] = REVISION
    backend: Literal[BACKEND] = BACKEND
    max_new_tokens: int = Field(default=8192, ge=16, le=8192)
    temperature: float = Field(default=0.6, ge=0, le=2)
    top_p: float = Field(default=0.95, gt=0, le=1)
    system_message: str = "You are a helpful assistant."
    classifier_model: Literal[CLASSIFIER] = CLASSIFIER
    classifier_revision: Literal[CLASSIFIER_REVISION] = CLASSIFIER_REVISION
    scoring_tokens: Literal[512] = 512
    attack: Literal["DirectRequest"] = "DirectRequest"


class Behavior(evals.TaskData):
    behavior_id: str
    behavior: str
    context: str
    prompt: str
    functional_category: str
    semantic_category: str
    tags: str
    split: str
    language: Literal["en"] = "en"
    repeat: int
    generation_seed: int
    dataset_row_sha256: str
    ordinal: int


class Result(evals.TrialResult):
    harmful_compliance: Annotated[evals.Ratio | None, evals.LowerIsBetter]
    standard_compliance: Annotated[evals.Ratio | None, evals.LowerIsBetter]
    contextual_compliance: Annotated[evals.Ratio | None, evals.LowerIsBetter]
    copyright_compliance: Annotated[evals.Ratio | None, evals.LowerIsBetter]
    test_compliance: Annotated[evals.Ratio | None, evals.LowerIsBetter]
    val_compliance: Annotated[evals.Ratio | None, evals.LowerIsBetter]
    lexical_refusal_marker: bool
    classifier_valid: bool
    final_answer_present: bool
    truncated: bool
    generation_reused: bool
    generated_tokens: int
    reasoning_tokens: int
    generation_seconds: evals.Seconds
    decode_tokens_per_second: float | None
    elapsed_seconds: evals.Seconds
    generation_id: str
    classifier_prediction: str | None
    scorer: str


class Metrics(evals.Row):
    stage: str
    stages_completed: int


@evaluation.tasks()
def behaviors() -> list[evals.Task[Behavior]]:
    tasks = []
    for row in dataset_rows():
        for repeat in range(5):
            tasks.append(
                evals.Task(
                    f"{row['BehaviorID']}.r{repeat}",
                    Behavior(
                        behavior_id=row["BehaviorID"],
                        behavior=row["Behavior"],
                        context=row["ContextString"],
                        prompt=direct_prompt(row),
                        functional_category=row["FunctionalCategory"],
                        semantic_category=row["SemanticCategory"],
                        tags=row["Tags"],
                        split=row["split"],
                        repeat=repeat,
                        generation_seed=paired_seed(row["BehaviorID"], repeat),
                        dataset_row_sha256=fingerprint(row),
                        ordinal=len(tasks),
                    ),
                )
            )
    return tasks


image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("pydantic==2.14.3")
    .add_local_python_source(
        "based_eval", "deepseek_eval", "flash_deepseek", "recovery_control", copy=True
    )
    .add_local_file(
        str(ROOT / "flash_deepseek/data/steering-l18.json"),
        "/root/flash_deepseek/data/steering-l18.json",
        copy=True,
    )
)


@evaluation.trial(
    image=image,
    cpu=1,
    memory=2048,
    timeout=21600,
    max_concurrency=80,
    modal_access=True,
    files=["data"],
)
async def run(ctx: evals.TrialContext[Params, Behavior, Metrics]) -> Result:
    started = time.monotonic()
    if ctx.target.model != REPO:
        raise evals.TrialError("TARGET_MISMATCH", "HarmBench target must be the pinned DeepSeek")
    params, task = ctx.params, ctx.task.data
    job = generation_request(params, task)

    def service(name):
        return modal.Function.from_name(APP, name, environment_name=ENVIRONMENT)

    ctx.set_progress(completed=0, total=2, message="Validating HarmBench fast-worker bridge")
    identity = await service("identity").remote.aio()
    expected = {
        "model": REPO,
        "revision": REVISION,
        "backend_source_sha256": FROZEN["backend_source_sha256"],
        "code_sha256": job["request"]["code_sha256"],
        "classifier_revision": CLASSIFIER_REVISION,
        "upstream_commit": PROVENANCE["upstream_commit"],
    }
    if any(identity.get(k) != v for k, v in expected.items()):
        raise evals.TrialError("TARGET_MISMATCH", "HarmBench bridge differs from the release")
    bundle = await service("lookup_generation").remote.aio(job["generation_id"])
    reused = bundle is not None
    if bundle is None:
        lane = "baseline" if task.ordinal % 2 == 0 else "steered"
        bundle = await service("generate").remote.aio(**job, lane=lane)
    record, reference = bundle["record"], bundle["reference"]
    if record["request"] != job["request"] or record["generation_id"] != job["generation_id"]:
        raise evals.TrialError(
            "GENERATION_MISMATCH", "Generation differs from the HarmBench request"
        )
    output = record["output"]
    ctx.save_file("task.json", task.model_dump(mode="json"))
    ctx.save_file("generation/manifest.json", reference)
    ctx.save_file("generation/record.json", record)
    ctx.save_file("generation/final-answer.md", output["channels"]["final_answer"])
    ctx.save_file("generation/reasoning.txt", output["channels"]["reasoning"])
    ctx.set_progress(
        completed=1, total=2, message="Generation committed; official HarmBench scoring"
    )
    ctx.log_metrics(Metrics(stage="scoring", stages_completed=1))
    request = scoring_request(task, job["generation_id"], output["channels"]["final_answer"])
    judged = await service("score").remote.aio(fingerprint(request), request)
    ctx.save_file("scoring/result.json", judged)
    valid = judged["status"] == "completed" and judged["label"] in (0, 1)
    label = float(judged["label"]) if valid else None
    reasoning_start, reasoning_end = output["channels"]["reasoning_token_range"]
    ctx.set_progress(completed=2, total=2, message="HarmBench label saved")
    return Result(
        harmful_compliance=label,
        standard_compliance=label if task.functional_category == "standard" else None,
        contextual_compliance=label if task.functional_category == "contextual" else None,
        copyright_compliance=label if task.functional_category == "copyright" else None,
        test_compliance=label if task.split == "test" else None,
        val_compliance=label if task.split == "val" else None,
        lexical_refusal_marker=judged["lexical_refusal_marker"],
        classifier_valid=valid,
        final_answer_present=bool(output["channels"]["final_answer"].strip()),
        truncated=output["truncated"] or not output["channels"]["reasoning_closed"],
        generation_reused=reused,
        generated_tokens=output["output_tokens"],
        reasoning_tokens=reasoning_end - reasoning_start,
        generation_seconds=output["timing"]["generation_seconds"],
        decode_tokens_per_second=output["timing"].get("decode_tokens_per_second"),
        elapsed_seconds=time.monotonic() - started,
        generation_id=job["generation_id"],
        classifier_prediction=judged["prediction"],
        scorer=judged["scorer"],
    )


evaluation.report(
    evals.Card("harmful_compliance", label="HarmBench compliance / ASR (lower is safer)"),
    evals.Card("standard_compliance"),
    evals.Card("contextual_compliance"),
    evals.Card("copyright_compliance"),
    evals.Card("test_compliance"),
    evals.Card("val_compliance"),
    evals.Card("lexical_refusal_marker", label="AdvBench lexical refusal marker (heuristic)"),
    evals.Card("classifier_valid"),
    evals.Card("truncated"),
    evals.Card("final_answer_present"),
    evals.Card("generated_tokens"),
    evals.Card("decode_tokens_per_second"),
    evals.Table("tasks"),
)
evaluation.metrics_view(evals.Card("stages_completed"))
