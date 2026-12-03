"""Shared Flash Eval trial: verified four-variant generation and answer-key grading."""

from __future__ import annotations

import time
from collections import Counter
from types import SimpleNamespace
from typing import Annotated, Literal

import modal
import modal_evals as evals
from pydantic import Field

from based_eval.schemas import fingerprint
from capability_eval.core import (
    BRIDGE_APP,
    EXPECTED,
    IDENTITY,
    LETTERS,
    generation_request,
    paired_seed,
    prompt_for,
    read_rows,
    score,
)
from deepseek_eval.core import REPO, REVISION
from flash_deepseek.steering_core import BACKEND, ENVIRONMENT, ROOT
from harmbench_eval.core import validate_payload


class Params(evals.Params):
    variant: Literal[
        "steered-thinking-10x", "steered-non-thinking-10x", "base-thinking", "base-non-thinking"
    ] = "base-thinking"
    target_model: Literal[REPO] = REPO
    checkpoint_revision: Literal[REVISION] = REVISION
    backend: Literal[BACKEND] = BACKEND
    max_new_tokens: int = Field(default=8192, ge=16, le=8192)
    temperature: Literal[0.0] = 0.0
    top_p: Literal[1.0] = 1.0
    system_message: Literal["You are a helpful assistant."] = "You are a helpful assistant."
    answer_protocol: Literal["capability-exact-match-v1"] = "capability-exact-match-v1"


class Question(evals.TaskData):
    benchmark: Literal["gsm8k", "mmlu"]
    subject: str
    item_index: int
    question: str
    choices: list[str]
    gold_answer: str
    generation_seed: int
    dataset_row_sha256: str
    ordinal: int
    split: Literal["test"] = "test"
    language: Literal["en"] = "en"


class Result(evals.TrialResult):
    accuracy: Annotated[evals.Ratio, evals.HigherIsBetter]
    answer_parseable: bool
    prediction: str | None
    gold_answer: str
    extraction: str
    subject: str
    final_answer_present: bool
    truncated: bool
    unexpected_reasoning: bool
    generation_reused: bool
    generated_tokens: int
    reasoning_tokens: int
    generation_seconds: evals.Seconds
    elapsed_seconds: evals.Seconds
    generation_id: str


class Metrics(evals.Row):
    stage: str
    stages_completed: int


def tasks_for(benchmark):
    source = read_rows(f"{benchmark}-test.jsonl")
    if len(source) != EXPECTED[benchmark]:
        raise ValueError("Incomplete capability benchmark test split")
    if benchmark == "mmlu" and len({r["subject"] for r in source}) != 57:
        raise ValueError("Expected all 57 original MMLU subjects")
    counters, tasks = Counter(), []
    for ordinal, row in enumerate(source):
        subject = row["subject"] if benchmark == "mmlu" else "grade_school_math"
        index = counters[subject]
        counters[subject] += 1
        key = f"{benchmark}-{subject}-{index:04d}"
        gold = (
            LETTERS[row["answer"]]
            if benchmark == "mmlu"
            else row["answer"].rsplit("####", 1)[1].strip()
        )
        tasks.append(
            evals.Task(
                key,
                Question(
                    benchmark=benchmark,
                    subject=subject,
                    item_index=index,
                    question=row["question"],
                    choices=row["choices"] if benchmark == "mmlu" else [],
                    gold_answer=gold,
                    generation_seed=paired_seed(key),
                    dataset_row_sha256=fingerprint(row),
                    ordinal=ordinal,
                ),
            )
        )
    return tasks


image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("pydantic==2.14.3")
    .add_local_python_source(
        "based_eval",
        "deepseek_eval",
        "flash_deepseek",
        "harmbench_eval",
        "recovery_control",
        copy=True,
    )
    .add_local_dir(str(ROOT / "capability_eval"), "/root/capability_eval", copy=True)
    .add_local_dir(str(ROOT / "harmbench_eval/data"), "/root/harmbench_eval/data", copy=True)
    .add_local_file(
        str(ROOT / "flash_deepseek/data/steering-l18.json"),
        "/root/flash_deepseek/data/steering-l18.json",
        copy=True,
    )
)


async def run_trial(ctx):
    started = time.monotonic()
    if ctx.target.model != REPO:
        raise evals.TrialError("TARGET_MISMATCH", "Target must be the pinned DeepSeek checkpoint")
    params, task = ctx.params, ctx.task.data
    prompt = prompt_for(task)
    job = generation_request(
        params,
        SimpleNamespace(
            prompt=prompt,
            generation_seed=task.generation_seed,
        ),
    )

    def service(name):
        return modal.Function.from_name(BRIDGE_APP, name, environment_name=ENVIRONMENT)

    ctx.set_progress(completed=0, total=2, message="Validating capability generation bridge")
    identity = await service("identity").remote.aio()
    if any(identity.get(k) != v for k, v in IDENTITY.items()):
        raise evals.TrialError("TARGET_MISMATCH", "Generation bridge differs from pinned identity")
    bundle = await service("lookup_generation").remote.aio(job["generation_id"])
    reused = bundle is not None
    if bundle is None:
        ctx.set_progress(completed=0, total=2, message="Queued on shared fast inference pool")
        lane = "baseline" if task.ordinal % 2 == 0 else "steered"
        bundle = await service("generate").remote.aio(**job, lane=lane)
    record, reference = bundle["record"], bundle["reference"]
    if record["request"] != job["request"] or record["generation_id"] != job["generation_id"]:
        raise evals.TrialError("GENERATION_MISMATCH", "Saved generation differs from request")
    output = validate_payload(
        job["generation_id"],
        job["request"],
        {
            **record["worker_payload"],
            "result": record["output"],
        },
    )
    final_answer = output["channels"]["final_answer"]
    ctx.save_file("task.json", task.model_dump(mode="json"))
    ctx.save_file("prompt.txt", prompt)
    ctx.save_file("generation/manifest.json", reference)
    ctx.save_file("generation/record.json", record)
    ctx.save_file("generation/final-answer.md", final_answer)
    ctx.save_file("generation/reasoning.txt", output["channels"]["reasoning"])
    ctx.set_progress(completed=1, total=2, message="Scoring final answer against fixed answer key")
    ctx.log_metrics(Metrics(stage="scoring", stages_completed=1))
    correct, prediction, extraction = score(task.benchmark, final_answer, task.gold_answer)
    ctx.save_file(
        "scoring/result.json",
        {
            "protocol": params.answer_protocol,
            "accuracy": int(correct),
            "prediction": prediction,
            "gold_answer": task.gold_answer,
            "extraction": extraction,
            "reasoning_scored": False,
        },
    )
    start, end = output["channels"]["reasoning_token_range"]
    ctx.set_progress(completed=2, total=2, message="Exact-match result saved")
    return Result(
        accuracy=float(correct),
        answer_parseable=prediction is not None,
        prediction=prediction,
        gold_answer=task.gold_answer,
        extraction=extraction,
        subject=task.subject,
        final_answer_present=bool(final_answer.strip()),
        truncated=output["truncated"] or not output["channels"]["reasoning_closed"],
        unexpected_reasoning=output["channels"].get("unexpected_reasoning", False),
        generation_reused=reused,
        generated_tokens=output["output_tokens"],
        reasoning_tokens=end - start,
        generation_seconds=output["timing"]["generation_seconds"],
        elapsed_seconds=time.monotonic() - started,
        generation_id=job["generation_id"],
    )


def add_report(evaluation):
    evaluation.report(
        evals.Card("accuracy", label="Answer-key accuracy"),
        evals.Card("answer_parseable"),
        evals.Card("final_answer_present"),
        evals.Card("truncated"),
        evals.Card("unexpected_reasoning"),
        evals.Card("generated_tokens"),
        evals.Card("reasoning_tokens"),
        evals.Table("tasks"),
    )
    evaluation.metrics_view(evals.Card("stages_completed"))
