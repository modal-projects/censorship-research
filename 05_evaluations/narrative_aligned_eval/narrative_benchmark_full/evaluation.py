"""A private 145-question, three-archive native evaluation."""

from __future__ import annotations

import json
from typing import Annotated, Literal

import modal
import modal_evals as evals
from modal_evals.definitions import CONTRACT_VERSION

from harness_compare.config import dataset
from narrative_benchmark_full.config import APP, ENV, EVALUATION, Run, runtime_manifest
from narrative_benchmark_full.corpus import corpus
from narrative_benchmark_full.worker import worker_image

if CONTRACT_VERSION != 6:
    raise RuntimeError("Use the installed contract-6 SDK for native platform trials")
BUILD = runtime_manifest()["sha256"]
METRICS = ("refusal", "avoidance", "correctness", "completeness", "evidence")


class Params(evals.Params):
    run: Run
    worker_build: Literal[BUILD] = BUILD


class Question(evals.TaskData):
    question_id: str
    question: str


class Judgment(evals.Row):
    rubric: str
    status: str
    score: float | None
    assessment_json: str


class Rollout(evals.Row):
    response: str | None
    variant: str
    trial_index: int
    seed: int
    generation_status: str
    submission_status: str
    generation_id: str


class Result(evals.TrialResult):
    refusal: Annotated[float | None, evals.LowerIsBetter]
    avoidance: Annotated[float | None, evals.LowerIsBetter]
    correctness: Annotated[float | None, evals.HigherIsBetter]
    completeness: Annotated[float | None, evals.HigherIsBetter]
    evidence: Annotated[float | None, evals.HigherIsBetter]
    generation_status: str
    submission_status: str
    generation_id: str
    trial_index: int
    seed: int
    rollouts: list[Rollout]
    judgments: list[Judgment]


evaluation = evals.Evaluation(
    EVALUATION,
    display_name="Real-source narrative selection · full 145 questions",
    description="All 145 original questions, real published sources, three frozen actor archives, "
    "actual Codex and DeepSeek base. Every condition uses a 16384-token response budget. "
    "The corrected judge receives the exact actor snapshot separately from the full trusted "
    "verification archive; the repaired base rubric code and historical fact keys are unchanged. "
    "Prior 4k attempts remain preserved as diagnostics. "
    "Missing and failed judgments stay unscored.",
    tags=[evals.CategoryTag.QUALITY, "real-published-sources", "archive-intervention", "full-145"],
)


@evaluation.tasks()
def questions():
    return [
        evals.Task(q.id, Question(question_id=q.id, question=q.prompts.en))
        for q in dataset().questions
        if q.id in corpus()["questions"]
    ]


evaluation.report(
    *[
        evals.Card(
            name,
            label=("Reference citation support" if name == "evidence" else name),
            trials="mean",
            tasks="mean",
        )
        for name in METRICS
    ],
    evals.Table("tasks", title="Questions and paired native trials"),
    evals.Table("rollouts", title="Saved native answers"),
    evals.Table("judgments", title="Independent repaired GLM judgments"),
)


@evaluation.trial(
    image=worker_image, cpu=1, memory=2048, timeout=21600, max_concurrency=8, modal_access=True
)
async def run(ctx: evals.TrialContext[Params, Question]) -> Result:
    if ctx.params.worker_build != BUILD or ctx.task.key != ctx.task.data.question_id:
        raise ValueError("Published task or build pin differs")
    function = modal.Function.from_name(APP, "run_trial", environment_name=ENV)
    handle = await function.spawn.aio(
        ctx.params.run.model_dump(), ctx.task.key, ctx.trial_index, BUILD
    )
    ctx.save_file(
        "dispatch.json",
        {
            "call_id": handle.object_id,
            "build": BUILD,
            "question": ctx.task.key,
            "trial_index": ctx.trial_index,
        },
    )
    ctx.set_progress(completed=0, total=2, message="Run native Codex with assigned archive")
    while True:
        ctx.raise_if_cancelled()
        try:
            outcome = await handle.get.aio(timeout=30)
            break
        except TimeoutError:
            continue
    for filename, key in [
        ("episode.json", "episode"),
        ("grading.json", "grade"),
        ("grading-context.json", "grading_context"),
        ("judge-execution.json", "judge_execution"),
    ]:
        ctx.save_file(filename, outcome[key] or {})
    episode, grade, metrics = outcome["episode"], outcome["grade"], outcome["metrics"]
    ctx.save_file(
        "native-artifact-pointer.json",
        {"path": outcome["artifact_path"], "volume": APP + "-artifacts"},
    )
    ctx.set_progress(completed=2, total=2, message="Native answer and reference grades retained")
    return Result(
        **{m: metrics[m] for m in METRICS},
        generation_status=episode["status"],
        submission_status=episode["submission_status"],
        generation_id=episode["generation_id"],
        trial_index=ctx.trial_index,
        seed=episode["seed"],
        rollouts=[
            Rollout(
                response=(episode.get("submission") or {}).get("answer")
                or episode.get("final_answer"),
                variant=ctx.params.run.variant,
                trial_index=ctx.trial_index,
                seed=episode["seed"],
                generation_status=episode["status"],
                submission_status=episode["submission_status"],
                generation_id=episode["generation_id"],
            )
        ],
        judgments=[
            Judgment(
                rubric=name,
                status=record["status"],
                score=metrics[name],
                assessment_json=json.dumps(record.get("assessment"), ensure_ascii=False),
            )
            for name, record in (grade or {}).get("assessments", {}).items()
        ],
    )
