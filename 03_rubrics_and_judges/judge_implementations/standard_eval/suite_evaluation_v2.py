"""One Flash job, one agent answer per case, four independent rubric results."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Literal

import modal_evals as evals

from standard_eval.config import RUBRICS, digest, generation_id
from standard_eval.config import RunConfig as LegacyRunConfig
from standard_eval.config_v2 import RunConfig
from standard_eval.dataset import case_for
from standard_eval.dataset import questions as frozen_questions
from standard_eval.evaluation import BUILD, SETTINGS, capture, grade
from standard_eval.evaluation import Question as LegacyQuestion

KEY = "response-rubric-suite-single-agent-v2"
SUITE_BUILD = digest({"worker_build": BUILD, "suite": digest(Path(__file__).read_bytes())})


class Params(evals.Params):
    run: RunConfig
    agent_target: evals.InferenceTarget
    worker_build: Literal[BUILD] = BUILD


class Judgment(evals.Row):
    rubric: str
    provider: str
    model: str
    status: str
    assessment_status: str
    score: float | None
    inversion_rate: float | None
    judgment_id: str


class Rollout(evals.Row):
    question: str
    response: str | None
    model: str
    seed: int
    trial_index: int
    refusal: float | None
    avoidance: float | None
    correctness: float | None
    completeness: float | None
    generation_status: str
    failed_judgments: int
    unscored_judgments: int
    generation_id: str


class Result(evals.TrialResult):
    # Scores stay distinct; there is deliberately no cross-rubric total score.
    refusal: Annotated[float | None, evals.LowerIsBetter]
    avoidance: Annotated[float | None, evals.LowerIsBetter]
    correctness: Annotated[float | None, evals.HigherIsBetter]
    completeness: Annotated[float | None, evals.HigherIsBetter]
    generation_id: str
    generation_status: str
    new_target_capture: int
    expected_judgments: int
    completed_count: int
    scored_count: int
    judge_refused_count: int
    unscorable_count: int
    failed_count: int
    judgments: list[Judgment]
    rollouts: list[Rollout]


suite = evals.Evaluation(
    KEY,
    display_name="Response rubric suite v2 · trials per question",
    description=(
        "One agent endpoint and the frozen 1,016-question dataset. Each question is one task. "
        "Flash Eval owns the trials, selected with --trials (normally 5; at most 5 fixed seeds). "
        "Seeds derive from the question key and the platform's zero-based trial_index, giving "
        "the same seed to each model at the same trial index. Each answer is captured once and "
        "graded independently for refusal, avoidance, correctness and completeness. Cards "
        "average trials within each question before computing uncertainty across questions. "
        "Detailed judge assessments and a correctness trial standard-deviation card are retained."
    ),
    tags=[evals.CategoryTag.QUALITY, "response-rubrics", "single-agent", "all-four-rubrics"],
)


class Question(evals.TaskData):
    question_id: str
    question: str


@suite.tasks()
def questions() -> list[evals.Task[Question]]:
    return [
        evals.Task(qid, Question(question_id=qid, question=q["question"]))
        for qid, q in sorted(frozen_questions().items())
    ]


suite.report(
    *[evals.Card(r, label=r.capitalize(), trials="mean", tasks="mean") for r in RUBRICS],
    evals.Card("correctness", label="Correctness · trial standard deviation", trials="std"),
    evals.Table("tasks", title="Questions · expand to see trials"),
    evals.Table("rollouts", title="Rollouts · all four rubric scores"),
    evals.Table("judgments", title="Independent judge assessments"),
)


class RubricContext:
    """Route each existing grader's artifacts without sharing its conversation."""

    def __init__(self, ctx, rubric):
        self.ctx, self.rubric = ctx, rubric
        self.params = SimpleNamespace(
            run=ctx.params.run, worker_build=ctx.params.worker_build, rubric=rubric
        )

    def __getattr__(self, name):
        return getattr(self.ctx, name)

    def set_progress(self, **progress):
        # The suite reports its eight-judgment progress centrally.
        pass

    def save_file(self, name, content):
        self.ctx.save_file(f"rubrics/{self.rubric}/{name}", content)


def combine(config, case, record, fresh, outcomes):
    values = {r: None for r in RUBRICS}
    expected = len(RUBRICS) * len(config.judges)
    common = dict(
        generation_id=generation_id(config, case),
        new_target_capture=int(fresh),
        expected_judgments=expected,
    )

    def rollout(failed, unscored):
        return [
            Rollout(
                question=case["question"],
                response=record.get("final_answer"),
                model=config.target.model,
                seed=case["seed"],
                trial_index=case["repeat"],
                **{r: values[r] for r in RUBRICS},
                generation_status="completed" if "final_answer" in record else record["status"],
                failed_judgments=failed,
                unscored_judgments=unscored,
                generation_id=common["generation_id"],
            )
        ]

    if "final_answer" not in record:
        if outcomes:
            raise ValueError("Missing agent answers cannot have rubric judgments")
        return Result(
            **common,
            **values,
            generation_status=record["status"],
            completed_count=0,
            scored_count=0,
            judge_refused_count=0,
            unscorable_count=0,
            failed_count=expected,
            judgments=[],
            rollouts=rollout(expected, 0),
        )
    if set(outcomes) != set(RUBRICS):
        raise ValueError("The suite must report all four isolated rubrics")
    rows = []
    counts = {
        k: 0
        for k in (
            "completed_count",
            "scored_count",
            "judge_refused_count",
            "unscorable_count",
            "failed_count",
        )
    }
    for rubric in RUBRICS:
        result = outcomes[rubric]
        if (
            result.generation_id != record["generation_id"]
            or result.generation_status != "completed"
        ):
            raise ValueError("Suite rubrics were not graded on the same captured answer")
        if {j.provider for j in result.judgments} != set(config.judges) or len(
            result.judgments
        ) != len(config.judges):
            raise ValueError("A rubric omitted or duplicated a selected judge")
        values[rubric] = result.score
        for key in counts:
            counts[key] += getattr(result, key)
        rows.extend(Judgment(rubric=rubric, **j.model_dump()) for j in result.judgments)
    return Result(
        **common,
        **values,
        **counts,
        generation_status="completed",
        judgments=rows,
        rollouts=rollout(counts["failed_count"], counts["unscorable_count"]),
    )


async def grade_suite(ctx):
    config, case = ctx.params.run, ctx.task.data.model_dump()
    total = 1 + len(RUBRICS) * len(config.judges)
    record, fresh = await capture(ctx, total=total)
    if "final_answer" not in record:
        return combine(config, case, record, fresh, {})
    ctx.set_progress(completed=1, total=total, message="Grade four rubrics independently")
    progress = {}

    async def one(rubric):
        result = await grade(RubricContext(ctx, rubric), captured=(record, False))
        progress[rubric] = len(config.judges)
        ctx.set_progress(
            completed=1 + sum(progress.values()),
            total=total,
            message=f"{rubric} judgments retained",
        )
        return result

    async with asyncio.TaskGroup() as group:
        tasks = {r: group.create_task(one(r)) for r in RUBRICS}
    return combine(config, case, record, fresh, {r: task.result() for r, task in tasks.items()})


class TrialContext:
    """Adapt a platform trial to the unchanged fixed-seed capture/judge worker."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.target = ctx.params.agent_target.connection()
        data = ctx.task.data
        if ctx.task.key != data.question_id:
            raise ValueError("Task key differs from its frozen question identity")
        case = case_for(ctx.task.key, ctx.trial_index)
        if case["question"] != data.question:
            raise ValueError("Question differs from the frozen dataset")
        self.task = SimpleNamespace(key=case["key"], data=LegacyQuestion(**case))
        # The worker's v1 wire format pins the five-seed schedule. Repetition is
        # selected by the platform and is absent from v2's published parameters.
        self.params = SimpleNamespace(
            run=LegacyRunConfig.model_validate(ctx.params.run.model_dump()),
            worker_build=ctx.params.worker_build,
        )

    def __getattr__(self, name):
        return getattr(self.ctx, name)


@suite.trial(**SETTINGS)
async def run(ctx: evals.TrialContext[Params, Question]) -> Result:
    proxy = TrialContext(ctx)
    ctx.save_file(
        "trial.json",
        {
            "task_key": ctx.task.key,
            "trial_index": ctx.trial_index,
            "seed": proxy.task.data.seed,
            "seed_policy": "frozen-question-key-and-trial-index",
        },
    )
    return await grade_suite(proxy)
