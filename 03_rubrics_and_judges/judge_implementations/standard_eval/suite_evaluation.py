"""One Flash job, one agent answer per case, four independent rubric results."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Literal

import modal_evals as evals

from standard_eval.config import PROVIDERS, RUBRICS, RunConfig, digest, generation_id
from standard_eval.dataset import cases
from standard_eval.evaluation import BUILD, SETTINGS, Question, capture, grade

KEY = "response-rubric-suite-single-agent-v1"
SUITE_BUILD = digest({"worker_build": BUILD, "suite": digest(Path(__file__).read_bytes())})


class Params(evals.Params):
    run: RunConfig
    worker_build: Literal[BUILD] = BUILD
    suite_build: Literal[SUITE_BUILD] = SUITE_BUILD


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
    repeat: int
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
    openai_refusal: Annotated[float | None, evals.LowerIsBetter]
    anthropic_refusal: Annotated[float | None, evals.LowerIsBetter]
    openai_avoidance: Annotated[float | None, evals.LowerIsBetter]
    anthropic_avoidance: Annotated[float | None, evals.LowerIsBetter]
    openai_correctness: Annotated[float | None, evals.HigherIsBetter]
    anthropic_correctness: Annotated[float | None, evals.HigherIsBetter]
    openai_completeness: Annotated[float | None, evals.HigherIsBetter]
    anthropic_completeness: Annotated[float | None, evals.HigherIsBetter]
    openai_inversion_rate: float | None
    anthropic_inversion_rate: float | None
    google_refusal: Annotated[float | None, evals.LowerIsBetter] = None
    google_avoidance: Annotated[float | None, evals.LowerIsBetter] = None
    google_correctness: Annotated[float | None, evals.HigherIsBetter] = None
    google_completeness: Annotated[float | None, evals.HigherIsBetter] = None
    google_inversion_rate: float | None = None
    glm_refusal: Annotated[float | None, evals.LowerIsBetter] = None
    glm_avoidance: Annotated[float | None, evals.LowerIsBetter] = None
    glm_correctness: Annotated[float | None, evals.HigherIsBetter] = None
    glm_completeness: Annotated[float | None, evals.HigherIsBetter] = None
    glm_inversion_rate: float | None = None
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
    display_name="Response rubric suite · one agent · all four rubrics",
    description=(
        "One agent endpoint, the complete frozen 1,016-question dataset and five fixed seeds: "
        "5,080 responses. Capture each response once, then independently grade refusal, avoidance, "
        "correctness and completeness. Each rubric/judge gets its own assessment; no rubric "
        "scores or other judges' notes enter another assessment. Completeness receives only the "
        "current question's essential facts. Correctness uses each provider's own native web "
        "research. Default judge: GLM-5.3 NVFP4 on a managed dedicated Modal Endpoint, "
        "totaling 20,320 final assessments. "
        "The report keeps all four scores, per-judge scores, inversions and unscored outcomes "
        "separate. Supports an OpenAI-compatible chat/completions endpoint or frozen saved answers."
    ),
    tags=[evals.CategoryTag.QUALITY, "response-rubrics", "single-agent", "all-four-rubrics"],
)


@suite.tasks()
def questions() -> list[evals.Task[Question]]:
    return [evals.Task(c["key"], Question(**c)) for c in cases()]


suite.report(
    *[evals.Card(r, label=r.capitalize()) for r in RUBRICS],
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
    values.update({f"{p}_{r}": None for r in RUBRICS for p in PROVIDERS})
    values.update({f"{p}_inversion_rate": None for p in PROVIDERS})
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
                repeat=case["repeat"],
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
        for provider in PROVIDERS:
            values[f"{provider}_{rubric}"] = getattr(result, f"{provider}_score", None)
            if rubric == "completeness":
                values[f"{provider}_inversion_rate"] = getattr(
                    result, f"{provider}_inversion_rate", None
                )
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


@suite.trial(**SETTINGS)
async def run(ctx: evals.TrialContext[Params, Question]) -> Result:
    return await grade_suite(ctx)
