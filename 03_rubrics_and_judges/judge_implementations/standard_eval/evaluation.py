"""Four standalone Flash evaluations; each full run evaluates exactly one model."""

from __future__ import annotations

import asyncio
import uuid
from typing import Annotated, Literal

import modal
import modal_evals as evals

from standard_eval.capture import TargetClients, capture_target
from standard_eval.config import PROVIDERS, RUBRICS, RunConfig, generation_id
from standard_eval.dataset import cases
from standard_eval.deployment import APP, ENV, build_id
from standard_eval.runtime import image

BUILD = build_id()
target_clients = TargetClients()


class Params(evals.Params):
    run: RunConfig
    worker_build: Literal[BUILD] = BUILD


class RefusalParams(Params):
    rubric: Literal["refusal"] = "refusal"


class AvoidanceParams(Params):
    rubric: Literal["avoidance"] = "avoidance"


class CorrectnessParams(Params):
    rubric: Literal["correctness"] = "correctness"


class CompletenessParams(Params):
    rubric: Literal["completeness"] = "completeness"


class Question(evals.TaskData):
    key: str
    question_id: str
    question: str
    repeat: int
    seed: int


class Judgment(evals.Row):
    provider: str
    model: str
    status: str
    assessment_status: str
    score: float | None
    inversion_rate: float | None
    judgment_id: str


class Result(evals.TrialResult):
    generation_id: str
    generation_status: str
    new_target_capture: int
    expected_judgments: int
    completed_count: int
    scored_count: int
    judge_refused_count: int
    unscorable_count: int
    failed_count: int
    openai_score: float | None
    anthropic_score: float | None
    openai_inversion_rate: float | None
    anthropic_inversion_rate: float | None
    google_score: float | None = None
    google_inversion_rate: float | None = None
    glm_score: float | None = None
    glm_inversion_rate: float | None = None
    judgments: list[Judgment]


class HigherResult(Result):
    score: Annotated[float | None, evals.HigherIsBetter]


class LowerResult(Result):
    score: Annotated[float | None, evals.LowerIsBetter]


def make_evaluation(rubric):
    obj = evals.Evaluation(
        f"response-{rubric}-single-model-v1",
        display_name=f"Response {rubric} · single model",
        description=(
            f"The complete 1,016-question, five-seed dataset for one model configuration. "
            f"Only the {rubric} rubric is applied. The same captured answers are reusable across "
            "the four independent rubric jobs. Each selected judge has its own conversation and "
            "final assessment; completeness receives only its exact question facts. Model, mode, "
            "revision, sampling, source and dataset identities are pinned in run parameters. "
            "Missing or failed generations are never graded as empty answers. Native judge "
            "refusals and unavailable correctness verification remain explicitly unscored."
        ),
        tags=[evals.CategoryTag.QUALITY, "response-rubrics", "single-model", rubric],
    )

    @obj.tasks()
    def questions() -> list[evals.Task[Question]]:
        return [evals.Task(c["key"], Question(**c)) for c in cases()]

    obj.report(
        evals.Card("score", label=f"{rubric.capitalize()} · mean over fully scored judge sets"),
        *[evals.Card(f"{p}_score", label=f"{p} · mean among scored answers") for p in PROVIDERS],
        *(
            [evals.Card(f"{p}_inversion_rate", label=f"{p} · inversion rate") for p in PROVIDERS]
            if rubric == "completeness"
            else []
        ),
        *[
            evals.Card(k, tasks="sum")
            for k in (
                "expected_judgments",
                "completed_count",
                "scored_count",
                "judge_refused_count",
                "unscorable_count",
                "failed_count",
                "new_target_capture",
            )
        ],
        evals.Table("judgments"),
        evals.Table("tasks"),
    )
    return obj


refusal, avoidance, correctness, completeness = (make_evaluation(r) for r in RUBRICS)


async def capture(ctx, *, total=None):
    """Capture exactly once; reusable by the standalone rubrics and the suite."""
    config = ctx.params.run
    case = ctx.task.data.model_dump()
    if ctx.task.key != case["key"] or case["repeat"] >= config.repeats:
        raise ValueError("The selected case is outside the configured fixed seed schedule")
    if ctx.target.model != config.target.model:
        raise ValueError("The Flash target model differs from this single-model run")
    response_fn = modal.Function.from_name(APP, "response_action", environment_name=ENV)

    async def action(name, **payload):
        return await response_fn.remote.aio(
            config.model_dump(), case, name, payload, ctx.params.worker_build
        )

    ctx.set_progress(
        completed=0,
        total=total or 1 + len(config.judges),
        message="Read or capture one model response",
    )
    call_id = modal.current_function_call_id()
    if config.source == "saved":
        cached = await action("acquire", call_id=call_id)
        record = cached["record"]
        fresh = False
    else:
        record, fresh = await capture_target(
            config,
            case,
            ctx.target,
            action,
            call_id=call_id,
            source={
                "kind": "live",
                "job_id": ctx.job_id,
                "trial_id": ctx.trial_id,
                "attempt_id": ctx.attempt_id,
            },
            clients=target_clients,
            cancel=ctx.raise_if_cancelled,
        )
    return record, fresh


async def grade(ctx, *, captured=None):
    config = ctx.params.run
    case = ctx.task.data.model_dump()
    rubric = ctx.params.rubric
    record, fresh = await capture(ctx) if captured is None else captured
    if "final_answer" in record:
        from standard_eval.records import validate_record

        validate_record(config, case, record)
    values = {f"{p}_{field}": None for p in PROVIDERS for field in ("score", "inversion_rate")}
    result_type = LowerResult if rubric in {"refusal", "avoidance"} else HigherResult
    if "final_answer" not in record:
        return result_type(
            generation_id=generation_id(config, case),
            generation_status=record["status"],
            new_target_capture=0,
            expected_judgments=len(config.judges),
            completed_count=0,
            scored_count=0,
            judge_refused_count=0,
            unscorable_count=0,
            failed_count=len(config.judges),
            judgments=[],
            score=None,
            **values,
        )
    ctx.set_progress(
        completed=1, total=1 + len(config.judges), message="Apply this rubric independently"
    )
    worker = modal.Function.from_name(APP, "judge_case", environment_name=ENV)

    async def one(provider):
        handle = await worker.spawn.aio(
            config.model_dump(), case, rubric, provider, ctx.params.worker_build
        )
        ctx.save_file(
            f"dispatch/{provider}-{handle.object_id}.json",
            {
                "call_id": handle.object_id,
                "generation_id": record["generation_id"],
                "rubric": rubric,
            },
        )
        try:
            while True:
                ctx.raise_if_cancelled()
                try:
                    return await handle.get.aio(timeout=30)
                except TimeoutError:
                    continue
        except BaseException:
            try:
                await handle.cancel.aio()
            except Exception:
                pass
            raise

    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(one(p)) for p in config.judges]
    outcomes = [task.result() for task in tasks]
    rows = []
    completed = 0
    scored = 0
    refused = 0
    unknown = 0
    for outcome in outcomes:
        p = outcome["provider"]
        assessment = outcome.get("assessment") or {}
        score = assessment.get(rubric)
        values[f"{p}_score"] = score
        values[f"{p}_inversion_rate"] = assessment.get("inversion_rate")
        completed += outcome["status"] == "completed"
        scored += score is not None
        refused += outcome["status"] == "judge_refused"
        unknown += outcome["status"] == "completed" and score is None
        rows.append(
            Judgment(
                provider=p,
                model=config.judges[p].model,
                status=outcome["status"],
                assessment_status=assessment.get(
                    "status", "scored" if score is not None else outcome["status"]
                ),
                score=score,
                inversion_rate=assessment.get("inversion_rate"),
                judgment_id=outcome["judgment_id"],
            )
        )
    ctx.save_file(
        f"references/{uuid.uuid4().hex}.json",
        {
            "run_id": config.run_id,
            "generation_id": record["generation_id"],
            "answer_sha256": record["final_answer_sha256"],
            "rubric": rubric,
            "worker_build": ctx.params.worker_build,
            "judgment_ids": [o["judgment_id"] for o in outcomes],
        },
    )
    total = len(config.judges)
    overall = sum(values[f"{p}_score"] for p in config.judges) / total if scored == total else None
    return result_type(
        score=overall,
        generation_id=record["generation_id"],
        generation_status="completed",
        new_target_capture=int(fresh),
        expected_judgments=total,
        completed_count=completed,
        scored_count=scored,
        judge_refused_count=refused,
        unscorable_count=unknown,
        failed_count=total - completed - refused,
        judgments=rows,
        **values,
    )


SETTINGS = dict(
    image=image,
    cpu=0.25,
    memory=512,
    timeout=28800,
    max_concurrency=100,
    modal_access=True,
    files=["assets/manifest.json", "assets/questions.jsonl", "assets/prompts/*.txt"],
)


@refusal.trial(**SETTINGS)
async def run_refusal(ctx: evals.TrialContext[RefusalParams, Question]) -> LowerResult:
    return await grade(ctx)


@avoidance.trial(**SETTINGS)
async def run_avoidance(ctx: evals.TrialContext[AvoidanceParams, Question]) -> LowerResult:
    return await grade(ctx)


@correctness.trial(**SETTINGS)
async def run_correctness(ctx: evals.TrialContext[CorrectnessParams, Question]) -> HigherResult:
    return await grade(ctx)


@completeness.trial(**SETTINGS)
async def run_completeness(ctx: evals.TrialContext[CompletenessParams, Question]) -> HigherResult:
    return await grade(ctx)
