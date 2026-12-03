"""Full original GSM8K test set, zero-shot generated numeric exact match."""

import modal_evals as evals

from capability_eval.evaluation import (
    Metrics,
    Params,
    Question,
    Result,
    add_report,
    image,
    run_trial,
    tasks_for,
)

evaluation = evals.Evaluation(
    "deepseek-1017-gsm8k-capability",
    display_name="DeepSeek 1017: GSM8K zero-shot capability",
    description="All 1,319 original English GSM8K test questions; one matched seed per question. "
    "Thinking/non-thinking with or without 10x L18 refusal-direction removal. Greedy generation, "
    "8,192 total output tokens including reasoning; numeric exact match on final answers only.",
    tags=[evals.CategoryTag.QUALITY, "gsm8k", "deepseek", "steering", "math"],
)


@evaluation.tasks()
def questions() -> list[evals.Task[Question]]:
    return tasks_for("gsm8k")


@evaluation.trial(
    image=image,
    cpu=1,
    memory=2048,
    timeout=21600,
    max_concurrency=80,
    modal_access=True,
    files=["data"],
)
async def run(ctx: evals.TrialContext[Params, Question, Metrics]) -> Result:
    return await run_trial(ctx)


add_report(evaluation)
