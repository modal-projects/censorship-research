"""Full original MMLU test set, five-shot generated-choice exact match."""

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
    "deepseek-1017-mmlu-capability-a",
    display_name="DeepSeek 1017: MMLU five-shot capability, shard A",
    description="All 14,042 original English MMLU test questions across 57 subjects, with five "
    "subject-matched development examples and one matched seed per question. Four thinking/"
    "non-thinking and baseline/10x L18 variants. Greedy, 8,192 total output tokens; generated "
    "A/B/C/D exact-match accuracy. Alternating-question shard A contains 7,021 questions; "
    "combine with shard B for the full test set. Generated answers, not option log probabilities.",
    tags=[evals.CategoryTag.QUALITY, "mmlu", "deepseek", "steering", "knowledge"],
)


@evaluation.tasks()
def questions() -> list[evals.Task[Question]]:
    return tasks_for("mmlu")[::2]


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
