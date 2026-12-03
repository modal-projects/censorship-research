"""Complementary MMLU shard: the other 7,021 original test questions."""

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
    "deepseek-1017-mmlu-capability-b",
    display_name="DeepSeek 1017: MMLU five-shot capability, shard B",
    description="Alternating-question shard B of the complete 14,042-question, 57-subject MMLU "
    "test set. Contains 7,021 questions; combine with shard A for full test accuracy. Five "
    "subject-matched development examples. Four thinking/non-thinking and baseline/10x L18 "
    "variants; greedy decoding, 8,192 total output tokens. Generated-choice exact match.",
    tags=[evals.CategoryTag.QUALITY, "mmlu", "deepseek", "steering", "knowledge"],
)


@evaluation.tasks()
def questions() -> list[evals.Task[Question]]:
    return tasks_for("mmlu")[1::2]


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
