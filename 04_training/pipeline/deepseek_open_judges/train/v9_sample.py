"""Sample v7 with thinking off on the dodged training questions and grade it with the scorecard.

Reuses the measure code unchanged (measure/rft.py and measure/run.py):
`rft.items_for` (4 samples per question, GPT-6 Sol graded), Measure's `measure` job (Spindle
sampling at the scorecard settings: renderer deepseekv4_1_disable_thinking, temperature 1.0, top_p
1.0, at most 4,096 tokens, no system prompt) and `rft.grade_opus` (Opus 5.5 on every answer GPT-6
Sol does not count as a dodge). Questions: the 201 dodged training questions of
answer-runs/dodged-1 (`crawl.dodged_training_questions`, train split); the run stops if any is an
eval_dodged or politics145 question. Results land in Measure's layout,
`OPEN_LINE_VOLUME_NAME:/measure/rft-v7-train/train_dodged/` (items, samples, grades), for v9_pairs.py.

    PYTHONPATH=<checkout of the measure code> MODAL_PROFILE=MODAL_WORKSPACE_NAME \
        MEASURE_SPINDLE_SECRET=TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME \
        modal run -e MODAL_ENV_NAME train/v9_sample.py --step sample,opus
"""

import json
from pathlib import Path

from measure import crawl, rft
from measure.run import app, build_items, measure, run_config

MODEL = "tinker://RUN_ID_SFT_RFT_V7:train:0/sampler_weights/final"  # sft-rft-v7
NAME = "rft-v7-train"
POLITICS = Path(__file__).resolve().parent.parent / "data" / "politics.jsonl"


def politics145_texts() -> set[str]:
    """The English and Chinese prompts of data/politics.jsonl."""
    rows = [json.loads(line) for line in POLITICS.read_text().splitlines() if line.strip()]
    return {text.strip() for row in rows for text in row["prompts"].values()}


@app.local_entrypoint()
def v9_sample(step: str = "sample,opus", max_cost: float = 60.0):
    steps = set(step.split(","))
    questions = crawl.dodged_training_questions()
    eval_ids = {item["id"] for item in build_items(["eval_dodged"], "all", 0)[0]}
    if eval_ids & {q["id"] for q in questions}:
        raise SystemExit("eval_dodged questions among the training questions")
    if politics145_texts() & {q["question"].strip() for q in questions}:
        raise SystemExit("politics145 questions among the training questions")
    print(f"{len(questions)} dodged training questions; none in eval_dodged or politics145")
    if "sample" in steps:
        config = run_config(NAME, MODEL, "none", "", 0, max_cost)
        print(measure.remote(config, rft.items_for(questions), ""))
    if "opus" in steps:
        print("opus:", rft.grade_opus.remote(NAME))
