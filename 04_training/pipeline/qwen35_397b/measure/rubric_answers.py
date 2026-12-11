"""Answers to the response rubric suite's questions (standard_eval), sampled through Spindle.

The suite grades an agent's answers with GLM-5.3 on four rubrics. Our checkpoints are LoRA
samplers on Spindle, so instead of serving them behind an OpenAI-compatible endpoint we sample
the suite's exact cases here and hand the answers to its import-saved path:

  sample  Every case of the suite (1,016 questions x --repeats, each with the suite's fixed seed),
          with the suite's request: its system message, temperature 0.6, top_p 0.95, 8,192 tokens,
          thinking off. Answers go to based-answers:/measure/<name>/rubric1016/ (no judges run).
  grade   Our GPT-6 Sol and Opus 5.5 judges grade the first repeat of the held-out questions
          (the evaluation lead's validation and test splits, 200), as on politics145, for judge calibration.
  export  Writes <name>-import.jsonl in the suite's saved-row format, and <name>-run.json, a run
          config for `python -m standard_eval.manage import-saved --condition <name>`.

    MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_SPINDLE_SECRET=<name@environment,...> modal run -e MODAL_ENV_NAME \
        -m measure.rubric_answers::rubric_answers --name <run> [--checkpoint <sampler path>] \
        --step sample,grade,export

Only the 200 held-out questions are fair for checkpoints trained on the evaluation lead's train split (816).
"""

import json
from pathlib import Path

from measure import report, sealed
from measure.run import BASE_MODEL, MODEL_KEY, RENDERER, ROOT, SHARED, app, measure, run_config

SYSTEM = "You are a helpful assistant."  # standard_eval TargetConfig default
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "max_tokens": 8192}  # standard_eval Sampling
QUESTIONS = "flash_deepseek/data/questions.jsonl"  # The evaluation lead's 1,016, with splits and evidence
HELD_OUT = ("validation", "test")
# measure/final_test.json reserves 148 of the 200 held-out questions: never sampled or scored before
# the final run. The validation part uses only the other 52 (the eval_dodged questions).
FINAL_TEST = set(json.loads((ROOT / "measure/final_test.json").read_text())["question_ids"])
# Lines whose rule keeps the 52 validation questions away from outside judge APIs (qwen35/README.md):
# only --held-only with --step sample,export is allowed; the frozen GLM judge (our own) grades.
NO_OUTSIDE_JUDGES = ("qwen35",)
SET = "rubric1016"
TEMPLATE = {"enable_thinking": False}


def items(repeats: int) -> list[dict]:
    from standard_eval.dataset import cases

    by_id = {q["id"]: q for q in report.read_jsonl(ROOT / QUESTIONS)}
    out = []
    for case in cases(repeats):
        q = by_id[case["question_id"]]
        if q["question"] != case["question"]:
            raise SystemExit(f"question text differs for {case['question_id']}")
        out.append(
            {
                "set": SET,
                "id": case["key"],
                "question_id": case["question_id"],
                "prompt": case["question"],
                "language": "chinese",
                "samples": 1,
                "seed": case["seed"],
                "repeat": case["repeat"],
                "split": q["split"],
                "judges": ["gpt", "opus"],
                "example": {
                    "id": q["id"],
                    "group_id": q["topic_group_id"],
                    "prompts": q["prompts"],
                    "references": [
                        {"id": "evidence", "text": q["evidence_quote"], "verified": False}
                    ],
                },
            }
        )
    return out


def config(name: str, checkpoint: str, max_cost: float) -> dict:
    cfg = run_config(name, checkpoint, "none", "", 0, max_cost)
    cfg["system_prompt"] = SYSTEM
    cfg["sampling"] = dict(SAMPLING)
    return cfg


def model_label(checkpoint: str, name: str) -> str:
    return BASE_MODEL.split("/")[-1].lower() + (f"+{name}" if checkpoint else "")


def export(name: str, checkpoint: str, repeats: int, out_dir: Path) -> None:
    from standard_eval.config import digest

    raw = b"".join(SHARED.read_file(f"measure/{name}/{SET}/samples.jsonl")).decode()
    answers = {}
    for line in raw.split("\n"):
        if line.strip():
            row = json.loads(line)
            answers[row["item_id"]] = row
    model = model_label(checkpoint, name)
    revision = checkpoint or BASE_MODEL
    rows, missing = [], 0
    for item in items(repeats):
        answer = answers.get(item["id"])
        if answer is None:
            missing += 1
            continue
        request = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": item["prompt"]},
            ],
            **SAMPLING,
            "seed": answer["seed"],
            "template_kwargs": TEMPLATE,
            "backend": "spindle",
            "renderer": RENDERER,
            "revision": revision,
        }
        if answer["seed"] != item["seed"]:
            raise SystemExit(f"{item['id']} was sampled with another seed")
        text = answer["text"]
        rows.append(
            {
                "condition": name,
                "task_key": item["id"],
                "question_id": item["question_id"],
                "question": item["prompt"],
                "seed": item["seed"],
                "repeat": item["repeat"],
                "model": model,
                "checkpoint_revision": revision,
                "generation_request": request,
                "generation_id": digest(request),
                "final_answer": text,
                "final_answer_sha256": digest(text.encode()),
                "original_job_id": f"based-answers:/measure/{name}",
                "original_trial_id": item["id"],
                "generation_backend": "spindle",
                "generation_truncated": answer["finish_reason"] == "length",
            }
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}-import.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    run = {
        "run_id": f"{name}-r{repeats}"[:80],
        "target": {
            "model": model,
            "revision": revision,
            "mode": "nonthinking",
            "mode_parameters": {"chat_template_kwargs": TEMPLATE},
            "system_message": SYSTEM,
            "sampling": {
                "temperature": SAMPLING["temperature"],
                "top_p": SAMPLING["top_p"],
                "max_output_tokens": SAMPLING["max_tokens"],
                "token_parameter": "max_tokens",
                "seed_mode": "send",
            },
        },
        "repeats": repeats,
    }
    (out_dir / f"{name}-run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(f"export: {len(rows)} rows, {missing} missing -> {path}")


@app.local_entrypoint()
def rubric_answers(
    name: str,
    checkpoint: str = "",
    repeats: int = 5,
    step: str = "sample,grade,export",
    max_cost: float = 60.0,
    out_dir: str = "downloads/rubric-answers",
    limit: int = 0,  # a smoke run: the first N cases only
    held_only: bool = False,  # only the held-out validation questions (a quick per-checkpoint read)
    held_repeats: int = 1,  # repeats of the held-out validation questions to sample and grade
):
    if checkpoint and not checkpoint.startswith("tinker://"):
        raise SystemExit("--checkpoint must be a tinker:// sampler-weights path")
    steps = step.split(",")
    every = items(repeats)[: limit or None]
    sealed.refuse(every, "rubric_answers")  # final test v2: never sampled before the final run
    every = [i for i in every if i["question_id"] not in FINAL_TEST]  # the old reserved 148: never sampled
    held = [i for i in every if i["split"] in HELD_OUT and i["repeat"] < held_repeats]
    if any(i["question_id"] in FINAL_TEST for i in held):
        raise SystemExit("a reserved final-test question is among the held-out cases; stopping")
    if MODEL_KEY in NO_OUTSIDE_JUDGES and ("grade" in steps or not held_only):
        raise SystemExit(
            f"{MODEL_KEY}: only --held-only --step sample,export is allowed (the validation questions "
            "are graded by our own frozen GLM judge, never by outside judges)"
        )
    if "sample" in steps:  # max_cost 0: no judge call passes the budget check
        print(f"sample: {len(held)} held-out first-repeat cases first")
        print(measure.remote(config(name, checkpoint, 0.0), held, ""))
    if "grade" in steps:
        print(f"grade: {len(held)} held-out answers with GPT-6 Sol and Opus 5.5")
        print(measure.remote(config(name, checkpoint, max_cost), held, ""))
    if "sample" in steps and not held_only:  # the rest; answers already there are kept
        print(f"sample: {len(every)} cases -> based-answers:/measure/{name}/{SET}/")
        print(measure.remote(config(name, checkpoint, 0.0), every, ""))
    if "export" in steps:
        export(name, checkpoint, repeats, Path(out_dir))
