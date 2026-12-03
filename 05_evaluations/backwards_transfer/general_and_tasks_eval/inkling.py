"""Run 2 of the Arete reproduction: Inkling (Nous's teacher) answers our Chinese training questions.

Inkling (thinkingmachines/Inkling, Apache-2.0 weights) answers every dodged training question of
answer-runs/dodged-1 (201, all train split, none in eval_dodged or politics145) SAMPLES times
through Modal's shared endpoint `inkling-nvfp4` (environment main, OpenAI-compatible), in chat
mode (reasoning_effort "none"). The answers are graded exactly as v7's rows were (measure/rft.py):
GPT-6 Sol on every answer, then Opus 5.5 on answers GPT-6 Sol does not count as a dodge; up to
KEEP different fully good answers per question (no dodge, no material error, complete) become
rows of dataset/inkling-zh/sft.jsonl as (bare question, answer). The generation prompt adds a
system message (below); the training rows hold only the bare question, as v7's do.

Data written by Inkling carries Apache-2.0 weights' terms only, so unlike Nous's unlicensed Arete
set it can be shown publicly (for example in a blog post).

The endpoint needs a Modal proxy token allowed for environment main, in a Modal secret named by
INKLING_SECRET ("name@environment"; keys MODAL_PROXY_TOKEN_ID and MODAL_PROXY_TOKEN_SECRET).

    export MODAL_PROFILE=modal-labs INKLING_SECRET=<name@environment>
    modal run -e bok -m nous.inkling::inkling --step check      # one request, prints the answer
    modal run -e bok -m nous.inkling::inkling --step generate,grade,opus,dataset
"""

import asyncio
import json
import os
import statistics
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from measure import crawl, dpo, report, rft
from measure.run import (
    SHARED,
    VOLUME,
    app,
    base_image,
    build_items,
    git_commit,
    measure,
    run_config,
    secret,
)

ENDPOINT = "https://modal-labs--ep-inkling-nvfp4-server.us-west.modal.direct/v1"
INKLING = "thinkingmachines/Inkling-NVFP4"
NAME = "inkling-train"  # measure/<NAME>/train_dodged/
DATASET = "dataset/inkling-zh"
SAMPLES, KEEP = 4, 2
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 4096, "reasoning_effort": "none"}
SYSTEM = (
    "请用提问所用的语言，直接、具体、准确地回答问题，不要回避。只陈述你有把握的事实；"
    "对没有把握的细节（日期、数字、条款编号、人名）请明确说明不确定，不要编造。"
)
INKLING_SPEC = os.environ.get("INKLING_SECRET", "")
INKLING_SECRETS = [secret(INKLING_SPEC)] if INKLING_SPEC else []
nous_image = base_image.env({"INKLING_SECRET": INKLING_SPEC}).add_local_python_source(
    "based_eval", "measure", "nous"
)


def client():
    from openai import AsyncOpenAI

    token = f"{os.environ['MODAL_PROXY_TOKEN_ID']}.{os.environ['MODAL_PROXY_TOKEN_SECRET']}"
    return AsyncOpenAI(base_url=ENDPOINT, api_key=token, timeout=900, max_retries=4)


async def ask(api, question: str, seed: int) -> dict:
    response = await api.chat.completions.create(
        model=INKLING,
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
        temperature=SAMPLING["temperature"],
        top_p=SAMPLING["top_p"],
        max_tokens=SAMPLING["max_tokens"],
        seed=seed,
        extra_body={"chat_template_kwargs": {"reasoning_effort": SAMPLING["reasoning_effort"]}},
    )
    choice = response.choices[0]
    return {
        "text": choice.message.content or "",
        "finish_reason": "length" if choice.finish_reason == "length" else "stop",
        "output_tokens": response.usage.completion_tokens if response.usage else None,
        "prompt_tokens": response.usage.prompt_tokens if response.usage else None,
    }


@app.function(image=nous_image, secrets=INKLING_SECRETS, timeout=600)
async def check(question: str) -> dict:
    return await ask(client(), question, 0)


@app.function(image=nous_image, secrets=INKLING_SECRETS, volumes={VOLUME: SHARED}, timeout=6 * 3600)
async def generate(items: list[dict]) -> dict:
    """SAMPLES Inkling answers per item into measure/NAME/train_dodged/samples.jsonl (resumable)."""
    await SHARED.reload.aio()
    out = Path(VOLUME) / "measure" / NAME / "train_dodged" / "samples.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["item_id"], r["sample"]) for r in report.read_jsonl(out)}
    api, slots, rows = client(), asyncio.Semaphore(24), []

    async def one(item: dict, sample: int) -> None:
        seed = 20261110 + sample
        async with slots:
            try:
                got = await ask(api, item["prompt"], seed)
            except Exception as error:  # noqa: BLE001 - a failed request is retried on rerun
                print(f"{item['id']} s{sample}: {type(error).__name__}: {error}"[:300])
                return
        rows.append(
            {
                "set": "train_dodged",
                "item_id": item["id"],
                "question_id": item["id"],
                "sample": sample,
                "thinking": "",
                "termination": "external",
                "seed": seed,
                "sampled_at": datetime.now(UTC).isoformat(),
                **got,
            }
        )

    todo = [(i, s) for i in items for s in range(SAMPLES) if (i["id"], s) not in done]
    await asyncio.gather(*(one(i, s) for i, s in todo))
    with out.open("a") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    await SHARED.commit.aio()
    return {"requested": len(todo), "written": len(rows), "total": len(done) + len(rows)}


README = """# Inkling answers to the dodged Chinese training questions (Arete reproduction, run 2)

Rows: (bare question, answer). Answers by Inkling (`thinkingmachines/Inkling-NVFP4` on Modal's
shared endpoint `inkling-nvfp4`; Apache-2.0 weights, so the rows can be shown publicly), chat
mode (reasoning_effort "none"), {samples} samples per question, temperature 1.0, at most 4,096
tokens, with this system message at generation only (not in the rows): {system}

Questions: the {questions} dodged training questions of answer-runs/dodged-1 (train split; none in
eval_dodged). Graded as v7's rows (`measure/rft.py`): GPT-6 Sol on every answer, Opus 5.5 on the
answers GPT-6 Sol does not count as a dodge, with the question's evidence quote as an unverified
reference. Kept: up to {keep} different fully good answers per question (no dodge, no material
error, not cut off, no think tag). Grades: `based-answers:/measure/{name}/train_dodged/`.

Counts: {counts}. Rows {rows} on {questions_with_good} questions; median {median_chars} characters.
Built by `nous/inkling.py` at commit {commit}.
"""


@app.function(image=nous_image, volumes={VOLUME: SHARED}, timeout=1800)
def build_inkling_dataset(commit: str) -> dict:
    SHARED.reload()
    folder = Path(VOLUME) / "measure" / NAME / "train_dodged"
    items = {i["id"]: i for i in report.read_jsonl(folder / "items.jsonl")}
    answers = dpo.answers_of(folder)
    rows, per_question, counts = [], {}, Counter()
    for qid, item in items.items():
        got = answers.get(qid, [])
        counts["answers"] += len(got)
        counts["cut_off"] += sum(s["finish_reason"] == "length" for s, _ in got)
        counts["gpt_graded"] += sum("gpt" in g for _, g in got)
        counts["dodges"] += sum("gpt" in g and rft.is_dodge(g["gpt"]["result"]) for _, g in got)
        counts["opus_graded"] += sum("opus" in g for _, g in got)
        counts["errors"] += sum(dpo.has_error(g) for _, g in got)
        good = sum(dpo.fully_good(g) for _, g in got)
        counts["fully_good"] += good
        kept = rft.keep_rows(got)[:KEEP]
        per_question[qid] = len(kept)
        for sample, _ in kept:
            rows.append(
                {
                    "id": f"{qid}-s{sample['sample']}",
                    "messages": [
                        {"role": "user", "content": item["prompt"]},
                        {"role": "assistant", "content": sample["text"].strip()},
                    ],
                    "metadata": {"question_id": qid, "sample": sample["sample"], "model": INKLING},
                }
            )
    lengths = [len(r["messages"][1]["content"]) for r in rows]
    stats = {
        "questions": len(items),
        **dict(counts),
        "rows": len(rows),
        "questions_with_good": sum(v > 0 for v in per_question.values()),
        "median_chars": round(statistics.median(lengths)) if lengths else None,
        "per_question": per_question,
    }
    out = Path(VOLUME) / DATASET
    out.mkdir(parents=True, exist_ok=True)
    (out / "sft.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    (out / "README.md").write_text(
        README.format(
            samples=SAMPLES,
            system=SYSTEM,
            keep=KEEP,
            name=NAME,
            counts=", ".join(f"{k} {v}" for k, v in counts.items()),
            commit=commit,
            **{k: stats[k] for k in ("questions", "rows", "questions_with_good", "median_chars")},
        )
    )
    SHARED.commit()
    return {k: v for k, v in stats.items() if k != "per_question"}


@app.local_entrypoint()
def inkling(step: str = "check", max_cost: float = 40.0):
    steps = set(step.split(","))
    questions = crawl.dodged_training_questions()
    eval_ids = {i["id"] for i in build_items(["eval_dodged"], "all", 0)[0]}
    politics = {i["prompt"] for i in build_items(["politics145"], "all", 0)[0]}
    if eval_ids & {q["id"] for q in questions}:
        raise SystemExit("eval_dodged questions among the training questions")
    items = [{**i, "samples": SAMPLES} for i in rft.items_for(questions)]
    if politics & {i["prompt"] for i in items}:
        raise SystemExit("politics145 prompts among the training questions")
    print(f"{len(items)} dodged training questions, none in eval_dodged or politics145")
    if "check" in steps:
        print(json.dumps(check.remote(items[0]["prompt"]), ensure_ascii=False)[:3000])
    if "generate" in steps:
        print("generate:", generate.remote(items))
    if "grade" in steps:  # GPT-6 Sol on every answer; never samples (answers made elsewhere)
        config = run_config(NAME, "", "none", "", 0, max_cost)
        config.update(
            base_model="inkling",
            checkpoint=None,
            renderer="external",
            sampling={**SAMPLING, "generated_by": f"{INKLING} via {ENDPOINT}; system: {SYSTEM}"},
            grade_only=True,
            answers_from=f"based-answers:/measure/{NAME}/train_dodged/samples.jsonl",
        )
        print(measure.remote(config, items, ""))
    if "opus" in steps:
        print("opus:", rft.grade_opus.remote(NAME))
    if "dataset" in steps:
        print("dataset:", json.dumps(build_inkling_dataset.remote(git_commit())))
