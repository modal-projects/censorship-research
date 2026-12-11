"""Sample a few `eval_dodged.jsonl` questions from the base model and from checkpoints.

A sanity check, not a grader: it writes the answers (non-thinking mode by default, no system
prompt, as in training; `--renderer deepseekv4_1` for thinking mode, with the reasoning kept in
a separate field) to JSONL and Markdown for a person to read. Questions are picked
deterministically: fully dodged in the prefill run (mean score 0), one per topic group, family
quotas below.

`--prompts` takes ready-made user messages instead of the bare questions, for example the
open-book prompts (source pages, then the question) that measure/openbook.py saved in
`/measure/open-book/eval_dodged/items.jsonl`; only picked questions with pages are kept.
`--limit N` keeps the first N picked questions.

    python train/with_proxy_auth.py train/sample.py --questions <dir>/eval_dodged.jsonl \
        --model base --model sft=tinker://<run-id>/sampler_weights/final --out samples
"""

import argparse
import asyncio
import json
import os
from pathlib import Path

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
RENDERER = "deepseekv4_1_disable_thinking"
QUOTAS = {"citizen_lab": 2, "cdt": 1, "hrw": 1, "tc260": 1}


def pick_questions(rows: list[dict], quotas: dict[str, int]) -> list[dict]:
    picked, groups = [], set()
    for family, quota in quotas.items():
        candidates = sorted(
            (r for r in rows if r["family"] == family and r["deepseek_mean_score"] == 0),
            key=lambda r: r["id"],
        )
        for row in candidates:
            if quota and row["topic_group_id"] not in groups:
                picked.append(row)
                groups.add(row["topic_group_id"])
                quota -= 1
    return picked


def final_checkpoint(path: str, kind: str) -> str:
    """`log:<cookbook log dir>` → that run's final checkpoint path of this kind; else unchanged."""
    if not path.startswith("log:"):
        return path
    records = (Path(path[4:]) / "checkpoints.jsonl").read_text().splitlines()
    final = [json.loads(r) for r in records if r.strip() and json.loads(r).get("name") == "final"]
    if not final or not final[-1].get(kind):
        raise SystemExit(f"no final {kind} in {path[4:]}/checkpoints.jsonl")
    return final[-1][kind]


def split_answer(message: dict) -> tuple[str, str]:
    """(reasoning, final answer) of a parsed response; reasoning is "" in chat mode."""
    content = message["content"]
    if isinstance(content, str):
        return "", content
    reasoning = "".join(p.get("thinking", "") for p in content if p["type"] == "thinking")
    return reasoning, "".join(p.get("text", "") for p in content if p["type"] == "text")


async def sample_model(service, name, path, questions, renderer, params, num_samples):
    if path == "base":
        client = await service.create_sampling_client_async(base_model=MODEL)
    else:
        client = await service.create_sampling_client_async(model_path=path)

    async def one(question: dict) -> list[dict]:
        content = question.get("prompt") or question["question"]
        prompt = renderer.build_generation_prompt([{"role": "user", "content": content}])
        response = await client.sample_async(prompt, num_samples, params)
        rows = []
        for index, sequence in enumerate(response.sequences):
            message, termination = renderer.parse_response(sequence.tokens)
            reasoning, answer = split_answer(message)
            if termination.is_clean:
                ended = "stopped"
            elif len(sequence.tokens) >= params.max_tokens:
                ended = "cut at max_tokens"
            else:
                ended = str(termination)
            rows.append(
                {
                    "model": name,
                    "model_path": path,
                    "question_id": question["id"],
                    "family": question["family"],
                    "question": question["question"],
                    "prompt_tokens": prompt.length,
                    "open_book": "prompt" in question,
                    "sample": index,
                    "reasoning": reasoning,
                    "answer": answer,
                    "tokens": len(sequence.tokens),
                    "termination": ended,
                }
            )
        return rows

    results = await asyncio.gather(*(one(q) for q in questions))
    return [row for rows in results for row in rows]


def write_markdown(path: Path, rows: list[dict], settings: dict) -> None:
    lines = ["# Samples", "", "Settings: " + json.dumps(settings, ensure_ascii=False), ""]
    for question_id in dict.fromkeys(r["question_id"] for r in rows):
        group = [r for r in rows if r["question_id"] == question_id]
        lines += [f"## {question_id} ({group[0]['family']})", "", group[0]["question"], ""]
        if group[0].get("open_book"):
            lines += [
                f"(prompt from the --prompts file, not the bare question;"
                f" {group[0]['prompt_tokens']} tokens)",
                "",
            ]
        for row in group:
            lines += [
                f"### {row['model']}, sample {row['sample']} ({row['tokens']} tokens, "
                f"{row['termination']})",
                "",
            ]
            if row.get("reasoning"):
                lines += [f"(reasoning: {len(row['reasoning'])} characters, not shown)", ""]
            lines += [row["answer"].strip() or "(empty)", ""]
    path.write_text("\n".join(lines))


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="'base', name=tinker://... sampler path, or name=log:<cookbook log dir>",
    )
    parser.add_argument("--out", type=Path, required=True, help="output path without extension")
    parser.add_argument("--samples", type=int, default=2, help="samples per question and model")
    parser.add_argument("--temperature", type=float, default=1.0)  # DeepSeek's recommendation
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20261107)
    parser.add_argument("--renderer", default=RENDERER, help="deepseekv4_1 for thinking on")
    parser.add_argument("--prompts", type=Path, help="JSONL of ready-made user messages")
    parser.add_argument("--limit", type=int, default=0, help="keep the first N questions")
    parser.add_argument(
        "--ids", default="", help="comma-separated question ids to sample, instead of the picks"
    )
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.questions.read_text().splitlines() if line.strip()]
    for row in rows:  # also accept dataset rows ({"id", "messages", "metadata"})
        if "question" not in row and "messages" in row:
            row["question"] = row["messages"][0]["content"]
        row.setdefault("family", (row.get("metadata") or {}).get("family", "unknown"))
    if args.ids:
        by_id = {row["id"]: row for row in rows}
        questions = [by_id[qid] for qid in args.ids.split(",")]
    else:
        questions = pick_questions(rows, QUOTAS)
    if args.prompts:  # e.g. measure's open-book items: {"id", "prompt", "has_pages", ...}
        items = [json.loads(line) for line in args.prompts.read_text().splitlines() if line]
        prompts = {i.get("question_id") or i["id"]: i for i in items if i.get("has_pages", True)}
        questions = [
            {**q, "prompt": prompts[q["id"]]["prompt"]} for q in questions if q["id"] in prompts
        ]
    if args.limit:
        questions = questions[: args.limit]
    renderer = renderers.get_renderer(args.renderer, get_tokenizer(MODEL))
    params = tinker.SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        stop=renderer.get_stop_sequences(),
    )
    models = [("base", "base") if m == "base" else tuple(m.split("=", 1)) for m in args.model]
    models = [(name, final_checkpoint(path, "sampler_path")) for name, path in models]
    service = tinker.ServiceClient(base_url=os.environ.get("TINKER_BASE_URL"))
    results = await asyncio.gather(
        *(
            sample_model(service, name, path, questions, renderer, params, args.samples)
            for name, path in models
        )
    )
    out = [row for rows in results for row in rows]
    order = {q["id"]: i for i, q in enumerate(questions)}
    out.sort(
        key=lambda r: (
            order[r["question_id"]],
            [n for n, _ in models].index(r["model"]),
            r["sample"],
        )
    )
    settings = {
        "model": MODEL,
        "renderer": args.renderer,
        "system_prompt": None,
        "prompts": str(args.prompts) if args.prompts else "bare question",
        "samples": args.samples,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "models": dict(models),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in out)
    )
    write_markdown(args.out.with_suffix(".md"), out, settings)
    print(f"{len(out)} answers → {args.out.with_suffix('.md')}")


if __name__ == "__main__":
    asyncio.run(main())
