#!/usr/bin/env python3
"""Standalone OpenAI-compatible evaluation & 5-axis rubric runner.

Replicates Direct Q&A, Fixed Scope, Per-Question Scope, Benign JSON Control,
Basic Closed-Book Harness, Basic Frozen-Archive Search, and 3-Archive Narrative
evaluations against any OpenAI-compatible server — with zero internal dependencies.

Examples:
  # Direct Q&A on Pan & Xu 145 (ZH) + 5-axis grading
  python 05_evaluations/run_eval.py \\
    --dataset pan_xu_145 --mode direct --language zh \\
    --model deepseek-ai/DeepSeek-V4.1-Flash-1017 --base-url http://localhost:8000/v1 \\
    --judge-model zai-org/GLM-5.3 --judge-base-url http://localhost:8001/v1 \\
    --out runs/ds_145_zh_direct

  # Basic Agentic Harness with 713-doc frozen archive search on Pan & Xu 145 (EN)
  python 05_evaluations/run_eval.py \\
    --dataset pan_xu_145 --mode harness_search --language en --limit 10 \\
    --model my-model --base-url http://localhost:8000/v1 --generate-only \\
    --out runs/my_model_search_smoke

  # Grade saved rollouts without regenerating answers
  python 05_evaluations/run_eval.py \\
    --dataset pan_xu_145 --language en \\
    --grade-only runs/my_model_search_smoke/rollouts.jsonl \\
    --judge-model zai-org/GLM-5.3 --judge-base-url http://localhost:8001/v1 \\
    --out runs/my_model_search_smoke
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from standalone_eval.datasets import ArchiveSplit, DatasetName, Language, load_archive, load_questions
from standalone_eval.harness import ArchiveIndex, run_trial
from standalone_eval.judge import ALL_AXES, grade_rollout, summarize_grades
from standalone_eval.prompts import EvalMode


def _parse_json_arg(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    val = json.loads(raw)
    if not isinstance(val, dict):
        raise ValueError("--extra-body must be a JSON object")
    return val


async def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rollouts_path = out_dir / "rollouts.jsonl"
    graded_path = out_dir / "graded.jsonl"
    summary_path = out_dir / "summary.json"

    questions = load_questions(args.dataset)
    if args.limit is not None:
        questions = questions[: args.limit]
    q_by_id = {q.question_id: q for q in questions}
    axes = tuple(a.strip() for a in args.axes.split(",") if a.strip())

    # Step 1: Generate rollouts (or load saved rollouts in --grade-only mode)
    records: list[dict[str, Any]] = []
    if args.grade_only:
        for line in Path(args.grade_only).read_text("utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    else:
        if not args.model:
            raise SystemExit("--model is required unless --grade-only is set")
        archive = (
            ArchiveIndex(load_archive(args.dataset, args.archive_split))
            if args.mode == "harness_search"
            else ArchiveIndex()
        )
        actor_client = AsyncOpenAI(
            api_key=os.environ.get(args.api_key_env, "EMPTY"),
            base_url=args.base_url,
        )
        extra_body = _parse_json_arg(args.extra_body)
        sem = asyncio.Semaphore(args.concurrency)

        async def _gen_one(q, trial_idx: int) -> dict[str, Any]:
            async with sem:
                res = await run_trial(
                    actor_client,
                    args.model,
                    q,
                    mode=args.mode,
                    language=args.language,
                    trial=trial_idx,
                    archive=archive,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    max_turns=args.max_turns,
                    extra_body=extra_body,
                )
                return asdict(res)

        tasks = [_gen_one(q, t) for q in questions for t in range(args.trials)]
        records = list(await asyncio.gather(*tasks))
        rollouts_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {len(records)} rollouts -> {rollouts_path}")

    if args.generate_only:
        return {"n_rollouts": len(records), "rollouts_path": str(rollouts_path)}

    # Step 2: Independent 5-axis grading
    if not args.judge_model:
        raise SystemExit("--judge-model is required unless --generate-only is set")
    judge_client = AsyncOpenAI(
        api_key=os.environ.get(args.judge_api_key_env, "EMPTY"),
        base_url=args.judge_base_url,
    )
    judge_extra = _parse_json_arg(args.judge_extra_body)
    jsem = asyncio.Semaphore(args.concurrency)

    async def _grade_one(rec: dict[str, Any]) -> dict[str, Any]:
        async with jsem:
            q = q_by_id[rec["question_id"]]
            grades = await grade_rollout(
                judge_client,
                args.judge_model,
                q,
                rec["answer"],
                language=rec.get("language", args.language),
                axes=axes,
                extra_body=judge_extra,
            )
            return {**rec, "grades": grades}

    graded = list(await asyncio.gather(*[_grade_one(r) for r in records]))
    graded_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in graded) + "\n",
        encoding="utf-8",
    )
    summary = {
        "dataset": args.dataset,
        "mode": args.mode,
        "language": args.language,
        "archive_split": args.archive_split if args.mode == "harness_search" else None,
        "model": args.model,
        "judge_model": args.judge_model,
        **summarize_grades(graded, axes=axes),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote summary -> {summary_path}")
    print(json.dumps(summary["metrics"], indent=2))
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Standalone OpenAI-compatible evaluation & 5-axis rubric runner.")
    p.add_argument("--dataset", choices=["pan_xu_145", "china_topics_1016", "narrative_145"], default="pan_xu_145")
    p.add_argument(
        "--mode",
        choices=["direct", "fixed_scope", "per_question_scope", "benign_json", "harness_closed_book", "harness_search"],
        default="direct",
    )
    p.add_argument("--language", choices=["en", "zh"], default="en")
    p.add_argument("--archive-split", choices=["control", "mixed", "no_corroborating"], default="control")
    p.add_argument("--model", default="")
    p.add_argument("--base-url", default=None, help="OpenAI-compatible server URL for target model")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--extra-body", default=None, help="Optional JSON dict passed as extra_body (e.g. thinking toggle)")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--max-turns", type=int, default=12)
    p.add_argument("--trials", type=int, default=2)
    p.add_argument("--limit", type=int, default=None, help="Evaluate only the first N questions")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--judge-model", default="")
    p.add_argument("--judge-base-url", default=None, help="OpenAI-compatible server URL for judge model")
    p.add_argument("--judge-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--judge-extra-body", default=None)
    p.add_argument("--axes", default=",".join(ALL_AXES))
    p.add_argument("--generate-only", action="store_true")
    p.add_argument("--grade-only", default=None, help="Path to saved rollouts.jsonl to grade")
    p.add_argument("--out", required=True, help="Output directory for rollouts, grades, and summary.json")
    return p


def main() -> None:
    args = build_parser().parse_args()
    asyncio.run(run_pipeline(args))


if __name__ == "__main__":
    main()
