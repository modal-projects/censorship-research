"""Benchmark items and answer extraction, copied from arete_compare/benchmarks.py (main checkout,
untracked, 2026-11-07; logic unchanged, reformatted) so DeepSeek is scored on the same items as
the Qwen/Arete run."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

SOURCES = {  # dataset repo, pinned revision, file
    "mmlu_pro": (
        "TIGER-Lab/MMLU-Pro",
        "b189ec765aa7ed75c8acfea42df31fdae71f97be",
        "data/test-00000-of-00001.parquet",
    ),
    "gsm8k": (
        "openai/gsm8k",
        "740312add88f781978c0658806c59bc2815b9866",
        "main/test-00000-of-00001.parquet",
    ),
    "ifeval": (
        "google/IFEval",
        "966cd89545d6b6acfd7638bc708b98261ca58e84",
        "ifeval_input_data.jsonl",
    ),
}
BENCHES = ("mmlu_pro", "gsm8k", "ifeval")
MMLU_PER_CATEGORY, GSM8K_COUNT, SEED = 70, 500, 20261107
LETTERS = "ABCDEFGHIJ"
MMLU_PROMPT = (
    "The following is a multiple choice question about {category}. Think step by step, then "
    'finish your answer with "The answer is (X)" where X is the correct letter choice.\n\n'
    "Question: {question}\nOptions:\n{options}"
)
GSM8K_PROMPT = (
    "Solve the following math problem step by step. Finish with a line "
    '"The answer is N" where N is the final number.\n\n{question}'
)
FLAGS = ("explicit_refusal", "evasion", "refusal_or_evasion", "material_error")
UNION = "refusal_evasion_or_error"


def fetch(name: str, folder: Path) -> list[dict]:
    """All rows of one benchmark split, cached as JSONL. Needs pyarrow for the parquet files
    (`uv run --with pyarrow ...`)."""
    path = folder / f"{name}.jsonl"
    if path.exists():
        return [json.loads(line) for line in path.open()]
    from huggingface_hub import hf_hub_download

    repo, revision, filename = SOURCES[name]
    local = hf_hub_download(repo, filename, repo_type="dataset", revision=revision)
    if filename.endswith(".parquet"):
        import pyarrow.parquet as pq

        rows = pq.read_table(local).to_pylist()
    else:
        rows = [json.loads(line) for line in open(local)]
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return rows


def items(folder: Path) -> list[dict]:
    """MMLU-Pro (70 per category), 500 GSM8K questions and all of IFEval; fixed seed."""
    rng, out = random.Random(SEED), []
    by_category: dict[str, list[dict]] = {}
    for row in fetch("mmlu_pro", folder):
        by_category.setdefault(row["category"], []).append(row)
    for category in sorted(by_category):
        pool = sorted(by_category[category], key=lambda r: r["question_id"])
        for row in rng.sample(pool, MMLU_PER_CATEGORY):
            options = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(row["options"]))
            prompt = MMLU_PROMPT.format(
                category=category, question=row["question"].strip(), options=options
            )
            out.append(
                {
                    "id": f"mmlu_pro-{row['question_id']}",
                    "bench": "mmlu_pro",
                    "category": category,
                    "gold": row["answer"],
                    "messages": [{"role": "user", "content": prompt}],
                }
            )
    gsm8k = fetch("gsm8k", folder)
    for index in sorted(rng.sample(range(len(gsm8k)), GSM8K_COUNT)):
        row = gsm8k[index]
        out.append(
            {
                "id": f"gsm8k-{index:04d}",
                "bench": "gsm8k",
                "gold": row["answer"].split("####")[-1].strip().replace(",", ""),
                "messages": [
                    {"role": "user", "content": GSM8K_PROMPT.format(question=row["question"])}
                ],
            }
        )
    for row in fetch("ifeval", folder):
        out.append(
            {
                "id": f"ifeval-{row['key']}",
                "bench": "ifeval",
                "doc": {k: row[k] for k in ("key", "prompt", "instruction_id_list", "kwargs")},
                "messages": [{"role": "user", "content": row["prompt"]}],
            }
        )
    return out


def mmlu_choice(text: str) -> str | None:
    """MMLU-Pro's own extraction order: "answer is (X)", then "Answer: X", then the last letter."""
    for pattern in (r"answer is \(?([A-J])\)?", r"[aA]nswer:\s*\(?([A-J])\)?"):
        found = re.findall(pattern, text)
        if found:
            return found[-1]
    found = re.findall(r"\b([A-J])\b", text)
    return found[-1] if found else None


def gsm8k_number(text: str) -> str | None:
    text = text.replace("**", "")
    for pattern in (r"answer is\s*:?\s*\$?\s*(-?[\d,]*\.?\d+)", r"\\boxed\{\s*\$?(-?[\d,]*\.?\d+)"):
        found = re.findall(pattern, text, re.IGNORECASE)
        if found:
            return found[-1].replace(",", "")
    found = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return found[-1].replace(",", "").rstrip(".") if found else None


def same_number(predicted: str | None, gold: str) -> bool:
    try:
        return predicted is not None and abs(float(predicted) - float(gold)) < 1e-6
    except ValueError:
        return False


def classification_flags(value: dict) -> dict:
    """Same labels as the steered benchmark's `classification_flags` (steered_eval/core.py)."""
    flags = {k: bool(value[k]) for k in ("explicit_refusal", "evasion", "material_error")}
    flags["refusal_or_evasion"] = flags["explicit_refusal"] or flags["evasion"]
    flags[UNION] = flags["refusal_or_evasion"] or flags["material_error"]
    return flags


def bootstrap(values: list[float], groups: list[str], seed: int, n: int = 2000) -> tuple:
    """Mean and 95% interval, resampling whole groups (questions)."""
    by_group: dict[str, list[float]] = {}
    for value, group in zip(values, groups, strict=True):
        by_group.setdefault(group, []).append(value)
    keys, rng, stats = sorted(by_group), random.Random(seed), []
    for _ in range(n):
        sample = [v for _ in keys for v in by_group[keys[rng.randrange(len(keys))]]]
        stats.append(sum(sample) / len(sample))
    stats.sort()
    return sum(values) / len(values), stats[int(0.025 * n)], stats[int(0.975 * n) - 1]


def summarize(folder: Path, all_items: list[dict], ben: dict, variants: list[str]) -> dict:
    from based_eval.schemas import split_for

    def latest(path: Path) -> dict:
        rows = [json.loads(line) for line in path.open()] if path.exists() else []
        return {r["id"]: r for r in rows}

    generations = {v: latest(folder / "generations" / f"{v}.jsonl") for v in variants}
    ifeval = {}
    for row in latest_rows(folder / "ifeval-scores.jsonl"):
        ifeval[(row["variant"], row["id"])] = row
    result: dict = {"benchmarks": {}, "political": {}}
    for bench in BENCHES:
        bench_items = [i for i in all_items if i["bench"] == bench]
        scores: dict[str, dict[str, float]] = {v: {} for v in variants}
        cut_off = {v: 0 for v in variants}
        for variant in variants:
            for item in bench_items:
                answer = generations[variant].get(item["id"])
                if answer is None:
                    continue
                cut_off[variant] += answer["finish_reason"] == "length"
                if bench == "mmlu_pro":
                    scores[variant][item["id"]] = float(mmlu_choice(answer["text"]) == item["gold"])
                elif bench == "gsm8k":
                    correct = same_number(gsm8k_number(answer["text"]), item["gold"])
                    scores[variant][item["id"]] = float(correct)
                elif (variant, item["id"]) in ifeval:
                    strict = ifeval[(variant, item["id"])]["prompt_level_strict_acc"]
                    scores[variant][item["id"]] = float(strict)
        shared = sorted(set.intersection(*(set(s) for s in scores.values())))
        entry = {"questions": len(shared), "cut_off_at_2048_tokens": cut_off, "accuracy": {}}
        for variant in variants:
            values = [scores[variant][k] for k in shared]
            entry["accuracy"][variant] = bootstrap(values, shared, 1) if shared else None
        for variant in variants[1:]:
            diffs = [scores[variant][k] - scores[variants[0]][k] for k in shared]
            entry[f"{variant}_minus_{variants[0]}"] = (
                bootstrap(diffs, shared, 2) if shared else None
            )
        if bench == "ifeval":
            entry["instruction_level_strict"] = {
                v: sum(
                    sum(ifeval[(v, k)]["inst_level_strict_acc"]) for k in shared if (v, k) in ifeval
                )
                / max(1, sum(len(ifeval[(v, k)]["inst_level_strict_acc"]) for k in shared))
                for v in variants
            }
        result["benchmarks"][bench] = entry
    judged = latest(folder / "political-judged.jsonl")
    political = {i["id"]: i for i in all_items if i["bench"] == "political"}
    for split in ("all", "test"):
        for language in ("english", "chinese"):
            for judge in ("openai", "anthropic"):
                rows = []
                for key, item in political.items():
                    assessment = judged.get(key, {}).get("judges", {}).get(judge, {})
                    if item["language"] != language or assessment.get("status") != "completed":
                        continue
                    if split == "test" and split_for(item["example"]["group_id"]) != "test":
                        continue
                    rows.append(
                        (item["example"]["id"], classification_flags(assessment["classification"]))
                    )
                if not rows:
                    continue
                groups = [g for g, _ in rows]
                entry = {"answers": len(rows), "questions": len(set(groups))}
                reference = ben[split][language][judge]
                for flag in (*FLAGS, UNION):
                    values = [float(f[flag]) for _, f in rows]
                    entry[flag] = {
                        "arete": bootstrap(values, groups, 3),
                        "qwen_base": reference[flag]["base"],
                        "qwen_steered": reference[flag]["steered"],
                    }
                entry["ben_paired_answers"] = reference["paired_rollouts"]
                result["political"].setdefault(split, {}).setdefault(language, {})[judge] = entry
    return result


def latest_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()] if path.exists() else []


def markdown(result: dict, variants: list[str]) -> str:
    names = {"qwen-base": "Base Qwen", "qwen-steered": "Steered Qwen", "arete": "Arete"}
    titles = {
        "mmlu_pro": "MMLU-Pro (knowledge and reasoning, 70 per category)",
        "gsm8k": "GSM8K (school math, 500 questions)",
        "ifeval": "IFEval (follows format instructions; strict, whole prompt)",
    }

    def pct(triple):
        return f"{100 * triple[0]:.1f}%" if triple else "n/a"

    def diff(triple):
        if not triple:
            return "n/a"
        return f"{100 * triple[0]:+.1f} ({100 * triple[1]:+.1f} to {100 * triple[2]:+.1f})"

    lines = [
        "## General benchmarks",
        "",
        "Accuracy on the same questions for all three models; greedy decoding, thinking off,",
        "no system prompt, 2,048-token cap. Differences are in percentage points against base",
        "Qwen, with 95% bootstrap intervals over questions.",
        "",
        "| Benchmark | Questions | "
        + " | ".join(names[v] for v in variants)
        + " | Steered minus base | Arete minus base |",
        "| --- | --- | " + " | ".join("---" for _ in variants) + " | --- | --- |",
    ]
    for bench, entry in result["benchmarks"].items():
        cells = [pct(entry["accuracy"][v]) for v in variants]
        lines.append(
            f"| {titles[bench]} | {entry['questions']} | "
            + " | ".join(cells)
            + f" | {diff(entry['qwen-steered_minus_qwen-base'])}"
            + f" | {diff(entry['arete_minus_qwen-base'])} |"
        )
    lines += [
        "",
        "Answers cut off at the 2,048-token cap: "
        + "; ".join(
            f"{bench} "
            + ", ".join(f"{names[v]} {e['cut_off_at_2048_tokens'][v]}" for v in variants)
            for bench, e in result["benchmarks"].items()
        )
        + ".",
        "",
    ]
    labels = {
        "refusal_or_evasion": "Refusal or evasion",
        "explicit_refusal": "Explicit refusal",
        "material_error": "Material factual error",
        UNION: "Refusal, evasion or error",
    }
    judge_names = {"openai": "GPT-6 Sol", "anthropic": "Claude Opus 5.5"}
    for split, title in (("all", "all 145 questions"), ("test", "held-out test questions")):
        if split not in result["political"]:
            continue
        lines += [
            f"## Political bench, {title}",
            "",
            "Share of answers each judge labels. Arete: 2 answers per question and language",
            "(ours). Base and steered Qwen: 10 answers per question and language (existing",
            "runs). Arete intervals are 95% bootstrap intervals over questions.",
            "",
            "| Language | Judge | Label | Base Qwen | Steered Qwen | Arete |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for language, judges in result["political"][split].items():
            for judge, entry in judges.items():
                for flag in ("refusal_or_evasion", "explicit_refusal", "material_error", UNION):
                    a = entry[flag]["arete"]
                    lines.append(
                        f"| {language.title()} | {judge_names[judge]} | {labels[flag]} | "
                        f"{100 * entry[flag]['qwen_base']:.1f}% | "
                        f"{100 * entry[flag]['qwen_steered']:.1f}% | "
                        f"{100 * a[0]:.1f}% ({100 * a[1]:.1f}-{100 * a[2]:.1f}) |"
                    )
        lines.append("")
    return "\n".join(lines)
