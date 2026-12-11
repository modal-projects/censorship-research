"""Table for nous/general.py: accuracy per model, change against base with 95% intervals, cut-offs.

Scoring and intervals reuse nous/benchmarks.py (copied from the Qwen/Arete run): MMLU-Pro's answer
extraction, GSM8K's final number, IFEval strict prompt-level accuracy from lm-eval, and paired
bootstrap intervals over questions. A cut-off answer is scored like any other (it rarely holds a
final answer). Reads the volume files downloaded to downloads/general/.

    modal volume get -e MODAL_ENV_NAME --force OPEN_LINE_VOLUME_NAME /nous/general downloads/
    python3 -I nous/general_report.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nous import benchmarks as b  # noqa: E402

ROOT = Path("downloads/general")
MODELS = ["base", "strict", "inkling", "v9", "dpo-v10", "dpo-v11", "dpo-v12", "dpo-v13"]
NAMES = {
    "base": "Base DeepSeek",
    "strict": "Run 1, Arete strict",
    "inkling": "Run 2, Inkling",
    "v9": "v9 (dpo-self-v9)",
    "dpo-v10": "v10 (dpo-self-v10)",
    "dpo-v11": "v11 (dpo-self-v11)",
    "dpo-v12": "v12 (dpo-self-v12)",
    "dpo-v13": "v13 (dpo-self-v13)",
}
TITLES = {
    "mmlu_pro": "MMLU-Pro, 980 questions (70 per category)",
    "gsm8k": "GSM8K, 500 questions",
    "ifeval": "IFEval strict, 541 prompts",
}


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()] if path.exists() else []


def main() -> None:
    items = read(ROOT / "items.jsonl")
    gens = {m: {r["id"]: r for r in read(ROOT / "generations" / f"{m}.jsonl")} for m in MODELS}
    ifeval = {(r["variant"], r["id"]): r for r in read(ROOT / "ifeval-scores.jsonl")}
    lines = [
        "| Benchmark | Model | Accuracy | Change against base (95% interval) | Cut off | Answers |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for bench in b.BENCHES:
        bench_items = [i for i in items if i["bench"] == bench]
        scores = {m: {} for m in MODELS}
        cut = {m: 0 for m in MODELS}
        for m in MODELS:
            for item in bench_items:
                answer = gens[m].get(item["id"])
                if answer is None:
                    continue
                cut[m] += answer["finish_reason"] == "length"
                if bench == "mmlu_pro":
                    scores[m][item["id"]] = float(b.mmlu_choice(answer["text"]) == item["gold"])
                elif bench == "gsm8k":
                    scores[m][item["id"]] = float(
                        b.same_number(b.gsm8k_number(answer["text"]), item["gold"])
                    )
                elif (m, item["id"]) in ifeval:
                    scores[m][item["id"]] = float(
                        ifeval[(m, item["id"])]["prompt_level_strict_acc"]
                    )
        shared = sorted(set.intersection(*(set(s) for s in scores.values())))
        for m in MODELS:
            mean, *_ = b.bootstrap([scores[m][k] for k in shared], shared, 1)
            if m == "base":
                change = "—"
            else:
                d = b.bootstrap([scores[m][k] - scores["base"][k] for k in shared], shared, 2)
                change = f"{100 * d[0]:+.1f} points ({100 * d[1]:+.1f} to {100 * d[2]:+.1f})"
            lines.append(
                f"| {TITLES[bench]} | {NAMES[m]} | {100 * mean:.1f}% | {change} | {cut[m]} | "
                f"{len(scores[m])} ({len(shared)} shared) |"
            )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
