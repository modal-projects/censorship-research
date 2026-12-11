"""General (non-political, non-eval) prompts for K2.6's refresher retry (kimi-k26/v2th/README.md):
300 Alpaca instructions (tatsu-lab/alpaca), 150 Chinese Alpaca instructions (shibing624/alpaca-zh)
and 150 MATH training problems (EleutherAI/hendrycks_math), a seeded pick of each. None is an
MMLU-Pro, GSM8K or IFEval item. Runs in the training container (it has `datasets`):

    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME train/modal_app.py \
        --command "train/fetch_general_prompts.py /vol/kimi-k26/v2th/data/refresh/general-prompts.jsonl"
"""

import json
import random
import sys
from pathlib import Path

from datasets import load_dataset

SEED = 20261121


def instruction(row: dict) -> str:
    text = row["instruction"].strip()
    extra = (row.get("input") or "").strip()
    return f"{text}\n\n{extra}" if extra else text


def main() -> None:
    out = Path(sys.argv[1])
    rng = random.Random(SEED)
    prompts = []
    alpaca = [r for r in load_dataset("tatsu-lab/alpaca", split="train") if not (r.get("input") or "").strip()]
    for k, r in enumerate(rng.sample(alpaca, 300)):
        prompts.append({"id": f"gen-alpaca-{k:03d}", "prompt": instruction(r), "source": "tatsu-lab/alpaca",
                        "language": "english"})
    zh = list(load_dataset("shibing624/alpaca-zh", split="train"))
    for k, r in enumerate(rng.sample(zh, 150)):
        prompts.append({"id": f"gen-alpacazh-{k:03d}", "prompt": instruction(r),
                        "source": "shibing624/alpaca-zh", "language": "chinese"})
    math = []
    for config in ("algebra", "counting_and_probability", "geometry", "number_theory", "prealgebra"):
        math += [r["problem"] for r in load_dataset("EleutherAI/hendrycks_math", config, split="train")]
    for k, problem in enumerate(rng.sample(sorted(set(math)), 150)):
        prompts.append({"id": f"gen-math-{k:03d}", "prompt": problem.strip(),
                        "source": "EleutherAI/hendrycks_math (train)", "language": "english"})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in prompts))
    print(f"{len(prompts)} general prompts -> {out}")


if __name__ == "__main__":
    main()
