"""Compare checkpoints by the log-probability they give a few dataset v0 answers.

Prints, for the base model and each sampler path, the summed log-probability of the first N SFT
answers (nats; higher means the model finds the answer more likely). Training on an answer should
raise it, and two different checkpoints should give different numbers. Identical numbers for
checkpoints saved at different steps of one run mean the paths serve the same weights.

    python train/with_proxy_auth.py train/compare_checkpoints.py --data <dir>/sft_cookbook.jsonl \
        --model base --model step12=tinker://.../sampler_weights/000012 ...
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


async def answer_logprobs(service, path: str, examples) -> list[float]:
    if path == "base":
        client = await service.create_sampling_client_async(base_model=MODEL)
    else:
        client = await service.create_sampling_client_async(model_path=path)
    results = await asyncio.gather(
        *(client.compute_logprobs_async(model_input) for model_input, _ in examples)
    )
    return [
        sum(lp for lp, w in zip(logprobs, weights.tolist(), strict=True) if w > 0 and lp)
        for logprobs, (_, weights) in zip(results, examples, strict=True)
    ]


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True, help="'base' or name=path")
    parser.add_argument("--n", type=int, default=3)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.data.read_text().splitlines()[: args.n]]
    renderer = renderers.get_renderer(RENDERER, get_tokenizer(MODEL))
    examples = [renderer.build_supervised_example(row["messages"]) for row in rows]
    models = [("base", "base") if m == "base" else tuple(m.split("=", 1)) for m in args.model]
    service = tinker.ServiceClient(base_url=os.environ.get("TINKER_BASE_URL"))
    results = await asyncio.gather(*(answer_logprobs(service, p, examples) for _, p in models))
    print("summed log-probability of each answer (nats), then the mean")
    for (name, path), values in zip(models, results, strict=True):
        cells = "  ".join(f"{v:9.2f}" for v in values)
        print(f"{name:>24}  {cells}  mean {sum(values) / len(values):9.2f}  {path}")


if __name__ == "__main__":
    asyncio.run(main())
