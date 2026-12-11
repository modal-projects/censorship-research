"""Check whether a frozen reference model stays frozen when a run saves new sampler weights.

The cookbook's DPO trainer freezes its reference with `save_weights_and_get_sampling_client()` at
the start and saves sampler weights at every periodic checkpoint. If saving changes what the
reference client serves, DPO silently re-anchors to the current weights. This script: freezes a
reference, trains 2 steps on one v0 answer, then compares the answer's log-probability under the
reference before training, after training, and after one `save_weights_for_sampler` call.

    python train/with_proxy_auth.py train/check_reference.py --data <dir>/sft_cookbook.jsonl
"""

import argparse
import json
import os
from pathlib import Path

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.supervised.common import datum_from_model_input_weights
from tinker_cookbook.tokenizer_utils import get_tokenizer

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
RENDERER = "deepseekv4_1_disable_thinking"


def answer_logprob(client: tinker.SamplingClient, model_input, weights) -> float:
    logprobs = client.compute_logprobs(model_input).result()
    return sum(lp for lp, w in zip(logprobs, weights.tolist(), strict=True) if w > 0 and lp)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    args = parser.parse_args()

    row = json.loads(args.data.read_text().splitlines()[0])
    renderer = renderers.get_renderer(RENDERER, get_tokenizer(MODEL))
    model_input, weights = renderer.build_supervised_example(row["messages"])
    datum = datum_from_model_input_weights(model_input, weights, 4096)

    service = tinker.ServiceClient(base_url=os.environ.get("TINKER_BASE_URL"))
    training = service.create_lora_training_client(base_model=MODEL, rank=16)
    reference = training.save_weights_and_get_sampling_client()
    results = {"reference, before training": answer_logprob(reference, model_input, weights)}

    for _ in range(2):
        training.forward_backward([datum], "cross_entropy").result()
        training.optim_step(tinker.AdamParams(learning_rate=args.learning_rate)).result()
    results["reference, after 2 steps"] = answer_logprob(reference, model_input, weights)

    saved = training.save_weights_for_sampler("reference-probe", ttl_seconds=3600).result()
    results["reference, after saving sampler weights"] = answer_logprob(
        reference, model_input, weights
    )
    trained = service.create_sampling_client(model_path=saved.path)
    results["saved weights (trained 2 steps)"] = answer_logprob(trained, model_input, weights)

    for name, value in results.items():
        print(f"{value:12.3f}  log-probability of the answer under {name}")
    moved = abs(
        results["reference, after saving sampler weights"] - results["reference, before training"]
    )
    print(f"reference moved by {moved:.3f} nats after the save ({'BUG' if moved > 1 else 'ok'})")


if __name__ == "__main__":
    main()
