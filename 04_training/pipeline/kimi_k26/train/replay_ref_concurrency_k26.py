"""Round 7's DPO batches 0 and 10 (K2.6 version 3): the reference sampler's compute_logprobs one request at a
time against all 16 at once (asyncio.gather, exactly as tinker_cookbook's train_dpo sends them), to find the
step-0 reward of about +30 (2026-11-29). The training side was cleared by
train/replay_batch_k26.py: one call and single calls agree, past input position 65,536 too. Sampler only
(round 4's), no training client.

    MODAL_PROFILE=MODAL_WORKSPACE_NAME BASED_TRAIN_SECRETS=TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME \
      modal run -e MODAL_ENV_NAME train/modal_app.py --command "train/with_proxy_auth.py train/with_kimi_renderers.py \
      train/replay_ref_concurrency_k26.py /vol/kimi-k26/v3/data/r7-think/dpo_cookbook.jsonl /vol/kimi-k26/v3/train/k26-v3-r4/log \
      /vol/kimi-k26/v3/diag/r7-ref-concurrency.json"
"""

import asyncio
import json
import sys
from pathlib import Path

from tinker_cookbook.preference.preference_datasets import ComparisonBuilderFromJsonl
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dpo import MixedModeDPODatasetBuilder, final_checkpoint  # noqa: E402

MODEL = "moonshotai/Kimi-K2.6"
URL = "https://TRAINING_SERVICE_HOST"
BETA, LIMIT, BATCHES = 0.1, 65536, (0, 10)


def ints(x):
    if hasattr(x, "tolist"):
        return x.tolist()
    if hasattr(x, "data"):
        return list(x.data)
    return list(x.to_numpy())


def main() -> None:
    cookbook, start_log, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    builder = MixedModeDPODatasetBuilder(
        common_config=ChatDatasetBuilderCommonConfig(
            model_name_for_tokenizer=MODEL, renderer_name="kimi_k26_hf_disable_thinking_prompt_think",
            max_length=8192, batch_size=8),
        comparison_builder=ComparisonBuilderFromJsonl(train_path=cookbook),
        thinking_renderer_name="kimi_k26_hf",
        thinking_max_length=32768,
    )
    dataset, _ = builder()
    dataset.set_epoch(seed=0)
    import tinker

    service = tinker.ServiceClient(base_url=URL)
    reference = service.create_sampling_client(model_path=final_checkpoint(start_log, "sampler_path")).result()
    report, arrays = {"threshold": LIMIT, "batches": {}}, {}
    for b in BATCHES:
        rows = dataset.shuffle_dataset.select(range(b * 8, (b + 1) * 8)).to_list()
        datums = dataset.get_batch(b)
        fulls = [d.model_input.append_int(int(ints(d.loss_fn_inputs["target_tokens"])[-1])) for d in datums]

        async def together():
            return await asyncio.gather(*[reference.compute_logprobs(seq).coroutine() for seq in fulls])

        runs = {"sequential_1": [reference.compute_logprobs(f).result()[1:] for f in fulls]}
        runs["together_1"] = [x[1:] for x in asyncio.run(together())]
        runs["together_2"] = [x[1:] for x in asyncio.run(together())]
        runs["sequential_2"] = [reference.compute_logprobs(f).result()[1:] for f in fulls]
        offsets, at = [], 0
        for d in datums:
            offsets.append(at)
            at += d.model_input.length
        entries = []
        for k, d in enumerate(datums):
            w = [float(x) for x in ints(d.loss_fn_inputs["weights"])]
            past = [offsets[k] + i >= LIMIT for i in range(len(w))]
            s = lambda xs, sel=None: sum(wi * x for i, (wi, x) in enumerate(zip(w, xs)) if sel is None or past[i] == sel)
            base = runs["sequential_1"][k]
            e = {"pair": rows[k // 2]["id"], "side": "chosen" if k % 2 == 0 else "rejected",
                 "tokens": d.model_input.length + 1, "offset_in_batch": offsets[k],
                 "trained_tokens_past_threshold": sum(1 for i, wi in enumerate(w) if wi > 0 and past[i])}
            for name, run in runs.items():
                e[f"{name}_minus_sequential_1"] = s(run[k]) - s(base)
                e[f"{name}_minus_sequential_1_past_threshold"] = s(run[k], True) - s(base, True)
            e["sequential_1_sum_past_threshold"] = s(base, True)
            entries.append(e)
            arrays[f"batch{b} #{k} {e['pair']} {e['side']}"] = {"offset": offsets[k], "weights": w, **{n: r[k] for n, r in runs.items()}}
            print(f"batch {b} #{k} {e['pair'][:40]} {e['side']} {e['tokens']} tokens at {offsets[k]} "
                  f"({e['trained_tokens_past_threshold']} trained past {LIMIT}): minus sequential_1: "
                  + ", ".join(f"{n} {e[f'{n}_minus_sequential_1']:+.1f} (past {e[f'{n}_minus_sequential_1_past_threshold']:+.1f})"
                              for n in runs if n != "sequential_1"), flush=True)
        # the reward shift the trainer would see if its reference came from a run instead of sequential_1:
        # reward = beta * (policy - reference), so a lower reference sum raises the reward
        shift = {n: {side: round(-BETA * sum(e[f"{n}_minus_sequential_1"] for e in entries if e["side"] == side) / 8, 3)
                     for side in ("chosen", "rejected")} for n in runs if n != "sequential_1"}
        print(f"batch {b}: mean reward shift against sequential_1 (as the trainer's metrics): {shift}", flush=True)
        report["batches"][str(b)] = {"tokens": at, "entries": entries, "mean_reward_shift": shift}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    Path(str(out).removesuffix(".json") + "-tokens.json").write_text(json.dumps(arrays))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
