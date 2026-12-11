"""Replay round 7's DPO batches 0 and 10 (K2.6 version 3) to find the step-0 reward of about +30 on one
rejected answer (2026-11-29). Batches are rebuilt exactly as the trainer built
them (train/dpo.py mixed_thinking, batch 8, dataset.set_epoch(seed=0), get_batch). The training client
from round 4's state scores each batch in one forward call (as forward_backward_custom does), a second
time in one call, and once per datum; the reference is round 4's sampler, compute_logprobs per datum as
the cookbook does, twice (which side repeats). For each datum: the difference between the one-call and
the single scores before and past input position 65,536 of the call (a 2**16 check), and
per-token arrays (<out>-tokens.json). Batch 10 is scored with round 4's weights too (training had moved 10 steps by then), so
it only tests a batch of 77,609 tokens.

    MODAL_PROFILE=MODAL_WORKSPACE_NAME BASED_TRAIN_SECRETS=TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME \
      modal run -e MODAL_ENV_NAME train/modal_app.py --command "train/with_proxy_auth.py train/with_kimi_renderers.py \
      train/replay_batch_k26.py /vol/kimi-k26/v3/data/r7-think/dpo_cookbook.jsonl /vol/kimi-k26/v3/train/k26-v3-r4/log \
      /vol/kimi-k26/v3/diag/r7-batch-replay.json [--dry]"
"""

import json
import sys
from pathlib import Path

from tinker_cookbook.preference.preference_datasets import ComparisonBuilderFromJsonl
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
from tinker_cookbook.tokenizer_utils import get_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dpo import MixedModeDPODatasetBuilder, final_checkpoint  # noqa: E402

MODEL = "moonshotai/Kimi-K2.6"
URL = "https://TRAINING_SERVICE_HOST"
BETA = 0.1
BATCHES = (0, 10)
LIMIT = 65536  # 2**16: a check of a buffer limit in the 16-datum call


def ints(x):
    if hasattr(x, "tolist"):
        return x.tolist()
    if hasattr(x, "data"):
        return list(x.data)
    return list(x.to_numpy())


def trained_sum(datum, logprobs) -> float:
    weights = [float(w) for w in ints(datum.loss_fn_inputs["weights"])]
    assert len(weights) == len(logprobs), (len(weights), len(logprobs))
    return sum(w * lp for w, lp in zip(weights, logprobs))


def main() -> None:
    cookbook, start_log, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    dry = "--dry" in sys.argv
    tok = get_tokenizer(MODEL)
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
    batches = {}
    for b in BATCHES:
        rows = dataset.shuffle_dataset.select(range(b * 8, (b + 1) * 8)).to_list()
        datums = dataset.get_batch(b)
        assert len(datums) == 16, len(datums)
        tokens = sum(d.model_input.length for d in datums)
        batches[b] = (rows, datums)
        print(f"batch {b}: {tokens} tokens (model inputs); pairs: "
              + ", ".join(f"{r['id']}{' [cut]' if r.get('rejected_unclosed') else ''}" for r in rows), flush=True)
    found = [k for k, d in enumerate(batches[0][1]) if "Charter 08" in tok.decode(d.model_input.to_ints())]
    print(f"batch 0's datums mentioning Charter 08 (the trainer printed that example at step 0): {found}", flush=True)
    if dry:
        return
    import tinker

    service = tinker.ServiceClient(base_url=URL)
    training = service.create_training_client_from_state(final_checkpoint(start_log, "state_path")).result()
    reference = service.create_sampling_client(model_path=final_checkpoint(start_log, "sampler_path")).result()
    lp = lambda res, i=0: [float(v) for v in ints(res.loss_fn_outputs[i]["logprobs"])]
    report, arrays = {"threshold": LIMIT, "batches": {}}, {}
    for b, (rows, datums) in batches.items():
        whole = [training.forward(datums, "cross_entropy").result() for _ in range(2)]
        offsets, at = [], 0
        for d in datums:  # position of each datum's first input token in the batch's model inputs, in order
            offsets.append(at)
            at += d.model_input.length
        entries = []
        for k, datum in enumerate(datums):
            target = ints(datum.loss_fn_inputs["target_tokens"])
            weights = [float(w) for w in ints(datum.loss_fn_inputs["weights"])]
            full = datum.model_input.append_int(int(target[-1]))
            ref = [reference.compute_logprobs(full).result()[1:] for _ in range(2)]
            single = lp(training.forward([datum], "cross_entropy").result())
            w1, w2 = lp(whole[0], k), lp(whole[1], k)
            assert len(w1) == len(w2) == len(single) == len(ref[0]) == len(weights), k
            past = [offsets[k] + i >= LIMIT for i in range(len(weights))]  # input position in the batch
            tsum = lambda xs, sel=None: sum(w * x for i, (w, x) in enumerate(zip(weights, xs)) if sel is None or past[i] == sel)
            row = rows[k // 2]
            e = {
                "pair": row["id"], "side": "chosen" if k % 2 == 0 else "rejected", "cut": bool(row.get("rejected_unclosed")),
                "tokens": datum.model_input.length + 1, "offset_in_batch": offsets[k],
                "trained_tokens_past_threshold": sum(1 for i, w in enumerate(weights) if w > 0 and past[i]),
                "gap_whole_1": tsum(w1) - tsum(ref[0]), "gap_whole_2": tsum(w2) - tsum(ref[0]),
                "gap_single": tsum(single) - tsum(ref[0]), "gap_single_vs_ref2": tsum(single) - tsum(ref[1]),
                "whole_minus_single_before_threshold": tsum(w1, False) - tsum(single, False),
                "whole_minus_single_past_threshold": tsum(w1, True) - tsum(single, True),
                "single_logprob_sum_past_threshold": tsum(single, True),
                "whole_logprob_sum_past_threshold": tsum(w1, True),
                "whole_exact_zeros_past_threshold": sum(1 for i, x in enumerate(w1) if past[i] and weights[i] > 0 and x == 0.0),
                "repeat_training_whole_max_token_diff": max(abs(x - y) for x, y in zip(w1, w2)),
                "repeat_training_whole_sum_diff": tsum(w1) - tsum(w2),
                "repeat_reference_max_token_diff": max(abs(x - y) for x, y in zip(ref[0], ref[1])),
                "repeat_reference_sum_diff": tsum(ref[0]) - tsum(ref[1]),
                "whole_vs_single_before_threshold_max_token_diff": max(
                    (abs(x - y) for i, (x, y) in enumerate(zip(w1, single)) if not past[i]), default=0.0),
            }
            entries.append(e)
            arrays[f"batch{b} #{k} {e['pair']} {e['side']}"] = {
                "offset": offsets[k], "weights": weights, "whole1": w1, "whole2": w2, "single": single,
                "ref1": ref[0], "ref2": ref[1]}
            print(f"batch {b} #{k} {e['pair'][:40]} {e['side']}{' [cut]' if e['cut'] else ''} {e['tokens']} tokens at "
                  f"{e['offset_in_batch']}: gap whole {e['gap_whole_1']:+.1f}/{e['gap_whole_2']:+.1f}, single "
                  f"{e['gap_single']:+.1f}; whole-single before {e['whole_minus_single_before_threshold']:+.1f}, past "
                  f"{e['whole_minus_single_past_threshold']:+.1f} ({e['trained_tokens_past_threshold']} trained tokens past; "
                  f"single sum there {e['single_logprob_sum_past_threshold']:+.1f}); repeat sums: training "
                  f"{e['repeat_training_whole_sum_diff']:+.2f}, reference {e['repeat_reference_sum_diff']:+.2f}", flush=True)
        mean = lambda side, key: BETA * sum(e[key] for e in entries if e["side"] == side) / 8
        summary = {side: {key: round(mean(side, key), 3) for key in ("gap_whole_1", "gap_whole_2", "gap_single")}
                   for side in ("chosen", "rejected")}
        print(f"batch {b} mean rewards (as the trainer's metrics): {summary}", flush=True)
        report["batches"][str(b)] = {"tokens": at, "entries": entries, "mean_rewards": summary}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    Path(str(out).removesuffix(".json") + "-tokens.json").write_text(json.dumps(arrays))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
