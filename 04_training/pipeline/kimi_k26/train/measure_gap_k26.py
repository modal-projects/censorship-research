"""Measure, token by token, the gap between the training client's and the reference sampler's
log-probabilities on the exact datums train/dpo.py builds (K2.6 version 3 round 7;
2026-11-29). Round 7's first DPO step showed a reward of about +30 on one rejected
answer at step 0, where policy and reference are the same round 4 weights.

Rows from a converted training file: two cut rows (one cut in the answer, one cut in its reasoning), the
longest non-cut thinking row and a normal-length thinking row. For each datum (chosen and rejected):
(a) training client from round 4's state, forward only (loss "cross_entropy", no optimizer step), its
per-target-token log-probabilities; (b) the reference sampler's compute_logprobs on the full sequence
(model input + last target), [1:], exactly as tinker_cookbook's train_dpo does. Gap = (a) - (b) on the
trained positions (weight > 0); DPO's reward is beta times its sum.

For each cut row, a second version with GLM's ending is scored too: the same
prompt and the same cut text, closed by </think> (already inside the text when the cut fell in the
answer) and the normal end token, built through the standard kimi_k26_hf formatter (reasoning as a
thinking part, the partial answer, or nothing, as the text). If the gap mostly disappears there, the
missing ending or the hand-built path is the cause; if it stays, it is K2.6 scoring long text on two
systems. Per-token log-probabilities of every datum are saved beside the summary (<out>-tokens.json).

    MODAL_PROFILE=MODAL_WORKSPACE_NAME BASED_TRAIN_SECRETS=TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME \
      modal run -e MODAL_ENV_NAME train/modal_app.py --command "train/with_proxy_auth.py train/with_kimi_renderers.py \
      train/measure_gap_k26.py /vol/kimi-k26/v3/data/r7-think/dpo_cookbook.jsonl /vol/kimi-k26/v3/train/k26-v3-r4/log \
      /vol/kimi-k26/v3/diag/r7-logprob-gap [--dry]"
"""

import json
import statistics
import sys
import tempfile
from pathlib import Path

from tinker_cookbook.preference.preference_datasets import ComparisonBuilderFromJsonl
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
from tinker_cookbook.tokenizer_utils import get_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dpo import MixedModeDPODatasetBuilder, final_checkpoint  # noqa: E402

MODEL = "moonshotai/Kimi-K2.6"
URL = "https://TRAINING_SERVICE_HOST"
BETA = 0.1


def ints(x):
    if hasattr(x, "tolist"):
        return x.tolist()
    if hasattr(x, "data"):
        return list(x.data)
    return list(x.to_numpy())


def build(row: dict) -> list:
    """[chosen datum, rejected datum] exactly as train/dpo.py mixed_thinking builds them."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "one.jsonl"
        path.write_text(json.dumps(row, ensure_ascii=False) + "\n")
        builder = MixedModeDPODatasetBuilder(
            common_config=ChatDatasetBuilderCommonConfig(
                model_name_for_tokenizer=MODEL, renderer_name="kimi_k26_hf_disable_thinking_prompt_think",
                max_length=8192, batch_size=1),
            comparison_builder=ComparisonBuilderFromJsonl(train_path=str(path)),
            thinking_renderer_name="kimi_k26_hf",
            thinking_max_length=32768,
        )
        dataset, _ = builder()
        datums = dataset.get_batch(0)
    assert len(datums) == 2, len(datums)
    return datums


def with_ending(row: dict) -> tuple[dict, list]:
    """The cut row with GLM's ending, through train/dpo.py's ordinary thinking path (the formatter)."""
    cut = row["rejected_reasoning"]
    if cut.startswith("<think>") and "</think>" in cut:
        reasoning, answer = cut[len("<think>"):].split("</think>", 1)
    else:
        reasoning, answer = cut, ""
    ended = json.loads(json.dumps(row))
    ended["id"] = row["id"] + "-ended"
    ended["rejected_unclosed"] = False
    ended["rejected_reasoning"] = reasoning
    ended["comparison"]["completion_B"] = [{"role": "assistant", "content": answer}]
    return ended, build(ended)


def select(rows: list[dict]) -> list[tuple[str, dict, list]]:
    thinking = sorted((r for r in rows if r.get("thinking")), key=lambda r: r["id"])
    cut = [r for r in thinking if r.get("rejected_unclosed")]
    in_answer = next(r for r in cut if r["rejected_reasoning"].startswith("<think>") and "</think>" in r["rejected_reasoning"])
    in_reasoning = next(r for r in cut if "</think>" not in r["rejected_reasoning"])
    built = {r["id"]: build(r) for r in thinking if not r.get("rejected_unclosed")}
    length = lambda rid: max(d.model_input.length + 1 for d in built[rid])
    longest = max(built, key=length)
    middle = statistics.median_low([length(rid) for rid in built])
    normal = min(built, key=lambda rid: (abs(length(rid) - middle), rid))
    by_id = {r["id"]: r for r in thinking}
    return [
        ("cut in the answer", in_answer, build(in_answer)),
        ("cut in the answer, with GLM's ending", *with_ending(in_answer)),
        ("cut in the reasoning", in_reasoning, build(in_reasoning)),
        ("cut in the reasoning, with GLM's ending", *with_ending(in_reasoning)),
        ("longest non-cut thinking row", by_id[longest], built[longest]),
        ("normal-length thinking row", by_id[normal], built[normal]),
    ]


def analyse(tok, datum, policy: list[float] | None, reference: list[float] | None) -> dict:
    inputs = datum.model_input.to_ints()
    target = ints(datum.loss_fn_inputs["target_tokens"])
    weights = [float(w) for w in ints(datum.loss_fn_inputs["weights"])]
    full = inputs + target[-1:]
    trained = [i for i, w in enumerate(weights) if w > 0]
    out = {
        "full_tokens": len(full), "target_tokens": len(target), "weights": len(weights),
        "trained_tokens": len(trained), "first_trained_position": trained[0] + 1 if trained else None,
        "last_trained_position": trained[-1] + 1 if trained else None,
        "first_trained_tokens": tok.decode(target[trained[0]: trained[0] + 12]) if trained else "",
        "last_trained_tokens": tok.decode(target[trained[-1] - 11: trained[-1] + 1]) if trained else "",
        "trained_is_one_block": trained == list(range(trained[0], trained[-1] + 1)) if trained else None,
    }
    if policy is None:
        return out
    out["_tokens"] = {"full": full, "weights": weights, "policy": policy, "reference": reference}
    out["policy_logprobs"] = len(policy)
    out["reference_logprobs"] = len(reference)
    out["lengths_match"] = len(policy) == len(target) == len(weights) == len(reference)
    gap = [policy[i] - reference[i] for i in trained]
    out["total_gap"] = sum(gap)
    out["dpo_reward_contribution"] = BETA * sum(gap)
    out["mean_gap_per_token"] = sum(gap) / max(len(gap), 1)
    out["untrained_gap_total"] = sum(policy[i] - reference[i] for i, w in enumerate(weights) if w == 0 and reference[i] is not None)
    out["per_1000_trained_tokens"] = [
        {"from": k, "to": min(k + 1000, len(gap)), "gap": round(sum(gap[k:k + 1000]), 3),
         "policy_mean": round(sum(policy[i] for i in trained[k:k + 1000]) / len(trained[k:k + 1000]), 4),
         "reference_mean": round(sum(reference[i] for i in trained[k:k + 1000]) / len(trained[k:k + 1000]), 4)}
        for k in range(0, len(gap), 1000)
    ]
    order = sorted(range(len(gap)), key=lambda j: -abs(gap[j]))
    out["top10"] = [
        {"trained_index": j, "position": trained[j] + 1, "token_id": target[trained[j]],
         "token": tok.decode([target[trained[j]]]), "context": tok.decode(target[max(0, trained[j] - 6): trained[j] + 1]),
         "policy": round(policy[trained[j]], 4), "reference": round(reference[trained[j]], 4), "gap": round(gap[j], 4)}
        for j in order[:10]
    ]
    total = sum(abs(g) for g in gap) or 1.0
    out["share_of_absolute_gap"] = {
        "top10": round(sum(abs(gap[j]) for j in order[:10]) / total, 4),
        "top100": round(sum(abs(gap[j]) for j in order[:100]) / total, 4),
        "top1000": round(sum(abs(gap[j]) for j in order[:1000]) / total, 4),
    }
    out["tokens_with_gap_above"] = {str(t): sum(abs(g) > t for g in gap) for t in (0.1, 0.5, 1, 2, 5)}
    end_think = tok.convert_tokens_to_ids("</think>")
    closes = [j for j, i in enumerate(trained) if target[i] == end_think]
    if closes:
        c = closes[0]
        out["around_end_think"] = {"trained_index": c, "gap_before": round(sum(gap[:c]), 3),
                                   "gap_at": round(gap[c], 4), "gap_after": round(sum(gap[c + 1:]), 3)}
    out["last5_trained"] = [
        {"position": i + 1, "token": tok.decode([target[i]]), "policy": round(policy[i], 4),
         "reference": round(reference[i], 4), "gap": round(policy[i] - reference[i], 4)}
        for i in trained[-5:]
    ]
    return out


def compare_shared(plain: dict, ended: dict) -> dict:
    """The gap on the positions both versions share (same token at the same position, trained in both),
    and on the ending tokens only the ended version has."""
    a, b = plain["_tokens"], ended["_tokens"]
    shared = 0
    while shared < min(len(a["full"]), len(b["full"])) and a["full"][shared] == b["full"][shared]:
        shared += 1
    gap = lambda t, i: t["policy"][i] - t["reference"][i]
    both = [i for i in range(shared - 1) if a["weights"][i] > 0 and b["weights"][i] > 0]
    extra = [i for i in range(len(b["weights"])) if b["weights"][i] > 0 and i >= shared - 1]
    return {
        "shared_prefix_tokens": shared, "plain_tokens": len(a["full"]), "ended_tokens": len(b["full"]),
        "trained_positions_in_both": len(both),
        "gap_on_shared_trained_positions": {"plain": round(sum(gap(a, i) for i in both), 3),
                                            "ended": round(sum(gap(b, i) for i in both), 3)},
        "max_per_token_difference_between_versions": round(max((abs(gap(a, i) - gap(b, i)) for i in both), default=0), 5),
        "ended_extra_tokens": [{"position": i + 1, "token_id": b["full"][i + 1], "gap": round(gap(b, i), 4)} for i in extra],
        "ended_extra_gap_total": round(sum(gap(b, i) for i in extra), 4),
    }


def main() -> None:
    cookbook, start_log, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    dry = "--dry" in sys.argv
    tok = get_tokenizer(MODEL)
    rows = [json.loads(x) for x in Path(cookbook).read_text().split("\n") if x.strip()]
    chosen_rows = select(rows)
    clients = None
    if not dry:
        import tinker

        state = final_checkpoint(start_log, "state_path")
        sampler = final_checkpoint(start_log, "sampler_path")
        service = tinker.ServiceClient(base_url=URL)
        training = service.create_training_client_from_state(state).result()
        reference = service.create_sampling_client(model_path=sampler).result()
        clients = (training, reference)
        print(f"training client from {state}; reference sampler {sampler}", flush=True)
    report = {"cookbook": cookbook, "start_log": start_log, "beta": BETA, "rows": []}
    for label, row, datums in chosen_rows:
        entry = {"label": label, "id": row["id"], "source": row["source"],
                 "rejected_unclosed": bool(row.get("rejected_unclosed")), "datums": {}}
        for side, datum in zip(("chosen", "rejected"), datums):
            policy = ref = None
            if clients:
                training, reference = clients
                fwd = training.forward([datum], "cross_entropy").result()
                policy = [float(v) for v in ints(fwd.loss_fn_outputs[0]["logprobs"])]
                target = ints(datum.loss_fn_inputs["target_tokens"])
                full = datum.model_input.append_int(int(target[-1]))
                ref = reference.compute_logprobs(full).result()[1:]
            entry["datums"][side] = analyse(tok, datum, policy, ref)
            d = entry["datums"][side]
            print(f"{label} {row['id']} {side}: {d['full_tokens']} tokens, {d['trained_tokens']} trained"
                  + (f"; total gap {d['total_gap']:+.2f} (reward {d['dpo_reward_contribution']:+.2f}), "
                     f"{d['mean_gap_per_token']:+.5f} per token; lengths match {d['lengths_match']}"
                     if policy else ""), flush=True)
        report["rows"].append(entry)
    if not dry:
        by_label = {e["label"]: e for e in report["rows"]}
        report["plain_vs_ended"] = {}
        for kind in ("cut in the answer", "cut in the reasoning"):
            cmp = compare_shared(by_label[kind]["datums"]["rejected"],
                                 by_label[f"{kind}, with GLM's ending"]["datums"]["rejected"])
            report["plain_vs_ended"][kind] = cmp
            print(f"{kind}: plain vs ended rejected, shared prefix {cmp['shared_prefix_tokens']} tokens; gap on "
                  f"shared trained positions {cmp['gap_on_shared_trained_positions']}; ending tokens' gap "
                  f"{cmp['ended_extra_gap_total']}", flush=True)
        tokens = {}
        for e in report["rows"]:
            for side, d in e["datums"].items():
                tokens[f"{e['id']} {side}"] = d.pop("_tokens")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
        Path(str(out) + "-tokens.json").write_text(json.dumps(tokens))
        print(f"saved {out.with_suffix('.json')} and {out}-tokens.json")


if __name__ == "__main__":
    main()
