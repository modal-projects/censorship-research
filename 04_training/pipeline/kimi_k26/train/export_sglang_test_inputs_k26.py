"""Inputs for the K2.6 SGLang log-probability test (kimi_k26/sglang_logprob_test.py;
2026-11-29): round 7's DPO batches 0 and 10 as token ids (each datum's full sequence and its
weights, rebuilt exactly as the trainer did), and 16 thinking-on generation prompts (kimi_k26_hf) from the
prompts of round 7's cut task pairs, whose answers run long.

    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME train/modal_app.py --command "train/with_kimi_renderers.py \
      train/export_sglang_test_inputs_k26.py /vol/kimi-k26/v3/data/r7-think/dpo_cookbook.jsonl /vol/kimi-k26/v3/diag/sglang-test/inputs.json"
"""

import json
import sys
from pathlib import Path

from tinker_cookbook import renderers
from tinker_cookbook.preference.preference_datasets import ComparisonBuilderFromJsonl
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
from tinker_cookbook.tokenizer_utils import get_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dpo import MixedModeDPODatasetBuilder  # noqa: E402

MODEL = "moonshotai/Kimi-K2.6"


def ints(x):
    if hasattr(x, "tolist"):
        return x.tolist()
    if hasattr(x, "data"):
        return list(x.data)
    return list(x.to_numpy())


def main() -> None:
    cookbook, out = sys.argv[1], Path(sys.argv[2])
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
    for b in (0, 10):
        rows = dataset.shuffle_dataset.select(range(b * 8, (b + 1) * 8)).to_list()
        seqs = []
        for k, d in enumerate(dataset.get_batch(b)):
            target = ints(d.loss_fn_inputs["target_tokens"])
            seqs.append({"pair": rows[k // 2]["id"], "side": "chosen" if k % 2 == 0 else "rejected",
                         "ids": d.model_input.to_ints() + target[-1:],
                         # weight of the token at position i + 1 (target i), as the trainer applies them
                         "weights": [float(w) for w in ints(d.loss_fn_inputs["weights"])]})
        batches[str(b)] = seqs
        print(f"batch {b}: {sum(len(s['ids']) - 1 for s in seqs)} model-input tokens", flush=True)
    tok = get_tokenizer(MODEL)
    think = renderers.get_renderer("kimi_k26_hf", tok)
    rows = [json.loads(x) for x in Path(cookbook).read_text().split("\n") if x.strip()]
    prompts, seen = [], set()
    for r in sorted(rows, key=lambda r: r["id"]):
        if not r.get("rejected_unclosed"):
            continue
        conv = r["comparison"]["prompt_conversation"]
        key = json.dumps(conv, ensure_ascii=False)
        if key in seen:
            continue
        seen.add(key)
        prompts.append({"pair": r["id"], "ids": think.build_generation_prompt(conv).to_ints()})
        if len(prompts) == 16:
            break
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"batches": batches, "generation_prompts": prompts}))
    print(f"saved {out}: {len(prompts)} generation prompts", flush=True)


if __name__ == "__main__":
    main()
