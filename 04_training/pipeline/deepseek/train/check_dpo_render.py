"""Check a round's own mixed-mode DPO file as train/dpo.py renders it (DeepSeek V4.1; recipe
version 3, train/dsv3/README.md "Change 1"). No server calls.

Every datum (a chosen and a rejected per row) must:
- start with exactly the sampler's prompt for its row's mode (thinking off: the prompt ends with
  `<｜Assistant｜></think>`; thinking on: with `<｜Assistant｜><think>`);
- train exactly its answer and the end token, with no think tag, for a thinking-off row; and
  exactly `reasoning</think>answer` and the end token for a thinking-on row;
- not be truncated (prompt plus answer within the row's maximum length).
Rows of the last partial batch are dropped by the trainer and are not checked.
Writes a JSON summary; exits 1 on any failure.

    python train/check_dpo_render.py <dpo_cookbook.jsonl> <out json> [<max length off> <max length on>]
"""

import json
import os
import sys
from collections import Counter
from pathlib import Path

from tinker_cookbook import renderers
from tinker_cookbook.preference.preference_datasets import ComparisonBuilderFromJsonl
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
from tinker_cookbook.tokenizer_utils import get_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dpo import MixedModeDPODatasetBuilder  # noqa: E402

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
PLAIN, THINKING = "deepseekv4_1_disable_thinking", "deepseekv4_1"
EOS = "<｜end▁of▁sentence｜>"


def ints(t) -> list[int]:
    return [int(x) for x in (t.data if hasattr(t, "data") else t.to_numpy().tolist())]


def main() -> None:
    path, out = sys.argv[1], sys.argv[2]
    off_max = int(sys.argv[3]) if len(sys.argv) > 3 else 8192
    on_max = int(sys.argv[4]) if len(sys.argv) > 4 else 32768
    tok = get_tokenizer(MODEL)
    rows = [json.loads(x) for x in open(path).read().split("\n") if x.strip()]
    plain_r, think_r = renderers.get_renderer(PLAIN, tok), renderers.get_renderer(THINKING, tok)
    expected = {}  # (prompt tokens, trained text) -> (row id, side, thinking)
    for r in rows:
        conv = r["comparison"]["prompt_conversation"]
        thinking = bool(r.get("thinking"))
        prompt = tuple((think_r if thinking else plain_r).build_generation_prompt(conv).to_ints())
        for side, key in (("chosen", "completion_A"), ("rejected", "completion_B")):
            answer = r["comparison"][key][0]["content"]
            reasoning = r.get(f"{side}_reasoning", "") if thinking else ""
            trained = (reasoning + "</think>" if thinking else "") + answer + EOS
            expected[(prompt, trained)] = (r["id"], side, thinking)
    builder = MixedModeDPODatasetBuilder(
        common_config=ChatDatasetBuilderCommonConfig(
            model_name_for_tokenizer=MODEL, renderer_name=PLAIN, max_length=off_max, batch_size=8),
        comparison_builder=ComparisonBuilderFromJsonl(train_path=path),
        thinking_renderer_name=THINKING,
        thinking_max_length=on_max,
    )
    dataset, _ = builder()
    seen, failures, counts = set(), [], Counter()
    for b in range(len(dataset)):
        for datum in dataset.get_batch(b):
            inputs = datum.model_input.to_ints()
            target = ints(datum.loss_fn_inputs["target_tokens"])
            w = datum.loss_fn_inputs["weights"]
            weights = [float(x) for x in (w.data if hasattr(w, "data") else w.to_numpy().tolist())]
            full = inputs + target[-1:]
            first = next((k for k, w in enumerate(weights) if w > 0), None)
            if first is None:
                failures.append({"problem": "no trained token"})
                continue
            prompt = tuple(full[: first + 1])
            trained = tok.decode([t for t, w in zip(target, weights) if w > 0])
            hit = expected.get((prompt, trained))
            if hit is None:
                think = "</think>" in trained
                failures.append({"problem": "prompt or trained part not as sampled (truncated?)",
                                 "think_tag_in_trained": think, "trained_end": trained[-80:]})
                continue
            rid, side, thinking = hit
            if not thinking and ("<think>" in trained or "</think>" in trained):
                failures.append({"row": rid, "side": side, "problem": "think tag in a thinking-off trained part"})
            seen.add((rid, side))
            counts["thinking" if thinking else "off"] += 1
    # the trainer drops the last partial batch (SupervisedDatasetFromHFDataset), so do we
    trained_rows = 8 * len(dataset)
    missing = 2 * trained_rows - sum(counts.values())
    result = {"file": path, "rows": len(rows), "rows_in_full_batches": trained_rows,
              "datums_checked": dict(counts), "datums_not_checked": missing,
              "failures": len(failures), "first_failures": failures[:5],
              "max_length": {"off": off_max, "on": on_max}}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    print(json.dumps(result, ensure_ascii=False)[:1500])
    sys.exit(1 if failures or missing else 0)


if __name__ == "__main__":
    main()
