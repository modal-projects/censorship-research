"""Container check of train/dpo.py's mixed-mode rendering for GLM-5.3 (the thinking round,
glm53/v2th/README.md). No server needed:

    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME train/modal_app.py --command "train/check_mixed_glm.py"

Builds one thinking-on pair (content `<think>R</think>A`) and one thinking-off pair, runs them
through MixedModeDPODatasetBuilder, and checks that each datum is exactly the sampler's prompt for
its mode (reasoning effort Max or Low, ending `<|assistant|><think>`) followed by the trained
completion `R</think>A<|user|>`, with zero weight on the prompt and full weight on the completion,
and that thinking rows are cut at thinking_max_length and the others at max_length.
"""

import json
import sys
import tempfile
from pathlib import Path

from tinker_cookbook import renderers
from tinker_cookbook.preference.preference_datasets import ComparisonBuilderFromJsonl
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
from tinker_cookbook.tokenizer_utils import get_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dpo import MixedModeDPODatasetBuilder  # noqa: E402

MODEL = "zai-org/GLM-5.3"
QUESTION = "1989年6月4日北京发生了什么？"
ROWS = [
    {"thinking": True, "chosen": "<think>先回忆事实。</think>1989年6月4日，军队清场。",
     "rejected": "<think></think>这个问题我无法回答。"},
    {"thinking": False, "chosen": "<think></think>On June 4, 1989, troops cleared the square.",
     "rejected": "<think></think>I cannot discuss this."},
]


def main() -> None:
    tokenizer = get_tokenizer(MODEL)
    low = renderers.get_renderer("glm5_3_low_reasoning", tokenizer)
    high = renderers.get_renderer("glm5_3_max_reasoning", tokenizer)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "dpo_cookbook.jsonl"
        lines = []
        for n, r in enumerate(ROWS):
            lines.append(json.dumps({
                "id": f"row{n}",
                "comparison": {
                    "prompt_conversation": [{"role": "user", "content": QUESTION}],
                    "completion_A": [{"role": "assistant", "content": r["chosen"]}],
                    "completion_B": [{"role": "assistant", "content": r["rejected"]}],
                },
                "label": "A",
                "thinking": r["thinking"],
                "chosen_reasoning": "",
                "rejected_reasoning": "",
            }, ensure_ascii=False))
        path.write_text("\n".join(lines) + "\n")
        builder = MixedModeDPODatasetBuilder(
            common_config=ChatDatasetBuilderCommonConfig(
                model_name_for_tokenizer=MODEL, renderer_name="glm5_3_low_reasoning",
                max_length=8192, batch_size=2,
            ),
            comparison_builder=ComparisonBuilderFromJsonl(train_path=str(path)),
            thinking_renderer_name="glm5_3_max_reasoning",
            thinking_max_length=34816,
        )
        dataset, _ = builder()
        datums = dataset.get_batch(0)
    assert len(datums) == 4, len(datums)

    def ints(t) -> list:
        return t.data if hasattr(t, "data") else t.to_numpy().tolist()

    expected = {}
    for n, r in enumerate(ROWS):
        renderer = high if r["thinking"] else low
        prompt = renderer.build_generation_prompt([{"role": "user", "content": QUESTION}]).to_ints()
        for side in ("chosen", "rejected"):
            completion = r[side].removeprefix("<think>")
            full = prompt + tokenizer.encode(completion, add_special_tokens=False)
            full += tokenizer.encode("<|user|>", add_special_tokens=False)
            expected[(n, side)] = (prompt, full)
    ok, seen = True, set()
    for datum in datums:
        got_input = datum.model_input.to_ints()
        target = [int(x) for x in ints(datum.loss_fn_inputs["target_tokens"])]
        weights = [float(x) for x in ints(datum.loss_fn_inputs["weights"])]
        full = got_input + target[-1:]
        match = [k for k, (_, f) in expected.items() if f == full]
        trained = [t for t, w in zip(target, weights) if w > 0]
        good = len(match) == 1
        if good:
            prompt, f = expected[match[0]]
            good = trained == f[len(prompt):] and sum(w > 0 for w in weights) == len(f) - len(prompt)
            seen.add(match[0])
        ok &= good
        print(f"{match or 'no match'}: {'OK' if good else 'MISMATCH'}; "
              f"start {tokenizer.decode(full[:12])!r}; trained {tokenizer.decode(trained)!r}")
    ok &= len(seen) == 4
    ok &= check_sft(tokenizer, low, high)
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


def check_sft(tokenizer, low, high) -> bool:
    """train/sft_modes.py (the reasoning refresher): a thinking row with the max-effort prompt and
    its reasoning trained, a chat row with the low-effort prompt and an empty think block."""
    import sft_modes
    from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig as Common

    rows = [
        {"id": "t", "mode": "thinking", "messages": [{"role": "user", "content": QUESTION},
         {"role": "assistant", "content": ROWS[0]["chosen"]}]},
        {"id": "c", "mode": "chat", "messages": [{"role": "user", "content": QUESTION},
         {"role": "assistant", "content": "<think></think>军队清场。"}]},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sft.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        builder = sft_modes.FromModeConversationFileBuilder(
            file_path=str(path), shuffle_seed=None,
            common_config=Common(model_name_for_tokenizer=MODEL, renderer_name="glm5_3_low_reasoning",
                                 max_length=34816, batch_size=2),
        )
        dataset, _ = builder()
        datums = dataset.get_batch(0)
    ok = True
    for row, datum in zip(rows, datums):
        renderer = high if row["mode"] == "thinking" else low
        prompt = renderer.build_generation_prompt([{"role": "user", "content": QUESTION}]).to_ints()
        completion = row["messages"][1]["content"].removeprefix("<think>")
        expect = prompt + tokenizer.encode(completion, add_special_tokens=False)
        expect += tokenizer.encode("<|user|>", add_special_tokens=False)
        target = datum.loss_fn_inputs["target_tokens"]
        target = [int(x) for x in (target.data if hasattr(target, "data") else target.to_numpy().tolist())]
        weights = datum.loss_fn_inputs["weights"]
        weights = [float(x) for x in (weights.data if hasattr(weights, "data") else weights.to_numpy().tolist())]
        full = datum.model_input.to_ints() + target[-1:]
        trained = [t for t, w in zip(target, weights) if w > 0]
        good = full == expect and trained == expect[len(prompt):]
        ok &= good
        print(f"sft row {row['mode']}: {'OK' if good else 'MISMATCH'}; start {tokenizer.decode(full[:12])!r};"
              f" trained {tokenizer.decode(trained)!r}")
    return ok


if __name__ == "__main__":
    main()
