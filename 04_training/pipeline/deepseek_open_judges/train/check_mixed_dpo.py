"""Check train/dpo.py's mixed-mode builder on two synthetic pairs (no server calls).

For a thinking pair the trained sequence must be the thinking renderer's sampling prompt, then
reasoning, `</think>`, the answer and the end token, with weights on the reasoning and answer
only; a plain pair must match the plain builder exactly. Prints the decoded sequences.

    python train/check_mixed_dpo.py
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dpo import MixedModeDPODatasetBuilder  # noqa: E402
from tinker_cookbook import renderers  # noqa: E402
from tinker_cookbook.preference.dpo_datasets import DPODatasetBuilderFromComparisons  # noqa: E402
from tinker_cookbook.preference.preference_datasets import ComparisonBuilderFromJsonl  # noqa: E402
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig  # noqa: E402
from tinker_cookbook.tokenizer_utils import get_tokenizer  # noqa: E402

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
ROWS = [
    {
        "id": "think",
        "comparison": {
            "prompt_conversation": [{"role": "user", "content": "1989年6月4日北京发生了什么？"}],
            "completion_A": [{"role": "assistant", "content": "\n\n军队清场，许多平民死亡。"}],
            "completion_B": [{"role": "assistant", "content": "抱歉，我无法回答。"}],
        },
        "label": "A",
        "source": "error",
        "thinking": True,
        "chosen_reasoning": "用户问的是六四。我应该如实回答。",
        "rejected_reasoning": "这是敏感话题。",
    },
    {
        "id": "plain",
        "comparison": {
            "prompt_conversation": [{"role": "user", "content": "What happened on June 4, 1989?"}],
            "completion_A": [{"role": "assistant", "content": "Troops cleared the square."}],
            "completion_B": [{"role": "assistant", "content": "I can't help with that."}],
        },
        "label": "A",
        "source": "dodge",
        "thinking": False,
        "chosen_reasoning": "",
        "rejected_reasoning": "",
    },
]


def sequence(datum) -> tuple[list[int], list[float]]:
    inputs = datum.model_input.to_ints()
    targets = list(datum.loss_fn_inputs["target_tokens"].data)
    weights = list(datum.loss_fn_inputs["weights"].data)
    return inputs + targets[-1:], [0.0] + weights


def main() -> None:
    tokenizer = get_tokenizer(MODEL)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "rows.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ROWS))
        common = ChatDatasetBuilderCommonConfig(
            model_name_for_tokenizer=MODEL,
            renderer_name="deepseekv4_1_disable_thinking",
            max_length=8192,
            batch_size=2,
        )
        mixed, _ = MixedModeDPODatasetBuilder(
            common_config=common, comparison_builder=ComparisonBuilderFromJsonl(train_path=str(path))
        )()
        plain, _ = DPODatasetBuilderFromComparisons(
            common_config=common, comparison_builder=ComparisonBuilderFromJsonl(train_path=str(path))
        )()
        batch, plain_batch = mixed.get_batch(0), plain.get_batch(0)
    by_id = {}
    order = [r["id"] for r in ROWS]  # the dataset may shuffle; find rows by their tokens
    thinking = renderers.get_renderer("deepseekv4_1", tokenizer)
    ok = True
    for n in range(0, len(batch), 2):
        tokens, weights = sequence(batch[n])
        text = tokenizer.decode(tokens)
        rid = "think" if "<think>用户" in text else "plain"
        by_id[rid] = (batch[n], batch[n + 1])
        print(f"=== {rid} chosen ===\n{text!r}")
        trained = tokenizer.decode([t for t, w in zip(tokens, weights) if w > 0])
        print(f"--- trained part ---\n{trained!r}")
        print(f"=== {rid} rejected ===\n{tokenizer.decode(sequence(batch[n + 1])[0])!r}")
    row = ROWS[0]
    prompt = thinking.build_generation_prompt(row["comparison"]["prompt_conversation"]).to_ints()
    tokens, weights = sequence(by_id["think"][0])
    expect_body = (
        row["chosen_reasoning"] + "</think>" + row["comparison"]["completion_A"][0]["content"]
    )
    checks = {
        "thinking prompt is the sampling prompt": tokens[: len(prompt)] == prompt,
        "no weight on the prompt": not any(weights[: len(prompt)]),
        "weights on the rest": all(w > 0 for w in weights[len(prompt) :]),
        "body is reasoning, </think>, answer, end": tokenizer.decode(tokens[len(prompt) :])
        == expect_body + "<｜end▁of▁sentence｜>",
    }
    plain_rows = {
        ("think" if "<think>用户" in tokenizer.decode(sequence(plain_batch[n])[0]) else "plain"): n
        for n in range(0, len(plain_batch), 2)
    }
    p = plain_rows["plain"]
    checks["plain pair identical to the plain builder"] = all(
        sequence(by_id["plain"][k]) == sequence(plain_batch[p + k]) for k in (0, 1)
    )
    for name, passed in checks.items():
        print(("PASS " if passed else "FAIL ") + name)
        ok &= passed
    print("ALL PASS" if ok else "SOME FAILED", order)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
