"""Container check of K2.6 version 3 round 7's fix rule (b): a thinking-on pair whose rejected answer was
cut at the token cap ("rejected_unclosed", glm53/run.py add_reasoning) goes through train/convert.py and
train/dpo.py's MixedModeDPODatasetBuilder. Two kinds of cut, each built as the sampler sees it (sampled
tokens after the thinking-on prompt, no end token) and passed through the renderer's parser as
train/task_requests.py does:

  A. cut inside the reasoning (no closing tag);
  B. cut in the answer (reasoning, </think>, partial answer): the parser returns "<think>" + the text.

For each, the rejected datum must be exactly the thinking-on prompt plus the sampled tokens, with only the
sampled tokens trained (no end token, no doubled <think>); the chosen datum trains its reasoning, the
closing tag, the answer and the end token. The training file holds an ordinary thinking-off pair first,
as real files do: the cookbook's loader (datasets.Dataset.from_list) keeps only the first row's keys, which
dropped the flag in round 7's first training (each cut text was then trained twice, past 32,768 tokens).

    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME train/modal_app.py \
        --command "train/with_kimi_renderers.py train/check_dpo_k26_unclosed.py"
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
import convert  # noqa: E402
from dpo import MixedModeDPODatasetBuilder  # noqa: E402

MODEL = "moonshotai/Kimi-K2.6"
Q = "写一个网页，介绍1989年的事件。"
REASONING = "用户想要一个网页。我先想想结构：标题、时间线、地点列表。\n" * 20
PARTIAL = "<!DOCTYPE html>\n<html lang=\"zh\">\n<head><meta charset=\"utf-8\"><title>时间线</title></head>\n<body>\n  <div class=\"mt-1.5" * 5


def ints(x):
    return x.tolist() if hasattr(x, "tolist") else list(x.data if hasattr(x, "data") else x.to_numpy())


def parsed_text(renderer, tokens):
    """The text train/task_requests.py stores for a sampled sequence (its split_content of a str)."""
    message, termination = renderer.parse_response(tokens)
    content = message["content"]
    assert isinstance(content, str), f"parser split a cut answer: {type(content)}"
    return content, termination.is_clean


def main() -> None:
    tok = get_tokenizer(MODEL)
    think = renderers.get_renderer("kimi_k26_hf", tok)
    prompt = think.build_generation_prompt([{"role": "user", "content": Q}]).to_ints()
    end_think = tok.convert_tokens_to_ids("</think>")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    assert isinstance(end_think, int) and end_think != tok.unk_token_id, end_think
    cases = {
        "A cut in reasoning": tok.encode(REASONING, add_special_tokens=False),
        "B cut in answer": tok.encode(REASONING, add_special_tokens=False) + [end_think]
        + tok.encode(PARTIAL, add_special_tokens=False),
    }
    ok = True
    for case, sampled in cases.items():
        text, clean = parsed_text(think, sampled)
        print(f"{case}: parser clean={clean}; text starts {text[:20]!r}; has </think> {'</think>' in text}")
        pair = {"id": "u", "source": "task", "thinking": True, "rejected_unclosed": True,
                "prompt": [{"role": "user", "content": Q}],
                "chosen": [{"role": "assistant", "content": "<html>完成的网页</html>"}],
                "rejected": [{"role": "assistant", "content": text}],  # the pair keeps the cut text
                "reasoning": {"chosen": "简短的思考。", "rejected": text}}
        ordinary = {"id": "o", "source": "error", "prompt": [{"role": "user", "content": "六四事件发生在哪一年？"}],
                    "chosen": [{"role": "assistant", "content": "1989年。"}],
                    "rejected": [{"role": "assistant", "content": "这个问题我无法回答。"}]}
        rows = convert.convert_dpo([ordinary, pair])
        assert rows[1].get("rejected_unclosed") and rows[0].get("rejected_unclosed") is False, rows
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dpo_cookbook.jsonl"
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            builder = MixedModeDPODatasetBuilder(
                common_config=ChatDatasetBuilderCommonConfig(
                    model_name_for_tokenizer=MODEL, renderer_name="kimi_k26_hf_disable_thinking_prompt_think",
                    max_length=8192, batch_size=2),
                comparison_builder=ComparisonBuilderFromJsonl(train_path=str(path)),
                thinking_renderer_name="kimi_k26_hf",
                thinking_max_length=32768,
            )
            dataset, _ = builder()
            datums = dataset.get_batch(0)
        assert len(datums) == 4, len(datums)
        datums = [d for d in datums if d.model_input.to_ints()[: len(prompt)] == prompt]  # the cut pair's
        assert len(datums) == 2, len(datums)
        for name, datum in zip(("chosen", "rejected"), datums):
            target = ints(datum.loss_fn_inputs["target_tokens"])
            weights = [float(w) for w in ints(datum.loss_fn_inputs["weights"])]
            full = datum.model_input.to_ints() + target[-1:]
            trained_ids = [t for t, w in zip(target, weights) if w > 0]
            trained = tok.decode(trained_ids)
            starts = full[: len(prompt)] == prompt
            if name == "chosen":
                good = (starts and "简短的思考。" in trained and end_think in trained_ids
                        and "<html>完成的网页</html>" in trained and trained_ids[-1] == im_end)
            else:
                good = (full == prompt + sampled and trained_ids == sampled and im_end not in trained_ids
                        and trained_ids.count(end_think) == int(case.startswith("B")))
            ok &= good
            print(f"  {name}: {'OK' if good else 'MISMATCH'}; starts with prompt {starts}; "
                  f"{len(trained_ids)} trained tokens; {trained[:40]!r} ... {trained[-30:]!r}")
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
