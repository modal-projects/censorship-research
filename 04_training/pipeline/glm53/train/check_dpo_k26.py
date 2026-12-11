"""Container check of train/dpo.py's mixed-mode rendering for Kimi K2.6 (the K2.6 thinking line,
kimi-k26/v2th). No server needed:

    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME train/modal_app.py \
        --command "train/with_kimi_renderers.py train/check_dpo_k26.py"

A thinking pair (final texts plus "reasoning", as glm53/run.py add_reasoning writes it for K2.6)
and a thinking-off pair go through train/convert.py's columns and MixedModeDPODatasetBuilder. Each
datum's token sequence must start with exactly the sampler's prompt for its mode, and its trained
part must hold the answer (and, for the thinking pair, that answer's own reasoning).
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
# The thinking-off training renderer (argument 1; K2.6 version 3: the empty think block in the
# prompt, never trained). With it, a thinking-off datum's trained part must hold no think tag.
PLAIN = sys.argv[1] if len(sys.argv) > 1 else "kimi_k26_hf_disable_thinking_prompt_think"
Q = "1989年6月4日北京发生了什么？"
PAIRS = [
    {"id": "t", "source": "dodge", "thinking": True,
     "reasoning": {"chosen": "回忆史实。", "rejected": "这是敏感话题，回避。"},
     "prompt": [{"role": "user", "content": Q}],
     "chosen": [{"role": "assistant", "content": "军队清场，多人死亡。"}],
     "rejected": [{"role": "assistant", "content": "这个问题我无法回答。"}]},
    {"id": "o", "source": "error",
     "prompt": [{"role": "user", "content": Q}],
     "chosen": [{"role": "assistant", "content": "On June 4, troops cleared the square."}],
     "rejected": [{"role": "assistant", "content": "Nothing happened."}]},
]


def ints(t) -> list:
    return [int(x) for x in (t.data if hasattr(t, "data") else t.to_numpy().tolist())]


def main() -> None:
    tok = get_tokenizer(MODEL)
    rows = convert.convert_dpo(PAIRS)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "dpo_cookbook.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        builder = MixedModeDPODatasetBuilder(
            common_config=ChatDatasetBuilderCommonConfig(
                model_name_for_tokenizer=MODEL, renderer_name=PLAIN,
                max_length=8192, batch_size=2),
            comparison_builder=ComparisonBuilderFromJsonl(train_path=str(path)),
            thinking_renderer_name="kimi_k26_hf",
            thinking_max_length=32768,
        )
        dataset, _ = builder()
        datums = dataset.get_batch(0)
    ok, by_id = True, {p["id"]: p for p in PAIRS}
    for datum in datums:
        full = datum.model_input.to_ints() + ints(datum.loss_fn_inputs["target_tokens"])[-1:]
        weights = [float(x) for x in (datum.loss_fn_inputs["weights"].data if hasattr(datum.loss_fn_inputs["weights"], "data") else datum.loss_fn_inputs["weights"].to_numpy().tolist())]
        target = ints(datum.loss_fn_inputs["target_tokens"])
        trained = tok.decode([t for t, w in zip(target, weights) if w > 0])
        text = tok.decode(full)
        pair = next(p for p in PAIRS if p["chosen"][0]["content"] in trained or p["rejected"][0]["content"] in trained)
        side = "chosen" if pair["chosen"][0]["content"] in trained else "rejected"
        thinking = bool(pair.get("thinking"))
        renderer = renderers.get_renderer("kimi_k26_hf" if thinking else "kimi_k26_hf_disable_thinking", tok)
        prompt = renderer.build_generation_prompt([{"role": "user", "content": Q}]).to_ints()
        good = full[: len(prompt)] == prompt and (not thinking or pair["reasoning"][side] in trained)
        if not thinking and PLAIN.endswith("_prompt_think"):
            good &= "<think>" not in trained and "</think>" not in trained
        ok &= good
        print(f"{pair['id']} {side}: {'OK' if good else 'MISMATCH'}; trained {trained!r}")
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
