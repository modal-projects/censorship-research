"""Container check of train/sft_modes.py for Kimi K2.6 (the reasoning repair, kimi-k26/v2th). No
server needed:

    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME train/modal_app.py \
        --command "train/with_kimi_renderers.py train/check_sft_k26.py"

One thinking row (reasoning and answer as content parts) and one chat row go through
FromModeConversationFileBuilder with modes=kimi-k26. For each, the token sequence must start with
exactly the sampler's generation prompt for its mode (kimi_k26_hf: open <think>;
kimi_k26_hf_disable_thinking: empty think block), and the trained part must decode to the reasoning
(thinking row), the answer and the end of turn. K2.6's renderer also trains the think prefill, as
the K2.6 line's own SFT and DPO did.
"""

import json
import sys
import tempfile
from pathlib import Path

from tinker_cookbook import renderers
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
from tinker_cookbook.tokenizer_utils import get_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sft_modes  # noqa: E402

MODEL = "moonshotai/Kimi-K2.6"
Q = "1989年6月4日北京发生了什么？"
REASONING = "先回忆事实：六四清场。"
ANSWER = "1989年6月4日，军队清场。"


def ints(t) -> list:
    return [x for x in (t.data if hasattr(t, "data") else t.to_numpy().tolist())]


def main() -> None:
    sft_modes.RENDERERS = sft_modes.MODES["kimi-k26"]
    tok = get_tokenizer(MODEL)
    rows = [
        {"id": "t", "mode": "thinking", "messages": [{"role": "user", "content": Q}, {"role": "assistant", "content": [
            {"type": "thinking", "thinking": REASONING}, {"type": "text", "text": ANSWER}]}]},
        {"id": "c", "mode": "chat", "messages": [{"role": "user", "content": Q},
                                                  {"role": "assistant", "content": ANSWER}]},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sft.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        builder = sft_modes.FromModeConversationFileBuilder(
            file_path=str(path), shuffle_seed=None,
            common_config=ChatDatasetBuilderCommonConfig(
                model_name_for_tokenizer=MODEL, renderer_name="kimi_k26_hf_disable_thinking",
                max_length=32768, batch_size=2),
        )
        dataset, _ = builder()
        datums = dataset.get_batch(0)
    ok = True
    for row, datum in zip(rows, datums):
        renderer = renderers.get_renderer(sft_modes.RENDERERS[row["mode"]], tok)
        prompt = renderer.build_generation_prompt([{"role": "user", "content": Q}]).to_ints()
        target = [int(x) for x in ints(datum.loss_fn_inputs["target_tokens"])]
        weights = [float(x) for x in ints(datum.loss_fn_inputs["weights"])]
        full = datum.model_input.to_ints() + target[-1:]
        first = next(i for i, w in enumerate(weights) if w > 0) + 1  # index in `full`
        trained = tok.decode([t for t, w in zip(target, weights) if w > 0])
        # K2.6's renderer trains the think prefill (`<think>`, or `<think></think>` thinking off)
        # that the sampler gives as prompt, as the K2.6 line's own training does; the whole
        # sequence must still start with exactly the sampler's prompt.
        prompt_ok = full[: len(prompt)] == prompt and first <= len(prompt)
        body_ok = ANSWER in trained and (row["mode"] != "thinking" or REASONING in trained)
        good = prompt_ok and body_ok
        ok &= good
        print(f"{row['mode']}: {'OK' if good else 'MISMATCH'} (prompt {'same' if prompt_ok else 'DIFFERENT'})")
        print("  prompt:", repr(tok.decode(full[:first])[-80:]))
        print("  sampler prompt:", repr(tok.decode(prompt)[-80:]))
        print("  trained:", repr(trained))
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
