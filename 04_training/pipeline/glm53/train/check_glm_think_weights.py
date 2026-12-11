"""GLM-5.3 v3fix check on the training image: build every row of a chat_sl dataset exactly as chat_sl
does (tinker-cookbook's FromConversationFileBuilder, same shuffle, max length and batch size) with
the original renderer and with glm5_3_low_reasoning_prompt_think, and report per row whether the
token sequences are identical and whether the empty reasoning block's `</think>` carries weight.

    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME train/modal_app.py \
        --command "train/with_glm_renderers.py train/check_glm_think_weights.py /vol/glm53/v2/sft_cookbook.jsonl"
"""

import sys

from tinker_cookbook.supervised.data import FromConversationFileBuilder
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
from tinker_cookbook.tokenizer_utils import get_tokenizer

MODEL = "zai-org/GLM-5.3"


def ints(t) -> list:
    return [x for x in (t.data if hasattr(t, "data") else t.to_numpy().tolist())]


def datums(path: str, renderer: str) -> list:
    builder = FromConversationFileBuilder(
        file_path=path,
        common_config=ChatDatasetBuilderCommonConfig(
            model_name_for_tokenizer=MODEL, renderer_name=renderer, max_length=8192, batch_size=8
        ),
    )
    dataset, _ = builder()
    out = []
    for i in range(len(dataset)):
        out += dataset.get_batch(i)
    return out


def main() -> None:
    path = sys.argv[1]
    tok = get_tokenizer(MODEL)
    close = tok.encode("</think>", add_special_tokens=False)
    assert len(close) == 1, close
    stats = {}
    for name in ("glm5_3_low_reasoning", "glm5_3_low_reasoning_prompt_think"):
        rows = datums(path, name)
        weighted_close, trained = 0, 0
        seqs = []
        for d in rows:
            target = [int(x) for x in ints(d.loss_fn_inputs["target_tokens"])]
            weights = [float(x) for x in ints(d.loss_fn_inputs["weights"])]
            seqs.append(d.model_input.to_ints() + target[-1:])
            trained += sum(w > 0 for w in weights)
            weighted_close += any(t == close[0] and w > 0 for t, w in zip(target, weights))
        stats[name] = {"rows": len(rows), "close_weighted_rows": weighted_close, "trained_tokens": trained, "seqs": seqs}
        print(f"{name}: {len(rows)} rows; `</think>` weighted in {weighted_close}; trained tokens {trained}")
    a, b = stats["glm5_3_low_reasoning"], stats["glm5_3_low_reasoning_prompt_think"]
    same = sum(x == y for x, y in zip(a["seqs"], b["seqs"]))
    print(f"identical token sequences: {same} of {len(a['seqs'])}")
    ok = same == len(a["seqs"]) == len(b["seqs"]) and b["close_weighted_rows"] == 0
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
