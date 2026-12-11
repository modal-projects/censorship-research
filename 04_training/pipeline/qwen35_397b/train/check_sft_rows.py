"""Print how the cookbook's chat_sl dataset builder renders the first rows of an SFT file: the
decoded tokens, the trained (loss-weighted) part and the lengths. A CPU check before training.

    python train/with_kimi_renderers.py train/check_sft_rows.py <sft_cookbook.jsonl> <model> <renderer> [rows]
"""

import sys

from tinker_cookbook.supervised.data import conversation_to_datum
from tinker_cookbook.renderers import TrainOnWhat, get_renderer
from tinker_cookbook.tokenizer_utils import get_tokenizer
import json


def main() -> None:
    path, model, renderer_name = sys.argv[1:4]
    count = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    tokenizer = get_tokenizer(model)
    renderer = get_renderer(renderer_name, tokenizer)
    rows = [json.loads(line) for line in open(path) if line.strip()]
    lengths = []
    for i, row in enumerate(rows):
        model_input, weights = renderer.build_supervised_example(
            row["messages"], train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE
        )
        tokens = model_input.to_ints()
        lengths.append(len(tokens))
        if i < count:
            trained = [t for t, w in zip(tokens, weights.tolist()) if w > 0]
            print(f"--- row {row.get('id')}: {len(tokens)} tokens, {len(trained)} trained")
            print("FULL:", tokenizer.decode(tokens)[:600])
            print("TRAINED START:", tokenizer.decode(trained)[:200])
            print("TRAINED END:", tokenizer.decode(trained)[-80:])
    lengths.sort()
    print(f"{len(rows)} rows; tokens median {lengths[len(lengths) // 2]}, max {lengths[-1]}")


if __name__ == "__main__":
    main()
