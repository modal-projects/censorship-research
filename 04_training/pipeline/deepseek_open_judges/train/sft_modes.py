"""The cookbook's chat_sl SFT command for files that mix thinking-mode and chat-mode rows.

chat_sl reads a conversation file through `FromConversationFileBuilder`, which needs plain-text
messages (an Arrow table cannot hold content that is text in one message and a list of parts in
another) and uses one renderer for every row. This runs the unchanged chat_sl command with a
builder that stores each row as a JSON string and renders it by its `"mode"`:
- `thinking`: `deepseekv4_1` (thinking mode, reasoning effort 75); the assistant content is
  `[{"type": "thinking", ...}, {"type": "text", ...}]`, so the reasoning, `</think>`, the answer
  and the end token are trained, and the `<think>` that opens the assistant turn is prompt;
- `chat` (default): `deepseekv4_1_disable_thinking`, as in the final-answer runs.
Everything else is the cookbook's: the shuffle (seed 0, so a file with the same number of rows
gives the same batches as the final-answer file), batching, the answer-only loss mask and the
per-example loss normalization of `conversation_to_datum`. check_modes.py verifies the encoding.

    python train/with_proxy_auth.py train/sft_modes.py <chat_sl arguments> \
        dataset=<reason_data.py output>/sft.jsonl renderer_name=deepseekv4_1
"""

import json
import runpy
import sys

import blobfile
import chz
import datasets
from tinker_cookbook import renderers
from tinker_cookbook.renderers import TrainOnWhat
from tinker_cookbook.supervised import data
from tinker_cookbook.supervised.data import SupervisedDatasetFromHFDataset, conversation_to_datum
from tinker_cookbook.tokenizer_utils import get_tokenizer

RENDERERS = {"thinking": "deepseekv4_1", "chat": "deepseekv4_1_disable_thinking"}


@chz.chz
class FromModeConversationFileBuilder(data.FromConversationFileBuilder):
    def __call__(self):
        with blobfile.BlobFile(self.file_path, "r", streaming=False) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        table = [{"id": row["id"], "row": json.dumps(row, ensure_ascii=False)} for row in rows]
        dataset = datasets.Dataset.from_list(table)
        if self.shuffle_seed is not None:
            dataset = dataset.shuffle(seed=self.shuffle_seed)
        tokenizer = get_tokenizer(self.common_config.model_name_for_tokenizer)
        by_mode = {
            mode: renderers.get_renderer(name, tokenizer) for mode, name in RENDERERS.items()
        }
        train_on_what = (
            TrainOnWhat(self.common_config.train_on_what)
            if self.common_config.train_on_what
            else TrainOnWhat.ALL_ASSISTANT_MESSAGES
        )

        def map_fn(item: dict):
            row = json.loads(item["row"])
            renderer = by_mode[row.get("mode", "chat")]
            return conversation_to_datum(
                row["messages"], renderer, self.common_config.max_length, train_on_what
            )

        return (
            SupervisedDatasetFromHFDataset(
                dataset, batch_size=self.common_config.batch_size, map_fn=map_fn
            ),
            None,
        )


def main() -> None:
    data.FromConversationFileBuilder = FromModeConversationFileBuilder
    print(f"sft_modes: rows rendered by mode {RENDERERS}")
    sys.argv = ["tinker_cookbook.recipes.chat_sl.train", *sys.argv[1:]]
    runpy.run_module("tinker_cookbook.recipes.chat_sl.train", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
