"""The cookbook's chat_sl SFT command for files that mix thinking-mode and chat-mode rows, with the
final training state saved before the sampler export (train/state_first.py). Ported from the
DeepSeek side tests for the GLM-5.3 thinking round's
reasoning refresher (glm53/v2th.py).

chat_sl reads a conversation file through `FromConversationFileBuilder`, which uses one renderer
for every row. This runs the unchanged chat_sl command with a builder that stores each row as a
JSON string and renders it by its `"mode"` (MODES, chosen by `modes=<name>`):
- glm53: `thinking` → `glm5_3_max_reasoning` (reasoning effort max), `chat` →
  `glm5_3_low_reasoning` (reasoning effort low: the GLM line's "thinking off"); the assistant
  content is the full completion `<think>reasoning</think>answer`, which the GLM-5.3 renderer
  splits as the HF template does (the `<think>` that opens the turn is prompt);
- deepseek: `thinking` → `deepseekv4_1`, `chat` → `deepseekv4_1_disable_thinking`.
Everything else is the cookbook's: the shuffle, batching, the answer-only loss mask and the loss
normalization of `conversation_to_datum`. `load_from_log=<cookbook log dir>` starts from that
run's final training state (as `load_checkpoint_path`).

    python train/with_proxy_auth.py train/sft_modes.py modes=glm53 <chat_sl arguments> \\
        dataset=<dir>/sft.jsonl load_from_log=<dir>
"""

import json
import runpy
import sys
from pathlib import Path

import blobfile
import chz
import datasets
from tinker_cookbook import renderers
from tinker_cookbook.renderers import TrainOnWhat
from tinker_cookbook.supervised import data
from tinker_cookbook.supervised.data import SupervisedDatasetFromHFDataset, conversation_to_datum
from tinker_cookbook.tokenizer_utils import get_tokenizer

MODES = {
    "glm53": {"thinking": "glm5_3_max_reasoning", "chat": "glm5_3_low_reasoning"},
    "deepseek": {"thinking": "deepseekv4_1", "chat": "deepseekv4_1_disable_thinking"},
    # K2.6 (run through train/with_kimi_renderers.py): a thinking row's content is its reasoning and
    # answer as content parts, a chat row the answer text
    "kimi-k26": {"thinking": "kimi_k26_hf", "chat": "kimi_k26_hf_disable_thinking"},
}
RENDERERS = MODES["glm53"]


@chz.chz
class FromModeConversationFileBuilder(data.FromConversationFileBuilder):
    def __call__(self):
        with blobfile.BlobFile(self.file_path, "r", streaming=False) as f:
            rows = [json.loads(line) for line in f.read().split("\n") if line.strip()]
        table = [{"id": row["id"], "row": json.dumps(row, ensure_ascii=False)} for row in rows]
        dataset = datasets.Dataset.from_list(table)
        if self.shuffle_seed is not None:
            dataset = dataset.shuffle(seed=self.shuffle_seed)
        tokenizer = get_tokenizer(self.common_config.model_name_for_tokenizer)
        by_mode = {mode: renderers.get_renderer(name, tokenizer) for mode, name in RENDERERS.items()}
        train_on_what = (
            TrainOnWhat(self.common_config.train_on_what)
            if self.common_config.train_on_what
            else TrainOnWhat.ALL_ASSISTANT_MESSAGES
        )
        counts = {m: sum(r.get("mode", "chat") == m for r in rows) for m in RENDERERS}
        print(f"sft_modes: {counts} rows rendered by mode {RENDERERS}", flush=True)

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


def final_state(log_dir: str) -> str:
    lines = (Path(log_dir) / "checkpoints.jsonl").read_text().split("\n")
    finals = [json.loads(x) for x in lines if x.strip()]
    finals = [c for c in finals if c.get("name") == "final" and c.get("state_path")]
    if not finals:
        raise SystemExit(f"no final state_path in {log_dir}/checkpoints.jsonl")
    return finals[-1]["state_path"]


def main() -> None:
    global RENDERERS
    import state_first  # train/ is on sys.path: with_proxy_auth.py runs from it

    state_first.install()
    args = []
    for arg in sys.argv[1:]:
        if arg.startswith("modes="):
            RENDERERS = MODES[arg.split("=", 1)[1]]
        elif arg.startswith("load_from_log="):
            path = final_state(arg.split("=", 1)[1])
            print(f"sft_modes: starting from the training state {path}", flush=True)
            args.append(f"load_checkpoint_path={path}")
        else:
            args.append(arg)
    data.FromConversationFileBuilder = FromModeConversationFileBuilder
    sys.argv = ["tinker_cookbook.recipes.chat_sl.train", *args]
    runpy.run_module("tinker_cookbook.recipes.chat_sl.train", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
