"""The cookbook's chat_sl SFT command, with its data-order seed set explicitly.

chat_sl always shuffles the conversation file with seed 0 (each epoch then reshuffles that order
with the epoch number). This runs the unchanged chat_sl command with `seed=<int>` as the file's
`shuffle_seed`, so a run can be repeated with a different data order to see how much a result
depends on luck. `lora_seed=<int>` also seeds the LoRA initialization, but the shared Spindle
server rejects that ("Miles multi-LoRA does not support per-model seeds"); there the server picks
the initialization and nothing records it.

    python train/with_proxy_auth.py train/sft_seeded.py seed=2 <chat_sl arguments>
"""

import functools
import runpy
import sys

import tinker
from tinker_cookbook.supervised import data


def take(name: str) -> int | None:
    values = [arg.split("=", 1)[1] for arg in sys.argv[1:] if arg.startswith(f"{name}=")]
    sys.argv[1:] = [arg for arg in sys.argv[1:] if not arg.startswith(f"{name}=")]
    if len(values) > 1:
        sys.exit(f"give {name}= at most once")
    return int(values[0]) if values else None


def main() -> None:
    seed, lora_seed = take("seed"), take("lora_seed")
    if seed is None:
        sys.exit("give seed=<int>")
    builder = data.FromConversationFileBuilder
    data.FromConversationFileBuilder = functools.partial(builder, shuffle_seed=seed)
    if lora_seed is not None:
        create = tinker.ServiceClient.create_lora_training_client

        def create_seeded(self, *args, **kwargs):
            kwargs.setdefault("seed", lora_seed)
            return create(self, *args, **kwargs)

        tinker.ServiceClient.create_lora_training_client = create_seeded
    print(f"sft_seeded: shuffle_seed={seed}, LoRA initialization seed={lora_seed or 'server'}")
    sys.argv = ["tinker_cookbook.recipes.chat_sl.train", *sys.argv[1:]]
    runpy.run_module("tinker_cookbook.recipes.chat_sl.train", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
