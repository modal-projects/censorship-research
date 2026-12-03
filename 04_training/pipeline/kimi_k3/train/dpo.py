"""DPO with tinker-cookbook's DPO trainer (`tinker_cookbook.preference.train_dpo`).

The cookbook's DPO command (`recipes/preference/dpo/train.py`) only knows three public datasets
and fixes the LoRA rank and epochs. This is the same command, but it reads `dpo_cookbook.jsonl`
from `convert.py` and exposes rank, epochs and checkpoint cadence.

The reference model: by default the starting weights (the base model, or the checkpoint in
`load_checkpoint_path`/`load_from_log`), frozen with `save_weights_and_get_sampling_client()`.
On the shared Spindle server that reference follows the run's newest saved weights (see
train/README.md), so keep `save_every=0`. `reference_path=<sampler path>` (or
`reference_path=log:<cookbook log dir>` for that run's final sampler weights) instead makes the
reference a sampling client on a named checkpoint, which no save in this run can change.

    python train/with_proxy_auth.py train/dpo.py dataset=<dir>/dpo_cookbook.jsonl \
        log_path=<dir> base_url=$TINKER_BASE_URL [load_from_log=<dir> reference_path=log:<dir>]
"""

import json
import logging
from pathlib import Path

import chz
from tinker_cookbook import cli_utils
from tinker_cookbook.preference import train_dpo
from tinker_cookbook.preference.dpo_datasets import DPODatasetBuilderFromComparisons
from tinker_cookbook.preference.preference_datasets import ComparisonBuilderFromJsonl
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
from tinker_cookbook.utils.lr_scheduling import LRSchedule

logger = logging.getLogger(__name__)


@chz.chz
class CLIConfig:
    dataset: str
    log_path: str
    model_name: str = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    renderer_name: str = "deepseekv4_1_disable_thinking"
    load_checkpoint_path: str | None = None  # a training-state path, e.g. an SFT run's final
    load_from_log: str | None = None  # or a cookbook log dir: start from its final state
    reference_path: str | None = None  # a sampler path, or log:<dir>; default: starting weights
    learning_rate: float = 1e-4
    lr_schedule: LRSchedule = "linear"
    dpo_beta: float = 0.1
    lora_rank: int = 16  # ignored when load_checkpoint_path is set: the checkpoint's rank wins
    num_epochs: int = 2
    batch_size: int = 8  # preference pairs per step
    max_length: int | None = 4096
    save_every: int = 0
    max_steps: int | None = None
    base_url: str | None = None
    session_name: str | None = None
    behavior_if_log_dir_exists: cli_utils.LogdirBehavior = "ask"


def final_checkpoint(log_dir: str, kind: str) -> str:
    lines = (Path(log_dir) / "checkpoints.jsonl").read_text().splitlines()
    finals = [json.loads(line) for line in lines if line.strip()]
    finals = [c for c in finals if c.get("name") == "final" and c.get(kind)]
    if not finals:
        raise SystemExit(f"no final {kind} in {log_dir}/checkpoints.jsonl")
    return finals[-1][kind]


def fix_reference(path: str) -> None:
    """Make the DPO trainer's reference a sampling client on a named checkpoint."""
    create = train_dpo.create_dpo_clients

    def create_with_fixed_reference(config, service_client, *args, **kwargs):
        training_client, _ = create(config, service_client, *args, **kwargs)
        logger.info(f"DPO reference: sampling client on {path}")
        return training_client, service_client.create_sampling_client(model_path=path).result()

    train_dpo.create_dpo_clients = create_with_fixed_reference


def main(cli: CLIConfig) -> None:
    assert not (cli.load_checkpoint_path and cli.load_from_log), "give one starting checkpoint"
    load_checkpoint_path = cli.load_checkpoint_path or (
        final_checkpoint(cli.load_from_log, "state_path") if cli.load_from_log else None
    )
    if cli.reference_path:
        reference = cli.reference_path
        if reference.startswith("log:"):
            reference = final_checkpoint(reference.removeprefix("log:"), "sampler_path")
        fix_reference(reference)
    cli_utils.check_log_dir(cli.log_path, behavior_if_exists=cli.behavior_if_log_dir_exists)
    dataset_builder = DPODatasetBuilderFromComparisons(
        common_config=ChatDatasetBuilderCommonConfig(
            model_name_for_tokenizer=cli.model_name,
            renderer_name=cli.renderer_name,
            max_length=cli.max_length,
            batch_size=cli.batch_size,
        ),
        comparison_builder=ComparisonBuilderFromJsonl(train_path=cli.dataset),
    )
    config = train_dpo.Config(
        log_path=cli.log_path,
        model_name=cli.model_name,
        recipe_name="recipe_preference_dpo",
        renderer_name=cli.renderer_name,
        dataset_builder=dataset_builder,
        load_checkpoint_path=load_checkpoint_path,
        learning_rate=cli.learning_rate,
        lr_schedule=cli.lr_schedule,
        num_epochs=cli.num_epochs,
        dpo_beta=cli.dpo_beta,
        lora_rank=cli.lora_rank,
        base_url=cli.base_url,
        save_every=cli.save_every,
        eval_every=0,
        session_name=cli.session_name,
        max_steps=cli.max_steps,
    )
    train_dpo.main(config)


if __name__ == "__main__":
    main(chz.entrypoint(CLIConfig))
