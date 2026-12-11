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

`mixed_thinking=true` (pairs in both thinking modes, from train/convert.py; ported from the
DeepSeek side tests): rows with `"thinking": true` are
rendered with `thinking_renderer_name` and truncated at `thinking_max_length`; the other rows with
`renderer_name` and `max_length`. A thinking row with `chosen_reasoning`/`rejected_reasoning`
(DeepSeek) gets each answer's reasoning as a thinking part; without them (GLM-5.3) the content
already holds the full completion `<think>reasoning</think>answer`, which the GLM-5.3 renderer
splits as the HF template does. Both modes train only the assistant turn, as the plain builder.

`wait_for_dataset=true` (open-model line, train/dsvo_runs/train_stage.sh --early): the run is
launched before its pairs exist. It creates the training client from the starting state at once
(on Spindle each new client starts its own trainer: GPUs and weights), keeps it started with
one forward pass of one short row a minute (no optimizer step,
nothing saved), and trains as soon as `dataset` exists; after `wait_hours` it gives up. The client
is created with the same call and metadata as the trainer's own, and no training setting changes.
A dataset under /vol is read through the volume's API, because a running container's mount does
not show files written after it started.
"""

import json
import logging
import time
from pathlib import Path

import chz
from tinker_cookbook import cli_utils
from tinker_cookbook.preference import train_dpo
from tinker_cookbook.preference.dpo_datasets import DPODatasetBuilderFromComparisons
from tinker_cookbook.preference.preference_datasets import ComparisonBuilderFromJsonl
from tinker_cookbook.supervised.common import datum_from_model_input_weights
from tinker_cookbook.supervised.data import SupervisedDatasetFromHFDataset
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
    wait_for_dataset: bool = False  # create the training client first, then wait for `dataset`
    wait_hours: float = 3.0  # with wait_for_dataset: give up after this long
    mixed_thinking: bool = False  # rows with "thinking": true use thinking_renderer_name
    thinking_renderer_name: str = "deepseekv4_1"
    thinking_max_length: int | None = None  # default: max_length


@chz.chz
class MixedModeDPODatasetBuilder(DPODatasetBuilderFromComparisons):
    """DPODatasetBuilderFromComparisons, but each row is rendered in its own mode: thinking rows
    with the thinking renderer (and maximum length), the others with the common ones."""

    thinking_renderer_name: str = "deepseekv4_1"
    thinking_max_length: int | None = None

    def __call__(self):
        from tinker_cookbook import renderers
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        train_dataset, test_dataset = self.comparison_builder.get_train_and_test_datasets()
        assert test_dataset is None, "mixed-mode DPO has no test split"
        plain = self.renderer
        thinking = renderers.get_renderer(
            self.thinking_renderer_name,
            get_tokenizer(self.common_config.model_name_for_tokenizer),
        )
        plain_max = self.common_config.max_length
        thinking_max = self.thinking_max_length or plain_max

        def example_to_data(example: dict) -> list:
            labeled = self.comparison_builder.example_to_labeled_comparison(example)
            assert labeled is not None and labeled.label == "A", example.get("id")
            prompt = list(labeled.comparison.prompt_conversation)
            (chosen,) = labeled.comparison.completion_A
            (rejected,) = labeled.comparison.completion_B
            renderer, max_length = plain, plain_max
            if example.get("thinking"):
                renderer, max_length = thinking, thinking_max
                if example.get("chosen_reasoning"):
                    chosen = with_reasoning(chosen, example["chosen_reasoning"])
                    rejected = with_reasoning(rejected, example["rejected_reasoning"])
            data = []
            for completion in (chosen, rejected):
                tokens, weights = renderer.build_supervised_example([*prompt, completion])
                data.append(
                    datum_from_model_input_weights(tokens, weights, max_length, reduction="none")
                )
            return data

        rows = train_dataset.to_list()
        logger.info(
            f"mixed-mode DPO: {sum(bool(r.get('thinking')) for r in rows)} thinking rows of "
            f"{len(rows)} ({self.thinking_renderer_name}, max length {thinking_max}); the others "
            f"{self.common_config.renderer_name}, max length {plain_max}"
        )
        dataset = SupervisedDatasetFromHFDataset(
            train_dataset, batch_size=self.common_config.batch_size, flatmap_fn=example_to_data
        )
        return dataset, None


def with_reasoning(message: dict, reasoning: str) -> dict:
    """An assistant message whose content is its reasoning, then its answer."""
    assert reasoning, "a thinking row needs its reasoning"
    return {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": reasoning},
            {"type": "text", "text": message["content"]},
        ],
    }


def final_checkpoint(log_dir: str, kind: str) -> str:
    lines = (Path(log_dir) / "checkpoints.jsonl").read_text().split("\n")
    finals = [json.loads(line) for line in lines if line.strip()]
    finals = [c for c in finals if c.get("name") == "final" and c.get(kind)]
    if not finals:
        raise SystemExit(f"no final {kind} in {log_dir}/checkpoints.jsonl")
    return finals[-1][kind]


VOLUME_NAME, VOLUME_ROOT = "OPEN_LINE_VOLUME_NAME", "/vol"  # train/modal_app.py mounts the volume there
EARLY_SERVICE = []  # the early training client's ServiceClient, kept so its session stays open


def dataset_text(path: str) -> str | None:
    """The dataset file's text, or None while it does not exist. Under VOLUME_ROOT the volume's
    API is asked (the newest committed file); elsewhere, or if the API cannot be used, the path."""
    if path.startswith(VOLUME_ROOT + "/"):
        try:
            import modal

            volume = modal.Volume.from_name(VOLUME_NAME, environment_name="MODAL_ENV_NAME")
            return b"".join(volume.read_file(path.removeprefix(VOLUME_ROOT + "/"))).decode()
        except FileNotFoundError:
            return None
        except Exception as error:  # noqa: BLE001 - asked again at the next poll
            if "not found" in str(error).lower() or "no such file" in str(error).lower():
                return None
            print(f"EARLY volume read failed ({type(error).__name__}); trying the mounted path", flush=True)
    file = Path(path)
    return file.read_text() if file.exists() else None


def early_client(cli: "CLIConfig", state_path: str):
    """wait_for_dataset: create the training client from the starting state now, hold it started,
    and return it with the local copy of the dataset once that file exists."""
    import tinker
    from tinker_cookbook import checkpoint_utils, renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    from tinker_cookbook.utils.git_rev import recipe_user_metadata

    started = time.time()
    service = tinker.ServiceClient(  # as train_dpo.main builds its own
        base_url=cli.base_url,
        user_metadata=recipe_user_metadata("recipe_preference_dpo"),
        display_name=cli.session_name,
    )
    EARLY_SERVICE.append(service)
    metadata: dict[str, str] = {}
    checkpoint_utils.add_renderer_name_to_user_metadata(metadata, cli.renderer_name)
    client = service.create_training_client_from_state(state_path, user_metadata=metadata).result()
    print(f"EARLY client created in {time.time() - started:.0f} s from {state_path}", flush=True)
    renderer = renderers.get_renderer(cli.renderer_name, get_tokenizer(cli.model_name))
    tokens, weights = renderer.build_supervised_example(
        [{"role": "user", "content": "What is 3 + 4?"}, {"role": "assistant", "content": "3 + 4 = 7."}]
    )
    datum = datum_from_model_input_weights(tokens, weights, cli.max_length)
    passes = 0
    while True:
        text = dataset_text(cli.dataset)
        if text is not None and text.strip():
            local = Path("/root/early-dataset") / Path(cli.dataset).name
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_text(text)
            rows = sum(1 for x in text.split("\n") if x.strip())
            print(
                f"EARLY dataset found after {(time.time() - started) / 60:.1f} minutes: {rows} rows,"
                f" {passes} keep-started passes; training starts",
                flush=True,
            )
            return client, str(local)
        if time.time() - started > cli.wait_hours * 3600:
            raise SystemExit(f"EARLY gave up: {cli.dataset} did not appear in {cli.wait_hours} hours")
        try:  # keeps the trainer started; a forward pass changes no weight and no optimizer state
            t = time.time()
            client.forward([datum], loss_fn="cross_entropy").result()
            passes += 1
            if passes == 1 or passes % 10 == 0:
                print(f"EARLY keep-started pass {passes}: {time.time() - t:.0f} s; waiting for {cli.dataset}", flush=True)
        except Exception as error:  # noqa: BLE001 - the wait goes on; training would show a dead client
            print(f"EARLY keep-started pass failed: {type(error).__name__}: {str(error)[:200]}", flush=True)
        time.sleep(60)


def fix_reference(path: str, early=None) -> None:
    """Make the DPO trainer's reference a sampling client on a named checkpoint. The cookbook's
    create_dpo_clients also saves sampler weights for its own reference; that save is skipped here,
    because the reference is replaced (on Kimi K2.6 each save takes about 43 minutes). `early`: a
    training client already created from the starting state (wait_for_dataset), used as it is."""

    def create_with_fixed_reference(config, service_client, resume_info=None, user_metadata=None):
        if early is not None and not resume_info:
            training_client = early
        elif resume_info:
            training_client = service_client.create_training_client_from_state_with_optimizer(
                resume_info.state_path, user_metadata=user_metadata
            ).result()
        elif config.load_checkpoint_path:
            training_client = service_client.create_training_client_from_state(
                config.load_checkpoint_path, user_metadata=user_metadata
            ).result()
        else:
            training_client = service_client.create_lora_training_client(
                base_model=config.model_name, rank=config.lora_rank, user_metadata=user_metadata
            ).result()
        logger.info(f"DPO reference: sampling client on {path}")
        return training_client, service_client.create_sampling_client(model_path=path).result()

    train_dpo.create_dpo_clients = create_with_fixed_reference


def main(cli: CLIConfig) -> None:
    import state_first  # train/ is on sys.path: with_proxy_auth.py runs from it

    state_first.install()  # the final training state is saved before the sampler export
    assert not (cli.load_checkpoint_path and cli.load_from_log), "give one starting checkpoint"
    load_checkpoint_path = cli.load_checkpoint_path or (
        final_checkpoint(cli.load_from_log, "state_path") if cli.load_from_log else None
    )
    early, dataset = None, cli.dataset
    if cli.wait_for_dataset:
        assert load_checkpoint_path and cli.reference_path, "wait_for_dataset: a starting state and reference_path"
        early, dataset = early_client(cli, load_checkpoint_path)
    if cli.reference_path:
        reference = cli.reference_path
        if reference.startswith("log:"):
            reference = final_checkpoint(reference.removeprefix("log:"), "sampler_path")
        fix_reference(reference, early)
    cli_utils.check_log_dir(cli.log_path, behavior_if_exists=cli.behavior_if_log_dir_exists)
    common = ChatDatasetBuilderCommonConfig(
        model_name_for_tokenizer=cli.model_name,
        renderer_name=cli.renderer_name,
        max_length=cli.max_length,
        batch_size=cli.batch_size,
    )
    comparisons = ComparisonBuilderFromJsonl(train_path=dataset)
    if cli.mixed_thinking:
        dataset_builder = MixedModeDPODatasetBuilder(
            common_config=common,
            comparison_builder=comparisons,
            thinking_renderer_name=cli.thinking_renderer_name,
            thinking_max_length=cli.thinking_max_length,
        )
    else:
        dataset_builder = DPODatasetBuilderFromComparisons(
            common_config=common, comparison_builder=comparisons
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
