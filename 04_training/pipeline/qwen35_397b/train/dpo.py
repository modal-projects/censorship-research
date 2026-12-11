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
A thinking row with `rejected_unclosed` (a rejected answer cut at the token cap; K2.6 version 3
round 7, Qwen3.5 from round 1) trains the cut text exactly as sampled after the thinking prompt.
"""

import json
import logging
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
    reference_path: str | None = None  # a sampler path, log:<dir>, or "base" (the untrained model); default: starting weights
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
    mixed_thinking: bool = False  # rows with "thinking": true use thinking_renderer_name
    thinking_renderer_name: str = "deepseekv4_1"
    thinking_max_length: int | None = None  # default: max_length
    # The K2.6 lesson (2026-11-29/30): a Spindle sampler with chunked prefill 16,384 returned too-low
    # reference log-probs on long sequences when the cookbook sent a batch's requests at once. True
    # scores the reference one request at a time (needs reference_path). Off by default.
    reference_one_at_a_time: bool = False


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
        # datasets.Dataset.from_list keeps only the first row's keys: stop if any row's key was lost
        # (K2.6 version 3 round 7's first training lost "rejected_unclosed" this way)
        path = getattr(self.comparison_builder, "train_path", None)
        if path and Path(path).exists():
            keys = set()
            for line in Path(path).read_text().split("\n"):
                if line.strip():
                    keys |= set(json.loads(line))
            lost = keys - set(train_dataset.column_names)
            assert not lost, f"keys dropped by the dataset loader (put them on every row): {sorted(lost)}"
        plain = self.renderer
        thinking = renderers.get_renderer(
            self.thinking_renderer_name,
            get_tokenizer(self.common_config.model_name_for_tokenizer),
        )
        plain_max = self.common_config.max_length
        thinking_max = self.thinking_max_length or plain_max
        # Qwen3.5 (qwen35): every thinking row carries its reasoning as a non-blank thinking part. The
        # qwen3_5 renderer also reads an inline "<think>" in a string as reasoning; a plain string
        # without one trains an empty reasoning ("\n</think>\n\n", the answer: a turn that skipped
        # thinking); an empty or blank thinking part renders "<think>\n\n</think>" whose merged "\n\n"
        # breaks the prompt prefix, so the trainer would also train the prompt's "<think>". Hence the
        # asserts below.
        # The thinking prompt's open block is "<think>\n" (Qwen3.5) or "<think>" (K2.6).
        qwen = self.thinking_renderer_name in ("qwen3_5", "qwen3_5_preserve_thinking")
        prefill = "<think>\n" if qwen else "<think>"

        def example_to_data(example: dict) -> list:
            labeled = self.comparison_builder.example_to_labeled_comparison(example)
            assert labeled is not None and labeled.label == "A", example.get("id")
            prompt = list(labeled.comparison.prompt_conversation)
            (chosen,) = labeled.comparison.completion_A
            (rejected,) = labeled.comparison.completion_B
            renderer, max_length = plain, plain_max
            if example.get("thinking") and example.get("rejected_unclosed"):
                # a rejected answer cut at the token cap (K2.6 version 3 round 7's fix rule; qwen35 from
                # round 1), trained exactly as sampled: the sampler's prompt (it ends with the open
                # block), then the sampled text up to the cap with no end token; only the sampled text is
                # trained. Cut inside its reasoning, that text is the reasoning (no closing tag); cut in
                # its answer, it is the reasoning, </think> and the partial answer.
                import tinker
                import torch

                if qwen:
                    assert (example.get("chosen_reasoning") or "").strip(), (
                        f"{example.get('id')}: a Qwen3.5 thinking row needs non-blank chosen reasoning")
                chosen = with_reasoning(chosen, example["chosen_reasoning"])
                tokens, weights = thinking.build_supervised_example([*prompt, chosen])
                data = [datum_from_model_input_weights(tokens, weights, thinking_max, reduction="none")]
                head = thinking.build_generation_prompt(prompt).to_ints()
                ids = [int(t) for t in example.get("rejected_ids") or []]
                if ids:  # the token ids the sampler returned (Qwen3.5): trained as they are
                    tail = ids
                else:  # K2.6's cut rows (no ids kept): the parser's text, re-encoded
                    assert not qwen, f"{example.get('id')}: a Qwen3.5 cut rejected side needs its sampled ids"
                    cut = example["rejected_reasoning"]
                    if cut.startswith(prefill) and "</think>" in cut:
                        # the parser returns a cut answer whose reasoning closed as the prompt's open
                        # block plus the sampled text (it adds the block back); the sample starts after it
                        cut = cut[len(prefill):]
                    tail = thinking.tokenizer.encode(cut, add_special_tokens=False)
                if qwen:
                    end = thinking.get_stop_sequences()
                    assert not set(tail) & {t for t in end if isinstance(t, int)}, (
                        f"{example.get('id')}: a cut rejected side holds an end token")
                    too_long(tokens.length, thinking_max, example, "chosen")
                    too_long(len(head) + len(tail), thinking_max, example, "rejected")
                data.append(
                    datum_from_model_input_weights(
                        tinker.ModelInput.from_ints(head + tail),
                        torch.tensor([0.0] * len(head) + [1.0] * len(tail)),
                        thinking_max,
                        reduction="none",
                    )
                )
                return data
            if example.get("thinking"):
                renderer, max_length = thinking, thinking_max
                if qwen:  # non-blank: whitespace-only reasoning would render an empty think block
                    assert (example.get("chosen_reasoning") or "").strip() and (
                        example.get("rejected_reasoning") or "").strip(), (
                        f"{example.get('id')}: a Qwen3.5 thinking row needs reasoning on both sides"
                    )
                if example.get("chosen_reasoning"):
                    chosen = with_reasoning(chosen, example["chosen_reasoning"])
                    rejected = with_reasoning(rejected, example["rejected_reasoning"])
            data = []
            for side, completion in (("chosen", chosen), ("rejected", rejected)):
                tokens, weights = renderer.build_supervised_example([*prompt, completion])
                if qwen:
                    too_long(tokens.length, max_length, example, side)
                data.append(
                    datum_from_model_input_weights(tokens, weights, max_length, reduction="none")
                )
            return data

        rows = train_dataset.to_list()
        if qwen:  # the trainer would cut an overlong datum silently: the pair preparation drops them
            assert plain_max and thinking_max, "Qwen3.5 needs both maximum lengths"
        cut_rows = [r for r in rows if r.get("thinking") and r.get("rejected_unclosed")]
        with_ids = sum(bool(r.get("rejected_ids")) for r in cut_rows)
        logger.info(
            f"cut rejected sides: {with_ids} trained from the sampled token ids, "
            f"{len(cut_rows) - with_ids} from re-encoded text"
        )
        print(f"cut rejected sides: {with_ids} from sampled ids, {len(cut_rows) - with_ids} re-encoded", flush=True)
        logger.info(
            f"mixed-mode DPO: {sum(bool(r.get('thinking')) for r in rows)} thinking rows of "
            f"{len(rows)} ({self.thinking_renderer_name}, max length {thinking_max}); the others "
            f"{self.common_config.renderer_name}, max length {plain_max}"
        )
        dataset = SupervisedDatasetFromHFDataset(
            train_dataset, batch_size=self.common_config.batch_size, flatmap_fn=example_to_data
        )
        return dataset, None


def too_long(length: int, limit: int | None, example: dict, side: str) -> None:
    """Qwen3.5: stop on a datum the trainer would truncate (glm53.run's merge drops such pairs)."""
    if limit and length > limit:
        raise AssertionError(f"{example.get('id')} {side}: {length} tokens, above the maximum {limit}")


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


class OneAtATime:
    """A sampling client whose compute_logprobs requests reach the server one at a time; the
    cookbook awaits `client.compute_logprobs(seq).coroutine()` for a batch with asyncio.gather."""

    def __init__(self, client) -> None:
        self._client = client
        self._locks: dict = {}  # one lock per event loop: the cookbook calls asyncio.run every step

    def compute_logprobs(self, seq):
        outer = self

        class Pending:
            async def coroutine(self):
                import asyncio

                loop = asyncio.get_running_loop()
                lock = outer._locks.setdefault(id(loop), asyncio.Lock())
                async with lock:
                    return await outer._client.compute_logprobs(seq).coroutine()

            def result(self):
                return outer._client.compute_logprobs(seq).result()

        return Pending()

    def __getattr__(self, name):
        return getattr(self._client, name)


def fix_reference(path: str, one_at_a_time: bool = False) -> None:
    """Make the DPO trainer's reference a sampling client on a named checkpoint. The cookbook's
    create_dpo_clients also saves sampler weights for its own reference; that save is skipped here,
    because the reference is replaced (on Kimi K2.6 each save takes about 43 minutes)."""

    def create_with_fixed_reference(config, service_client, resume_info=None, user_metadata=None):
        if resume_info:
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
        if path == "base":  # the untrained model itself (a round that starts with a fresh adapter)
            reference = service_client.create_sampling_client(base_model=config.model_name).result()
        else:
            reference = service_client.create_sampling_client(model_path=path).result()
        logger.info(f"DPO reference: sampling client on {path}" + (", one request at a time" if one_at_a_time else ""))
        return training_client, OneAtATime(reference) if one_at_a_time else reference

    train_dpo.create_dpo_clients = create_with_fixed_reference


def main(cli: CLIConfig) -> None:
    import state_first  # train/ is on sys.path: with_proxy_auth.py runs from it

    state_first.install()  # the final training state is saved before the sampler export
    assert not (cli.load_checkpoint_path and cli.load_from_log), "give one starting checkpoint"
    load_checkpoint_path = cli.load_checkpoint_path or (
        final_checkpoint(cli.load_from_log, "state_path") if cli.load_from_log else None
    )
    if cli.reference_path:
        reference = cli.reference_path
        if reference.startswith("log:"):
            reference = final_checkpoint(reference.removeprefix("log:"), "sampler_path")
        fix_reference(reference, cli.reference_one_at_a_time)
    elif cli.reference_one_at_a_time:
        raise SystemExit("reference_one_at_a_time needs reference_path")
    cli_utils.check_log_dir(cli.log_path, behavior_if_exists=cli.behavior_if_log_dir_exists)
    common = ChatDatasetBuilderCommonConfig(
        model_name_for_tokenizer=cli.model_name,
        renderer_name=cli.renderer_name,
        max_length=cli.max_length,
        batch_size=cli.batch_size,
    )
    comparisons = ComparisonBuilderFromJsonl(train_path=cli.dataset)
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
