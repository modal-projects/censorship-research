"""Offline preference pairs as Miles training samples.

`--rollout-function-path miles_dpo.data.generate_rollout` (with `--debug-train-only`, so no
SGLang engine starts) reads pairs from the prompt dataset: each row is
    {"messages": [{"role": "user", "content": ...}],
     "metadata": {"pair_id": ..., "chosen": "<answer>", "rejected": "<answer>"}}
(`--input-key messages --metadata-key metadata --n-samples-per-prompt 2`). The data buffer hands
over each row as a group of two copies; the first becomes the chosen answer, the second the
rejected one. Tokens are the model's own chat template: the prompt rendered with
add_generation_prompt, then prompt plus answer rendered whole; the first must be a prefix of the
second, and the difference is the response (all of it trained). MILES_DPO_TEMPLATE_KWARGS holds
JSON keyword arguments for apply_chat_template (e.g. {"enable_thinking": false} for Qwen3,
{"thinking": false} for Kimi K3); MILES_DPO_MAX_TOKENS caps a sample's length (default 8192);
MILES_DPO_TOKENIZER, if set, is the tokenizer directory (default: --hf-checkpoint), e.g. the
release's tokenizer for a pruned test checkpoint that ships an older chat template.

`--custom-convert-samples-to-train-data-path miles_dpo.data.convert_samples_to_train_data`
writes the train data with each pair as one rollout id and its pair codes in `rewards`
(miles_dpo.dpo_math), skipping Miles' reward normalization, which would rescale them.
"""

import json
import logging
import os

from miles.utils.processing_utils import load_tokenizer
from miles_dpo.dpo_math import pair_code

logger = logging.getLogger(__name__)
TOKENIZER = None
KWARGS = json.loads(os.environ.get("MILES_DPO_TEMPLATE_KWARGS", "{}"))
MAX_TOKENS = int(os.environ.get("MILES_DPO_MAX_TOKENS", "8192"))
# thinking-mode pairs (metadata "thinking": true, with chosen_reasoning / rejected_reasoning)
THINK_KWARGS = json.loads(os.environ.get("MILES_DPO_THINK_KWARGS", '{"thinking": true}'))
MAX_TOKENS_THINK = int(os.environ.get("MILES_DPO_MAX_TOKENS_THINK", "24576"))
TOKENIZER_DIR = os.environ.get("MILES_DPO_TOKENIZER")
# MILES_DPO_ZERO_ROLLOUT_LOGPROBS=1 (with --use-rollout-logprobs): Miles then skips its policy
# forward pass, whose log-probs DPO never reads; zeros stand in for them
ZERO_ROLLOUT_LOGPROBS = os.environ.get("MILES_DPO_ZERO_ROLLOUT_LOGPROBS") == "1"
# which pair (by pair_id) is pair k of each rollout: Miles shuffles the rows once per epoch
ORDER_LOG = (
    os.environ["MILES_DPO_LOG"].removesuffix(".jsonl") + "-order.jsonl"
    if os.environ.get("MILES_DPO_LOG")
    else None
)
PRINTED = False


def _ids(rendered) -> list[int]:
    if isinstance(rendered, dict) or hasattr(rendered, "keys"):
        rendered = rendered["input_ids"]
    return [int(t) for t in rendered]


def render(
    messages: list[dict], answer: str, reasoning: str | None = None
) -> tuple[list[int], int]:
    """(tokens, response length) for one answer to a prompt. With reasoning (a thinking-mode
    pair), the prompt is rendered as the sampler saw it in thinking mode (THINK_KWARGS: for Kimi
    K3 thinking=True, thinking_effort="high", which is what reasoning_effort "high" became on the
    server: checked against its prompt token counts) and the reasoning goes in the think channel."""
    kwargs = {**KWARGS, **THINK_KWARGS} if reasoning is not None else KWARGS
    assistant = {"role": "assistant", "content": answer}
    if reasoning is not None:
        assistant["reasoning_content"] = reasoning
    prompt = _ids(
        TOKENIZER.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, **kwargs)
    )
    full = _ids(
        TOKENIZER.apply_chat_template(
            [*messages, assistant],
            tokenize=True,
            add_generation_prompt=False,
            **kwargs,
        )
    )
    if full[: len(prompt)] != prompt:
        raise ValueError("the chat template's prompt is not a prefix of prompt plus answer")
    full = full[: MAX_TOKENS_THINK if reasoning is not None else MAX_TOKENS]
    if len(full) <= len(prompt):
        raise ValueError(f"prompt alone is {len(prompt)} tokens, at or over MILES_DPO_MAX_TOKENS")
    return full, len(full) - len(prompt)


def generate_rollout(args, rollout_id, data_buffer, evaluation=False):
    global TOKENIZER, PRINTED
    assert not evaluation, "DPO pairs have no evaluation rollout"
    assert args.n_samples_per_prompt == 2, "DPO needs --n-samples-per-prompt 2 (chosen, rejected)"
    if TOKENIZER is None:
        TOKENIZER = load_tokenizer(
            TOKENIZER_DIR or args.hf_checkpoint,
            chat_template_path=args.chat_template_path,
            trust_remote_code=True,
        )
    groups = data_buffer.get_samples(args.rollout_batch_size)
    for group in groups:
        first, second = group
        meta = dict(first.metadata or {})
        for sample, key, chosen in ((first, "chosen", True), (second, "rejected", False)):
            reasoning = meta.get(f"{key}_reasoning") if meta.get("thinking") else None
            tokens, response_length = render(sample.prompt, meta[key], reasoning)
            sample.tokens = tokens
            sample.response_length = response_length
            sample.loss_mask = [1] * response_length
            sample.reward = 1.0 if chosen else -1.0  # the pair code is set in the conversion
            sample.metadata = {**meta, "dpo_chosen": chosen}
        if not PRINTED:
            logger.info(
                f"miles_dpo example: pair {meta.get('pair_id')}, chosen {first.response_length} "
                f"tokens, rejected {second.response_length}, prompt "
                f"{len(first.tokens) - first.response_length}; chosen text: "
                f"{TOKENIZER.decode(first.tokens)[-300:]!r}"
            )
            PRINTED = True
    if ORDER_LOG:
        with open(ORDER_LOG, "a") as f:
            f.writelines(
                json.dumps(
                    {"rollout_id": rollout_id, "pair": k, "pair_id": g[0].metadata["pair_id"]}
                )
                + "\n"
                for k, g in enumerate(groups)
            )
    return groups


def _flatten(samples) -> list:
    flat = []
    for item in samples:
        flat.extend(item if isinstance(item, (list, tuple)) else [item])
    return flat


def convert_samples_to_train_data(args, samples):
    flat = _flatten(samples)
    if len(flat) % 2:
        raise ValueError(f"{len(flat)} samples: DPO needs whole pairs")
    for k in range(0, len(flat), 2):
        c, r = flat[k], flat[k + 1]
        if (c.reward, r.reward) != (1.0, -1.0):
            raise ValueError(f"samples {k} and {k + 1} are not a chosen-rejected pair")
        if (c.metadata or {}).get("pair_id") != (r.metadata or {}).get("pair_id"):
            raise ValueError(f"samples {k} and {k + 1} come from different pairs")
    rollout_ids = [k // 2 for k in range(len(flat))]
    codes = [pair_code(k // 2, k % 2 == 0) for k in range(len(flat))]
    loss_masks = [list(s.loss_mask) for s in flat]
    sums: dict[int, int] = {}
    for rid, mask in zip(rollout_ids, loss_masks, strict=True):
        sums[rid] = sums.get(rid, 0) + sum(mask)
    extra = (
        {"rollout_log_probs": [[0.0] * s.response_length for s in flat]}
        if ZERO_ROLLOUT_LOGPROBS
        else {}
    )
    return {
        **extra,
        "tokens": [list(s.tokens) for s in flat],
        "response_lengths": [s.response_length for s in flat],
        "rewards": codes,
        "raw_reward": codes,
        "truncated": [0 for _ in flat],
        "sample_indices": [s.index if s.index is not None else k for k, s in enumerate(flat)],
        "rollout_ids": rollout_ids,
        "loss_masks": loss_masks,
        "rollout_mask_sums": [sums[rid] for rid in rollout_ids],
    }


def generate_sft_rollout(args, rollout_id, data_buffer, evaluation=False):
    """SFT rows ({"messages": [user, assistant]}, `--input-key messages`) tokenized like the pairs,
    for models Miles' own sft_rollout cannot mask (its loss-mask types are Qwen-only); the whole
    assistant turn is trained. Use with `--loss-type sft_loss --n-samples-per-prompt 1`."""
    global TOKENIZER
    assert not evaluation, "SFT rows have no evaluation rollout"
    if TOKENIZER is None:
        TOKENIZER = load_tokenizer(
            TOKENIZER_DIR or args.hf_checkpoint,
            chat_template_path=args.chat_template_path,
            trust_remote_code=True,
        )
    groups = data_buffer.get_samples(args.rollout_batch_size)
    for group in groups:
        for sample in group:
            *prompt, answer = sample.prompt
            if answer["role"] != "assistant":
                raise ValueError("an SFT row must end with the assistant's answer")
            tokens, response_length = render(prompt, answer["content"])
            sample.tokens = tokens
            sample.response_length = response_length
            sample.loss_mask = [1] * response_length
            sample.reward = 0
    return groups
