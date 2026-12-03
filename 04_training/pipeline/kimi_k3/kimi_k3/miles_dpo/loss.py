"""DPO as a Miles custom loss: `--loss-type custom_loss --custom-loss-function-path
miles_dpo.loss.dpo_loss_function`.

Each preference pair is two training samples of one rollout (miles_dpo.data): the chosen answer
and the rejected one, told apart by their pair codes (miles_dpo.dpo_math), which travel as the
rewards and reach the loss as GRPO advantages (see `_pair_codes`). A static
even `--micro-batch-size` without `--use-dynamic-batch-size` keeps both halves of a pair in one
micro-batch (Miles' static schedule cuts a step into fixed contiguous chunks and gives whole
chunks to DP ranks);
`pair_indices` raises if a pair is ever split.

The reference: `--use-kl-loss --kl-loss-coef 0` makes Miles run its "ref" model forward first
and put `ref_log_probs` in the batch. Under LoRA the ref backup holds only the trainable
adapters, so the reference is the starting adapter (the base model on a fresh run, the SFT
adapter when `--lora-adapter-path` loads it) and costs no second copy of the base.

The loss returned is the sum over this micro-batch's pairs; Miles divides by the step's rollout
count (pairs), so a step's loss is the mean over pairs, as tinker-cookbook's DPO. Sequence sums
are taken over each sample's response tokens; under context parallelism the local partial sums
are added across CP ranks with an identity backward, so each rank gets the gradient for its own
tokens once. Environment: MILES_DPO_BETA (default 0.1), MILES_DPO_LOG (a JSONL file for
per-pair rows, written by TP rank 0 and CP rank 0 of each DP rank).
"""

import json
import os
import time

import torch
import torch.distributed as dist
from miles.backends.training_utils.loss.hub.response_layout import response_layout
from miles.backends.training_utils.parallel import get_parallel_state
from miles_dpo import hooks
from miles_dpo.dpo_math import dpo_terms, pair_indices

BETA = float(os.environ.get("MILES_DPO_BETA", "0.1"))
LOG = os.environ.get("MILES_DPO_LOG")


class _SumAcrossGroup(torch.autograd.Function):
    """All-reduce (sum) forward, identity backward."""

    @staticmethod
    def forward(ctx, x, group):
        y = x.clone()
        dist.all_reduce(y, group=group)
        return y

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def _sequence_sums(layout, rows: torch.Tensor, cp) -> torch.Tensor:
    masks = layout.per_sample(layout.loss_masks().to(torch.float32))
    sums = torch.stack(
        [(r.float() * m).sum() for r, m in zip(layout.per_sample(rows), masks, strict=True)]
    )
    if cp.size > 1:
        sums = _SumAcrossGroup.apply(sums, cp.group)
    return sums


def _pair_codes(batch, cp) -> list[float]:
    """Each sample's pair code. The micro-batch has no `rewards`, but under the GRPO estimator
    (no normalization, KL coefficient 0) Miles' `advantages` are the reward on every token; a
    sample's local CP slice may be empty, so the first value is averaged over CP ranks that hold
    one."""
    first = [a.reshape(-1)[:1].float() for a in batch["advantages"]]
    values = torch.stack([f.sum() for f in first])
    counts = torch.stack([torch.tensor(float(f.numel()), device=values.device) for f in first])
    if cp.size > 1:
        dist.all_reduce(values, group=cp.group)
        dist.all_reduce(counts, group=cp.group)
    if bool((counts == 0).any()):
        raise RuntimeError("a sample has no response tokens on any CP rank")
    return (values / counts).tolist()


def dpo_loss_function(args, batch, logits, sum_of_sample_mean):
    if "ref_log_probs" not in batch:
        raise RuntimeError("DPO needs ref_log_probs: pass --use-kl-loss --kl-loss-coef 0")
    if args.advantage_estimator != "grpo" or args.normalize_advantages:
        raise RuntimeError("DPO reads pair codes from GRPO advantages: keep the defaults")
    state = get_parallel_state()
    layout = response_layout(args, batch, logits, sum_of_sample_mean)
    log_probs, _ = layout.score(logits, with_entropy=False, entropy_requires_grad=False)
    policy = _sequence_sums(layout, log_probs, state.cp)
    ref_rows = layout.rows([x.detach() for x in batch["ref_log_probs"]])
    with torch.no_grad():
        ref = _sequence_sums(layout, ref_rows, state.cp)
    codes = _pair_codes(batch, state.cp)
    chosen, rejected = pair_indices(codes)
    losses, chosen_reward, rejected_reward = dpo_terms(
        policy[chosen], policy[rejected], ref[chosen], ref[rejected], BETA
    )
    loss = losses.sum()
    if log_probs.numel() == 0:  # keep the graph connected
        loss = loss + 0 * logits.sum(dtype=torch.float32)
    margin = (chosen_reward - rejected_reward).detach()
    # Miles reports each metric as its step total over the step's rollouts (pairs): pair sums.
    metrics = {
        "loss": losses.detach().sum(),
        "dpo_loss": losses.detach().sum(),
        "dpo_accuracy": (margin > 0).float().sum(),
        "dpo_margin": margin.sum(),
        "dpo_chosen_reward": chosen_reward.detach().sum(),
        "dpo_rejected_reward": rejected_reward.detach().sum(),
    }
    if LOG and state.tp.rank == 0 and state.cp.rank == 0 and torch.is_grad_enabled():
        rows = [
            {
                "rollout_id": hooks.CURRENT["rollout_id"],
                "step_id": hooks.CURRENT["step_id"],
                "dp_rank": state.intra_dp.rank,
                "pair": abs(int(codes[c])) - 1,
                "policy_chosen": float(policy[c]),
                "policy_rejected": float(policy[r]),
                "ref_chosen": float(ref[c]),
                "ref_rejected": float(ref[r]),
                "loss": float(pair_loss),
                "margin": float(m),
                "time": time.time(),
            }
            for c, r, pair_loss, m in zip(chosen, rejected, losses.detach(), margin, strict=True)
        ]
        with open(LOG, "a") as f:
            f.writelines(json.dumps(row) + "\n" for row in rows)
    return loss, metrics
