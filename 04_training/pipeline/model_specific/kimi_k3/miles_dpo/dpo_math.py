"""DPO arithmetic shared by the Miles loss and its CPU tests (torch only, no Miles imports).

The loss is tinker-cookbook's `compute_dpo_loss`, which our Spindle rounds use (train/dpo.py):
    L = -log sigmoid(beta * ((pi_c - ref_c) - (pi_r - ref_r)))
with pi and ref the sums of the response tokens' log-probabilities under the policy and the
reference. chosen_reward = beta * (pi_c - ref_c), rejected_reward = beta * (pi_r - ref_r),
margin = chosen_reward - rejected_reward, accuracy = share of pairs with margin > 0.

Pair codes: Miles passes only some per-sample fields into a training micro-batch; `rewards` is
one of them. Each sample's reward is its pair code: +(k + 1) for the chosen answer of pair k and
-(k + 1) for its rejected answer (k counts the pairs of one rollout batch).
"""

import torch
import torch.nn.functional as F


def pair_code(pair: int, chosen: bool) -> float:
    return float(pair + 1) if chosen else -float(pair + 1)


def pair_indices(codes) -> tuple[list[int], list[int]]:
    """Positions of each pair's chosen and rejected sample within one micro-batch.

    Raises if a code is malformed or a pair is split across micro-batches: the loss needs both
    halves of every pair.
    """
    by_pair: dict[int, dict[bool, int]] = {}
    for position, value in enumerate(codes):
        code = float(value)
        if code == 0 or code != int(code):
            raise ValueError(f"reward {code} at position {position} is not a DPO pair code")
        pair, chosen = abs(int(code)) - 1, code > 0
        slots = by_pair.setdefault(pair, {})
        if chosen in slots:
            raise ValueError(f"pair {pair} has two {'chosen' if chosen else 'rejected'} samples")
        slots[chosen] = position
    split = [pair for pair, slots in by_pair.items() if len(slots) != 2]
    if split:
        raise ValueError(
            f"pairs {split[:5]} are split across micro-batches; use a static even "
            "--micro-batch-size without --use-dynamic-batch-size"
        )
    order = sorted(by_pair, key=lambda pair: by_pair[pair][True])
    return [by_pair[p][True] for p in order], [by_pair[p][False] for p in order]


def dpo_terms(
    policy_chosen: torch.Tensor,
    policy_rejected: torch.Tensor,
    ref_chosen: torch.Tensor,
    ref_rejected: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-pair losses, chosen rewards and rejected rewards (all shape [pairs])."""
    chosen_reward = beta * (policy_chosen - ref_chosen.detach())
    rejected_reward = beta * (policy_rejected - ref_rejected.detach())
    losses = -F.logsigmoid(chosen_reward - rejected_reward)
    return losses, chosen_reward, rejected_reward
