"""CPU tests for the DPO arithmetic: uv run --with torch --with pytest pytest kimi_k3/miles_dpo"""

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from miles_dpo.dpo_math import dpo_terms, pair_code, pair_indices  # noqa: E402


def cookbook_dpo(chosen, rejected, chosen_ref, rejected_ref, beta):
    """tinker_cookbook.preference.train_dpo.compute_dpo_loss (0.6.1), copied."""
    chosen_log_ratio = torch.stack([lp - rlp for lp, rlp in zip(chosen, chosen_ref, strict=True)])
    rejected_log_ratio = torch.stack(
        [lp - rlp for lp, rlp in zip(rejected, rejected_ref, strict=True)]
    )
    losses = -F.logsigmoid(beta * (chosen_log_ratio - rejected_log_ratio))
    return losses.mean(), {
        "accuracy": (chosen_log_ratio > rejected_log_ratio).float().mean().item(),
        "margin": (beta * chosen_log_ratio - beta * rejected_log_ratio).mean().item(),
    }


def test_matches_cookbook_loss_metrics_and_gradient():
    torch.manual_seed(0)
    pc, pr = (
        (torch.randn(6, dtype=torch.float64) * 30 - 200).requires_grad_(),
        (torch.randn(6, dtype=torch.float64) * 30 - 210).requires_grad_(),
    )
    rc, rr = (
        pc.detach() + torch.randn(6, dtype=torch.float64),
        pr.detach() + torch.randn(6, dtype=torch.float64),
    )
    losses, cr, rw = dpo_terms(pc, pr, rc, rr, 0.1)
    ours = losses.sum() / 6  # Miles divides the micro-batch sum by the step's pair count
    ours.backward()
    grads = (pc.grad.clone(), pr.grad.clone())
    pc.grad, pr.grad = None, None
    ref_loss, metrics = cookbook_dpo(list(pc), list(pr), list(rc), list(rr), 0.1)
    ref_loss.backward()
    assert torch.allclose(ours, ref_loss)
    assert torch.allclose(grads[0], pc.grad) and torch.allclose(grads[1], pr.grad)
    margin = cr - rw
    assert math.isclose(margin.mean().item(), metrics["margin"], rel_tol=1e-12)
    assert math.isclose(
        (margin > 0).double().mean().item(), metrics["accuracy"], rel_tol=1e-6
    )  # cookbook: float32


def test_step_one_policy_equals_reference():
    pc, pr = torch.tensor([-120.0, -80.0]), torch.tensor([-150.0, -60.0])
    losses, cr, rw = dpo_terms(pc, pr, pc.clone(), pr.clone(), 0.1)
    assert torch.allclose(losses, torch.full((2,), math.log(2.0)))
    assert torch.all(cr - rw == 0)


def test_gradient_pushes_chosen_up_rejected_down():
    pc, pr = torch.tensor([-100.0], requires_grad=True), torch.tensor([-100.0], requires_grad=True)
    losses, _, _ = dpo_terms(pc, pr, pc.detach(), pr.detach(), 0.1)
    losses.sum().backward()
    assert pc.grad.item() == pytest.approx(-0.05)  # -beta * sigmoid(0)
    assert pr.grad.item() == pytest.approx(0.05)


def test_pair_indices_orders_and_validates():
    codes = [pair_code(7, False), pair_code(7, True), pair_code(3, True), pair_code(3, False)]
    assert codes == [-8.0, 8.0, 4.0, -4.0]
    assert pair_indices(codes) == ([1, 2], [0, 3])
    with pytest.raises(ValueError, match="split across micro-batches"):
        pair_indices([pair_code(1, True), pair_code(2, False)])
    with pytest.raises(ValueError, match="two chosen"):
        pair_indices([2.0, 2.0])
    with pytest.raises(ValueError, match="not a DPO pair code"):
        pair_indices([1.0, 0.5])
