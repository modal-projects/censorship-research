# Stopping rule: what the literature says (2026-11-13)

Three independent reviews: two Claude subagents (iterative DPO; over-optimization and checkpoint
selection) and GPT-6 Sol with web search (both questions). They agree on the points below. Abstract-
level reading only; 2026 preprints seen as search snippets are marked.

## How many rounds published work runs
- Self-Rewarding LMs (Yuan et al. 2024, 2401.10020): 3 iterations, fixed ("only ran three"). AlpacaEval 2 win
  rate 9.94 -> 15.38 -> 20.44%; length 1,092 -> 1,552 -> 2,552 chars; GSM8K 60.3 -> 59.3 -> 57.7.
- Iterative RPO (Pang et al. 2024, 2404.19733): 3-4 fixed rounds; GSM8K 55.6 -> 73.1 -> 78.0 -> 81.1 -> 81.6 (+17.5,
  +4.9, +3.1, +0.5); usable pairs shrink (ARC ~20k -> 11k -> 5k); checkpoints picked on a held-out split;
  same prompts every round; DPO+NLL loss.
- SPIN (Chen et al. 2024, 2401.01335): rounds 0-3, gains +2.66, +1.32, +0.85, +0.19; fixed count.
- DICE (Chen et al. 2024, 2406.09760): 2 rounds; a 3rd round with reused prompts dropped LC-AlpacaEval
  20.71 -> 14.02 (Zephyr).
- Xiong et al. (2312.11456) and RLHF Workflow (Dong et al. 2024, 2405.07863): 3 fixed rounds, fresh prompts,
  best model chosen on a validation set; length grows; they suggest early stopping, replay, validation.
- Pseudo-feedback preference optimization (2411.16345): iterative DPO saturates; fixed prompt sets
  overfit; fresh prompts kept gains to round 5 for one model, another peaked at round 2.
- Llama 3 (2407.21783): 6 post-training cycles; Tulu 3 (2411.15124): online DPO not adopted.
- Online beats offline at equal KL (Tang et al. 2024, 2405.08448; snippet).
=> Fixed 3-6 rounds, shrinking gains, best-on-validation selection; no paper proposes a statistical
stopping test.

## Over-optimization and judges
- Gao et al. 2022 (2210.10760); Rafailov et al. 2024 (2406.02900): proxy optimization degrades the true score,
  for DPO-style methods too, starting early.
- Length exploitation: Singhal et al. 2023 (2310.03716); Park et al. 2024 (2403.19159).
- Judge self-preference and familiarity bias: Panickssery et al. 2024 (2404.13076); Wataoka et al. 2024 (2410.21819).
- Training on evaluator approval can raise approval without accuracy: Wen et al. 2024 (2409.12822).
=> Validate with a judge that never labels training data, ideally another model family (GLM here);
watch for training-judge gains that the independent judge does not see; track length.

## Checkpoint selection with a reused validation set
- Reusable holdout (Dwork et al. 2014/2015, 1411.2664, 1506.02629); the Ladder (Blum and Hardt 2015, 1502.04585):
  only accept a new best when it beats the old best by a margin. Our promotion rule is Ladder-like.
- Picking the best of several noisy rounds is biased upward (winner's curse); a single untouched
  final-test evaluation fixes the reported number.
- Error bars for evals: Miller 2024 (2411.00640): paired comparisons over items.
=> Treat the stopping rule as a budget rule; freeze judges, prompts and the metric beforehand; the
final claim comes from the untouched final test. Stricter per-round bounds (Bonferroni 99.4%) were
suggested by one review; we keep 97.5% one-sided because the final test, not the rule, carries the
claim, and an over-strict rule would stop as soon as gains fall to the 1-3 point range.
