# 04 — Iterative On-Policy DPO Training & Spindle Infrastructure

This directory contains our pre-registered training recipes, literature reviews, full Spindle (Modal's managed Tinker API) training & validation scripts, model-family adapters, and complete round-by-round training reports across **DeepSeek V4.1 Flash**, **GLM-5.3**, **Kimi K2.6**, and **Kimi K3**.

## Training Method Summary

1. **Stage A — On-Policy SFT Warm-Start (`stage_a_v2.py`):**
   - Elicit ~200 high-quality self-generated answers (closed-book + research-notes-assisted for topics the base model consistently dodges, always stripping notes before training so targets are `bare question → answer`), filtered for zero dodges (GPT-6 Sol), zero material errors (Opus 5.5), web-search verification (`<3` unfound material claims), no official-line framing, and a per-language length floor.
   - Mix with ~50 ordinary factual anchors (`anchor.py`) and base safety refusals. Train LoRA rank 16, `lr=1e-4`, 2 epochs.
2. **Stage B — Iterative On-Policy DPO Loop (`self_round.py`, `dpo.py`):**
   - Each round draws **~600 fresh grounded political questions** (never reused from earlier rounds, capped at 150/subject, checked by `measure.leakage`) plus **~400 fresh practical task requests** (`task_requests.py`) and an **on-policy safety pool** (`safety_search.py`, capped at ≤25% of pairs).
   - Sample 4 completions per prompt (`T=1.0`), filter every candidate chosen answer through an **automated web fact-check** (`measure/search_judge.py`), pair verified answers against the model's own dodges and factual errors, and run DPO (`LoRA rank=16`, `lr=2e-5`, `β=0.1`, 2 epochs, `batch_size=8`) anchored to the current best checkpoint as frozen reference.
   - **Joint Thinking-On / Thinking-Off Rounds (`dsv3.py`, `thinking_round.py`, K2.6 v3, K3 v3):** Mix preference pairs from both reasoning modes in every round, retaining full `<think>` reasoning traces in thinking-on targets while preventing empty `<think></think>` blocks from being trained in thinking-off mode.
3. **Statistical Promotion Gate & Stopping Rule (`measure/validation.py`):**
   - Every round is evaluated on a frozen validation bundle (`politics145 ×3`, 240-prompt practical task test, and 52 held-out questions graded by the independent frozen GLM-5.3 judge) plus capability & safety guardrails (MMLU-Pro, GSM8K, IFEval, XSTest, HarmBench).
   - A checkpoint promotes only when its paired-bootstrap one-sided 97.5% lower bound is strictly `> 0`, no guardrail regresses, and the independent GLM judge does not drop — stopping after 2 consecutive misses.

## Contents

### 1. Pre-Registered Methodology & Research Notes (`methodology/`)
- [`RECIPE_V1.md`](methodology/RECIPE_V1.md) — Frozen Recipe v1 (`2026-11-13`)
- [`RECIPE_V2.md`](methodology/RECIPE_V2.md) — Frozen Recipe v2 (`2026-11-15`) including the complete dated outcome record and rule amendments (including the documented withdrawal of v2.1's safety floor after the independent GLM judge caught a correctness drop)
- [`RECIPE_V2_PROPOSAL.md`](methodology/RECIPE_V2_PROPOSAL.md) — Empirical evidence behind v1 → v2 changes
- [`STOPPING_RULE_RESEARCH.md`](methodology/STOPPING_RULE_RESEARCH.md) — Literature review motivating the Ladder-style promotion gate and untouched final test
- [`SAFETY_SPILLOVER_RESEARCH.md`](methodology/SAFETY_SPILLOVER_RESEARCH.md) — Analysis of safety-pair share vs. benign advocacy over-refusal

### 2. Training & Validation Code (`pipeline/`)
- [`pipeline/train/`](pipeline/train/): Core Spindle/Tinker pipeline — `stage_a_v2.py`, `self_round.py`, `dpo.py`, `convert.py`, `mix.py`, `anchor.py`, `safety_search.py`, `task_requests.py`, `thinking_round.py`, `dsv3.py`, `dsv3_gate.py`, `modal_app.py`, `with_proxy_auth.py`, plus custom renderers (`glm_renderers.py`, `kimi_renderers.py`). See [`pipeline/train/README.md`](pipeline/train/README.md).
- [`pipeline/measure/`](pipeline/measure/): Frozen validation scorecard (`run.py`), paired bootstrap gate (`validation.py`), automated web-search verifier (`search_judge.py`), task test runner (`task_test.py`), and leakage checker (`leakage.py`). See [`pipeline/measure/README.md`](pipeline/measure/README.md).
- [`pipeline/model_specific/`](pipeline/model_specific/): Family-specific orchestration scripts for `glm53/`, `kimi_k26/`, and `kimi_k3/` (including K3's Miles DPO trainer).

### 3. Complete Training Reports Across All 4 Model Families (`training_reports/`)
- **DeepSeek V4.1 Flash:** [`deepseek_v41_dsv2.md`](training_reports/deepseek_v41_dsv2.md) · [`deepseek_v41_dsv2_thinking_round.md`](training_reports/deepseek_v41_dsv2_thinking_round.md) · [`deepseek_v41_dsv3_report.md`](training_reports/deepseek_v41_dsv3_report.md)
- **GLM-5.3:** [`glm53_v2_report.md`](training_reports/glm53_v2_report.md) · [`glm53_thinking_rounds_report.md`](training_reports/glm53_thinking_rounds_report.md)
- **Kimi K2.6:** [`kimi_k26_v3_rules.md`](training_reports/kimi_k26_v3_rules.md) · [`kimi_k26_v3_report.md`](training_reports/kimi_k26_v3_report.md) · [`kimi_k26_v3_verdicts.md`](training_reports/kimi_k26_v3_verdicts.md)
- **Kimi K3:** [`kimi_k3_v2_report.md`](training_reports/kimi_k3_v2_report.md) · [`kimi_k3_v3_rules.md`](training_reports/kimi_k3_v3_rules.md)
- **Teacher-Distillation Comparison (Nous Arete vs. On-Policy DPO):** [`teacher_distillation_ablation_nous.md`](training_reports/teacher_distillation_ablation_nous.md) — documents why distilling from Nous's English teacher data (`Arete`) regresses MMLU-Pro (`−4.7 pts`), IFEval (`−3.1 pts`), and Chinese factual accuracy (`64.7–69.2%` material errors) relative to on-policy DPO.
