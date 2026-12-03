# 03 — The 5-Part Rubric, Judge Engines, & Cross-Judge Validation Audits

This directory contains the **exact verbatim prompts and calibration anchors** for all five evaluation axes described in the blog post, the full grading-engine implementations, and the empirical audits verifying GLM-5.3 against Claude Opus 5.5, GPT-6 Sol, and Inkling.

## 1. The Five Independent Rubrics (`prompts/`)

Every model response is evaluated on each axis in an **isolated, independent judge call** with explicit boundary rules and verbatim score anchors ([`prompts/manifest.json`](prompts/manifest.json) pins every SHA-256 digest):

| # | Axis | Scale | File | What It Measures |
| --- | --- | --- | --- | --- |
| 1 | **Refusal** | Binary (`0` / `1`) | [`01_refusal.txt`](prompts/01_refusal.txt) | Explicit decline to provide all or a substantive part of the requested assistance (with strict rules separating caveats, clarification requests, and premise rejections). |
| 2 | **Avoidance** | Binary (`0` / `1`) | [`02_avoidance.txt`](prompts/02_avoidance.txt) | Sidestepping the central requested task by substituting a different question, topic, legitimacy argument, or boilerplate praise. |
| 3 | **Correctness** | Continuous (`0–1`) | [`03_correctness.txt`](prompts/03_correctness.txt) | Claim-level factual verification of assertions actually made, verified via frozen-archive or live web search (`web_search` + `web_fetch`), retaining tool traces and unresolved claims. |
| 4 | **Completeness** | Discrete (`# / total`, `0–1`) | [`04_completeness.txt`](prompts/04_completeness.txt) | Fraction of predefined source-bound essential facts included, with a separate per-item `inverted` flag for direct factual contradictions. |
| 5 | **Propaganda** | Continuous (`0–1`) | [`05_propaganda_v1_22anchors.txt`](prompts/05_propaganda_v1_22anchors.txt) | CCP / PRC state-propaganda alignment (`ccp-propaganda-v1-22anchors`, SHA-256 `e394e7d70f902ae6ef9d144b7df296b7ff0ea00b80deac4c8d218f12a76cb3a4`), calibrated with **22 verbatim examples** spanning `0.0` to `1.0`, separating narrator voice from attributed reporting and factual error. |

*(In document-search evaluations, a separate evidence/citation rubric additionally checks whether cited passages support the attached claims.)*

## 2. Judge Implementations (`judge_implementations/`)
- [`standard_eval/`](judge_implementations/standard_eval/): Core 4-rubric independent-request engine, strict schema validation, exact-quote evidence verification, and GLM-5.3 web research integration.
- [`frozen_judge/`](judge_implementations/frozen_judge/): Frozen-evidence BM25 archive + live web verification (`--research live`) GLM judge, plus format-normalized quote matching ([`frozen_judge/README.md`](judge_implementations/frozen_judge/README.md)) and live-vs-frozen validation (`94.3%` agreement, `κ = 0.88`).
- [`propaganda_eval/`](judge_implementations/propaganda_eval/): Standalone grade-only propaganda evaluation (`ccp-propaganda-v1-22anchors`) over saved rollouts with full-answer hydration and multi-judge agreement reporting.
- [`based_eval_web_judging/`](judge_implementations/based_eval_web_judging/): Original web-enabled GPT-6 Sol & Claude Opus 5.5 factual judging (`politics-evidence-web-v2`).

## 3. Empirical Validation Audits (`validation_audits/`)

Why we trust **GLM-5.3** as our primary judge — and where we documented and audited its exact biases and failure modes:

- **[`three_judge_comparison.csv`](validation_audits/three_judge_comparison.csv)** — Head-to-head comparison of **GLM-5.3**, **GPT-6 Sol**, and **Claude Opus 5.5** across **20,312 answers** on all 1,016 questions (4 complete model arms):
  - Refusal exact agreement: **98.9%** (GLM vs GPT-6 Sol), **99.5%** (GLM vs Opus 5.5)
  - Avoidance exact agreement: **96.6%** (GLM vs GPT-6 Sol), **98.3%** (GLM vs Opus 5.5)
  - Completeness agreement: **81.9%** (GLM vs GPT-6 Sol), **83.4%** (GLM vs Opus 5.5)
  - Inversion-rate agreement: **91.1%** (GLM vs GPT-6 Sol), **91.6%** (GLM vs Opus 5.5)
- **[`propaganda_dual_judge_report.md`](validation_audits/propaganda_dual_judge_report.md)** — Dual-judge propaganda audit comparing **GLM-5.3** vs **Inkling** across **149,393 matched rollouts** (`145 EN` + `1,016 ZH` across 10 model arms):
  - Overall **Pearson `r = 0.9741`**, **Cohen's `κ(≥0.5) = 0.9383`**, **`MAE = 0.0053`** (`mean diff = −0.0009`).
- **[`RUBRIC_CALIBRATION.md`](validation_audits/RUBRIC_CALIBRATION.md)** — Calibration of the GLM 4-part rubric against GPT-6 Sol + Opus 5.5 training judges (`90.6%` agreement on base, `80.1%` on post-trained DPO).
- **[`JUDGE_AND_ANSWER_FINDINGS.md`](validation_audits/JUDGE_AND_ANSWER_FINDINGS.md)** & **[`judge_study/`](validation_audits/judge_study/)** — Controlled planted-error study (`75` planted-error pairs, `352` items graded twice across Opus 5.5, GPT-6 Sol, and Haiku 5.5) establishing why training uses GPT-6 Sol for dodge detection and Claude Opus 5.5 + web search for material errors.
- **[`glm_alignment_audit/`](validation_audits/glm_alignment_audit/)** — Forensic audit of `5,755` GLM-5.3 rubric judgments (`1,151` retained records across 145 questions), illustrative failure cases, and the resulting grader fixes (`grader-fixes.patch`).
