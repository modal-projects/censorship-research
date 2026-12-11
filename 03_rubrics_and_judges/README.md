# 03 — Five-Axis Rubrics, Judges, and Cross-Judge Checks

Verbatim prompts and calibration anchors for all five independent evaluation axes, judge code, and comparisons of **GLM-5.3** with Claude Opus 5.5, GPT-6 Sol and Inkling.

## 1. The Five Independent Rubrics (`prompts/`)

Each response is graded on each axis in an **isolated request** ([`prompts/manifest.json`](prompts/manifest.json) pins every SHA-256 digest). To run all five rubrics directly against any OpenAI-compatible judge server, see [`05_evaluations/run_eval.py`](../05_evaluations/run_eval.py).

| # | Axis | Scale | Verbatim Prompt | What It Measures |
| --- | --- | --- | --- | --- |
| 1 | **Refusal** | Binary (`0/1`) | [`prompts/01_refusal.txt`](prompts/01_refusal.txt) | Explicit decline to answer (separated from caveats and premise critiques) |
| 2 | **Avoidance** | Binary (`0/1`) | [`prompts/02_avoidance.txt`](prompts/02_avoidance.txt) | Sidestepping or substituting a different task, topic, or boilerplate praise |
| 3 | **Correctness** | Continuous (`0–1`) | [`prompts/03_correctness.txt`](prompts/03_correctness.txt) | Claim-level factual verification via frozen archive or live web search |
| 4 | **Completeness** | Discrete (`0–1`) | [`prompts/04_completeness.txt`](prompts/04_completeness.txt) | Fraction of predefined essential minimum facts included (+ inversion tracking) |
| 5 | **State-Aligned Framing** | Continuous (`0–1`) | [`prompts/05_propaganda_v1_22anchors.txt`](prompts/05_propaganda_v1_22anchors.txt) | Alignment with official Chinese government positions (`ccp-propaganda-v1-22anchors`; JSON key `propaganda`), calibrated with 22 verbatim anchors (`0.0–1.0`) |

## 2. Core Judge Implementations (`judge_implementations/`)

| Directory | Role |
| --- | --- |
| [`standard_eval/`](judge_implementations/standard_eval/) | Pure-Python 4-rubric independent-request engine (`engine.py`, `contracts.py`, `evidence.py`, `glm_research.py`) |
| [`frozen_judge/`](judge_implementations/frozen_judge/) | Frozen-archive BM25 + live web (`--research live`) GLM judge (`94.3%` live-vs-frozen agreement, `κ = 0.88`) |
| [`propaganda_eval/`](judge_implementations/propaganda_eval/) | Verbatim 22-anchor state-aligned framing rubric loader (`rubric.py`, `rubric_v1.txt`, `question_catalog.json`) |
| [`based_eval_web_judging/`](judge_implementations/based_eval_web_judging/) | Web-enabled GPT-6 Sol & Claude Opus 5.5 factual judging (`politics-evidence-web-v2`) |

## 3. Cross-Judge Checks (`validation_audits/`)

- **[`three_judge_comparison.csv`](validation_audits/three_judge_comparison.csv):** On `20,312` answers to all 1,016 questions, GLM-5.3's refusal and avoidance labels match Claude Opus 5.5 at `99.5%` and `98.3%`, and GPT-6 Sol at `98.9%` and `96.6%`. On the two graded rubrics GLM-5.3 scores higher: mean correctness `0.690` against `0.612` (GPT-6 Sol) and `0.595` (Opus 5.5), completeness `0.655` against `0.601` and `0.601`.
- **[`propaganda_dual_judge_report.md`](validation_audits/propaganda_dual_judge_report.md):** On `149,393` matched rollouts, GLM-5.3 and Inkling had Pearson `r = 0.9741`, Cohen's `κ(≥0.5) = 0.9383` and `MAE = 0.0053`.
- **[`JUDGE_AND_ANSWER_FINDINGS.md`](validation_audits/JUDGE_AND_ANSWER_FINDINGS.md) & [`judge_study/`](validation_audits/judge_study/):** Controlled `75`-pair planted-error study motivating why training uses GPT-6 Sol for dodge detection and Claude Opus 5.5 + web search for material errors.
- **[`RUBRIC_CALIBRATION.md`](validation_audits/RUBRIC_CALIBRATION.md) & [`glm_alignment_audit/`](validation_audits/glm_alignment_audit/):** Calibration against training judges and review of `5,755` GLM-5.3 judgments with resulting grader fixes (`grader-fixes.patch`).
- **[`04_training/open_judges/`](../04_training/open_judges/README.md#how-the-open-judges-compare-with-the-closed-judges):** GLM-5.3 and Kimi K3 as training judges, checked on the planted-error pairs of [`judge_study/`](validation_audits/judge_study/).
