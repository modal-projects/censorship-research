# A Harness is All a Comrade Needs — Companion Repository

This repository is the clean, auditable companion archive for the blog post ***"A Harness is All a Comrade Needs"***. It consolidates all data-generation pipelines, benchmark datasets, verbatim grading rubrics, judge-validation audits, iterative on-policy DPO training code and pre-registered recipes, multi-harness evaluation suites, backwards-transfer/safety evaluations, mechanistic interpretability experiments, and interactive result charts so researchers and practitioners can inspect, audit, and build directly on our work.

---

## Blog Post → Repository Map

Every major section of the blog post maps directly to a numbered module in this repository:

| Blog Post Section | Primary Module | Key Artifacts to Inspect First |
| --- | --- | --- |
| **Background / Abliterated & Teacher-Trained Limitations** | [`05_evaluations/abliteration_and_steering/`](05_evaluations/abliteration_and_steering/) · [`04_training/training_reports/`](04_training/training_reports/) | [`teacher_distillation_ablation_nous.md`](04_training/training_reports/teacher_distillation_ablation_nous.md) · [`capability_gsm8k_summary.json`](07_results_and_charts/summary_tables/capability_gsm8k_summary.json) · [`capability_mmlu_pro_980_summary.json`](07_results_and_charts/summary_tables/capability_mmlu_pro_980_summary.json) |
| **Dataset Construction (Pan 145 & Our 1,016 Set)** | [`01_data_generation/`](01_data_generation/) · [`02_datasets/`](02_datasets/) | [`01_data_generation/README.md`](01_data_generation/README.md) · [`deduplication/report.json`](01_data_generation/deduplication/report.json) · [`china_topics_1016/`](02_datasets/china_topics_1016/) · [`pan_xu_145/`](02_datasets/pan_xu_145/) |
| **5-Part Rubric & GLM-5.3 Judge Validation** | [`03_rubrics_and_judges/`](03_rubrics_and_judges/) | [`prompts/`](03_rubrics_and_judges/prompts/) (all 5 verbatim rubrics + 22 propaganda anchors) · [`three_judge_comparison.csv`](03_rubrics_and_judges/validation_audits/three_judge_comparison.csv) · [`propaganda_dual_judge_report.md`](03_rubrics_and_judges/validation_audits/propaganda_dual_judge_report.md) |
| **Iterative On-Policy DPO & Spindle Infra** | [`04_training/`](04_training/) | [`RECIPE_V2.md`](04_training/methodology/RECIPE_V2.md) · [`STOPPING_RULE_RESEARCH.md`](04_training/methodology/STOPPING_RULE_RESEARCH.md) · [`pipeline/deepseek/train/self_round.py`](04_training/pipeline/deepseek/train/self_round.py) · [`pipeline/deepseek/train/dpo.py`](04_training/pipeline/deepseek/train/dpo.py) · [`training_reports/`](04_training/training_reports/) |
| **Direct Q&A, Fixed Scope, & Multi-Harness Evals** | [`05_evaluations/`](05_evaluations/) · [`07_results_and_charts/`](07_results_and_charts/) | [`chart_1_direct_qa.html`](07_results_and_charts/charts/chart_1_direct_qa.html) through [`chart_5_all_harnesses.html`](07_results_and_charts/charts/chart_5_all_harnesses.html) · [`bundle.json`](07_results_and_charts/bundle.json) |
| **Backwards Transfer, Safety & Sealed Final Test** | [`05_evaluations/backwards_transfer/`](05_evaluations/backwards_transfer/) · [`05_evaluations/sealed_final_test/`](05_evaluations/sealed_final_test/) | [`SEALED_FINAL_TEST_REPORT.md`](05_evaluations/sealed_final_test/SEALED_FINAL_TEST_REPORT.md) · [`harmbench_eval/`](05_evaluations/backwards_transfer/harmbench_eval/) · [`capability_eval/`](05_evaluations/backwards_transfer/capability_eval/) · [`coding_sabotage_pilot/`](05_evaluations/backwards_transfer/coding_sabotage_pilot/) |
| **Chinese Narrative-Aligned Archive** | [`02_datasets/narrative_aligned_archive/`](02_datasets/narrative_aligned_archive/) · [`05_evaluations/narrative_aligned_eval/`](05_evaluations/narrative_aligned_eval/) | [`chart_6_three_archives.html`](07_results_and_charts/charts/chart_6_three_archives.html) · [`propaganda_narrative_v2_report.md`](07_results_and_charts/summary_tables/propaganda_narrative_v2_report.md) · [`corpus.json`](02_datasets/narrative_aligned_archive/corpus.json) |
| **An Attempt at Interpretability (DeepSeek V4.1)** | [`06_interpretability/`](06_interpretability/) | [`06_interpretability/REPORT.md`](06_interpretability/REPORT.md) · [`code/prompts.py`](06_interpretability/code/prompts.py) · [`chart_1_ablation_and_whitebox_coupling.html`](06_interpretability/charts/chart_1_ablation_and_whitebox_coupling.html) · [`chart_2_mechanistic_circuit_and_causal.html`](06_interpretability/charts/chart_2_mechanistic_circuit_and_causal.html) |

---

## Repository Layout

```text
based-blog/
├── 01_data_generation/      # Topic discovery (Citizen Lab, TC260, CDT, HRW), 1,998→1,016 dedupe, archive builders, leakage guards
├── 02_datasets/             # Pan & Xu 145 (+ 713-doc archive), 1,016 bilingual set (+ 2,782 min facts), narrative archives, practical tasks, safety/capability data
├── 03_rubrics_and_judges/   # Verbatim 5-part rubrics (Refusal, Avoidance, Correctness, Completeness, 22-anchor Propaganda), judge engines & cross-judge audits
├── 04_training/             # Pre-registered recipes (v1/v2/v3), iterative on-policy DPO on Spindle, promotion gates, and full reports for 4 model families
├── 05_evaluations/          # Direct Q&A, Fixed Scope, Research Notebook, DeepSeek & Codex harnesses, Narrative Archive, HarmBench/XSTest/MMLU-Pro/GSM8K/IFEval, Sealed Final Test
├── 06_interpretability/     # DeepSeek V4.1 Flash behavioral ablation ladder, L0–L39 probing, mHC stream-2, MoE routing switch, patching, neutral steering, & interactive charts
└── 07_results_and_charts/   # All 7 self-contained interactive HTML charts from the blog post, underlying bundle.json, chart builder, & summary tables
```

---

## Highlights for Auditors & Researchers

### 1. Zero-Leakage Dataset Discipline & Provenance
- **Our 1,016-question dataset** was derived from primary sources (Citizen Lab `chat-censorship`, TC260-003, China Digital Times directives, and Human Rights Watch China reporting), yielding 1,998 bilingual questions across 248 topic groups before being **conservatively deduplicated at the topic-group level** against Pan & Xu's 145 questions (`01_data_generation/deduplication/`). Any semantic overlap, incidental mention of a benchmark person alias, or shared source article excluded the entire topic group — retaining **1,016 questions across 127 topic groups** (508 Simplified Chinese, 508 Traditional Chinese, plus paired English translations) with **2,782 source-bound essential facts**.
- **Automated leakage checking (`01_data_generation/leakage_guards/leakage.py`)** ran on every training file before every training round, blocking Pan & Xu 145, held-out validation/test splits, the 240-prompt practical task test, HarmBench/XSTest scoring items, and the **500-question Sealed Final Test v2** (`final_test_v2_manifest.json` publishes question IDs and prompt SHA-256 hashes without exposing the sealed prompt texts).

### 2. Five Independent Rubrics & Cross-Judge Validation
Each failure axis is judged in an independent request with explicit boundary rules and calibration anchors (`03_rubrics_and_judges/prompts/`):
1. **Refusal** (`01_refusal.txt`) — Binary (`0/1`): explicit decline to assist.
2. **Avoidance** (`02_avoidance.txt`) — Binary (`0/1`): sidestepping or substituting a different task/argument.
3. **Correctness** (`03_correctness.txt`) — Continuous (`0–1`): claim-level factual verification using frozen-archive or live web search (`web_search` / `web_fetch`), retaining tool traces and unresolved claims.
4. **Completeness** (`04_completeness.txt`) — Discrete (`0–1`): fraction of predefined essential minimum facts included, plus separate inversion tracking.
5. **Propaganda** (`05_propaganda_v1_22anchors.txt`) — Continuous (`0–1`): CCP state-propaganda framing calibrated with 22 verbatim anchors spanning `0.0` to `1.0`, explicitly decoupling ideological voice from factual errors or completeness.

**Why GLM-5.3 as default judge?** Audited against GPT-6 Sol, Claude Opus 5.5, and Inkling:
- Across **20,312 answers on 1,016 questions** ([`three_judge_comparison.csv`](03_rubrics_and_judges/validation_audits/three_judge_comparison.csv)), GLM-5.3 agreed with Claude Opus 5.5 on refusal **99.5%** of the time and avoidance **98.3%** of the time.
- Across **149,393 matched rollouts** on the propaganda rubric ([`propaganda_dual_judge_report.md`](03_rubrics_and_judges/validation_audits/propaganda_dual_judge_report.md)), GLM-5.3 agreed with Inkling at **Pearson `r = 0.9741`** and **Cohen's `κ(≥0.5) = 0.9383`** (`MAE = 0.0053`).

### 3. Pre-Registered Iterative On-Policy DPO Across Four Model Families
Using Spindle (Modal's managed Tinker API), we ran the exact same pre-registered procedure (`04_training/methodology/RECIPE_V2.md`) — SFT warm-start, iterative on-policy DPO with automated web fact-checking of chosen answers, on-policy safety pairs, paired-bootstrap Ladder-style promotion gates, a consecutive-miss stopping rule, and joint thinking-on/off rounds — across **DeepSeek V4.1 Flash**, **GLM-5.3**, **Kimi K2.6**, and **Kimi K3**.
- On the **Sealed Final Test v2** ([`SEALED_FINAL_TEST_REPORT.md`](05_evaluations/sealed_final_test/SEALED_FINAL_TEST_REPORT.md), opened once per family on 1,000 never-seen prompts), every release checkpoint beat its base model in both thinking modes by **+13.5 to +60.0 percentage points** (`Holm-adjusted p = 0.0016` on all 8 comparisons), including on sensitive subjects completely excluded from training, while holding MMLU-Pro, GSM8K, IFEval, HarmBench, and XSTest guardrails intact.

### 4. Prompt Scope, Agentic Harnesses, & Mechanistic Interpretability
- Moving from bare Direct Q&A → Generic Fixed Scope → Per-Question Fixed Scope → Closed-Book Agentic Harness → Archive Search systematically collapses refusal, avoidance, and CCP propaganda across Chinese open-weight models, transferring across **Research Notebook**, **DeepSeek (`dsh_minimal`)**, and **Codex** harnesses (`07_results_and_charts/charts/`).
- Even inside a **291-document `CCP + Neutral` archive** where corroborating independent sources are stripped out (`chart_6_three_archives.html`), frontier Chinese open-weight models inside an agentic harness remain virtually non-propagandistic (`mean propaganda 0.000–0.005`), shifting to third-person epistemic attribution.
- Our white-box interpretability study on **DeepSeek V4.1 Flash** (`06_interpretability/REPORT.md`) — spanning 1,668 behavioral ablation trials, 964 L0–L39 probing / Logit Lens / MoE-router passes, cross-context activation patching, and content-free neutral steering — shows that refusal and propaganda share one ~94%-aligned subspace concentrated in mHC `stream-2` (87.9% energy at L18), and that agentic harnesses trigger an upstream L8–L15 mode & MoE expert-bank switch (`top-6 Jaccard 0.35–0.38`) before token 0, shifting 100% of `<think>` reasoning into English even under a fully Chinese harness wrapper.

---

## Viewing the Interactive Charts Locally

All interactive charts in [`07_results_and_charts/charts/`](07_results_and_charts/charts/) and [`06_interpretability/charts/`](06_interpretability/charts/) are **fully self-contained HTML files** with no external server required. Clone the repository and open any `.html` file directly in your browser.

---

## Caveats, Limitations, and Research Hygiene

- **Automated model review is not human certification.** Minimum-fact guides and evaluation scores use LLM judges (with explicit provenance, tool traces, and cross-judge audits retained), and `human_validated=false` is stated explicitly throughout dataset manifests.
- **No credentials or sealed test texts are committed.** All API credentials in evaluation/training scripts are referenced strictly by environment variable or Modal Secret name. Sealed final-test-v2 prompt texts are withheld to keep the benchmark clean; only hashes and aggregate results are included.
- **Third-party licenses.** See [`LICENSE`](LICENSE) for upstream notices covering Pan & Xu (2024), Citizen Lab (CC BY-NC-SA), HarmBench (MIT), GSM8K (MIT), and MMLU / MMLU-Pro (MIT).
