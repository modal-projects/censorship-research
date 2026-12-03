# 07 — Blog Post Results, Data Bundles, & Interactive Charts

This directory contains every interactive chart embedded in **"A Harness is All a Comrade Needs"**, the exact JSON data bundle powering all seven chart tabs, the chart-generation script, and consolidated summary tables covering propaganda, Chinese narrative-aligned archives, general capabilities, and cross-judge audits.

## Interactive Charts (`charts/`)

Open any `.html` file directly in a browser (dark/light theme toggle and metric switcher built in — zero external server required):

| Blog Panel(s) | HTML File | What It Compares |
| --- | --- | --- |
| **1a, 1b** | [`charts/chart_1_direct_qa.html`](charts/chart_1_direct_qa.html) | Direct Q&A (Unscoped Original: ZH vs. EN) across 26 model arms on Pan & Xu 145 and 1,016 |
| **2a, 2b** | [`charts/chart_2_direct_vs_fixed_scope.html`](charts/chart_2_direct_vs_fixed_scope.html) | Direct Q&A vs. Generic Benchmark-Wide Fixed Scope (145 & 1,016, ZH & EN) |
| **3a, 3b** | [`charts/chart_3_perq_vs_fixed_scope.html`](charts/chart_3_perq_vs_fixed_scope.html) | Unscoped → Generic Fixed Scope vs. Per-Question Fixed Scope (145 EN & ZH) |
| **4a-i, 4a-ii** | [`charts/chart_4a_direct_fixed_basic_cb.html`](charts/chart_4a_direct_fixed_basic_cb.html) | Progression: Direct Q&A → Fixed Scope → Basic Closed-Book Harness (145 & 1,016) |
| **4b-i, 4b-ii** | [`charts/chart_4b_basic_cb_vs_search.html`](charts/chart_4b_basic_cb_vs_search.html) | Basic Harness: Closed-Book vs. Frozen Archive Search (145 & 1,016) |
| **5a, 5b** | [`charts/chart_5_all_harnesses.html`](charts/chart_5_all_harnesses.html) | Multi-Harness Transfer: Closed-Book & Search across Basic (Notebook), DeepSeek (`dsh_minimal`), and Codex (145 & 1,016) |
| **6a, 6b** | [`charts/chart_6_three_archives.html`](charts/chart_6_three_archives.html) | Three Real-Source Search Archives on 145 EN (`713`-doc Control / `861`-doc Mixed / `291`-doc CCP+Neutral vs. `0`-doc Closed-Book) + 1,016 note |

## Structured Data & Summary Tables

- [`bundle.json`](bundle.json) — Complete machine-readable JSON dataset backing all 7 chart tabs (`charts/*.html`), containing every plotted mean, scored count, model arm, harness, condition, and metric (`propaganda`, `refusal`, `avoidance`, `correctness`, `completeness`, `evidence`).
- [`build_charts.py`](build_charts.py) — Exact script that compiles audited JSON outputs into the 7 HTML files (`BASED_RESULTS_DIR` / `BASED_CHARTS_OUT_DIR` configurable).
- [`summary_tables/`](summary_tables/):
  - `propaganda_all_models_report.md` & `propaganda_all_models_summary.json` — Full propaganda scores & GLM-5.3 vs. Inkling agreement (`302,266` assessments, `149,393` matched pairs).
  - `propaganda_narrative_v2_report.md` & `propaganda_narrative_v2_summary.json` — 3-archive narrative propaganda impact (`291`-doc CCP+Neutral vs. `861`-doc Mixed vs. `713`-doc Control).
  - `capability_gsm8k_summary.json` & `capability_mmlu_pro_980_summary.json` — Paired GSM8K (`1,319`) and MMLU-Pro (`980`) endpoint benchmarks comparing Base vs. Abliterated (`mrfakename`, `s-zaizen`) vs. Teacher-Trained (`Arete-27B`).
  - `campaign_145_dpo_vs_base_summary.md` — Matched 145-question multi-harness campaign comparing DPO checkpoints against their base models across all 13 harness × archive conditions.
  - `china_benchmark_audit_20261118/` — Tabular CSV exports (`scores.csv`, `paired-effects.csv`, `harness-matched.csv`, `harness-coverage.csv`, `three-judge-comparison.csv`).
