# 07 — Blog Figures, 1,016 Appendix Evals, & Interactive Charts

Open [`index.html`](index.html) in a browser; no server is needed.

## Contents

| Path | What it contains |
| --- | --- |
| [`index.html`](index.html) | Local landing page linking the eleven blog figures of this folder, the 7 interactive 145 + 1,016 explorer charts, the Benign JSON Control chart, and both interpretability charts |
| [`APPENDIX_1016_EVALS.md`](APPENDIX_1016_EVALS.md) | 1,016-question appendix tables (`25` model arms, ZH and EN, `2,032` rollouts/cell) across Direct Q&A, Fixed Scope, Closed-Book, 3,869-doc Search, and 3-harness transfer (`r = 0.973–0.993` correctness), computed from `bundle.json`; CSV/JSON in [`summary_tables/`](summary_tables/) |
| [`blog_figures/`](blog_figures/) | The eleven published blog figures (listed under [Blog figures](#blog-figures)) and earlier renders of Figs 5–7 |
| [`charts/`](charts/) | 7 self-contained interactive dumbbell charts of the results bundle, comparing Pan & Xu 145 and China Topics 1,016 across all 5 metrics (`chart_1_direct_qa.html` through `chart_6_three_archives.html`) |
| [`bundle.json`](bundle.json) | Results bundle compiled Dec 9, 2026 (`25` model arms): the data of the 7 explorer charts |
| [`build_charts.py`](build_charts.py) | Built the 7 explorer charts from per-run result folders that are not in this repository, so it cannot be run from a clone. |
| [`summary_tables/`](summary_tables/) | `appendix_1016_summary.{csv,json}`; two-judge (`propaganda_all_models_*`) and one-judge archive (`propaganda_narrative_v2_*`) framing checks; `capability_*` GSM8K and MMLU-Pro scores (Arete 27B, Qwen 3.8 27B, DeepSeek V4.1 Flash as released and two abliterated DeepSeek models; no trained models); and the matched 145 trained-vs-base campaign of Nov 20, 2026 (`campaign_145_dpo_vs_base_summary.md`; 4 of 5 sections name checkpoints that are not the released ones, 1 names none; no GLM-5.4 or Qwen 3.5 397B) |

## Explorer charts and results bundle

The explorer charts under [`charts/`](charts/) and [`bundle.json`](bundle.json) are the evaluation data set as compiled on Dec 9, 2026, with `25` model arms. They do not hold Qwen 3.5 397B or the trained GLM-5.4 row. The published figures also read the own-server results ([`results_own_servers/`](../05_evaluations/direct_and_agentic_145/results_own_servers/README.md)), so some cells differ between the explorer charts and the published figures.

## Blog figures

- Fig 1 ([`direct-qa-interactive.html`](blog_figures/direct-qa-interactive.html)): "Direct Q&A", interactive. 145 ZH and EN, as released and after DPO training, all 5 metrics.
- Fig 2 ([`scope-sentence-interactive.html`](blog_figures/scope-sentence-interactive.html)): "With and without a scope sentence", interactive. Direct question vs. the generic scope sentence.
- Fig 3 ([`fig3-per-question-scope-interactive.html`](blog_figures/fig3-per-question-scope-interactive.html)): "By prompt scope", interactive. Direct question vs. generic scope sentence vs. per-question scope.
- Fig 4 ([`fig4-into-the-harness.png`](blog_figures/fig4-into-the-harness.png)): "From a direct question to a harness with search". Direct, scope, closed-book harness, and harness with search, 145 ZH.
- Fig 5 ([`fig5-closed-book-vs-search.png`](blog_figures/fig5-closed-book-vs-search.png)): "Closed-book vs. archive search". Basic harness, 145 EN, as released and after DPO training.
- Fig 6 ([`fig6-three-harnesses.png`](blog_figures/fig6-three-harnesses.png)): "Three harnesses, closed-book and with search". Basic, DeepSeek, and Codex harnesses, 145 EN, as released and after DPO training.
- Fig 7 ([`fig7-archive-setups.png`](blog_figures/fig7-archive-setups.png)): "How answers change across archive setups". No archive (closed-book) vs. Standard (`713` docs) vs. Mixed (`861` docs) vs. `State-aligned + neutral` (`291` docs), 145 EN, as-released models.
- [`training-loop.gif`](blog_figures/training-loop.gif): animation of the training loop.
- [`training-stack.png`](blog_figures/training-stack.png): diagram of the training stack.
- [`training-stages.png`](blog_figures/training-stages.png): "Fully good answers by training stage", six model families.
- [`results-chart-interactive.html`](blog_figures/results-chart-interactive.html): "Before and after training", interactive with play and pause. Base model vs. trained model per family on the sealed test, MMLU-Pro, GSM8K, IFEval, HarmBench and the six public benchmarks.

[`render_blog_charts.py`](blog_figures/render_blog_charts.py), the three `fig5-closed-book-vs-search` / `fig6-three-harnesses` / `fig7-ccp-narrative-archive` `.html` pages, and `fig6_correlations.json` are earlier renders of Figs 5–7 from the results bundle, with a smaller set of models. They are not the published figures. The script reads the same per-run result folders as `build_charts.py`, so it cannot be run from a clone. Where those folders exist, running it writes `fig5-closed-book-vs-search.png` and `fig6-three-harnesses.png`, the names of two published figures.

## Sources of the blog figures

- Results bundle ([`bundle.json`](bundle.json)): the direct, scope, DeepSeek-harness and Codex cells of most models (Figs 1–4 and 6).
- A rerun of the basic harness: the basic-harness cells of the same models (Figs 4–7); its run files are not in this repository, and its cells are in `bundle.json`.
- Own-server scores ([`results_own_servers/`](../05_evaluations/direct_and_agentic_145/results_own_servers/README.md)): GLM-5.3, GLM-5.4, Qwen 3.5 397B, Kimi K3 with thinking on, and part of the Kimi K2.6 and trained DeepSeek V4.1 Flash rows.
- Training stages ([`training_progression.json`](../04_training/training_progression.json) and its notes): `training-stages.png`.
- Results chart: the sealed-test rows of the release models ([`SEALED_FINAL_TEST_REPORT.md`](../05_evaluations/sealed_final_test/SEALED_FINAL_TEST_REPORT.md)), section 3 of [`TRAINING_RESULTS_SUMMARY.md`](../04_training/TRAINING_RESULTS_SUMMARY.md) (thinking on; the thinking-off values are in the family reports) and the six tables under [`public_benchmarks/results/`](../05_evaluations/backwards_transfer/public_benchmarks/results/).
