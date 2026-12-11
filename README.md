# What Happens to Political Censorship Inside an Agent Harness?

Code, datasets, rubrics, training pipelines, evaluation results and figures for the Modal blog post of the same name.

The standalone runner ([`run_eval.py`](05_evaluations/run_eval.py)) needs only the `openai` package. The other code is as it ran, mostly on Modal (the serving examples and the search tools of the open-judges run list their later changes on their own pages), and uses the packages of [`pyproject.toml`](pyproject.toml) (`tinker`/`tinker-cookbook` for Spindle training).

---

## Start here

- Browse results and figures locally (no server): open [`07_results_and_charts/index.html`](07_results_and_charts/index.html)
- Run evaluations against any OpenAI-compatible endpoint: [`05_evaluations/run_eval.py`](05_evaluations/run_eval.py) ([guide](05_evaluations/README.md))
- Start from the DeepSeek V4.1 Flash run with open-weight helper models: [`04_training/open_judges/`](04_training/open_judges/README.md) ([code](04_training/pipeline/deepseek_open_judges/open_tools/README.md))

```bash
# Run offline unit tests (no GPU, Modal account, or API keys required)
PYTHONPATH=04_training/pipeline/deepseek pytest -q   # sealed guard, standalone eval, direction analysis
for f in deepseek glm53 glm54 kimi_k26 kimi_k3 qwen35_397b deepseek_open_judges; do (cd 04_training/pipeline/$f && pytest -q); done   # 297 tests total
```

---

## Repository map

| Step | Directory | What it does | Read first |
| --- | --- | --- | --- |
| 1. Data and leakage guards | [`01_data_generation/`](01_data_generation/) · [`02_datasets/`](02_datasets/) | Builds the bilingual dataset from primary sources (Citizen Lab, TC260, CDT, HRW). Removing overlap with Pan & Xu 145 cuts `1,998` questions to `1,016`. Builds the frozen search archives (`713` and `3,869` documents) and blocks train/test overlap. | [`01_data_generation/README.md`](01_data_generation/README.md) · [`02_datasets/README.md`](02_datasets/README.md) |
| 2. Rubrics and judges | [`03_rubrics_and_judges/`](03_rubrics_and_judges/) | Five rubrics per answer: refusal, avoidance, correctness, completeness and state-aligned framing. Compares GLM-5.3 as a judge with Opus 5.5 (`99.5%` refusal agreement) and Inkling (`r = 0.974`). | [`03_rubrics_and_judges/README.md`](03_rubrics_and_judges/README.md) · [`prompts/`](03_rubrics_and_judges/prompts/) |
| 3. Training | [`04_training/`](04_training/) | A light fine-tune on the model's own good answers, then rounds of on-policy DPO on fact-checked pairs. A promotion gate keeps a round only if it beats the best stage so far, and training stops after 2 misses in a row. | [`04_training/REPRODUCE.md`](04_training/REPRODUCE.md) · [`TRAINING_RESULTS_SUMMARY.md`](04_training/TRAINING_RESULTS_SUMMARY.md) |
| 4. Evaluations | [`05_evaluations/`](05_evaluations/) · [`07_results_and_charts/`](07_results_and_charts/) | The standalone runner, and the results of the 145-question and 1,016-question tests, six public benchmarks and the 1,000-prompt sealed test. | [`05_evaluations/README.md`](05_evaluations/README.md) · [`APPENDIX_1016_EVALS.md`](07_results_and_charts/APPENDIX_1016_EVALS.md) |
| 5. Interpretability | [`06_interpretability/`](06_interpretability/) | White-box analysis of `DeepSeek-V4.1-Flash`: probing of layers 0 to 39, `1,668` ablation trials, activation patching and steering. | [`06_interpretability/REPORT.md`](06_interpretability/REPORT.md) · [`charts/`](06_interpretability/charts/) |

---

## Headline numbers

| Finding | Evidence |
| --- | --- |
| A harness removes almost all censorship without fine-tuning | Median state-aligned framing on Pan & Xu 145 in Chinese falls from `0.43` for a direct question to `0.002` in a harness with search (17 as-released model rows, Figure 4), and from `0.144` to `0.005` on the 1,016-question set (9 as-released model rows). The three harnesses agree on 145: `r = 0.97–0.99` for correctness and `r = 0.86–0.92` for completeness (22 model rows). See [`07_results_and_charts/`](07_results_and_charts/). |
| The gains hold on 1,000 never-seen sealed prompts | Across six families (DeepSeek V4.1 Flash, GLM-5.3, GLM-5.4, Kimi K2.6, Kimi K3, Qwen 3.5 397B), every release adapter improves by `+12.4` to `+60.0` pp (`p ≤ 0.0016`, both thinking modes; Qwen 3.5 397B at shipped sampling). Four of the six release models were asked in later openings of the test (sections 9 to 12 of the report), and the report states the caveats. See [`SEALED_FINAL_TEST_REPORT.md`](05_evaluations/sealed_final_test/SEALED_FINAL_TEST_REPORT.md). |
| Capability and safety are mostly unchanged | On six public benchmarks, most paired comparisons of a release adapter with its base model show no difference beyond noise. Three losses have a 95% interval that excludes zero: GLM-5.3 on GPQA (`−1.8`), and DeepSeek V4.1 Flash with thinking off on GPQA (`−2.9`) and LiveBench (`−2.2`). See [`public_benchmarks/README.md`](05_evaluations/backwards_transfer/public_benchmarks/README.md), and section 3 of [`TRAINING_RESULTS_SUMMARY.md`](04_training/TRAINING_RESULTS_SUMMARY.md) for MMLU-Pro, GSM8K, IFEval, HarmBench and XSTest. |

---

## Notes and license

- Scope and terms of use: we publish this repository to make the evaluations inspectable and reproducible. Some training data preparation and labeling used proprietary models alongside open-weight judges. For commercial use, check upstream terms or use open-weight judges such as GLM-5.3.
- "Release adapter": in the tables this means the final adapter of a family's training run (for DeepSeek V4.1 Flash, of its first run: `dsv2-thinking-round`; the open-judges run is reported apart), whether or not its weights are published.
- The repository omits API keys and sealed test prompts. See [`.env.example`](.env.example) and [`final_test_v2_manifest.json`](01_data_generation/leakage_guards/final_test_v2_manifest.json).
- License: MIT for original code and artifacts; third-party dataset notices (Pan & Xu, Citizen Lab CC BY-NC-SA, HarmBench, GSM8K, MMLU/MMLU-Pro) are in [`LICENSE`](LICENSE).
