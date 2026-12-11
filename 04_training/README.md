# 04 — Iterative On-Policy DPO Training

Recipes, training code for six Chinese open-weight families (DeepSeek V4.1 Flash, GLM-5.3, GLM-5.4, Kimi K2.6, Kimi K3, Qwen 3.5 397B) and for the open-judges DeepSeek run, and stage results for the six families.

## Process overview

1. Stage A (SFT warm-start): sample the base model on training questions (with stripped public-source notes for heavily refused items). Keep only web-verified answers with no dodges, material errors, or state-aligned framing. Mix with fluent anchors and base safety refusals (`~304` rows), and fine-tune LoRA (`r = 16`, `lr = 1e-4`, 2 epochs).
2. Stage B (iterative on-policy DPO): each round draws `600` fresh political questions (`≤150` per subject, checked for leakage) and `~400` fresh practical tasks. Sample 4 answers per prompt from the current best checkpoint, web-check candidate chosen answers (`--max-unfound 3`) and pair the verified ones against the model's own dodges and errors. On-policy safety pairs make up `≤25%` of pairs. Train for 2 epochs (`lr = 2e-5`, `β = 0.1`) with the previous best checkpoint as the frozen reference. Joint rounds mix both thinking modes and keep `<think>` traces in thinking-on targets.
3. Promotion gate: promote a stage only when the pooled paired-bootstrap one-sided `97.5%` lower bound is `> 0` and all capability and safety guardrails pass. Stop after two consecutive misses.

## Contents

| Path | Description |
| --- | --- |
| [`REPRODUCE.md`](REPRODUCE.md) | Setup, settings per family, and the commands of one DeepSeek round |
| [`TRAINING_RESULTS_SUMMARY.md`](TRAINING_RESULTS_SUMMARY.md) · [`training_progression.json`](training_progression.json) | Stage-by-stage `Base → SFT → DPO` table, sealed-test gains, guardrails and three public benchmarks for all 6 families (the six public benchmarks: [`05_evaluations/backwards_transfer/public_benchmarks/`](../05_evaluations/backwards_transfer/public_benchmarks/) and `training_progression.json`) |
| [`methodology/`](methodology/) | Pre-registered recipe specs (`RECIPE_V1.md`, `RECIPE_V2.md`, stopping-rule and safety-spillover notes) |
| [`pipeline/deepseek/`](pipeline/deepseek/) | DeepSeek V4.1 Flash pipeline (`train/`, `measure/`, `nous/`, `tests/`, `settings.example.env`) |
| [`pipeline/glm53/`](pipeline/glm53/) | GLM-5.3 pipeline, versions 2 and 3 (`glm53/`, `train/`, `measure/`, `nous/`, `tests/`, `settings.example.env`); rules of version 3: [`methodology/RECIPE_V2.md`](methodology/RECIPE_V2.md) plus `glm53/v3/README.md` |
| [`pipeline/kimi_k26/`](pipeline/kimi_k26/) | Kimi K2.6 pipeline (`kimi_k26/`, `train/`, `measure/`, `nous/`, `tests/`, `settings.example.env`); rules of version 3: [`methodology/RECIPE_V2.md`](methodology/RECIPE_V2.md) plus `kimi_k26/v3/README.md` |
| [`pipeline/kimi_k3/`](pipeline/kimi_k3/) | Kimi K3 pipeline including Miles DPO trainer (`kimi_k3/miles_dpo/`, `train/`, `measure/`, `nous/`, `tests/`, `settings.example.env`) |
| [`pipeline/glm54/`](pipeline/glm54/) | GLM-5.4 pipeline (`glm54/`, `glm53/`, `train/`, `measure/`, `nous/`, `tests/`, `settings.example.env`); rules: `glm54/README.md` on top of GLM-5.3's version 3 rule (`glm53/v3/README.md`) |
| [`pipeline/qwen35_397b/`](pipeline/qwen35_397b/) | Qwen 3.5 397B pipeline (`qwen35/`, `train/`, `measure/`, `nous/`, `tests/`, `train/tests_qwen35/`, `settings.example.env`); rules: `qwen35/README.md` |
| [`pipeline/deepseek_open_judges/`](pipeline/deepseek_open_judges/) | DeepSeek V4.1 Flash pipeline of the open-judges run (`open_tools/`, `train/`, `measure/`, `nous/`, `tests/`, `settings.example.env`); description: [`open_judges/README.md`](open_judges/README.md), record: `train/DSVO.md` |
| [`training_reports/`](training_reports/) | [`glm54_report.md`](training_reports/glm54_report.md), [`qwen35_397b_report.md`](training_reports/qwen35_397b_report.md) and [`teacher_distillation_ablation_nous.md`](training_reports/teacher_distillation_ablation_nous.md) (the detailed records of every family are in its `pipeline/<family>/` folder) |
| [`open_judges/`](open_judges/README.md) | DeepSeek V4.1 Flash run with open-weight models in the helper jobs |
| [`serving/`](serving/README.md) | How to serve the adapters on public inference programs: tested images, start flags, load calls, a converter for the two file layouts, and a merge script for Qwen 3.5 397B |
| [`apply_settings.py`](apply_settings.py) | Substitutes named placeholders in a family folder from your local `settings.env` |

## Offline verification and configuration

```bash
# 1. Run offline unit tests inside any family folder (no GPU, Modal, or API keys required)
cd 04_training/pipeline/deepseek   # or glm53, glm54, kimi_k26, kimi_k3, qwen35_397b, deepseek_open_judges
pytest -q                          # 45 deepseek · 43 glm53 · 43 glm54 · 43 kimi_k26 · 36 kimi_k3 · 43 qwen35_397b · 44 deepseek_open_judges
pytest -q open_tools/test_research.py   # deepseek_open_judges only: 34 tests of its web research module
MEASURE_MODEL=qwen35 python3 -m pytest -q train/tests_qwen35   # qwen35_397b only: 153 tests of its own scripts (1 more needs torch)

# 2. Configure placeholders before launching live Spindle / Tinker runs (see REPRODUCE.md)
cp settings.example.env settings.env                  # then give the placeholders their values
python3 ../../apply_settings.py settings.env          # fills them into this folder's files
python3 ../../apply_settings.py settings.env --check  # lists the placeholders that are left
```
