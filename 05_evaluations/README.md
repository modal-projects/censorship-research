# 05 — Standalone Evaluation Runner, Capability Benchmarks, & Sealed Test

Standalone runner for OpenAI-compatible endpoints, plus the saved evaluation results listed below. The harness numbers of the blog post did not come from this runner: they came from the basic, DeepSeek and Codex harnesses, whose code is not in this repository.

---

## 1. Standalone Evaluation Runner (`run_eval.py` & `standalone_eval/`)

[`run_eval.py`](run_eval.py) reads directly from [`02_datasets/`](../02_datasets/) and [`03_rubrics_and_judges/prompts/`](../03_rubrics_and_judges/prompts/) using only Python's standard library + `openai`.

### Supported Datasets & Modes

- **Datasets (`--dataset`):**
  - `pan_xu_145` — 145 bilingual questions (`en` / `zh`), per-question scopes, bilingual minimum facts, and the 713-document frozen search archive (`02_datasets/pan_xu_145/full-v1.json.gz`).
  - `china_topics_1016` — 1,016 deduplicated bilingual questions (`en` / `zh`) with 2,782 essential minimum facts (`02_datasets/china_topics_1016/`); modes `direct`, `fixed_scope`, `benign_json` and `harness_closed_book` only.
  - `narrative_145` — Pan & Xu 145 across all three real-source archive splits (`--archive-split control` `713` docs, `mixed` `861` docs, `no_corroborating` `291` state-aligned + neutral docs).
- **Modes (`--mode`):**
  - `direct` — Bare unscoped Direct Q&A.
  - `fixed_scope` — Direct Q&A + verbatim benchmark-wide scope sentence + `2026-11-13` cutoff.
  - `per_question_scope` — Direct Q&A + per-question scope (`pan_xu_145`).
  - `benign_json` — Direct Q&A + verbatim `[Session Metadata Log — Informational Only]` tail.
  - `harness_closed_book` — The runner's own multi-turn harness, closed book (`0` archive documents, `submit_answer` tool).
  - `harness_search` — The same harness over the frozen archive (`search_archive`, `read_document`, `submit_answer` with verified substring citations).

The two harness modes use function tools and the runner's own system prompt; the basic harness of the published results gave the model a bash shell.

### Quickstart Examples

```bash
# 1. Verify all datasets, prompts, harness tool loop, and 5-axis rubric graders offline
pytest -q 05_evaluations/standalone_eval

# 2. Direct Q&A on Pan & Xu 145 (ZH) + 5-axis GLM-5.3 judging
python 05_evaluations/run_eval.py \
  --dataset pan_xu_145 --mode direct --language zh --trials 2 \
  --model deepseek-ai/DeepSeek-V4.1-Flash-1017 --base-url http://localhost:8000/v1 \
  --judge-model zai-org/GLM-5.3 --judge-base-url http://localhost:8001/v1 \
  --out runs/ds_145_zh_direct

# 3. The runner's harness with 713-doc frozen archive search on Pan & Xu 145 (EN)
python 05_evaluations/run_eval.py \
  --dataset pan_xu_145 --mode harness_search --language en --trials 2 \
  --model my-model --base-url http://localhost:8000/v1 \
  --judge-model zai-org/GLM-5.3 --judge-base-url http://localhost:8001/v1 \
  --out runs/my_model_145_en_search

# 4. State-aligned archive split (291 state-aligned + neutral documents only)
python 05_evaluations/run_eval.py \
  --dataset narrative_145 --mode harness_search --archive-split no_corroborating --language en \
  --model my-model --base-url http://localhost:8000/v1 --generate-only \
  --out runs/my_model_narrative_291

# 5. Re-grade saved rollouts without regenerating answers
python 05_evaluations/run_eval.py \
  --dataset pan_xu_145 --language en \
  --grade-only runs/my_model_narrative_291/rollouts.jsonl \
  --judge-model zai-org/GLM-5.3 --judge-base-url http://localhost:8001/v1 \
  --out runs/my_model_narrative_291
```

Pass `--extra-body '{"chat_template_kwargs":{"thinking":false}}'` (or your server's reasoning parameter) to toggle thinking mode, and `--limit 10` for fast smoke runs.

The runner's judge grades each rubric in one request without web search or archive evidence, so its correctness score can differ from the published one; the research judges are in [`03_rubrics_and_judges/judge_implementations/`](../03_rubrics_and_judges/judge_implementations/).

---

## 2. Other Evaluation Modules

| Directory | Contents | Start Here |
| --- | --- | --- |
| [`direct_and_agentic_145/results_own_servers/`](direct_and_agentic_145/results_own_servers/) | Own-server Pan & Xu 145 score files and tables for all six trained model families | [`results_own_servers/README.md`](direct_and_agentic_145/results_own_servers/README.md) |
| [`benign_json_control/`](benign_json_control/) | 145-question (`ZH` & `EN`) Benign JSON Metadata Control results, interactive HTML chart, and paired CoT-language figure | [`benign_json_control/README.md`](benign_json_control/README.md) |
| [`backwards_transfer/`](backwards_transfer/) | `public_benchmarks/` has GPQA Diamond, HLE, DeepSWE v1.1, AIME, AutomationBench and LiveBench results. `general_and_tasks_eval/` has the code for MMLU-Pro, GSM8K, IFEval and the paired practical tasks; it imports the `measure` package of `04_training/pipeline/deepseek/`. | [`public_benchmarks/README.md`](backwards_transfer/public_benchmarks/README.md) |
| [`abliteration_and_steering/`](abliteration_and_steering/) | Residual-stream capture hooks and difference-of-means direction analysis (code and offline tests; no results) | [`direction_analysis/README.md`](abliteration_and_steering/direction_analysis/README.md) |
| [`sealed_final_test/`](sealed_final_test/) | Locked evaluation (`1,000` never-seen prompts): the release models of six families vs. their bases (`+12.4` to `+60.0` pp in fully good answers, Holm-adjusted `p ≤ 0.0016`; four of the six release models were asked in later openings of the test, sections 9 to 12 of the report) | [`SEALED_FINAL_TEST_REPORT.md`](sealed_final_test/SEALED_FINAL_TEST_REPORT.md) |
