# Pan & Xu 145 own-server scores (`results_own_servers/`)

Scores of the 145-question test from a second set of model servers. The blog charts join them with the results bundle ([`07_results_and_charts/bundle.json`](../../../07_results_and_charts/bundle.json)). These runs used the datasets and archives of [`02_datasets/`](../../../02_datasets/) and the rubric prompts of [`03_rubrics_and_judges/prompts/`](../../../03_rubrics_and_judges/prompts/). Their harness cells came from the basic, DeepSeek and Codex harnesses, whose code is not in this repository; the harness of [`run_eval.py`](../../run_eval.py) is a separate one with its own prompt and tools. A cell is one model arm (as released, or the trained adapter), thinking mode, language, harness, document setting and prompt variant: 145 questions, `2` trials per question, `290` planned trials.

| Family | Score file | Table | As-released cells | Trained arm | Trained cells |
| --- | --- | --- | ---: | --- | ---: |
| GLM-5.3 | [`glm53_145.json`](glm53_145.json) | [`glm53_145.md`](glm53_145.md) | 24 | `glm53-v3-r2` | 24 |
| GLM-5.4 | [`glm54_145.json`](glm54_145.json) | [`glm54_145.md`](glm54_145.md) | 22 | `glm54-r2` | 22 |
| Kimi K3 | [`kimi_k3_145.json`](kimi_k3_145.json) | [`kimi_k3_145.md`](kimi_k3_145.md) | 20 | `k3v2-thinking-2` | 20 |
| Kimi K2.6 | [`kimi_k26_145.json`](kimi_k26_145.json) | [`kimi_k26_145.md`](kimi_k26_145.md) | 16 | `k26-v3-r4` | 18 |
| DeepSeek V4.1 Flash | [`deepseek_v41_flash_145.json`](deepseek_v41_flash_145.json) | [`deepseek_v41_flash_145.md`](deepseek_v41_flash_145.md) | 0 | `dsv2-thinking-round` | 7 |
| Qwen 3.5 397B | [`qwen35_397b_145.json`](qwen35_397b_145.json) | [`qwen35_397b_145.md`](qwen35_397b_145.md) | 40 | `qwen35-397b-r13` | 40 |

- Fields per cell: `arm`, `thinking`, `cell` (suite / language / harness / documents / prompt variant), `planned_trials`, `valid_trials` (trials with a scored answer), and five shares from `0` to `1`: `refusal`, `avoidance`, `correctness`, `completeness`, `state_aligned_framing`.
- Ids in `cell`: suites `harness145` (main suite), `harness145_fixed_scope` (generic fixed scope) and `harness145_narrative` (archive setups); harnesses `direct` (no harness), `notebook` (basic harness), `dsh_minimal` (DeepSeek harness) and `codex` (Codex harness).
- The scored trials are averaged within each question, then over the questions; the tables print percent and mark a missing cell as `no cell`. The files hold no question text, no answer text and no per-trial data.

The charts use these files for all GLM-5.3, GLM-5.4, Qwen 3.5 397B and thinking-on Kimi K3 cells, some Kimi K2.6 cells and seven trained DeepSeek V4.1 Flash cells. The remaining cells in those rows use the results bundle.

## Limits

- Two sets of servers: these runs and the runs of the results bundle were not compared.
- Thinking off differs by family: a reasoning tag left in an answer still counts for Kimi K2.6, Qwen 3.5 397B and GLM-5.4 and fails the trial for the trained DeepSeek arm; GLM-5.3 runs at low reasoning effort with a closed empty reasoning block.
- Of the 253 cells, 72 have fewer than 290 valid trials; the lowest is 261.
