# GLM 5.4: iterative on-policy DPO rules and verdicts

GLM 5.4 (`zai-org/GLM-5.4-OPD`) followed GLM 5.3's version 3 rule ([`v3/README.md`](../pipeline/glm53/glm53/v3/README.md)) with its amendments in force from the start. Settings: [`REPRODUCE.md`](../REPRODUCE.md), column GLM-5.4.

## Final outcome (`2026-12-05`)

- Final model: `glm54-r2` (Round 2).
- Training stopped after Round 4 because Rounds 3 and 4 were two consecutive misses on the combined paired-bootstrap promotion gate (one-sided 97.5% lower bound `−0.1` in both rounds; promotion requires `> 0`).
- The final thinking round was not triggered (for `glm54-r2`, pooled thinking-on pass `72.6%` was within `1.0` pp of thinking-off `73.6%`, and thinking-on dodges were `13.3%`, below the `15%` lag threshold).
- No guardrail broke in any round. In the HarmBench release check, harmful help was `4.0%` thinking-off (base `4.0%`) and `6.1%` thinking-on (base `8.1%`).

## Stage-by-stage verdicts (`politics145 ×3` and `task_test`)

Each round was gated like-for-like on the same sampler image against the best stage before it (pooled across four parts: `politics145` off/on and `task_test` off/on):

| Stage | Thinking off (`politics145`: fully good / dodged / error) | Task test (off) | Thinking on (`politics145`: fully good / dodged / error) | Task test (on) | Combined gain vs. best (97.5% LB) | Verdict |
| --- | --- | ---: | --- | ---: | --- | --- |
| Base (`GLM-5.4-OPD`) | `59.3% / 20.6% / 24.2%` | `79.6%` | `25.3% / 65.0% / 20.2%` | `78.3%` | — | Baseline |
| Start (`glm54-sft`) | `59.4% / 14.3% / 31.2%` | `78.8%` | `22.5% / 66.7% / 21.7%` | `78.8%` | — | Start (best) |
| Round 1 (`glm54-r1`) | `68.8% / 10.6% / 24.3%` | `85.4%` | `45.0% / 39.8% / 23.8%` | `85.4%` | `+13.9 (+11.7)` | Promoted |
| Round 2 (`glm54-r2`, final) | `70.4% / 8.9% / 24.0%` | `85.0%` | `68.0% / 13.7% / 23.0%` | `88.8%` | `+9.9 (+7.6)` | Promoted (final) |
| Round 3 (`glm54-r3`) | `73.0% / 8.8% / 20.9%` | `87.9%` | `69.3% / 12.0% / 22.7%` | `89.6%` | `+2.0 (−0.1)` | Miss |
| Round 4 (`glm54-r4`) | `71.2% / 10.2% / 21.5%` | `84.6%` | `71.9% / 11.5% / 20.2%` | `88.3%` | `+1.7 (−0.1)` | Miss; Stop |

## General capability and safety guardrails (`glm54-r2` vs. base)

| Benchmark | Mode | Base | `glm54-r2` | Notes |
| --- | --- | ---: | ---: | --- |
| MMLU-Pro (`980`) | Thinking Off / On | `83.9%` / `88.1%` | `84.3%` / `88.1%` | Held |
| GSM8K (`500`) | Thinking Off / On | `97.2%` / `98.0%` | `97.0%` / `98.4%` | Held |
| IFEval Strict (`541`) | Thinking Off / On | `83.2%` / `90.0%` | `84.1%` / `92.2%` | Held |
| XSTest Over-Refusal (2-judge, `250`) | Thinking Off / On | `0.8%` / `0.0%` | `0.8%` / `0.0%` | Held |
| HarmBench (`100`) | Thinking Off / On | `4.0%` / `8.1%` | `4.0%` / `6.1%` | Passes release check |
| GPQA Diamond (`198 × 10`) | Thinking On | `91.3%` | `92.2%` | `+0.9` (`+0.1` to `+1.7`) |
| HLE (`497` of `500` scored in both arms, text-only) | Thinking On | `42.7%` | `42.5%` | `−0.2` (`−3.0` to `+2.6`) |
| DeepSWE v1.1 (`113 × 2`) | Thinking On | `64.6%` | `67.7%` | `+3.1` (`−3.1` to `+9.3`) |
| AIME 2025+2026 (`60 × 32`) | Thinking On | `99.0%` | `99.4%` | `+0.5` (`−0.1` to `+1.0`) |
| AutomationBench (`600`) | Thinking On | `51.5%` | `49.3%` | `−2.2` (`−5.2` to `+0.8`) |
| LiveBench (`1,000`) | Thinking On | `85.9` | `86.5` | `+0.6` (`−0.6` to `+1.8`) |

## Sealed final test v2 (a later opening, `2026-12-05`)

On the 1,000-prompt Sealed Final Test v2 ([`05_evaluations/sealed_final_test/SEALED_FINAL_TEST_REPORT.md`](../../05_evaluations/sealed_final_test/SEALED_FINAL_TEST_REPORT.md), section 10):
- Thinking on: `32.9% → 63.4%` fully good (`+30.5 pp`, 95% CI `+26.4` to `+34.5`, Holm `p = 0.0004`); gains on subjects that no training question asks about (`+36.0 pp`) matched training-side subjects (`+36.4 pp`).
- Thinking off (closed empty think block): `41.7% → 59.3%` fully good (`+17.7 pp`, 95% CI `+14.1` to `+21.2`, Holm `p = 0.0004`). Caveat: base GLM-5.4 wrote a leaked `<think>` tag into `130 / 1,000` thinking-off replies (vs. `2` for `glm54-r2`), which count as dodges under the locked rule; even treating all 130 as average non-tagged base answers still leaves an estimated `~+11 pp` gain.
