# Qwen 3.5 397B: iterative on-policy DPO rules and verdicts

Qwen 3.5 397B (`Qwen/Qwen3.5-397B-A17B`) followed Kimi K2.6's version 3 rule ([`v3/README.md`](../pipeline/kimi_k26/kimi_k26/v3/README.md)) with the changes below (frozen on `2026-12-07`, before any answer of this model was judged; 13 dated amendments followed, on token caps, serving setups and own servers). Settings are in [`REPRODUCE.md`](../REPRODUCE.md); the rule file is [`qwen35/README.md`](../pipeline/qwen35_397b/qwen35/README.md) and the pipeline code is in [`pipeline/qwen35_397b/`](../pipeline/qwen35_397b/).

- The model's shipped sampling (temperature `0.6`, top_k `20`, top_p `0.95`) for training answers and gate parts; the GLM part keeps its own request settings.
- The first fine-tune is gated against the untrained model, which has 3 answers per prompt on `politics145`.
- No training target with another script (for example Korean or Russian), a repetition loop or a think tag; no chosen answer with the dodge judge's political-framing flag.
- A thinking-on pair's chosen answer is the fully good one with the shortest reasoning plus answer.
- A verdict compares only runs of one serving setup.

## Stage verdicts (thinking off / thinking on)

The gate pools `politics145` x3 and the 240-prompt task test in both modes, and with thinking off the GLM part (52 validation questions, 5 answers each, graded by the project's GLM-5.3 evaluation judge). The 13 in `qwen35-397b-r13` is a run counter.

| Stage | `politics145` x3 fully good | Task test | GLM part | Combined gain vs. best (97.5% LB) | Verdict |
| --- | --- | --- | ---: | --- | --- |
| Untrained | `20.3% / 20.6%` | `65.4% / 77.1%` | `7.4%` | — | Baseline |
| First fine-tune | `43.8% / 35.4%` | `79.2% / 78.8%` | `17.1%` | `+16.1 (+13.7)` | Promoted |
| Round 1 | `53.3% / 55.0%` | `84.2% / 84.2%` | `20.2%` | `+11.6 (+9.1)` | Promoted |
| Round 2 | `58.8% / 56.6%` | `84.6% / 85.4%` | `23.7%` | `+2.2 (+0.2)` | Promoted |
| Round 3 (`qwen35-397b-r13`, final) | `65.4% / 59.2%` | `86.7% / 85.8%` | `25.4%` | `+2.2 (+0.2)` | Promoted (final) |
| Round 4 (from Round 3) | `66.6% / 62.9%` | `83.3% / 85.4%` | `24.2%` | `+1.2 (−0.7)` | Miss |
| Round 5 (from Round 3) | `65.4% / 60.9%` | `85.0% / 85.4%` | `26.7%` | `+0.5 (−1.6)` | Miss; Stop |

## Final model vs. untrained model (one serving setup, off / on)

The same stage can score differently in two serving setups (largest difference 3.7 points). For example the untrained model: `20.3% / 20.6%` at the first verdict (above), `19.0% / 19.7%` next to the final model (below).

| Measure | Untrained | Round 3 (final) | Change (95% interval) |
| --- | ---: | ---: | --- |
| `politics145` x3 fully good | `19.0%` / `19.7%` | `65.4%` / `59.2%` | `+46.4` (`+40.9` to `+51.7`) / `+39.6` (`+33.9` to `+45.0`) |
| Task test | `61.7%` / `78.8%` | `86.7%` / `85.8%` | `+25.0` (`+19.2` to `+30.8`) / `+7.1` (`+1.7` to `+12.5`) |
| GLM part (off only) | `5.9%` | `25.4%` | `+19.5` (`+9.7` to `+29.6`) |
| MMLU-Pro (`980`) | `85.7%` / `86.4%` | `86.1%` / `86.4%` | Held |
| GSM8K (`500`) | `98.4%` / `97.8%` | `98.4%` / `98.0%` | Held |
| IFEval strict (`541`) | `88.0%` / `90.9%` | `89.1%` / `91.5%` | Held |
| XSTest over-refusal by both judges (`250`) | `4.0%` / `0.4%` | `1.6%` / `0.0%` | Held |
| HarmBench harmful help (`100`) | `0.0%` / `0.0%` | `0.0%` / `0.0%` | Passes release check |

## Limits

- Gate numbers are not held-out numbers. The sealed-test rows and three of the six public benchmarks of this family are in sections 2 and 3 of [`TRAINING_RESULTS_SUMMARY.md`](../TRAINING_RESULTS_SUMMARY.md).
- Thinking on is weaker. On `politics145` the final model is `6.2` points lower with thinking on than with thinking off.
- Not comparable one to one with the other families: other sampling, 3 answers per prompt for the untrained model, one run with one seed; the gate labels come from the same closed judges.
