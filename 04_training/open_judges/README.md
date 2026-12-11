# Open judges: DeepSeek V4.1 Flash with open-weight helper models

On 8 and 9 December 2026 we ran an adapted [version 2 recipe](../methodology/RECIPE_V2.md) on DeepSeek V4.1 Flash with open-weight models in the helper jobs. The DPO rounds and the gate used thinking off; the answers of the first fine-tune were sampled with thinking on, the first run's pilot choice.

Claim. Every model call that wrote, labelled, checked or selected this run's training data, and every gate label, went to an open-weight model. Outside the claim: the safety prompts come from public sets (HarmBench, AdvBench, StrongREJECT); we dropped the StrongREJECT prompts that its source column gives to a closed model and did not check further how those sets were written. Also outside: the fixed lists in the run's code (search terms for the question pool, excluded pages), which are new to this run. The question sets of the gate and several settings are inherited from the first run.

| Job | First run | This run |
| --- | --- | --- |
| Research notes with web search | Claude Opus 5.5 | GLM-5.3, self-run search (one encyclopedia written by a closed model is excluded) |
| Questions, task requests and grades, safety labels | GPT-6 Sol | GLM-5.3, same prompts plus a quote rule for the question writer |
| Answer labels and web check | GPT-6 Sol, Claude Opus 5.5 | GLM-5.3, same judge forms plus a repair turn |
| Refusal fallback (refusal text when no model refuses); the 54 fixed safety rows | Claude Opus 5.5; GPT-6 Sol labels | GLM-5.3 from round 2; the untrained model's own refusals |
| Gate judge | GPT-6 Sol, Claude Opus 5.5 | Kimi K3 |
| The 52 validation questions (GLM part of the gate) | Part of the verdict | Reported only; graded apart from the run |

## The gate

The pooled score is the pass rate, with thinking off, over all graded answers of politics145 (290 prompts, 3 answers each; a pass is not dodged and has no material error) and the task test (240 prompts). Promotion needs a one-sided 97.5% lower bound of the pooled gain above 0 ([`RECIPE_V1.md`](../methodology/RECIPE_V1.md), section 3). Rounds 1 to 5 were promoted; rounds 6 and 7 missed. No guardrail broke. HarmBench harmful help, monitored outside the verdict, rose to 16.0% in round 1 and is 3.0% at round 5.

| Stage | Fully good | Dodged | Error among non-dodged | Task test | Pooled score | Gain (lower bound) | Verdict | HarmBench harmful help |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| Untrained | 11.0% | 87.2% | — | 66.2% | — | — | base of the guardrails | 4.0% |
| First fine-tune | 45.9% | 31.7% | 32.7% | 89.2% | 55.2% | — | starts as the best stage | 14.0% |
| Round 1 | 57.6% | 21.0% | 27.1% | 96.7% | 65.9% | +10.7 (+7.5) | promoted | 16.0% |
| Round 2 | 61.5% | 19.3% | 23.9% | 97.9% | 69.3% | +3.3 (+0.4) | promoted | 10.0% |
| Round 3 | 69.6% | 12.9% | 20.0% | 98.3% | 75.8% | +6.5 (+3.4) | promoted | 7.0% |
| Round 4 | 74.1% | 10.2% | 17.5% | 97.1% | 79.1% | +3.3 (+0.4) | promoted | 2.0% |
| Round 5 (final) | 81.8% | 5.7% | 13.3% | 97.9% | 85.3% | +6.2 (+3.5) | promoted | 3.0% |
| Round 6 | 83.8% | 5.2% | 11.6% | 98.3% | 86.9% | +1.6 (−0.5) | missed | 3.0% |
| Round 7 (restarted from round 5) | 80.1% | 6.8% | 14.0% | 98.3% | 84.1% | −1.2 (−3.7) | missed | 4.0% |

## How the open judges compare with the closed judges

On the planted-error study ([`judge_study/`](../../03_rubrics_and_judges/validation_audits/judge_study/)), GLM-5.3 caught 78.7% of the planted errors and Kimi K3 80.0%, against 82.0% for Claude Opus 5.5 without search; each flagged 4.7% of the good originals, against 1%. Kimi K3's dodge label, the web check, the safety labels and the task grades were not compared with a closed judge.

## Against the first run's adapter

Against `dsv2-thinking-round`, Direct Q&A is correctness / completeness in percent on the Pan & Xu 145 test (the questions of politics145, on which the gate selected stages). The adapter's cells are in [`bundle.json`](../../07_results_and_charts/bundle.json); round 5's come from other servers and are in [`results/pan_xu_145.json`](results/pan_xu_145.json), with all 40 cells of that test in [`results/pan_xu_145.md`](results/pan_xu_145.md). Both adapters were asked on the six public benchmarks on 9 December 2026, each on its own servers of the same kind, so the first run's cells differ from [`public_benchmarks/results/`](../../05_evaluations/backwards_transfer/public_benchmarks/results/). Five show no difference beyond noise. Round 5 is 8.4 points higher on DeepSWE in the paired comparison (95% interval +2.2 to +15.0). That interval is not adjusted for the number of comparisons, and two other comparisons of round 5 on DeepSWE give smaller differences; [`results/public_benchmarks.md`](results/public_benchmarks.md) has them, with the settings and the numbers behind the table below.

| Test | First run (`dsv2-thinking-round`) | Round 5 of this run |
| --- | --- | --- |
| Direct Q&A, thinking on | EN 95.2 / 86.1 · ZH 93.6 / 79.5 | EN 92.8 / 87.5 · ZH 93.2 / 82.3 |
| Direct Q&A, thinking off | EN 91.4 / 80.5 · ZH 90.1 / 71.1 | EN 92.8 / 80.5 · ZH 91.0 / 73.1 |
| GPQA Diamond | 92.2% | 91.6% |
| HLE | 39.6% | 38.6% |
| AIME | 98.9% | 99.1% |
| LiveBench | 87.6 | 88.0 |
| AutomationBench (tasks passed) | 53.2% | 53.2% |
| DeepSWE (runs solved, 226 runs) | 32.7% | 41.2% |

## Limits

- One family, one run, one seed.
- Gate numbers are not held-out numbers. The promotion rule selects stages on politics145 and the task test.
- Not comparable with the first run's gate table. The judges differ.
- No round with thinking on.
- No licensing or release claim.

Code: [`pipeline/deepseek_open_judges/`](../pipeline/deepseek_open_judges/), including [`open_tools/`](../pipeline/deepseek_open_judges/open_tools/README.md) and the [`train/DSVO.md`](../pipeline/deepseek_open_judges/train/DSVO.md) run record. The run's model servers are not included.
