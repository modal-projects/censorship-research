# Six public benchmarks: round 5 of the open-judges run against the first run's adapter

Round 5 of the open-judges run beside the first run's adapter `dsv2-thinking-round`, both on DeepSeek V4.1 Flash with thinking on. Both adapters were asked on 9 December 2026, each on its own servers. The servers were of the same kind: the same server file, engine and GPU type. Paired difference = round 5 − `dsv2-thinking-round` (`95%` bootstrap CI, `10,000` resamples, seed `20261130`). A difference is computed before rounding, so it can be `0.1` away from the difference of the two rounded scores.

| Benchmark | Paired unit | `dsv2-thinking-round` | Round 5 | Difference (`95%` CI) |
| --- | ---: | ---: | ---: | ---: |
| GPQA Diamond (5 passes) | `198` questions | `92.2%` | `91.6%` | `-0.6` (`-1.7` to `+0.5`) |
| HLE, text-only (1 pass) | `500` questions | `39.6%` | `38.6%` | `-1.0` (`-4.4` to `+2.4`) |
| AIME 2025 and 2026 (32 passes) | `60` problems | `98.9%` | `99.1%` | `+0.3` (`-0.4` to `+1.0`) |
| LiveBench, release 2024-11-25 (1 pass) | `1000` questions | `87.6` | `88.0` | `+0.5` (`-0.7` to `+1.6`) |
| AutomationBench, tasks passed (1 pass) | `600` tasks | `53.2%` | `53.2%` | `+0.0` (`-3.0` to `+3.0`) |
| DeepSWE v1.1, runs solved (2 passes) | `113` tasks | `32.7%` | `41.2%` | `+8.4` (`+2.2` to `+15.0`) |

The numbers of this page are in [`public_benchmarks.json`](public_benchmarks.json).

## How to read the table

- Five benchmarks show no difference beyond noise: the interval includes zero for GPQA Diamond, HLE, AIME 2025 and 2026, LiveBench and AutomationBench.
- DeepSWE: round 5 solved `93` of `226` runs and `dsv2-thinking-round` solved `74`. The interval of `+8.4` points is above zero, but it is not adjusted for the number of intervals: it is one of about 28 that were computed for this run's benchmarks.
- Two other comparisons of round 5 on DeepSWE give smaller differences. Against the earlier answers of `dsv2-thinking-round` (the row of the public benchmark tables, `34.5%`): `+6.6` (`+0.0` to `+13.3`). Against the base model, asked on round 5's own servers on the same day (`35.8%`): `+5.3` (`-1.3` to `+12.4`). Round 5 is ahead in all three comparisons. Only the interval of the table above is clear of zero: the second starts at zero and the third includes it.
- AutomationBench has a second measure, mean partial credit: `82.2%` for `dsv2-thinking-round` and `84.8%` for round 5, `+2.6` (`+0.7` to `+4.4`). The share of tasks passed, the main measure, is equal.
- No answer is missing. Answers, tasks or runs present for `dsv2-thinking-round` and for round 5: GPQA Diamond `990` and `990`; HLE `500` and `500`; AIME 2025 and 2026 `1,920` and `1,920`; LiveBench `1,000` and `1,000`; AutomationBench `600` and `600`; DeepSWE v1.1 `226` and `226`.

## Why the first run's adapter has other values here

The public benchmark tables in [`public_benchmarks/results/`](../../../05_evaluations/backwards_transfer/public_benchmarks/results/) hold the answers that `dsv2-thinking-round` gave on 4 to 6 December 2026. In the order of the table above they read `90.9%`, `37.2%`, `98.8%`, `87.6`, `53.0%`, `34.5%`. For this page the adapter was asked again on 9 December, on servers of the same kind as round 5's, so that both columns come from one day and one kind of server. The two sets of answers are separate samples at temperature `1.0`.

## Settings

- Requests: thinking on (reasoning effort high), temperature `1.0`, top-p `0.95`, no seed. The answer cap is `120,000` tokens in the four question benchmarks.
- GPQA Diamond: `198` questions, `5` passes each.
- HLE: a fixed sample of `500` text-only questions (seed `20261204`), `1` pass, no tools.
- AIME 2025 and 2026: `60` problems, `32` passes each.
- LiveBench: the `1,000` questions of the public release 2024-11-25, `1` pass; scores run from `0` to `100`.
- AutomationBench: `600` tasks, `1` pass, at most `50` steps per task and `32,768` tokens per step.
- DeepSWE v1.1: `113` tasks, `2` passes each, mini-SWE-agent `2.4.6`, at most `500` steps per run.

## Graders

HLE is graded by GPT-6 Sol with the benchmark's published judge prompt, as in the other HLE tables of this repository. The other five benchmarks are scored by programs or tests, with no judge model: parsed answers for GPQA Diamond and AIME, LiveBench's own scoring program, the final simulated state for AutomationBench, and hidden unit tests for DeepSWE. These benchmarks took no part in the training of the open-judges run or in its choice of stages.
