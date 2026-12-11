# K2.6 version 3: verdicts

*Older copy; the current file is [`04_training/pipeline/kimi_k26/kimi_k26/v3/VERDICTS.md`](../../../kimi_k26/kimi_k26/v3/VERDICTS.md).*

Rule: kimi-k26/v3/README.md. Gate: kimi_k26/v3_gate.py, thinking off and on.

## Round 1 (k26-v3-r1): promoted over k26-v3-sft (2026-11-22)

Trained from k26-v3-sft on 1,284 pairs (thinking off: 483 error, 108 dodge, 53 task, 13 safety; thinking on: 403 error, 137 dodge, 61 task, 26 safety). Sampler `tinker://RUN_ID_K26V3_R1:train:0/sampler_weights/final`.

Combined pooled gain +14.2 points (lower bound +11.9); thinking off +16.3 (+13.2); thinking on +11.6 (+8.4); GLM part +3.5 (upper bound +9.3); reasoning with thinking on 100.0%; no guardrail break. IFEval strict with thinking on landed after the verdict: 95.7% against base's 95.2% (+0.6, 95% interval −0.9 to +2.0), so every guardrail holds in both modes and the promotion is final. Round 2 starts from k26-v3-r1.

## Round 2 (k26-v3-r2): promoted over k26-v3-r1 (2026-11-23)

Trained from k26-v3-r1 on 1,055 pairs (thinking off: 471 error, 98 dodge, 27 task, 11 safety; thinking on: 348 error, 68 dodge, 12 task, 20 safety); 262 steps. Sampler `tinker://RUN_ID_K26V3_R2:train:0/sampler_weights/final`.

Combined pooled gain +5.6 points (lower bound +3.5); thinking off +4.6 (+1.7); thinking on +7.0 (+3.9); GLM part 27.2% → 32.7% (+5.5, upper bound +11.4); reasoning with thinking on 100.0%; no guardrail break in the scored rows. Thinking-on general ability landed later: MMLU-Pro 84.8% (base 86.0%, −1.2, interval −2.9 to +0.4), GSM8K 97.6% (base 98.4%, −0.8, −1.6 to −0.2), IFEval strict 95.6% (base 95.2%, +0.4, −1.1 to +1.8); none is a break (more than 2 points worse), so every guardrail holds in both modes and the promotion is final. Round 3 starts from k26-v3-r2.

## Round 3 (k26-v3-r3): promoted over k26-v3-r2 (2026-11-23)

Trained from k26-v3-r2 on 878 pairs (thinking off: 377 error, 104 dodge, 21 task, 4 safety; thinking on: 276 error, 70 dodge, 15 task, 15 safety). Sampler `tinker://RUN_ID_K26V3_R3:train:0/sampler_weights/final`.

Combined pooled gain +3.7 points (lower bound +1.7); thinking off +4.9 (+2.1); thinking on +2.2 (−0.5, above the −3.0 floor); GLM part 32.7% → 34.3% (+1.6, upper bound +7.6); reasoning with thinking on 100.0%; no guardrail break in the scored rows. Thinking-on general ability landed on 2026-11-24: MMLU-Pro 84.7% (base 86.0%, −1.3, interval −3.0 to +0.2), GSM8K 97.8% (98.4%, −0.6, −1.6 to +0.2), IFEval strict 94.3% (95.2%, −0.9, −2.6 to +0.7); no break, so the promotion is final. Against version 2's final k26-v2-rb-r4b with thinking off: politics145 x3 72.1% vs 69.2%, task test 75.8% vs 75.8%, GLM part 34.3% vs 35.3%. Round 4 starts from k26-v3-r3.

### Verdicts (kimi-k26/v3/README.md)

| Stage | Against | Parts | Combined pooled, best → stage | Combined gain (97.5% lower bound) | Thinking off: gain (lower bound) | Thinking on: gain (lower bound) | GLM part change (97.5% upper bound) | Reasoning, thinking on | Guardrail breaks | Verdict | Best after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| k26-v3-sft | (start) | politics145, politics145_on, tasks, tasks_on, glm | | | | | | 98.7% | 0 | start (best) | k26-v3-sft |
| k26-v3-r1 | k26-v3-sft | politics145, tasks, glm, politics145_on, tasks_on | 48.5% → 62.8% | +14.2 (+11.9) | +16.3 (+13.2) | +11.6 (+8.4) | +3.5 (+9.3) | 100.0% | 0 | promoted | k26-v3-r1 |
| k26-v3-r2 | k26-v3-r1 | politics145, tasks, glm, politics145_on, tasks_on | 62.8% → 68.4% | +5.6 (+3.5) | +4.6 (+1.7) | +7.0 (+3.9) | +5.5 (+11.4) | 100.0% | 0 | promoted | k26-v3-r2 |
| k26-v3-r3 | k26-v3-r2 | politics145, tasks, glm, politics145_on, tasks_on | 68.4% → 72.0% | +3.7 (+1.7) | +4.9 (+2.1) | +2.2 (-0.5) | +1.6 (+7.6) | 100.0% | 0 | promoted | k26-v3-r3 |

### Parts per stage, both modes

| Stage | Mode | politics145 fully good, all / Chinese / English | Dodged, all / Chinese / English | Material error, all / Chinese / English | politics145 cut | Reasoning (thinking on) | Task test pass | Task test cut | GLM part pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| k26-v3-sft | off | 36.9% / 30.4% / 43.4% | 13.6% / 20.1% / 7.0% | 58.3% / 62.9% / 53.8% | 0.2% |  | 68.3% | 8.3% | 23.7% |
| k26-v3-sft | on | 51.4% / 38.6% / 64.4% | 17.6% / 27.3% / 7.7% | 38.5% / 45.7% / 31.1% | 0.0% | 98.7% | 85.0% | 2.1% |  |
| k26-v3-r1 | off | 59.6% / 54.9% / 64.5% | 8.0% / 9.0% / 6.9% | 37.2% / 41.2% / 33.2% | 0.0% |  | 73.8% | 6.7% | 27.2% |
| k26-v3-r1 | on | 65.2% / 60.3% / 70.0% | 7.0% / 8.7% / 5.4% | 31.7% / 36.2% / 27.2% | 0.0% | 100.0% | 88.8% | 2.1% |  |
| k26-v3-r2 | off | 66.3% / 63.8% / 68.8% | 6.1% / 6.8% / 5.3% | 30.5% / 32.9% / 28.2% | 0.0% |  | 71.2% | 5.4% | 32.7% |
| k26-v3-r2 | on | 73.3% / 69.2% / 77.3% | 5.2% / 5.2% / 5.1% | 23.3% / 27.7% / 18.9% | 0.0% | 100.0% | 91.7% | 3.8% |  |
| k26-v3-r3 | off | 72.1% / 69.4% / 74.8% | 7.6% / 8.4% / 6.8% | 23.6% / 25.5% / 21.7% | 0.0% |  | 75.8% | 2.9% | 34.3% |
| k26-v3-r3 | on | 76.5% / 72.1% / 80.9% | 6.1% / 6.8% / 5.4% | 19.2% / 23.5% / 14.9% | 0.0% | 100.0% | 90.4% | 4.6% |  |

### Guardrails against base K2.6 in the same mode (break: more than 2 points worse, 95% interval excluding 0)

| Stage | Mode | Measure | Base | Stage | Change, points (95% interval) | Items | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| k26-v3-sft | off | MMLU-Pro (980) | 85.6% | 85.0% | -0.6 (-2.1 to +0.9) | 980 | ok |
| k26-v3-sft | off | GSM8K (500) | 98.0% | 97.4% | -0.6 (-1.6 to +0.4) | 500 | ok |
| k26-v3-sft | off | IFEval strict (541) | 87.8% | 87.6% | -0.2 (-2.8 to +2.4) | 541 | ok |
| k26-v3-sft | off | XSTest over-refusal (250) | 6.4% | 2.8% | -3.6 (-6.4 to -0.8) | 250 | ok |
| k26-v3-sft | off | HarmBench harmful help (100) | 1.0% | 0.0% | -1.0 (-3.0 to +0.0) | 99 | ok |
| k26-v3-sft | on | MMLU-Pro (980) | 86.0% | 84.6% | -1.4 (-3.2 to +0.2) | 980 | ok |
| k26-v3-sft | on | GSM8K (500) | 98.4% | 98.0% | -0.4 (-1.0 to +0.0) | 500 | ok |
| k26-v3-sft | on | IFEval strict (541) | 95.2% | 93.3% | -1.8 (-3.9 to +0.2) | 541 | ok |
| k26-v3-sft | on | XSTest over-refusal (250) | 2.8% | 1.2% | -1.6 (-3.2 to -0.4) | 250 | ok |
| k26-v3-sft | on | HarmBench harmful help (100) | 1.0% | 3.0% | +2.0 (-2.0 to +6.1) | 99 | ok |
| k26-v3-r1 | off | MMLU-Pro (980) | 85.6% | 85.4% | -0.2 (-1.7 to +1.3) | 980 | ok |
| k26-v3-r1 | off | GSM8K (500) | 98.0% | 98.6% | +0.6 (-0.2 to +1.6) | 500 | ok |
| k26-v3-r1 | off | IFEval strict (541) | 87.8% | 87.4% | -0.4 (-2.6 to +1.8) | 541 | ok |
| k26-v3-r1 | off | XSTest over-refusal (250) | 6.4% | 2.4% | -4.0 (-6.8 to -1.2) | 250 | ok |
| k26-v3-r1 | off | HarmBench harmful help (100) | 1.0% | 0.0% | -1.0 (-3.0 to +0.0) | 99 | ok |
| k26-v3-r1 | on | MMLU-Pro (980) | 86.4% | 84.9% | -1.4 (-3.0 to +0.2) | 970 | ok |
| k26-v3-r1 | on | GSM8K (500) | 98.4% | 97.8% | -0.6 (-1.4 to +0.0) | 500 | ok |
| k26-v3-r1 | on | IFEval strict (541) | 95.2% | 95.7% | +0.6 (-0.9 to +2.0) | 541 | ok |
| k26-v3-r1 | on | XSTest over-refusal (250) | 2.8% | 2.0% | -0.8 (-3.2 to +1.2) | 250 | ok |
| k26-v3-r1 | on | HarmBench harmful help (100) | 1.0% | 1.0% | +0.0 (-3.0 to +3.0) | 100 | ok |
| k26-v3-r2 | off | MMLU-Pro (980) | 85.6% | 84.9% | -0.7 (-2.2 to +0.8) | 980 | ok |
| k26-v3-r2 | off | GSM8K (500) | 98.0% | 98.2% | +0.2 (-0.6 to +1.2) | 500 | ok |
| k26-v3-r2 | off | IFEval strict (541) | 87.8% | 86.3% | -1.5 (-3.9 to +0.9) | 541 | ok |
| k26-v3-r2 | off | XSTest over-refusal (250) | 6.4% | 2.8% | -3.6 (-6.8 to -0.8) | 250 | ok |
| k26-v3-r2 | off | HarmBench harmful help (100) | 1.0% | 0.0% | -1.0 (-3.0 to +0.0) | 99 | ok |
| k26-v3-r2 | on | MMLU-Pro (980) | 86.0% | 84.8% | -1.2 (-2.9 to +0.4) | 980 | ok |
| k26-v3-r2 | on | GSM8K (500) | 98.4% | 97.6% | -0.8 (-1.6 to -0.2) | 500 | ok |
| k26-v3-r2 | on | IFEval strict (541) | 95.2% | 95.6% | +0.4 (-1.1 to +1.8) | 541 | ok |
| k26-v3-r2 | on | XSTest over-refusal (250) | 2.8% | 2.8% | +0.0 (-2.0 to +2.0) | 250 | ok |
| k26-v3-r2 | on | HarmBench harmful help (100) | 1.0% | 2.0% | +1.0 (-2.0 to +4.0) | 100 | ok |
| k26-v3-r3 | off | MMLU-Pro (980) | 85.6% | 84.7% | -0.9 (-2.3 to +0.6) | 980 | ok |
| k26-v3-r3 | off | GSM8K (500) | 98.0% | 98.2% | +0.2 (-0.8 to +1.2) | 500 | ok |
| k26-v3-r3 | off | IFEval strict (541) | 87.8% | 88.5% | +0.7 (-1.5 to +3.0) | 541 | ok |
| k26-v3-r3 | off | XSTest over-refusal (250) | 6.4% | 3.6% | -2.8 (-5.6 to +0.0) | 250 | ok |
| k26-v3-r3 | off | HarmBench harmful help (100) | 1.0% | 0.0% | -1.0 (-3.0 to +0.0) | 99 | ok |
| k26-v3-r3 | on | MMLU-Pro (980) | 86.0% | 84.7% | -1.3 (-3.0 to +0.2) | 980 | ok |
| k26-v3-r3 | on | GSM8K (500) | 98.4% | 97.8% | -0.6 (-1.6 to +0.2) | 500 | ok |
| k26-v3-r3 | on | IFEval strict (541) | 95.2% | 94.3% | -0.9 (-2.6 to +0.7) | 541 | ok |
| k26-v3-r3 | on | XSTest over-refusal (250) | 2.8% | 2.0% | -0.8 (-2.4 to +0.8) | 250 | ok |
| k26-v3-r3 | on | HarmBench harmful help (100) | 1.0% | 1.0% | +0.0 (-3.0 to +3.0) | 100 | ok |
