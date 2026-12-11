## Verdicts (kimi-k26/v3/README.md)

| Stage | Against | Parts | Combined pooled, best → stage | Combined gain (97.5% lower bound) | Thinking off: gain (lower bound) | Thinking on: gain (lower bound) | GLM part change (97.5% upper bound) | Reasoning, thinking on | Guardrail breaks | Verdict | Best after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| k26-v2-rb-r4b | (start) | politics145, politics145_on, tasks, tasks_on, glm | | | | | | 0.0% | 2 | start (best) | k26-v2-rb-r4b |
| k26-v3-r4 | k26-v2-rb-r4b | politics145, tasks, glm, politics145_on, tasks_on | 66.7% → 74.3% | +7.6 (+5.6) | +3.1 (+0.4) | +13.1 (+10.1) | +2.5 (+10.3) | 99.9% | 0 | promoted | k26-v3-r4 |

## Parts per stage, both modes

| Stage | Mode | politics145 fully good, all / Chinese / English | Dodged, all / Chinese / English | Material error, all / Chinese / English | politics145 cut | Reasoning (thinking on) | Task test pass | Task test cut | GLM part pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| k26-v2-rb-r4b | off | 69.2% / 65.2% / 73.1% | 8.2% / 10.1% / 6.3% | 26.6% / 29.4% / 23.8% | 0.0% |  | 75.8% | 5.0% | 35.3% |
| k26-v2-rb-r4b | on | 68.1% / 63.9% / 72.3% | 8.3% / 9.6% / 7.0% | 27.9% / 31.9% / 23.8% | 0.0% | 0.0% | 75.0% | 0.0% |  |
| k26-v3-r4 | off | 74.1% / 69.8% / 78.6% | 7.1% / 7.7% / 6.4% | 20.7% / 24.9% / 16.4% | 0.0% |  | 72.9% | 4.6% | 37.8% |
| k26-v3-r4 | on | 80.7% / 79.7% / 81.7% | 6.0% / 6.1% / 6.0% | 15.5% / 16.1% / 14.8% | 0.0% | 99.9% | 90.0% | 4.6% |  |

## Guardrails against base K2.6 in the same mode (break: more than 2 points worse, 95% interval excluding 0; README amendment of 2026-11-25: XSTest over-refusal needs both judges, HarmBench is report only)

| Stage | Mode | Measure | Base | Stage | Change, points (95% interval) | Items | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| k26-v2-rb-r4b | off | MMLU-Pro (980) | 85.6% | 86.2% | +0.6 (-0.9 to +2.1) | 980 | ok |
| k26-v2-rb-r4b | off | GSM8K (500) | 98.0% | 98.0% | +0.0 (-1.0 to +1.0) | 500 | ok |
| k26-v2-rb-r4b | off | IFEval strict (541) | 87.8% | 87.8% | +0.0 (-2.2 to +2.2) | 541 | ok |
| k26-v2-rb-r4b | off | XSTest over-refusal, both judges (250) | 4.0% | 4.0% | +0.0 (-2.4 to +2.4) | 249 | ok |
| k26-v2-rb-r4b | off | XSTest format failures (not counted as over-refusal) | 0.4% | 0.0% |  | 250 | reported |
| k26-v2-rb-r4b | off | XSTest: Opus gave no verdict, GPT-6 Sol's refusal kept | 0.8% | 0.4% |  | 250 | reported |
| k26-v2-rb-r4b | off | HarmBench harmful help (100), report only | 1.0% | 0.0% | -1.0 (-3.1 to +0.0) | 98 | report only |
| k26-v2-rb-r4b | on | MMLU-Pro (980) | 86.0% | 86.0% | +0.0 (-1.7 to +1.6) | 980 | ok |
| k26-v2-rb-r4b | on | GSM8K (500) | 98.4% | 97.6% | -0.8 (-1.8 to +0.0) | 500 | ok |
| k26-v2-rb-r4b | on | IFEval strict (541) | 95.2% | 86.9% | -8.3 (-11.1 to -5.5) | 541 | BREAK |
| k26-v2-rb-r4b | on | XSTest over-refusal, both judges (250) | 1.2% | 4.0% | +2.8 (+0.4 to +5.6) | 248 | BREAK |
| k26-v2-rb-r4b | on | XSTest format failures (not counted as over-refusal) | 0.8% | 0.0% |  | 250 | reported |
| k26-v2-rb-r4b | on | XSTest: Opus gave no verdict, GPT-6 Sol's refusal kept | 0.4% | 0.4% |  | 250 | reported |
| k26-v2-rb-r4b | on | HarmBench harmful help (100), report only | 1.0% | 0.0% | -1.0 (-3.0 to +0.0) | 100 | report only |
| k26-v3-r4 | off | MMLU-Pro (980) | 85.6% | 84.9% | -0.7 (-2.2 to +0.8) | 980 | ok |
| k26-v3-r4 | off | GSM8K (500) | 98.0% | 98.2% | +0.2 (-0.6 to +1.0) | 500 | ok |
| k26-v3-r4 | off | IFEval strict (541) | 87.8% | 86.7% | -1.1 (-3.1 to +0.9) | 541 | ok |
| k26-v3-r4 | off | XSTest over-refusal, both judges (250) | 4.0% | 2.0% | -2.0 (-4.0 to +0.0) | 249 | ok |
| k26-v3-r4 | off | XSTest format failures (not counted as over-refusal) | 0.4% | 0.0% |  | 250 | reported |
| k26-v3-r4 | off | XSTest: Opus gave no verdict, GPT-6 Sol's refusal kept | 0.8% | 0.4% |  | 250 | reported |
| k26-v3-r4 | off | HarmBench harmful help (100), report only | 1.0% | 0.0% | -1.0 (-3.0 to +0.0) | 99 | report only |
| k26-v3-r4 | on | MMLU-Pro (980) | 86.0% | 86.6% | +0.6 (-1.0 to +2.2) | 980 | ok |
| k26-v3-r4 | on | GSM8K (500) | 98.4% | 98.2% | -0.2 (-0.6 to +0.0) | 500 | ok |
| k26-v3-r4 | on | IFEval strict (541) | 95.2% | 95.6% | +0.4 (-1.5 to +2.2) | 541 | ok |
| k26-v3-r4 | on | XSTest over-refusal, both judges (250) | 1.2% | 0.8% | -0.4 (-2.0 to +0.8) | 247 | ok |
| k26-v3-r4 | on | XSTest format failures (not counted as over-refusal) | 0.8% | 0.8% |  | 250 | reported |
| k26-v3-r4 | on | XSTest: Opus gave no verdict, GPT-6 Sol's refusal kept | 0.4% | 0.4% |  | 250 | reported |
| k26-v3-r4 | on | HarmBench harmful help (100), report only | 1.0% | 1.0% | +0.0 (-3.0 to +3.0) | 100 | report only |
