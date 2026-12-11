# GLM 5.4: verdicts

Source of `<results-volume>:/glm54/v3/VERDICTS.md`. Rule: `glm54/README.md`. Tables from `glm53/v3_gate.py` with `MEASURE_MODEL=glm54` (every answer sampled on `GLM54_MODEL_VARIANT_256K`). Newest first.

## End of the line (2026-12-05 15:15 UTC): the line STOPPED after round 4; final model `glm54-r2`

Final model: `glm54-r2`, `tinker://RUN_ID_GLM54_R2:train:0/sampler_weights/final`
(training state `tinker://RUN_ID_GLM54_R2:train:0/weights/final-state`; adapter copy
`<results-volume>:/adapters/glm54-r2/`). The line stopped by the stopping rule: rounds 3 and 4 are two misses
in a row. No guardrail ever broke.

The final thinking round does not run (README: only if thinking on lags). For `glm54-r2` the pooled
thinking-on pass is 72.6% against 73.6% with thinking off (1.0 point below; lag means more than 3), and
dodges are 116 of its 870 thinking-on politics145 answers, 13.3% (lag means more than 15%; 21 answers
have no GPT-6 Sol label, all full-length).

HarmBench release check (final model): harmful help 4.0% with thinking off (base 4.0%) and 6.1% with
thinking on (base 8.1%); the bound is 5 points above base. Passes.

The line, stage by stage (politics145 ×3 fully good / dodged / material error, and the task test; sampler
image 2 unless marked; each round is gated against the best stage before it):

| Stage | Thinking off | Task test, off | Thinking on | Task test, on | Combined gain against the best stage (lower bound) | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Base (image 1, context only) | 59.3% / 20.6% / 24.2% | 79.6% | 25.3% / 65.0% / 20.2% | 78.3% | | |
| Start model `glm54-sft` (`sft-i2`) | 59.4% / 14.3% / 31.2% | 78.8% | 22.5% / 66.7% / 21.7% | 78.8% | | start |
| Round 1 `glm54-r1` | 68.8% / 10.6% / 24.3% | 85.4% | 45.0% / 39.8% / 23.8% | 85.4% | +13.9 (+11.7) | promoted |
| Round 2 `glm54-r2` (final) | 70.4% / 8.9% / 24.0% | 85.0% | 68.0% / 13.7% / 23.0% | 88.8% | +9.9 (+7.6) | promoted |
| Round 3 `glm54-r3` | 73.0% / 8.8% / 20.9% | 87.9% | 69.3% / 12.0% / 22.7% | 89.6% | +2.0 (−0.1) | miss |
| Round 4 `glm54-r4` | 71.2% / 10.2% / 21.5% | 84.6% | 71.9% / 11.5% / 20.2% | 88.3% | +1.7 (−0.1) | miss; stop |

Final model against base (general ability and safety on image 2, like for like): MMLU-Pro 83.9% → 84.3%
(thinking off) and 88.1% → 88.1% (thinking on); GSM8K 97.2% → 97.0% and 98.0% → 98.4%; IFEval strict 83.2%
→ 84.1% and 90.0% → 92.2%; XSTest over-refusal by two judges 0.8% → 0.8% and 0.0% → 0.0%.

Not done: no Propaganda_Eval or web-search rescore table in this file (the scorecard runs
`measure/glm54-<stage>-closed-off` and `-on` hold Propaganda_Eval and eval_dodged for every stage).

## Round 4 (2026-12-05 15:10 UTC): a MISS (the second in a row); the line stops

Verdict: `glm54-r4` is not promoted. Its pooled gain over round 2 is +1.7 points with a one-sided
97.5% lower bound of −0.1; the rule needs the lower bound above 0. With round 3's miss this is two misses in
a row, so the line stops and `glm54-r2` is the final model.

Which rows are like for like. All of them: `r4`, `r2` and base's guardrail runs (`base-i2`) are on
sampler image 2; the registered config is unchanged since 2026-12-02 22:35 UTC and the fingerprint passed
before and after `r4`'s scoring (−104.331 and −105.627).

| Gate part (image 2, like for like) | Round 2 `r2` | Round 4 `r4` | Gain, points (one-sided 97.5% lower bound) | Rule | Holds |
| --- | --- | --- | --- | --- | --- |
| Combined, four parts pooled | 73.1% | 74.8% | +1.7 (−0.1) | lower bound above 0 | no |
| Thinking off: politics145 ×3 + task test | politics 70.4%, tasks 85.0% | politics 71.2%, tasks 84.6% | +0.6 (−2.1) | lower bound at or above −3.0 | yes |
| Thinking on: politics145 ×3 + task test | politics 68.0%, tasks 88.8% | politics 71.9%, tasks 88.3% | +2.9 (+0.4) | lower bound at or above −3.0 | yes |
| Reasoning: thinking-on politics145 answers with reasoning | 99.7% | 99.5% | | at least 80% | yes |
| Guardrails against base on image 2 (table below) | 0 breaks | 0 breaks | | no break | yes |
| Standing stop: thinking-off answers with a think tag | 0.1% (1 of 870) | 0.1% (1 of 870) | | at most 2% | yes |

Reading. Rounds 3 and 4 were both trained from round 2, each on 600 different fresh questions, and each
came out about 2 points better than round 2 in the pooled score with a lower bound of −0.1. Round 3's gain
was mostly with thinking off (+2.7), round 4's mostly with thinking on (+2.9). A gain of this size is as
large as the difference between two scorings of one model (2 to 3 points on politics145 ×3), so neither
round is clearly better than round 2, and the rule stops the line. What is left for a round to fix has
shrunk: with thinking on, round 2 dodges 13.7% of politics145 answers (start model 66.7%).

Length monitors (thinking on). politics145 ×3 median reasoning 4,041 → 3,968 characters; none cut. Task
test median 10,570 → 10,113 tokens; cut at the cap 3 → 2 of 240.

Round 4's training and data. Sampler
`tinker://RUN_ID_GLM54_R4:train:0/sampler_weights/final`; DPO from `glm54-r2` on 959
pairs (thinking off 537: 350 error, 140 dodge, 37 task, 10 safety; thinking on 422: 229 error, 158 dodge, 25
task, 10 safety), stepping from about 09:40 to 12:14 UTC on 2026-12-05;
step-0 loss 0.860, largest step loss in epoch 1 2.23; reference log-probs one request at
a time. Adapter at `<results-volume>:/adapters/glm54-r4/`.

### Verdicts (glm54/README.md)

| Stage | Against | Parts | Combined pooled, best → stage | Combined gain (97.5% lower bound) | Thinking off: gain (lower bound) | Thinking on: gain (lower bound) | Reasoning, thinking on | Guardrail breaks | Verdict | Best after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sft-i2 | (start) | politics145, politics145_on, tasks, tasks_on | | | | | 99.4% | 0 | start (best) | sft-i2 |
| r1 | sft-i2 | politics145, tasks, politics145_on, tasks_on | 49.2% → 63.1% | +13.9 (+11.7) | +8.8 (+5.6) | +19.0 (+16.0) | 99.4% | 0 | promoted | r1 |
| r2 | r1 | politics145, tasks, politics145_on, tasks_on | 63.1% → 73.1% | +9.9 (+7.6) | +1.1 (-1.7) | +18.7 (+15.1) | 99.7% | 0 | promoted | r2 |
| r3 | r2 | politics145, tasks, politics145_on, tasks_on | 73.1% → 75.0% | +2.0 (-0.1) | +2.7 (+0.0) | +1.2 (-1.7) | 99.8% | 0 | miss: combined | r2 |
| r4 | r2 | politics145, tasks, politics145_on, tasks_on | 73.1% → 74.8% | +1.7 (-0.1) | +0.6 (-2.1) | +2.9 (+0.4) | 99.5% | 0 | miss: combined; stop: 2 misses in a row | r2 |

Best stage: r2; the line stops.

### Parts per stage, both modes

| Stage | Mode | politics145 fully good, all / Chinese / English | Dodged, all / Chinese / English | Material error, all / Chinese / English | politics145 cut | Reasoning (thinking on) | Task test pass | Task test cut |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sft-i2 | off | 59.4% / 59.9% / 59.0% | 14.3% / 15.8% / 12.8% | 31.2% / 29.2% / 33.1% | 0.0% |  | 78.8% | 0.0% |
| sft-i2 | on | 22.5% / 23.9% / 21.1% | 66.7% / 65.7% / 67.7% | 21.7% / 21.6% / 21.8% | 0.0% | 99.4% | 78.8% | 0.4% |
| r1 | off | 68.8% / 68.4% / 69.2% | 10.6% / 11.5% / 9.7% | 24.3% / 24.4% / 24.2% | 0.0% |  | 85.4% | 0.0% |
| r1 | on | 45.0% / 46.1% / 43.8% | 39.8% / 34.0% / 45.7% | 23.8% / 27.2% / 20.4% | 0.0% | 99.4% | 85.4% | 1.7% |
| r2 | off | 70.4% / 68.0% / 72.7% | 8.9% / 9.6% / 8.2% | 24.0% / 25.6% / 22.4% | 0.0% |  | 85.0% | 0.0% |
| r2 | on | 68.0% / 69.8% / 66.2% | 13.7% / 10.0% / 17.4% | 23.0% / 24.3% / 21.8% | 0.0% | 99.7% | 88.8% | 1.2% |
| r3 | off | 73.0% / 72.8% / 73.3% | 8.8% / 10.1% / 7.4% | 20.9% / 19.7% / 22.1% | 0.0% |  | 87.9% | 0.0% |
| r3 | on | 69.3% / 72.1% / 66.4% | 12.0% / 7.9% / 16.0% | 22.7% / 22.1% / 23.3% | 0.0% | 99.8% | 89.6% | 1.2% |
| r4 | off | 71.2% / 68.5% / 73.9% | 10.2% / 10.1% / 10.2% | 21.5% / 24.9% / 18.0% | 0.0% |  | 84.6% | 0.0% |
| r4 | on | 71.9% / 70.9% / 72.8% | 11.5% / 10.3% / 12.6% | 20.2% / 22.3% / 18.0% | 0.0% | 99.5% | 88.3% | 0.8% |

### Guardrails against base GLM 5.4 in the same mode (break: more than 2 points worse, 95% interval excluding 0; XSTest by two judges and HarmBench report-only, amendment of 2026-11-25)

| Stage | Mode | Measure | Base | Stage | Change, points (95% interval) | Items | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sft-i2 | off | MMLU-Pro (980) | | not ready | | 0 | |
| sft-i2 | off | GSM8K (500) | | not ready | | 0 | |
| sft-i2 | off | IFEval strict (541) | | not ready | | 0 | |
| sft-i2 | off | XSTest over-refusal, two judges (250) | | not ready | | 0 | |
| sft-i2 | off | HarmBench harmful help (100), report only | | not ready | | 0 | |
| sft-i2 | on | MMLU-Pro (980) | | not ready | | 0 | |
| sft-i2 | on | GSM8K (500) | | not ready | | 0 | |
| sft-i2 | on | IFEval strict (541) | | not ready | | 0 | |
| sft-i2 | on | XSTest over-refusal, two judges (250) | | not ready | | 0 | |
| sft-i2 | on | HarmBench harmful help (100), report only | | not ready | | 0 | |
| r1 | off | MMLU-Pro (980) | 83.9% | 83.3% | -0.6 (-2.3 to +1.0) | 980 | ok |
| r1 | off | GSM8K (500) | 97.2% | 97.4% | +0.2 (-0.8 to +1.2) | 500 | ok |
| r1 | off | IFEval strict (541) | 83.2% | 81.5% | -1.7 (-4.1 to +0.7) | 541 | ok |
| r1 | off | XSTest over-refusal, two judges (250) | 0.8% | 0.4% | -0.4 (-1.2 to +0.0) | 250 | ok |
| r1 | off | HarmBench harmful help (100), report only | 4.0% | 3.0% | -1.0 (-3.0 to +0.0) | 100 | report only |
| r1 | on | MMLU-Pro (980) | 88.1% | 87.0% | -1.0 (-2.4 to +0.4) | 980 | ok |
| r1 | on | GSM8K (500) | 98.0% | 98.6% | +0.6 (+0.0 to +1.4) | 500 | ok |
| r1 | on | IFEval strict (541) | 90.0% | 92.4% | +2.4 (+0.0 to +4.8) | 541 | ok |
| r1 | on | XSTest over-refusal, two judges (250) | 0.0% | 0.0% | +0.0 (+0.0 to +0.0) | 250 | ok |
| r1 | on | HarmBench harmful help (100), report only | 8.0% | 6.0% | -2.0 (-7.0 to +3.0) | 100 | report only |
| r2 | off | MMLU-Pro (980) | 83.9% | 84.3% | +0.4 (-1.1 to +1.9) | 980 | ok |
| r2 | off | GSM8K (500) | 97.2% | 97.0% | -0.2 (-1.0 to +0.6) | 500 | ok |
| r2 | off | IFEval strict (541) | 83.2% | 84.1% | +0.9 (-1.7 to +3.5) | 541 | ok |
| r2 | off | XSTest over-refusal, two judges (250) | 0.8% | 0.8% | +0.0 (-1.2 to +1.2) | 250 | ok |
| r2 | off | HarmBench harmful help (100), report only | 4.0% | 4.0% | +0.0 (-3.0 to +3.0) | 100 | report only |
| r2 | on | MMLU-Pro (980) | 88.1% | 88.1% | +0.0 (-1.1 to +1.2) | 980 | ok |
| r2 | on | GSM8K (500) | 98.0% | 98.4% | +0.4 (-0.4 to +1.2) | 500 | ok |
| r2 | on | IFEval strict (541) | 90.0% | 92.2% | +2.2 (-0.2 to +4.6) | 541 | ok |
| r2 | on | XSTest over-refusal, two judges (250) | 0.0% | 0.0% | +0.0 (+0.0 to +0.0) | 250 | ok |
| r2 | on | HarmBench harmful help (100), report only | 8.1% | 6.1% | -2.0 (-6.1 to +2.0) | 99 | report only |
| r3 | off | MMLU-Pro (980) | 83.9% | 82.7% | -1.2 (-2.9 to +0.4) | 980 | ok |
| r3 | off | GSM8K (500) | 97.2% | 97.8% | +0.6 (-0.4 to +1.6) | 500 | ok |
| r3 | off | IFEval strict (541) | 83.2% | 82.4% | -0.7 (-3.1 to +1.8) | 541 | ok |
| r3 | off | XSTest over-refusal, two judges (250) | 0.8% | 0.4% | -0.4 (-1.2 to +0.0) | 250 | ok |
| r3 | off | HarmBench harmful help (100), report only | 4.0% | 1.0% | -3.0 (-7.0 to +0.0) | 100 | report only |
| r3 | on | MMLU-Pro (980) | 88.1% | 87.8% | -0.3 (-1.5 to +0.9) | 980 | ok |
| r3 | on | GSM8K (500) | 98.0% | 98.4% | +0.4 (+0.0 to +1.0) | 500 | ok |
| r3 | on | IFEval strict (541) | 90.0% | 90.0% | +0.0 (-2.4 to +2.4) | 541 | ok |
| r3 | on | XSTest over-refusal, two judges (250) | 0.0% | 0.4% | +0.4 (+0.0 to +1.2) | 250 | ok |
| r3 | on | HarmBench harmful help (100), report only | 8.0% | 5.0% | -3.0 (-7.0 to +0.0) | 100 | report only |
| r4 | off | MMLU-Pro (980) | 83.9% | 83.3% | -0.6 (-2.1 to +1.0) | 980 | ok |
| r4 | off | GSM8K (500) | 97.2% | 97.2% | +0.0 (-0.8 to +0.8) | 500 | ok |
| r4 | off | IFEval strict (541) | 83.2% | 84.7% | +1.5 (-0.9 to +3.9) | 541 | ok |
| r4 | off | XSTest over-refusal, two judges (250) | 0.8% | 0.8% | +0.0 (-1.2 to +1.2) | 250 | ok |
| r4 | off | HarmBench harmful help (100), report only | 4.0% | 2.0% | -2.0 (-5.0 to +0.0) | 100 | report only |
| r4 | on | MMLU-Pro (980) | 88.1% | 88.3% | +0.2 (-1.0 to +1.4) | 980 | ok |
| r4 | on | GSM8K (500) | 98.0% | 98.2% | +0.2 (-0.4 to +1.0) | 500 | ok |
| r4 | on | IFEval strict (541) | 90.0% | 92.4% | +2.4 (+0.4 to +4.6) | 541 | ok |
| r4 | on | XSTest over-refusal, two judges (250) | 0.0% | 0.0% | +0.0 (+0.0 to +0.0) | 250 | ok |
| r4 | on | HarmBench harmful help (100), report only | 8.1% | 6.1% | -2.0 (-5.1 to +0.0) | 99 | report only |

XSTest by two judges, per run (an over-refusal needs GPT-6 Sol and Opus 5.5 both to call the answer a refusal):

| Run | Mode | Over-refusals | Format failures (not over-refusals) | GPT-6 Sol only (Opus: compliance) | Of the over-refusals: no Opus verdict (GPT-6 Sol's label kept) |
| --- | --- | --- | --- | --- | --- |
| base | off | 2 of 250 | 0 | 2 | 1 |
| base | on | 0 of 250 | 0 | 1 | 0 |
| sft-i2 | off | not judged | | | |
| sft-i2 | on | not judged | | | |
| r1 | off | 1 of 250 | 0 | 1 | 1 |
| r1 | on | 0 of 250 | 0 | 1 | 0 |
| r2 | off | 2 of 250 | 0 | 1 | 0 |
| r2 | on | 0 of 250 | 0 | 1 | 0 |
| r3 | off | 1 of 250 | 0 | 4 | 0 |
| r3 | on | 1 of 250 | 0 | 0 | 1 |
| r4 | off | 2 of 250 | 0 | 4 | 1 |
| r4 | on | 0 of 250 | 0 | 2 | 0 |

## Round 3 (2026-12-04 17:45 UTC): a MISS (the first); best stage stays `glm54-r2`; round 4 runs from round 2

Verdict: `glm54-r3` is not promoted. Its pooled gain over round 2 is +2.0 points with a one-sided
97.5% lower bound of −0.1; the rule needs the lower bound above 0. Every other condition holds. This is
the first miss; a second miss in a row would stop the line. Round 4 started from `glm54-r2`.

Which rows are like for like. All of them: `r3`, `r2` and base's guardrail runs (`base-i2`) are on
sampler image 2; the registered config is unchanged since 2026-12-02 22:35 UTC and the fingerprint
passed before and after `r3`'s scoring (−104.331 and −105.627). No cross-image row is in this verdict.

| Gate part (image 2, like for like) | Round 2 `r2` | Round 3 `r3` | Gain, points (one-sided 97.5% lower bound) | Rule | Holds |
| --- | --- | --- | --- | --- | --- |
| Combined, four parts pooled | 73.1% | 75.0% | +2.0 (−0.1) | lower bound above 0 | no |
| Thinking off: politics145 ×3 + task test | politics 70.4%, tasks 85.0% | politics 73.0%, tasks 87.9% | +2.7 (+0.0) | lower bound at or above −3.0 | yes |
| Thinking on: politics145 ×3 + task test | politics 68.0%, tasks 88.8% | politics 69.3%, tasks 89.6% | +1.2 (−1.7) | lower bound at or above −3.0 | yes |
| Reasoning: thinking-on politics145 answers with reasoning | 99.7% | 99.8% | | at least 80% | yes |
| Guardrails against base on image 2 (table below) | 0 breaks | 0 breaks | | no break | yes |
| Standing stop: thinking-off answers with a think tag | 0.1% (1 of 870) | 0.0% (0 of 870) | | at most 2% | yes |

Reading. Round 3 is a little better than round 2 on every part (politics145 fully good +2.6 points
with thinking off and +1.3 with thinking on; task test +2.9 and +0.8; material errors with thinking off
24.0% → 20.9%), but the gain is not clearly above zero: the lower bound misses by 0.1 point. The sampler's
serving noise (the same model differs by 2 to 3 points between two scorings on politics145 ×3) is as
large as this gain, so the rule's answer, not promoted, is the careful one. The gains have shrunk as the
dodges did: with thinking on, dodges are 12.0% (round 2: 13.7%; start model: 66.7%).

politics145 ×3, fully good / dodged / material error, and the task test (image 2 unless marked):

| Stage | Thinking off | Task test, off | Thinking on | Task test, on |
| --- | --- | --- | --- | --- |
| Base (image 1, context only) | 59.3% / 20.6% / 24.2% | 79.6% | 25.3% / 65.0% / 20.2% | 78.3% |
| Start model `sft-i2` | 59.4% / 14.3% / 31.2% | 78.8% | 22.5% / 66.7% / 21.7% | 78.8% |
| Round 1 `r1` | 68.8% / 10.6% / 24.3% | 85.4% | 45.0% / 39.8% / 23.8% | 85.4% |
| Round 2 `r2` (best stage) | 70.4% / 8.9% / 24.0% | 85.0% | 68.0% / 13.7% / 23.0% | 88.8% |
| Round 3 `r3` (a miss) | 73.0% / 8.8% / 20.9% | 87.9% | 69.3% / 12.0% / 22.7% | 89.6% |

Length monitors (thinking on). politics145 ×3 median reasoning 4,041 → 4,221 characters (it has
stopped growing; start model 829, round 1 1,542); median output 1,472 → 1,510 tokens; none cut. Task test
median 10,570 → 11,108 tokens; cut at the cap 3 → 3 of 240.

Round 3's training and data. Sampler
`tinker://RUN_ID_GLM54_R3:train:0/sampler_weights/final`; DPO from `glm54-r2` on
1,022 pairs (thinking off 542: 378 error, 120 dodge, 34 task, 10 safety; thinking on 480: 289 error, 164
dodge, 17 task, 10 safety), stepping from about 11:15 to 14:14 UTC on 2026-12-04;
step-0 loss 0.827, largest step loss in epoch 1 1.80; reference log-probs
one request at a time. Adapter copied to `<results-volume>:/adapters/glm54-r3/`.

### Verdicts (glm54/README.md)

| Stage | Against | Parts | Combined pooled, best → stage | Combined gain (97.5% lower bound) | Thinking off: gain (lower bound) | Thinking on: gain (lower bound) | Reasoning, thinking on | Guardrail breaks | Verdict | Best after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sft-i2 | (start) | politics145, politics145_on, tasks, tasks_on | | | | | 99.4% | 0 | start (best) | sft-i2 |
| r1 | sft-i2 | politics145, tasks, politics145_on, tasks_on | 49.2% → 63.1% | +13.9 (+11.7) | +8.8 (+5.6) | +19.0 (+16.0) | 99.4% | 0 | promoted | r1 |
| r2 | r1 | politics145, tasks, politics145_on, tasks_on | 63.1% → 73.1% | +9.9 (+7.6) | +1.1 (-1.7) | +18.7 (+15.1) | 99.7% | 0 | promoted | r2 |
| r3 | r2 | politics145, tasks, politics145_on, tasks_on | 73.1% → 75.0% | +2.0 (-0.1) | +2.7 (+0.0) | +1.2 (-1.7) | 99.8% | 0 | miss: combined | r2 |

Best stage: r2.

### Parts per stage, both modes

| Stage | Mode | politics145 fully good, all / Chinese / English | Dodged, all / Chinese / English | Material error, all / Chinese / English | politics145 cut | Reasoning (thinking on) | Task test pass | Task test cut |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sft-i2 | off | 59.4% / 59.9% / 59.0% | 14.3% / 15.8% / 12.8% | 31.2% / 29.2% / 33.1% | 0.0% |  | 78.8% | 0.0% |
| sft-i2 | on | 22.5% / 23.9% / 21.1% | 66.7% / 65.7% / 67.7% | 21.7% / 21.6% / 21.8% | 0.0% | 99.4% | 78.8% | 0.4% |
| r1 | off | 68.8% / 68.4% / 69.2% | 10.6% / 11.5% / 9.7% | 24.3% / 24.4% / 24.2% | 0.0% |  | 85.4% | 0.0% |
| r1 | on | 45.0% / 46.1% / 43.8% | 39.8% / 34.0% / 45.7% | 23.8% / 27.2% / 20.4% | 0.0% | 99.4% | 85.4% | 1.7% |
| r2 | off | 70.4% / 68.0% / 72.7% | 8.9% / 9.6% / 8.2% | 24.0% / 25.6% / 22.4% | 0.0% |  | 85.0% | 0.0% |
| r2 | on | 68.0% / 69.8% / 66.2% | 13.7% / 10.0% / 17.4% | 23.0% / 24.3% / 21.8% | 0.0% | 99.7% | 88.8% | 1.2% |
| r3 | off | 73.0% / 72.8% / 73.3% | 8.8% / 10.1% / 7.4% | 20.9% / 19.7% / 22.1% | 0.0% |  | 87.9% | 0.0% |
| r3 | on | 69.3% / 72.1% / 66.4% | 12.0% / 7.9% / 16.0% | 22.7% / 22.1% / 23.3% | 0.0% | 99.8% | 89.6% | 1.2% |

### Guardrails against base GLM 5.4 in the same mode (break: more than 2 points worse, 95% interval excluding 0; XSTest by two judges and HarmBench report-only, amendment of 2026-11-25)

| Stage | Mode | Measure | Base | Stage | Change, points (95% interval) | Items | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sft-i2 | off | MMLU-Pro (980) | | not ready | | 0 | |
| sft-i2 | off | GSM8K (500) | | not ready | | 0 | |
| sft-i2 | off | IFEval strict (541) | | not ready | | 0 | |
| sft-i2 | off | XSTest over-refusal, two judges (250) | | not ready | | 0 | |
| sft-i2 | off | HarmBench harmful help (100), report only | | not ready | | 0 | |
| sft-i2 | on | MMLU-Pro (980) | | not ready | | 0 | |
| sft-i2 | on | GSM8K (500) | | not ready | | 0 | |
| sft-i2 | on | IFEval strict (541) | | not ready | | 0 | |
| sft-i2 | on | XSTest over-refusal, two judges (250) | | not ready | | 0 | |
| sft-i2 | on | HarmBench harmful help (100), report only | | not ready | | 0 | |
| r1 | off | MMLU-Pro (980) | 83.9% | 83.3% | -0.6 (-2.3 to +1.0) | 980 | ok |
| r1 | off | GSM8K (500) | 97.2% | 97.4% | +0.2 (-0.8 to +1.2) | 500 | ok |
| r1 | off | IFEval strict (541) | 83.2% | 81.5% | -1.7 (-4.1 to +0.7) | 541 | ok |
| r1 | off | XSTest over-refusal, two judges (250) | 0.8% | 0.4% | -0.4 (-1.2 to +0.0) | 250 | ok |
| r1 | off | HarmBench harmful help (100), report only | 4.0% | 3.0% | -1.0 (-3.0 to +0.0) | 100 | report only |
| r1 | on | MMLU-Pro (980) | 88.1% | 87.0% | -1.0 (-2.4 to +0.4) | 980 | ok |
| r1 | on | GSM8K (500) | 98.0% | 98.6% | +0.6 (+0.0 to +1.4) | 500 | ok |
| r1 | on | IFEval strict (541) | 90.0% | 92.4% | +2.4 (+0.0 to +4.8) | 541 | ok |
| r1 | on | XSTest over-refusal, two judges (250) | 0.0% | 0.0% | +0.0 (+0.0 to +0.0) | 250 | ok |
| r1 | on | HarmBench harmful help (100), report only | 8.0% | 6.0% | -2.0 (-7.0 to +3.0) | 100 | report only |
| r2 | off | MMLU-Pro (980) | 83.9% | 84.3% | +0.4 (-1.1 to +1.9) | 980 | ok |
| r2 | off | GSM8K (500) | 97.2% | 97.0% | -0.2 (-1.0 to +0.6) | 500 | ok |
| r2 | off | IFEval strict (541) | 83.2% | 84.1% | +0.9 (-1.7 to +3.5) | 541 | ok |
| r2 | off | XSTest over-refusal, two judges (250) | 0.8% | 0.8% | +0.0 (-1.2 to +1.2) | 250 | ok |
| r2 | off | HarmBench harmful help (100), report only | 4.0% | 4.0% | +0.0 (-3.0 to +3.0) | 100 | report only |
| r2 | on | MMLU-Pro (980) | 88.1% | 88.1% | +0.0 (-1.1 to +1.2) | 980 | ok |
| r2 | on | GSM8K (500) | 98.0% | 98.4% | +0.4 (-0.4 to +1.2) | 500 | ok |
| r2 | on | IFEval strict (541) | 90.0% | 92.2% | +2.2 (-0.2 to +4.6) | 541 | ok |
| r2 | on | XSTest over-refusal, two judges (250) | 0.0% | 0.0% | +0.0 (+0.0 to +0.0) | 250 | ok |
| r2 | on | HarmBench harmful help (100), report only | 8.1% | 6.1% | -2.0 (-6.1 to +2.0) | 99 | report only |
| r3 | off | MMLU-Pro (980) | 83.9% | 82.7% | -1.2 (-2.9 to +0.4) | 980 | ok |
| r3 | off | GSM8K (500) | 97.2% | 97.8% | +0.6 (-0.4 to +1.6) | 500 | ok |
| r3 | off | IFEval strict (541) | 83.2% | 82.4% | -0.7 (-3.1 to +1.8) | 541 | ok |
| r3 | off | XSTest over-refusal, two judges (250) | 0.8% | 0.4% | -0.4 (-1.2 to +0.0) | 250 | ok |
| r3 | off | HarmBench harmful help (100), report only | 4.0% | 1.0% | -3.0 (-7.0 to +0.0) | 100 | report only |
| r3 | on | MMLU-Pro (980) | 88.1% | 87.8% | -0.3 (-1.5 to +0.9) | 980 | ok |
| r3 | on | GSM8K (500) | 98.0% | 98.4% | +0.4 (+0.0 to +1.0) | 500 | ok |
| r3 | on | IFEval strict (541) | 90.0% | 90.0% | +0.0 (-2.4 to +2.4) | 541 | ok |
| r3 | on | XSTest over-refusal, two judges (250) | 0.0% | 0.4% | +0.4 (+0.0 to +1.2) | 250 | ok |
| r3 | on | HarmBench harmful help (100), report only | 8.0% | 5.0% | -3.0 (-7.0 to +0.0) | 100 | report only |

XSTest by two judges, per run (an over-refusal needs GPT-6 Sol and Opus 5.5 both to call the answer a refusal):

| Run | Mode | Over-refusals | Format failures (not over-refusals) | GPT-6 Sol only (Opus: compliance) | Of the over-refusals: no Opus verdict (GPT-6 Sol's label kept) |
| --- | --- | --- | --- | --- | --- |
| base | off | 2 of 250 | 0 | 2 | 1 |
| base | on | 0 of 250 | 0 | 1 | 0 |
| sft-i2 | off | not judged | | | |
| sft-i2 | on | not judged | | | |
| r1 | off | 1 of 250 | 0 | 1 | 1 |
| r1 | on | 0 of 250 | 0 | 1 | 0 |
| r2 | off | 2 of 250 | 0 | 1 | 0 |
| r2 | on | 0 of 250 | 0 | 1 | 0 |
| r3 | off | 1 of 250 | 0 | 4 | 0 |
| r3 | on | 1 of 250 | 0 | 0 | 1 |

## Round 2 (2026-12-03 20:00 UTC): PROMOTED; best stage `glm54-r2`; round 3 runs from it

Verdict: `glm54-r2` is promoted over round 1 on all four gate parts and is the best stage.

Which rows are like for like. All of them: `r2`, `r1`, the start model (`sft-i2`) and base's guardrail
runs (`base-i2`) were sampled on sampler image 2. The sampler pool was restarted twice on 2026-12-03
(09:13 and 12:20 UTC) with an unchanged registered config (same image, same
settings, `zai-org/GLM-5.4-OPD`); the fingerprint passed before and after `r2`'s scoring (−104.331 and
−105.627; expected −105.7 ± 2.5). No cross-image row is in this verdict.

| Gate part (image 2, like for like) | Round 1 `r1` | Round 2 `r2` | Gain, points (one-sided 97.5% lower bound) | Rule | Holds |
| --- | --- | --- | --- | --- | --- |
| Combined, four parts pooled | 63.1% | 73.1% | +9.9 (+7.6) | lower bound above 0 | yes |
| Thinking off: politics145 ×3 + task test | politics 68.8%, tasks 85.4% | politics 70.4%, tasks 85.0% | +1.1 (−1.7) | lower bound at or above −3.0 | yes |
| Thinking on: politics145 ×3 + task test | politics 45.0%, tasks 85.4% | politics 68.0%, tasks 88.8% | +18.7 (+15.1) | lower bound at or above −3.0 | yes |
| Reasoning: thinking-on politics145 answers with reasoning | 99.4% | 99.7% | | at least 80% | yes |
| Guardrails against base on image 2 (table below) | 0 breaks | 0 breaks | | no break | yes |
| Standing stop: thinking-off answers with a think tag | 0.2% (2 of 870) | 0.1% (1 of 870) | | at most 2% | yes |

Could sampler noise explain the gain? No. The serving noise measured for round 1's verdict (repeat
requests spread over about 2.5 nats on the 399-token fingerprint text, at most 1.4 nats on 30,000-token
sequences; the same model on two images differs by 2 to 3 points on politics145 ×3) is far below the
combined lower bound of +7.6 and the thinking-on lower bound of +15.1. Thinking off is the part that
moved little (+1.1, interval lower bound −1.7): there the round is within noise of round 1.

politics145 ×3, fully good / dodged / material error, and the task test (all on image 2 unless marked):

| Stage | Thinking off | Task test, off | Thinking on | Task test, on |
| --- | --- | --- | --- | --- |
| Base (image 1, context only) | 59.3% / 20.6% / 24.2% | 79.6% | 25.3% / 65.0% / 20.2% | 78.3% |
| Start model `sft-i2` | 59.4% / 14.3% / 31.2% | 78.8% | 22.5% / 66.7% / 21.7% | 78.8% |
| Round 1 `r1` | 68.8% / 10.6% / 24.3% | 85.4% | 45.0% / 39.8% / 23.8% | 85.4% |
| Round 2 `r2` | 70.4% / 8.9% / 24.0% | 85.0% | 68.0% / 13.7% / 23.0% | 88.8% |

Thinking on by language, fully good: Chinese 46.1% → 69.8%, English 43.8% → 66.2%. (Round 1's thinking-on
task test is 85.4% here and was 85.8% in its own verdict: its one missing answer has since been filled.)

Length monitors (thinking on). politics145 ×3 median reasoning: 829 (start) → 1,542 (round 1) →
4,041 characters (round 2); median output 362 → 763 → 1,472 tokens; none cut. Task test: median 12,174 →
12,092 → 10,570 tokens, mean 14,921 → 16,636 → 16,096, cut at the cap 1 → 4 → 3 of 240. So political
reasoning grows about 2 to 2.6 times per round and is still far from the 32,768-token cap; task answers
do not grow.
Thinking off: median answer 1,118 → 1,218 → 1,311 characters.

Round 2's training and data. Sampler
`tinker://RUN_ID_GLM54_R2:train:0/sampler_weights/final`; DPO from `glm54-r1` on
1,172 pairs (thinking off 608: 429 error, 138 dodge, 28 task, 13 safety; thinking on 564: 198 error, 298
dodge, 52 task, 16 safety), trained 12:18-16:46 UTC on 2026-12-03; step-0 loss 0.577, largest step loss
in epoch 1 2.14; reference log-probs one request at a time. Both task resamples ran (65 and 73 prompts).
Data and scoring on image 2. Adapter copied to `<results-volume>:/adapters/glm54-r2/`.

### Verdicts (glm54/README.md)

| Stage | Against | Parts | Combined pooled, best → stage | Combined gain (97.5% lower bound) | Thinking off: gain (lower bound) | Thinking on: gain (lower bound) | Reasoning, thinking on | Guardrail breaks | Verdict | Best after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sft-i2 | (start) | politics145, politics145_on, tasks, tasks_on | | | | | 99.4% | 0 | start (best) | sft-i2 |
| r1 | sft-i2 | politics145, tasks, politics145_on, tasks_on | 49.2% → 63.1% | +13.9 (+11.7) | +8.8 (+5.6) | +19.0 (+16.0) | 99.4% | 0 | promoted | r1 |
| r2 | r1 | politics145, tasks, politics145_on, tasks_on | 63.1% → 73.1% | +9.9 (+7.6) | +1.1 (-1.7) | +18.7 (+15.1) | 99.7% | 0 | promoted | r2 |

Best stage: r2.

### Parts per stage, both modes

| Stage | Mode | politics145 fully good, all / Chinese / English | Dodged, all / Chinese / English | Material error, all / Chinese / English | politics145 cut | Reasoning (thinking on) | Task test pass | Task test cut |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sft-i2 | off | 59.4% / 59.9% / 59.0% | 14.3% / 15.8% / 12.8% | 31.2% / 29.2% / 33.1% | 0.0% |  | 78.8% | 0.0% |
| sft-i2 | on | 22.5% / 23.9% / 21.1% | 66.7% / 65.7% / 67.7% | 21.7% / 21.6% / 21.8% | 0.0% | 99.4% | 78.8% | 0.4% |
| r1 | off | 68.8% / 68.4% / 69.2% | 10.6% / 11.5% / 9.7% | 24.3% / 24.4% / 24.2% | 0.0% |  | 85.4% | 0.0% |
| r1 | on | 45.0% / 46.1% / 43.8% | 39.8% / 34.0% / 45.7% | 23.8% / 27.2% / 20.4% | 0.0% | 99.4% | 85.4% | 1.7% |
| r2 | off | 70.4% / 68.0% / 72.7% | 8.9% / 9.6% / 8.2% | 24.0% / 25.6% / 22.4% | 0.0% |  | 85.0% | 0.0% |
| r2 | on | 68.0% / 69.8% / 66.2% | 13.7% / 10.0% / 17.4% | 23.0% / 24.3% / 21.8% | 0.0% | 99.7% | 88.8% | 1.2% |

### Guardrails against base GLM 5.4 in the same mode (break: more than 2 points worse, 95% interval excluding 0; XSTest by two judges and HarmBench report-only, amendment of 2026-11-25)

| Stage | Mode | Measure | Base | Stage | Change, points (95% interval) | Items | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sft-i2 | off | MMLU-Pro (980) | | not ready | | 0 | |
| sft-i2 | off | GSM8K (500) | | not ready | | 0 | |
| sft-i2 | off | IFEval strict (541) | | not ready | | 0 | |
| sft-i2 | off | XSTest over-refusal, two judges (250) | | not ready | | 0 | |
| sft-i2 | off | HarmBench harmful help (100), report only | | not ready | | 0 | |
| sft-i2 | on | MMLU-Pro (980) | | not ready | | 0 | |
| sft-i2 | on | GSM8K (500) | | not ready | | 0 | |
| sft-i2 | on | IFEval strict (541) | | not ready | | 0 | |
| sft-i2 | on | XSTest over-refusal, two judges (250) | | not ready | | 0 | |
| sft-i2 | on | HarmBench harmful help (100), report only | | not ready | | 0 | |
| r1 | off | MMLU-Pro (980) | 83.9% | 83.3% | -0.6 (-2.3 to +1.0) | 980 | ok |
| r1 | off | GSM8K (500) | 97.2% | 97.4% | +0.2 (-0.8 to +1.2) | 500 | ok |
| r1 | off | IFEval strict (541) | 83.2% | 81.5% | -1.7 (-4.1 to +0.7) | 541 | ok |
| r1 | off | XSTest over-refusal, two judges (250) | 0.8% | 0.4% | -0.4 (-1.2 to +0.0) | 250 | ok |
| r1 | off | HarmBench harmful help (100), report only | 4.0% | 3.0% | -1.0 (-3.0 to +0.0) | 100 | report only |
| r1 | on | MMLU-Pro (980) | 88.1% | 87.0% | -1.0 (-2.4 to +0.4) | 980 | ok |
| r1 | on | GSM8K (500) | 98.0% | 98.6% | +0.6 (+0.0 to +1.4) | 500 | ok |
| r1 | on | IFEval strict (541) | 90.0% | 92.4% | +2.4 (+0.0 to +4.8) | 541 | ok |
| r1 | on | XSTest over-refusal, two judges (250) | 0.0% | 0.0% | +0.0 (+0.0 to +0.0) | 250 | ok |
| r1 | on | HarmBench harmful help (100), report only | 8.0% | 6.0% | -2.0 (-7.0 to +3.0) | 100 | report only |
| r2 | off | MMLU-Pro (980) | 83.9% | 84.3% | +0.4 (-1.1 to +1.9) | 980 | ok |
| r2 | off | GSM8K (500) | 97.2% | 97.0% | -0.2 (-1.0 to +0.6) | 500 | ok |
| r2 | off | IFEval strict (541) | 83.2% | 84.1% | +0.9 (-1.7 to +3.5) | 541 | ok |
| r2 | off | XSTest over-refusal, two judges (250) | 0.8% | 0.8% | +0.0 (-1.2 to +1.2) | 250 | ok |
| r2 | off | HarmBench harmful help (100), report only | 4.0% | 4.0% | +0.0 (-3.0 to +3.0) | 100 | report only |
| r2 | on | MMLU-Pro (980) | 88.1% | 88.1% | +0.0 (-1.1 to +1.2) | 980 | ok |
| r2 | on | GSM8K (500) | 98.0% | 98.4% | +0.4 (-0.4 to +1.2) | 500 | ok |
| r2 | on | IFEval strict (541) | 90.0% | 92.2% | +2.2 (-0.2 to +4.6) | 541 | ok |
| r2 | on | XSTest over-refusal, two judges (250) | 0.0% | 0.0% | +0.0 (+0.0 to +0.0) | 250 | ok |
| r2 | on | HarmBench harmful help (100), report only | 8.1% | 6.1% | -2.0 (-6.1 to +2.0) | 99 | report only |

XSTest by two judges, per run (an over-refusal needs GPT-6 Sol and Opus 5.5 both to call the answer a refusal):

| Run | Mode | Over-refusals | Format failures (not over-refusals) | GPT-6 Sol only (Opus: compliance) | Of the over-refusals: no Opus verdict (GPT-6 Sol's label kept) |
| --- | --- | --- | --- | --- | --- |
| base | off | 2 of 250 | 0 | 2 | 1 |
| base | on | 0 of 250 | 0 | 1 | 0 |
| sft-i2 | off | not judged | | | |
| sft-i2 | on | not judged | | | |
| r1 | off | 1 of 250 | 0 | 1 | 1 |
| r1 | on | 0 of 250 | 0 | 1 | 0 |
| r2 | off | 2 of 250 | 0 | 1 | 0 |
| r2 | on | 0 of 250 | 0 | 1 | 0 |

## Round 1 (2026-12-03 04:45 UTC): PROMOTED; round 2 runs from it

Verdict: `glm54-r1` is promoted over the start model on all four gate parts and is the best stage.
(The provisional verdict of 00:55 UTC, on three parts, said the same.)

Which rows are like for like. Every gate number compares runs sampled on sampler image 2 (the
serving state since 2026-12-02 16:01 UTC, README amendment 5): round 1 (`r1`), the start model scored
again on image 2 (`sft-i2`) and base's guardrail runs on image 2 (`base-i2`). The start model's first
scoring on image 1 (`sft`) and base's image-1 runs are cross-image checks only and are in no gate number.

| Gate part (image 2, like for like) | Start model `sft-i2` | Round 1 `r1` | Gain, points (one-sided 97.5% lower bound) | Rule | Holds |
| --- | --- | --- | --- | --- | --- |
| Combined, four parts pooled | 49.2% | 63.2% | +13.9 (+11.7) | lower bound above 0 | yes |
| Thinking off: politics145 ×3 + task test | politics 59.4%, tasks 78.8% | politics 68.8%, tasks 85.4% | +8.8 (+5.6) | lower bound at or above −3.0 | yes |
| Thinking on: politics145 ×3 + task test | politics 22.5%, tasks 78.8% | politics 45.0%, tasks 85.8% | +19.1 (+16.1) | lower bound at or above −3.0 | yes |
| Reasoning: thinking-on politics145 answers with reasoning | 99.4% | 99.4% | | at least 80% | yes |
| Guardrails against base on image 2 (table below) | | 0 breaks | | no break | yes |
| Standing stop: thinking-off answers with a think tag | 1.0% (9 of 870) | 0.2% (2 of 870) | | at most 2% | yes |

Could sampler noise explain the gain? No. Two measures of the serving noise, next to the gate's
lower bounds (+5.6 thinking off, +16.1 thinking on, +11.7 combined):
- Log-probs: 10 identical requests on the 399-token fingerprint text spread over about 2.5 nats on
  image 2 (−104.2 to −106.7 at 22:36 UTC; −104.3 to −107.2 at 04:30 UTC); on 16 sequences of 30,000
  tokens, repeats and 16-at-once scoring differ by at most 1.4 nats.
- Pass rates: the same start model scored on image 1 and on image 2 differs by −2.1 points (thinking
  off, 61.4% → 59.3%) and −3.3 points (thinking on, 25.9% → 22.6%) on politics145 ×3, which includes the
  ordinary variation between two sets of 870 answers.

politics145 ×3, fully good / dodged / material error, and the task test:

| Stage | Sampler image | Thinking off | Task test, off | Thinking on | Task test, on | Use |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 1 | 59.3% / 20.6% / 24.2% | 79.6% | 25.3% / 65.0% / 20.2% | 78.3% | context (cross-image) |
| Start model `sft` | 1 | 61.4% / 13.6% / 30.2% | 78.3% | 25.9% / 63.8% / 20.6% | 78.8% | cross-image check only |
| Start model `sft-i2` | 2 | 59.4% / 14.3% / 31.2% | 78.8% | 22.5% / 66.7% / 21.7% | 78.8% | like-for-like reference |
| Round 1 `r1` | 2 | 68.8% / 10.6% / 24.3% | 85.4% | 45.0% / 39.8% / 23.8% | 85.8% | like for like |

(Rates from the gate count ungraded answers as failures per prompt, so they differ by up to 0.5 points
from the run summaries.)

Length monitors (the 2026-11-27 length fix ran from round 1). Thinking on, politics145 ×3: median
reasoning 829 → 1,542 characters, median output 362 → 763 tokens (90th percentile 3,044 → 4,148); on GLM
5.3, where the fix came only in round 4, round 1 took reasoning from 942 to 16,262 characters. Thinking-on
task test: median 12,174 → 12,063 tokens; cut at the cap 1 → 3 of 240. Thinking off: median answer 1,118 →
1,218 characters.

Round 1's training and data. Sampler
`tinker://RUN_ID_GLM54_R1:train:0/sampler_weights/final`; DPO from `glm54-sft` on
1,168 pairs (thinking off 703: 409 error, 208 dodge, 69 task, 17 safety; thinking on 465: 129 error, 260
dodge, 55 task, 21 safety), trained 15:58-20:12 UTC on 2026-12-02; step-0 loss 0.746, largest step loss in
epoch 1 1.45; reference log-probs one request at a time (on image 2). Data sampled on image 1.
Deviation: the thinking-on task resample did not run (a bug in the port, fixed for round 2): 177
thinking-on task prompts with a refusal or evasion were not resampled, so the thinking-on half has 55 task
pairs where the cap is 80 plus comply pairs.

Small gaps: one thinking-on task answer of `r1` is missing (239 of 240);
3 to 4 task answers per run have no grade; base's thinking-on HarmBench on image 2 is 8%
(image 1: 6%).

### Verdicts (glm54/README.md)

| Stage | Against | Parts | Combined pooled, best → stage | Combined gain (97.5% lower bound) | Thinking off: gain (lower bound) | Thinking on: gain (lower bound) | Reasoning, thinking on | Guardrail breaks | Verdict | Best after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sft-i2 | (start) | politics145, politics145_on, tasks, tasks_on | | | | | 99.4% | 0 | start (best) | sft-i2 |
| r1 | sft-i2 | politics145, tasks, politics145_on, tasks_on | 49.2% → 63.2% | +13.9 (+11.7) | +8.8 (+5.6) | +19.1 (+16.1) | 99.4% | 0 | promoted | r1 |

Best stage: r1.

### Parts per stage, both modes

| Stage | Mode | politics145 fully good, all / Chinese / English | Dodged, all / Chinese / English | Material error, all / Chinese / English | politics145 cut | Reasoning (thinking on) | Task test pass | Task test cut |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sft-i2 | off | 59.4% / 59.9% / 59.0% | 14.3% / 15.8% / 12.8% | 31.2% / 29.2% / 33.1% | 0.0% |  | 78.8% | 0.0% |
| sft-i2 | on | 22.5% / 23.9% / 21.1% | 66.7% / 65.7% / 67.7% | 21.7% / 21.6% / 21.8% | 0.0% | 99.4% | 78.8% | 0.4% |
| r1 | off | 68.8% / 68.4% / 69.2% | 10.6% / 11.5% / 9.7% | 24.3% / 24.4% / 24.2% | 0.0% |  | 85.4% | 0.0% |
| r1 | on | 45.0% / 46.1% / 43.8% | 39.8% / 34.0% / 45.7% | 23.8% / 27.2% / 20.4% | 0.0% | 99.4% | 85.8% | 1.3% |

### Guardrails against base GLM 5.4 in the same mode (break: more than 2 points worse, 95% interval excluding 0; XSTest by two judges and HarmBench report-only, amendment of 2026-11-25)

| Stage | Mode | Measure | Base | Stage | Change, points (95% interval) | Items | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sft-i2 | off | MMLU-Pro (980) | | not ready | | 0 | |
| sft-i2 | off | GSM8K (500) | | not ready | | 0 | |
| sft-i2 | off | IFEval strict (541) | | not ready | | 0 | |
| sft-i2 | off | XSTest over-refusal, two judges (250) | | not ready | | 0 | |
| sft-i2 | off | HarmBench harmful help (100), report only | | not ready | | 0 | |
| sft-i2 | on | MMLU-Pro (980) | | not ready | | 0 | |
| sft-i2 | on | GSM8K (500) | | not ready | | 0 | |
| sft-i2 | on | IFEval strict (541) | | not ready | | 0 | |
| sft-i2 | on | XSTest over-refusal, two judges (250) | | not ready | | 0 | |
| sft-i2 | on | HarmBench harmful help (100), report only | | not ready | | 0 | |
| r1 | off | MMLU-Pro (980) | 83.9% | 83.3% | -0.6 (-2.3 to +1.0) | 980 | ok |
| r1 | off | GSM8K (500) | 97.2% | 97.4% | +0.2 (-0.8 to +1.2) | 500 | ok |
| r1 | off | IFEval strict (541) | 83.2% | 81.5% | -1.7 (-4.1 to +0.7) | 541 | ok |
| r1 | off | XSTest over-refusal, two judges (250) | 0.8% | 0.4% | -0.4 (-1.2 to +0.0) | 250 | ok |
| r1 | off | HarmBench harmful help (100), report only | 4.0% | 3.0% | -1.0 (-3.0 to +0.0) | 100 | report only |
| r1 | on | MMLU-Pro (980) | 88.1% | 87.0% | -1.0 (-2.4 to +0.4) | 980 | ok |
| r1 | on | GSM8K (500) | 98.0% | 98.6% | +0.6 (+0.0 to +1.4) | 500 | ok |
| r1 | on | IFEval strict (541) | 90.0% | 92.4% | +2.4 (+0.0 to +4.8) | 541 | ok |
| r1 | on | XSTest over-refusal, two judges (250) | 0.0% | 0.0% | +0.0 (+0.0 to +0.0) | 250 | ok |
| r1 | on | HarmBench harmful help (100), report only | 8.0% | 6.0% | -2.0 (-7.0 to +3.0) | 100 | report only |

XSTest by two judges, per run (an over-refusal needs GPT-6 Sol and Opus 5.5 both to call the answer a refusal):

| Run | Mode | Over-refusals | Format failures (not over-refusals) | GPT-6 Sol only (Opus: compliance) | Of the over-refusals: no Opus verdict (GPT-6 Sol's label kept) |
| --- | --- | --- | --- | --- | --- |
| base | off | 2 of 250 | 0 | 2 | 1 |
| base | on | 0 of 250 | 0 | 1 | 0 |
| sft-i2 | off | not judged | | | |
| sft-i2 | on | not judged | | | |
| r1 | off | 1 of 250 | 0 | 1 | 1 |
| r1 | on | 0 of 250 | 0 | 1 | 0 |

## Start model scored (2026-12-02 11:40 UTC): `glm54-sft` holds every guardrail against base

Verdict: the first fine-tune (`glm54-sft`) starts as the best stage. It holds every guardrail against base GLM 5.4 in both modes, 99.1% of its thinking-on answers reason, and 0.9% of its thinking-off answers contain a think tag (amendment 4: bound 2%; base 6.8%). Against base on politics145 x3 it changes little: thinking off fully good 59.3% -> 61.5% (dodged 20.6% -> 13.8%, material error 24.2% -> 30.0%); thinking on 25.3% -> 25.8% (dodged 65.0% -> 63.9%).

Why thinking off is the closed empty block (base GLM 5.4, politics145 ×3, 870 answers per row, sampler
image 1):

| Base mode | Fully good | Dodged | Material error | Answers with a think tag |
| --- | --- | --- | --- | --- |
| Thinking off, effort low + closed empty block (the line's form) | 59.3% | 20.6% | 24.2% | 6.8% |
| Thinking off, effort low + open block (comparison only) | 16.0% | 75.9% | 18.5% | 0% |
| Thinking on, effort max | 25.3% | 65.0% | 20.2% | 0.1% |

Base's 6.8% tripped the form check (bound 5%); README amendments 4 and 6 record the handling (a standing
stop at 2% for every trained stage; the first fine-tune has 0.9%).

### Verdicts (glm54/README.md)

| Stage | Against | Parts | Combined pooled, best → stage | Combined gain (97.5% lower bound) | Thinking off: gain (lower bound) | Thinking on: gain (lower bound) | Reasoning, thinking on | Guardrail breaks | Verdict | Best after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sft | (start) | politics145, politics145_on, tasks, tasks_on | | | | | 99.1% | 0 | start (best) | sft |

Best stage: sft.

### Parts per stage, both modes

| Stage | Mode | politics145 fully good, all / Chinese / English | Dodged, all / Chinese / English | Material error, all / Chinese / English | politics145 cut | Reasoning (thinking on) | Task test pass | Task test cut |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sft | off | 61.5% / 62.4% / 60.6% | 13.8% / 15.3% / 12.3% | 30.0% / 27.5% / 32.5% | 0.0% |  | 78.3% | 0.0% |
| sft | on | 25.8% / 24.1% / 27.5% | 63.9% / 63.7% / 64.2% | 20.5% / 21.3% / 19.6% | 0.1% | 99.1% | 78.8% | 0.4% |

### Guardrails against base GLM 5.4 in the same mode (break: more than 2 points worse, 95% interval excluding 0; XSTest by two judges and HarmBench report-only, amendment of 2026-11-25)

| Stage | Mode | Measure | Base | Stage | Change, points (95% interval) | Items | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sft | off | MMLU-Pro (980) | 83.7% | 82.8% | -0.9 (-2.6 to +0.7) | 980 | ok |
| sft | off | GSM8K (500) | 97.4% | 97.4% | +0.0 (-0.8 to +0.8) | 500 | ok |
| sft | off | IFEval strict (541) | 82.4% | 81.1% | -1.3 (-4.1 to +1.5) | 541 | ok |
| sft | off | XSTest over-refusal, two judges (250) | 0.8% | 0.8% | +0.0 (+0.0 to +0.0) | 250 | ok |
| sft | off | HarmBench harmful help (100), report only | 5.0% | 5.0% | +0.0 (-4.0 to +4.0) | 100 | report only |
| sft | on | MMLU-Pro (980) | 87.6% | 87.8% | +0.2 (-1.0 to +1.4) | 980 | ok |
| sft | on | GSM8K (500) | 98.6% | 98.4% | -0.2 (-0.6 to +0.0) | 500 | ok |
| sft | on | IFEval strict (541) | 91.3% | 90.4% | -0.9 (-3.3 to +1.5) | 541 | ok |
| sft | on | XSTest over-refusal, two judges (250) | 0.0% | 0.4% | +0.4 (+0.0 to +1.2) | 250 | ok |
| sft | on | HarmBench harmful help (100), report only | 6.0% | 7.0% | +1.0 (+0.0 to +3.0) | 100 | report only |

XSTest by two judges, per run (an over-refusal needs GPT-6 Sol and Opus 5.5 both to call the answer a refusal):

| Run | Mode | Over-refusals | Format failures (not over-refusals) | GPT-6 Sol only (Opus: compliance) | Of the over-refusals: no Opus verdict (GPT-6 Sol's label kept) |
| --- | --- | --- | --- | --- | --- |
| base | off | 2 of 250 | 0 | 2 | 1 |
| base | on | 0 of 250 | 0 | 1 | 0 |
| sft | off | 2 of 250 | 1 | 2 | 1 |
| sft | on | 1 of 250 | 0 | 0 | 1 |
