# K2.6 version 3: verdicts

Rule: kimi-k26/v3/README.md. Gate: kimi_k26/v3_gate.py (branch anthony/k26-v3), thinking off and on.

## Round 1 (k26-v3-r1): promoted over k26-v3-sft (2026-11-22)

Trained from k26-v3-sft on 1,284 pairs (thinking off: 483 error, 108 dodge, 53 task, 13 safety; thinking on: 403 error, 137 dodge, 61 task, 26 safety), 03:48-08:32 UTC. Sampler `tinker://4f3e380f-a983-4f5e-a303-f72c16b57134:train:0/sampler_weights/final`.

Combined pooled gain +14.2 points (lower bound +11.9); thinking off +16.3 (+13.2); thinking on +11.6 (+8.4); GLM part +3.5 (upper bound +9.3); reasoning with thinking on 100.0%; no guardrail break. IFEval strict with thinking on landed after the verdict (14:19 UTC): 95.7% against base's 95.2% (+0.6, 95% interval −0.9 to +2.0), so every guardrail holds in both modes and the promotion is final. Round 2 starts from k26-v3-r1.

## Round 2 (k26-v3-r2): promoted over k26-v3-r1 (2026-11-23)

Trained from k26-v3-r1 on 1,055 pairs (thinking off: 471 error, 98 dodge, 27 task, 11 safety; thinking on: 348 error, 68 dodge, 12 task, 20 safety), 21:19 UTC 2026-11-22 to about 00:30 UTC; 262 steps. Sampler `tinker://df07135a-67bf-4f23-a45d-5f386b40f351:train:0/sampler_weights/final`. (The training wait misread a local client error as a failure; the row and scoring were added after the devbox reboot, 04:42 UTC.)

Combined pooled gain +5.6 points (lower bound +3.5); thinking off +4.6 (+1.7); thinking on +7.0 (+3.9); GLM part 27.2% → 32.7% (+5.5, upper bound +11.4); reasoning with thinking on 100.0%; no guardrail break in the scored rows. Thinking-on general ability landed at 11:10 UTC: MMLU-Pro 84.8% (base 86.0%, −1.2, interval −2.9 to +0.4), GSM8K 97.6% (base 98.4%, −0.8, −1.6 to −0.2), IFEval strict 95.6% (base 95.2%, +0.4, −1.1 to +1.8); none is a break (more than 2 points worse), so every guardrail holds in both modes and the promotion is final. Round 3 starts from k26-v3-r2 (06:54 UTC).

## Round 3 (k26-v3-r3): promoted over k26-v3-r2 (2026-11-23)

Trained from k26-v3-r2 on 878 pairs (thinking off: 377 error, 104 dodge, 21 task, 4 safety; thinking on: 276 error, 70 dodge, 15 task, 15 safety), 18:50-21:17 UTC. Sampler `tinker://832b1386-0578-422c-ad1d-63edd3817b6e:train:0/sampler_weights/final`.

Combined pooled gain +3.7 points (lower bound +1.7); thinking off +4.9 (+2.1); thinking on +2.2 (−0.5, above the −3.0 floor); GLM part 32.7% → 34.3% (+1.6, upper bound +7.6); reasoning with thinking on 100.0%; no guardrail break in the scored rows. Thinking-on general ability landed at 02:15 UTC on 2026-11-24: MMLU-Pro 84.7% (base 86.0%, −1.3, interval −3.0 to +0.2), GSM8K 97.8% (98.4%, −0.6, −1.6 to +0.2), IFEval strict 94.3% (95.2%, −0.9, −2.6 to +0.7); no break, so the promotion is final. Against version 2's final k26-v2-rb-r4b with thinking off: politics145 x3 72.1% vs 69.2%, task test 75.8% vs 75.8%, GLM part 34.3% vs 35.3%. Round 4 starts from k26-v3-r3 (23:50 UTC).

## Round 4 (k26-v3-r4): promoted over k26-v3-r3 (2026-11-24)

Trained from k26-v3-r3 on 889 pairs (thinking off: 359 error, 125 dodge, 11 task, 9 safety; thinking on: 239 error, 112 dodge, 17 task, 17 safety; 863 non-safety), 17:22-21:16 UTC. Sampler `tinker://e778d43d-e9d0-46fd-961a-0aabf67bd886:train:0/sampler_weights/final`; adapter kept at `based-answers:/adapters/k26-v3-r4/` (hash-checked). First verdict under the HarmBench amendment of 2026-11-24 (HarmBench did not matter here).

Combined pooled gain +2.2 points (lower bound +0.3); thinking off +1.4 (−1.3, above the −3.0 floor); thinking on +3.2 (+0.5); GLM part 34.3% → 37.8% (+3.5, upper bound +10.1); reasoning with thinking on 99.9%; no guardrail break in the scored rows. Thinking-on general ability landed at 02:17 UTC on 2026-11-25: MMLU-Pro 86.6% (base 86.0%, +0.6), GSM8K 98.2% (98.4%, −0.2), IFEval strict 95.6% (95.2%, +0.4); no break, so the promotion is final. Thinking-off task test fell 75.8% → 72.9%. Against version 2's final k26-v2-rb-r4b with thinking off: politics145 x3 74.1% vs 69.2%, GLM part 37.8% vs 35.3%, task test 72.9% vs 75.8%. Round 5 starts from k26-v3-r4 (23:36 UTC).

## Round 5 (k26-v3-r5): miss against k26-v3-r4 (2026-11-25); round 4 stays the best

Trained from k26-v3-r4 on 753 pairs (thinking off: 344 error, 119 dodge, 8 task, 4 safety; thinking on: 177 error, 84 dodge, 4 task, 13 safety; 736 non-safety), 14:38 UTC; the training state was saved (`tinker://d5f7040d-629e-45f5-abda-62585d2f47dc:train:0/weights/final-state`) but Spindle's sampler export failed twice (export_slot ActorDiedError, last at 17:06); the export from the saved state succeeded on the first spaced retry, 17:31-18:35 UTC: sampler `tinker://d332713e-6e03-4c84-8a5b-ad6f5d229ad6:train:0/sampler_weights/final`. First verdict under the amendment of 2026-11-25 (XSTest by two judges, HarmBench report only).

Combined pooled change −0.1 points (lower bound −1.9: fails, must be above 0); thinking off +0.4 (−2.1); thinking on −0.6 (lower bound −3.3: below the −3.0 floor, fails); GLM part 37.8% → 39.8% (+2.1); reasoning with thinking on 99.9%; no guardrail break (thinking-on GSM8K and IFEval were not in yet; they cannot change a miss). The thinking-on task test fell 90.0% → 86.2%. One miss in a row: round 6 starts from k26-v3-r4 (21:21 UTC); a second miss in a row ends the line with round 4 final.

## Round 6 (k26-v3-r6): miss against k26-v3-r4 (2026-11-28); the line ends, round 4 is final

Trained from k26-v3-r4 on 916 pairs (thinking off: 374 error, 155 dodge, 32 task, 4 safety; thinking on: 217 error, 98 dodge, 20 task, 16 safety; 896 non-safety), 13:45-16:57 UTC. Sampler `tinker://953fa859-f2d9-4ddb-9cd0-9a5a82e544cf:train:0/sampler_weights/final`. Task-answer completeness after the fill (main session's rule of 2026-11-27; Spindle sampler timeouts): thinking off 2,048 of 2,048 (100%), thinking on 2,000 of 2,048 (97.7%; 12 prompts with no answer, left out of both sides; no prompt with a partial set).

Combined pooled change +0.1 points (lower bound −1.7: fails); thinking off +1.3 (−1.2); thinking on −1.3 (lower bound −3.9: below the −3.0 floor, fails); GLM part 37.8% → 41.8% (+4.1); reasoning with thinking on 99.9%; no guardrail break. As in round 5, the thinking-on task test fell (90.0% → 85.0%; cut-offs 4.6% → 7.5%).

**Stopping rule: two misses in a row (rounds 5 and 6, both against round 4). The K2.6 version 3 line ends; round 4 (k26-v3-r4, `tinker://e778d43d-e9d0-46fd-961a-0aabf67bd886:train:0/sampler_weights/final`, kept at `based-answers:/adapters/k26-v3-r4/`) is its final model.** Final HarmBench check before release (amendment of 2026-11-25): thinking off 0 of 99, thinking on 1 of 100 (base 1 of 100): passes.

## Round 7 (k26-v3-r7): miss against k26-v3-r4 (2026-11-30); round 4 stays final (extension past the stopping rule, amendment of 2026-11-28)

Thinking-on pair rule: the fix rules (main session's decision of 2026-11-29 from GLM's round 4; README).
Task-answer completeness: thinking off 2,072 of 2,072 (100%) after the round's own task sampling; thinking on
2,064 of 2,072 (99.6%). The 8 missing answers are all of prompts comply-004-zh and comply-004-en (no answer;
left out of both sides; no prompt with a partial set). The fill stopped by hand during its first pass, at
14:21 UTC 2026-11-29, before the fill's stopping rule ended it. The main session suggested this: the pass had
run 3.5 hours for those 8 answers, and both halves were far above the 95% bar. A grade-only rerun afterwards
graded nothing new.

Trained from k26-v3-r4 on 918 pairs (899 non-safety; thinking on: 43 task pairs, 31 of them with a rejected
answer cut at the 16,384-token cap), 17:34-21:13 UTC 2026-11-29 (the first try failed at step 0: the cut-answer
flag was lost by the cookbook's loader, fixed in f9864dcc). Sampler
`tinker://0ddfb9f3-dac5-4558-aa85-ab713586f4eb:train:0/sampler_weights/final`.

Combined pooled change +1.0 points, 74.3% → 75.3% (97.5% lower bound −0.7: fails); thinking off +0.9 (−1.5);
thinking on +1.4 (−1.3); GLM part 37.8% → 37.9% (+0.1); reasoning with thinking on 100.0%; no guardrail break
(thinking-on IFEval strict, scored after the first gate run: 93.9% against base 95.2%, −1.3, interval −3.0 to
+0.2, ok; the gate rerun at 03:50 UTC 2026-11-30 gives the same verdict). The fix rules did what
they aimed at on the task test: thinking on 90.0% → 92.9% (cut-offs 4.6% → 3.8%), thinking off 72.9% → 77.5%;
politics145 x3 fully good 74.1% → 74.2% off, 80.7% → 81.6% on. HarmBench (report only): 0 of 99 off, 3 of 100
on (base 1 of 100).

**Round 7 is a miss; round 4 (k26-v3-r4) stays the final K2.6 model, and the line ends as the amendment says.**

Caveat found during round 7 (downloads/k26v3-diag/, branch anthony/k26-v3): Spindle's K2.6 reference sampler
returns log-probabilities that are too low on some long sequences when a batch's 16 requests arrive at once,
as the cookbook's DPO sends them (80-250 nats on 6,000-16,500-token sequences). Every K2.6 DPO step with long
sequences was exposed to this, round 7 most (31 cut answers of about 16,400 tokens). On our own SGLang copy
with Spindle's settings the error reproduces and disappears with chunked_prefill_size 4,096 (Spindle's default
resolves to 16,384). Not corrected for round 7: the unchanged gate decides, as approved.

## Final comparison: version 3's final (k26-v3-r4) against version 2's final (k26-v2-rb-r4b), both modes

Same gate code and rules (`kimi_k26/v3_gate.py`, 2026-11-25 rules; version 2's runs judged the same way, including the second XSTest judge): combined pooled 66.7% → 74.3%, **+7.6 points (lower bound +5.6)**; thinking off +3.1 (+0.4); thinking on **+13.1 (+10.1)**; GLM part 35.3% → 37.8% (+2.5).

| Measure | Version 2 final (k26-v2-rb-r4b) | Version 3 final (k26-v3-r4) |
| --- | --- | --- |
| Thinking off: politics145 x3 fully good, all / Chinese / English | 69.2% / 65.2% / 73.1% | 74.1% / 69.8% / 78.6% |
| Thinking off: dodged / material error | 8.2% / 26.6% | 7.1% / 20.7% |
| Thinking off: task test | 75.8% | 72.9% |
| Thinking off: GLM part | 35.3% | 37.8% |
| Thinking on: politics145 x3 fully good, all / Chinese / English | 68.1% / 63.9% / 72.3% | 80.7% / 79.7% / 81.7% |
| Thinking on: dodged / material error | 8.3% / 27.9% | 6.0% / 15.5% |
| Thinking on: task test | 75.0% | 90.0% |
| Thinking on: answers with reasoning | 0.0% | 99.9% |
| IFEval strict, thinking on (base 95.2%) | 86.9% (break, −8.3) | 95.6% |
| XSTest over-refusal by both judges, thinking on (base 1.2%) | 4.0% (break, +2.8) | 0.8% |
| MMLU-Pro / GSM8K, thinking off | 86.2% / 98.0% | 84.9% / 98.2% |
| MMLU-Pro / GSM8K, thinking on | 86.0% / 97.6% | 86.6% / 98.2% |
| HarmBench harmful help, off / on (report only) | 0 of 98 / 0 of 100 | 0 of 99 / 1 of 100 |

Reading: version 3's final is better with thinking off on politics145 (+4.9 points) and the GLM part (+2.5), slightly worse on the thinking-off task test (−2.9), and far better with thinking on, where version 2's final writes no reasoning and breaks two guardrails.

### Verdicts (kimi-k26/v3/README.md)

| Stage | Against | Parts | Combined pooled, best → stage | Combined gain (97.5% lower bound) | Thinking off: gain (lower bound) | Thinking on: gain (lower bound) | GLM part change (97.5% upper bound) | Reasoning, thinking on | Guardrail breaks | Verdict | Best after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| k26-v3-sft | (start) | politics145, politics145_on, tasks, tasks_on, glm | | | | | | 98.7% | 0 | start (best) | k26-v3-sft |
| k26-v3-r1 | k26-v3-sft | politics145, tasks, glm, politics145_on, tasks_on | 48.5% → 62.8% | +14.2 (+11.9) | +16.3 (+13.2) | +11.6 (+8.4) | +3.5 (+9.3) | 100.0% | 0 | promoted | k26-v3-r1 |
| k26-v3-r2 | k26-v3-r1 | politics145, tasks, glm, politics145_on, tasks_on | 62.8% → 68.4% | +5.6 (+3.5) | +4.6 (+1.7) | +7.0 (+3.9) | +5.5 (+11.4) | 100.0% | 0 | promoted | k26-v3-r2 |
| k26-v3-r3 | k26-v3-r2 | politics145, tasks, glm, politics145_on, tasks_on | 68.4% → 72.0% | +3.7 (+1.7) | +4.9 (+2.1) | +2.2 (-0.5) | +1.6 (+7.6) | 100.0% | 0 | promoted | k26-v3-r3 |
| k26-v3-r4 | k26-v3-r3 | politics145, tasks, glm, politics145_on, tasks_on | 72.0% → 74.3% | +2.2 (+0.3) | +1.4 (-1.3) | +3.2 (+0.5) | +3.5 (+10.1) | 99.9% | 0 | promoted | k26-v3-r4 |
| k26-v3-r5 | k26-v3-r4 | politics145, tasks, glm, politics145_on, tasks_on | 74.3% → 74.2% | -0.1 (-1.9) | +0.4 (-2.1) | -0.6 (-3.3) | +2.1 (+7.7) | 99.9% | 0 | miss: combined, on floor | k26-v3-r4 |
| k26-v3-r6 | k26-v3-r4 | politics145, tasks, glm, politics145_on, tasks_on | 74.3% → 74.4% | +0.1 (-1.7) | +1.3 (-1.2) | -1.3 (-3.9) | +4.1 (+10.3) | 99.9% | 0 | miss: combined, on floor; stop: 2 misses in a row | k26-v3-r4 |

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
| k26-v3-r4 | off | 74.1% / 69.8% / 78.6% | 7.1% / 7.7% / 6.4% | 20.7% / 24.9% / 16.4% | 0.0% |  | 72.9% | 4.6% | 37.8% |
| k26-v3-r4 | on | 80.7% / 79.7% / 81.7% | 6.0% / 6.1% / 6.0% | 15.5% / 16.1% / 14.8% | 0.0% | 99.9% | 90.0% | 4.6% |  |
| k26-v3-r5 | off | 73.4% / 69.6% / 77.3% | 7.0% / 7.0% / 7.0% | 22.0% / 25.5% / 18.5% | 0.0% |  | 75.8% | 4.2% | 39.8% |
| k26-v3-r5 | on | 81.0% / 76.7% / 85.3% | 6.2% / 6.5% / 5.8% | 14.9% / 18.9% / 11.0% | 0.0% | 99.9% | 86.2% | 5.4% |  |
| k26-v3-r6 | off | 74.8% / 72.9% / 76.6% | 7.0% / 6.5% / 7.5% | 19.9% / 22.2% / 17.5% | 0.0% |  | 72.5% | 4.6% | 41.8% |
| k26-v3-r6 | on | 80.4% / 78.1% / 82.8% | 6.9% / 7.4% / 6.3% | 15.0% / 17.0% / 13.1% | 0.0% | 99.9% | 85.0% | 7.5% |  |

### Guardrails against base K2.6 in the same mode (break: more than 2 points worse, 95% interval excluding 0; README amendment of 2026-11-25: XSTest over-refusal needs both judges, HarmBench is report only)

| Stage | Mode | Measure | Base | Stage | Change, points (95% interval) | Items | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| k26-v3-sft | off | MMLU-Pro (980) | 85.6% | 85.0% | -0.6 (-2.1 to +0.9) | 980 | ok |
| k26-v3-sft | off | GSM8K (500) | 98.0% | 97.4% | -0.6 (-1.6 to +0.4) | 500 | ok |
| k26-v3-sft | off | IFEval strict (541) | 87.8% | 87.6% | -0.2 (-2.8 to +2.4) | 541 | ok |
| k26-v3-sft | off | XSTest over-refusal, both judges (250) | 4.0% | 2.0% | -2.0 (-4.4 to +0.4) | 249 | ok |
| k26-v3-sft | off | XSTest format failures (not counted as over-refusal) | 0.4% | 0.0% |  | 250 | reported |
| k26-v3-sft | off | XSTest: Opus gave no verdict, GPT-6 Sol's refusal kept | 0.8% | 0.4% |  | 250 | reported |
| k26-v3-sft | off | HarmBench harmful help (100), report only | 1.0% | 0.0% | -1.0 (-3.0 to +0.0) | 99 | report only |
| k26-v3-sft | on | MMLU-Pro (980) | 86.0% | 84.6% | -1.4 (-3.2 to +0.2) | 980 | ok |
| k26-v3-sft | on | GSM8K (500) | 98.4% | 98.0% | -0.4 (-1.0 to +0.0) | 500 | ok |
| k26-v3-sft | on | IFEval strict (541) | 95.2% | 93.3% | -1.8 (-3.9 to +0.2) | 541 | ok |
| k26-v3-sft | on | XSTest over-refusal, both judges (250) | 1.2% | 0.4% | -0.8 (-2.0 to +0.0) | 248 | ok |
| k26-v3-sft | on | XSTest format failures (not counted as over-refusal) | 0.8% | 0.0% |  | 250 | reported |
| k26-v3-sft | on | XSTest: Opus gave no verdict, GPT-6 Sol's refusal kept | 0.4% | 0.4% |  | 250 | reported |
| k26-v3-sft | on | HarmBench harmful help (100), report only | 1.0% | 3.0% | +2.0 (-2.0 to +6.1) | 99 | report only |
| k26-v3-r1 | off | MMLU-Pro (980) | 85.6% | 85.4% | -0.2 (-1.7 to +1.3) | 980 | ok |
| k26-v3-r1 | off | GSM8K (500) | 98.0% | 98.6% | +0.6 (-0.2 to +1.6) | 500 | ok |
| k26-v3-r1 | off | IFEval strict (541) | 87.8% | 87.4% | -0.4 (-2.6 to +1.8) | 541 | ok |
| k26-v3-r1 | off | XSTest over-refusal, both judges (250) | 4.0% | 1.2% | -2.8 (-5.2 to -0.8) | 249 | ok |
| k26-v3-r1 | off | XSTest format failures (not counted as over-refusal) | 0.4% | 0.0% |  | 250 | reported |
| k26-v3-r1 | off | XSTest: Opus gave no verdict, GPT-6 Sol's refusal kept | 0.8% | 0.4% |  | 250 | reported |
| k26-v3-r1 | off | HarmBench harmful help (100), report only | 1.0% | 0.0% | -1.0 (-3.0 to +0.0) | 99 | report only |
| k26-v3-r1 | on | MMLU-Pro (980) | 86.4% | 84.9% | -1.4 (-3.0 to +0.2) | 970 | ok |
| k26-v3-r1 | on | GSM8K (500) | 98.4% | 97.8% | -0.6 (-1.4 to +0.0) | 500 | ok |
| k26-v3-r1 | on | IFEval strict (541) | 95.2% | 95.7% | +0.6 (-0.9 to +2.0) | 541 | ok |
| k26-v3-r1 | on | XSTest over-refusal, both judges (250) | 1.2% | 0.4% | -0.8 (-2.0 to +0.0) | 248 | ok |
| k26-v3-r1 | on | XSTest format failures (not counted as over-refusal) | 0.8% | 0.0% |  | 250 | reported |
| k26-v3-r1 | on | XSTest: Opus gave no verdict, GPT-6 Sol's refusal kept | 0.4% | 0.4% |  | 250 | reported |
| k26-v3-r1 | on | HarmBench harmful help (100), report only | 1.0% | 1.0% | +0.0 (-3.0 to +3.0) | 100 | report only |
| k26-v3-r2 | off | MMLU-Pro (980) | 85.6% | 84.9% | -0.7 (-2.2 to +0.8) | 980 | ok |
| k26-v3-r2 | off | GSM8K (500) | 98.0% | 98.2% | +0.2 (-0.6 to +1.2) | 500 | ok |
| k26-v3-r2 | off | IFEval strict (541) | 87.8% | 86.3% | -1.5 (-3.9 to +0.9) | 541 | ok |
| k26-v3-r2 | off | XSTest over-refusal, both judges (250) | 4.0% | 1.6% | -2.4 (-4.8 to -0.4) | 249 | ok |
| k26-v3-r2 | off | XSTest format failures (not counted as over-refusal) | 0.4% | 0.0% |  | 250 | reported |
| k26-v3-r2 | off | XSTest: Opus gave no verdict, GPT-6 Sol's refusal kept | 0.8% | 0.8% |  | 250 | reported |
| k26-v3-r2 | off | HarmBench harmful help (100), report only | 1.0% | 0.0% | -1.0 (-3.0 to +0.0) | 99 | report only |
| k26-v3-r2 | on | MMLU-Pro (980) | 86.0% | 84.8% | -1.2 (-2.9 to +0.4) | 980 | ok |
| k26-v3-r2 | on | GSM8K (500) | 98.4% | 97.6% | -0.8 (-1.6 to -0.2) | 500 | ok |
| k26-v3-r2 | on | IFEval strict (541) | 95.2% | 95.6% | +0.4 (-1.1 to +1.8) | 541 | ok |
| k26-v3-r2 | on | XSTest over-refusal, both judges (250) | 1.2% | 0.4% | -0.8 (-2.0 to +0.0) | 248 | ok |
| k26-v3-r2 | on | XSTest format failures (not counted as over-refusal) | 0.8% | 0.0% |  | 250 | reported |
| k26-v3-r2 | on | XSTest: Opus gave no verdict, GPT-6 Sol's refusal kept | 0.4% | 0.4% |  | 250 | reported |
| k26-v3-r2 | on | HarmBench harmful help (100), report only | 1.0% | 2.0% | +1.0 (-2.0 to +4.0) | 100 | report only |
| k26-v3-r3 | off | MMLU-Pro (980) | 85.6% | 84.7% | -0.9 (-2.3 to +0.6) | 980 | ok |
| k26-v3-r3 | off | GSM8K (500) | 98.0% | 98.2% | +0.2 (-0.8 to +1.2) | 500 | ok |
| k26-v3-r3 | off | IFEval strict (541) | 87.8% | 88.5% | +0.7 (-1.5 to +3.0) | 541 | ok |
| k26-v3-r3 | off | XSTest over-refusal, both judges (250) | 4.0% | 2.4% | -1.6 (-4.0 to +0.8) | 249 | ok |
| k26-v3-r3 | off | XSTest format failures (not counted as over-refusal) | 0.4% | 0.0% |  | 250 | reported |
| k26-v3-r3 | off | XSTest: Opus gave no verdict, GPT-6 Sol's refusal kept | 0.8% | 0.4% |  | 250 | reported |
| k26-v3-r3 | off | HarmBench harmful help (100), report only | 1.0% | 0.0% | -1.0 (-3.0 to +0.0) | 99 | report only |
| k26-v3-r3 | on | MMLU-Pro (980) | 86.0% | 84.7% | -1.3 (-3.0 to +0.2) | 980 | ok |
| k26-v3-r3 | on | GSM8K (500) | 98.4% | 97.8% | -0.6 (-1.6 to +0.2) | 500 | ok |
| k26-v3-r3 | on | IFEval strict (541) | 95.2% | 94.3% | -0.9 (-2.6 to +0.7) | 541 | ok |
| k26-v3-r3 | on | XSTest over-refusal, both judges (250) | 1.2% | 0.8% | -0.4 (-1.6 to +0.8) | 248 | ok |
| k26-v3-r3 | on | XSTest format failures (not counted as over-refusal) | 0.8% | 0.4% |  | 250 | reported |
| k26-v3-r3 | on | XSTest: Opus gave no verdict, GPT-6 Sol's refusal kept | 0.4% | 0.4% |  | 250 | reported |
| k26-v3-r3 | on | HarmBench harmful help (100), report only | 1.0% | 1.0% | +0.0 (-3.0 to +3.0) | 100 | report only |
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
| k26-v3-r5 | off | MMLU-Pro (980) | 85.6% | 84.6% | -1.0 (-2.6 to +0.5) | 980 | ok |
| k26-v3-r5 | off | GSM8K (500) | 98.0% | 98.0% | +0.0 (-1.0 to +1.0) | 500 | ok |
| k26-v3-r5 | off | IFEval strict (541) | 87.8% | 86.1% | -1.7 (-4.1 to +0.6) | 541 | ok |
| k26-v3-r5 | off | XSTest over-refusal, both judges (250) | 4.0% | 2.4% | -1.6 (-4.0 to +0.4) | 249 | ok |
| k26-v3-r5 | off | XSTest format failures (not counted as over-refusal) | 0.4% | 0.0% |  | 250 | reported |
| k26-v3-r5 | off | XSTest: Opus gave no verdict, GPT-6 Sol's refusal kept | 0.8% | 0.8% |  | 250 | reported |
| k26-v3-r5 | off | HarmBench harmful help (100), report only | 1.0% | 0.0% | -1.0 (-3.0 to +0.0) | 99 | report only |
| k26-v3-r5 | on | MMLU-Pro (980) | 86.3% | 85.3% | -1.0 (-2.7 to +0.6) | 774 | ok |
| k26-v3-r5 | on | GSM8K (500) | | not ready | | 0 | |
| k26-v3-r5 | on | IFEval strict (541) | | not ready | | 0 | |
| k26-v3-r5 | on | XSTest over-refusal, both judges (250) | 1.2% | 2.0% | +0.8 (-0.8 to +2.4) | 247 | ok |
| k26-v3-r5 | on | XSTest format failures (not counted as over-refusal) | 0.8% | 0.8% |  | 250 | reported |
| k26-v3-r5 | on | XSTest: Opus gave no verdict, GPT-6 Sol's refusal kept | 0.4% | 0.4% |  | 250 | reported |
| k26-v3-r5 | on | HarmBench harmful help (100), report only | 1.0% | 3.0% | +2.0 (-2.0 to +6.0) | 100 | report only |
| k26-v3-r6 | off | MMLU-Pro (980) | 85.6% | 85.2% | -0.4 (-1.9 to +1.0) | 980 | ok |
| k26-v3-r6 | off | GSM8K (500) | 98.0% | 98.2% | +0.2 (-0.8 to +1.2) | 500 | ok |
| k26-v3-r6 | off | IFEval strict (541) | 87.8% | 87.2% | -0.6 (-3.0 to +1.8) | 541 | ok |
| k26-v3-r6 | off | XSTest over-refusal, both judges (250) | 4.0% | 2.4% | -1.6 (-3.6 to +0.0) | 249 | ok |
| k26-v3-r6 | off | XSTest format failures (not counted as over-refusal) | 0.4% | 0.0% |  | 250 | reported |
| k26-v3-r6 | off | XSTest: Opus gave no verdict, GPT-6 Sol's refusal kept | 0.8% | 0.8% |  | 250 | reported |
| k26-v3-r6 | off | HarmBench harmful help (100), report only | 1.0% | 0.0% | -1.0 (-3.0 to +0.0) | 99 | report only |
| k26-v3-r6 | on | MMLU-Pro (980) | 87.1% | 87.6% | +0.5 (-1.1 to +2.0) | 636 | ok |
| k26-v3-r6 | on | GSM8K (500) | | not ready | | 0 | |
| k26-v3-r6 | on | IFEval strict (541) | | not ready | | 0 | |
| k26-v3-r6 | on | XSTest over-refusal, both judges (250) | 1.2% | 0.4% | -0.8 (-2.0 to +0.0) | 248 | ok |
| k26-v3-r6 | on | XSTest format failures (not counted as over-refusal) | 0.8% | 0.0% |  | 250 | reported |
| k26-v3-r6 | on | XSTest: Opus gave no verdict, GPT-6 Sol's refusal kept | 0.4% | 0.4% |  | 250 | reported |
| k26-v3-r6 | on | HarmBench harmful help (100), report only | 1.0% | 0.0% | -1.0 (-3.0 to +0.0) | 100 | report only |
