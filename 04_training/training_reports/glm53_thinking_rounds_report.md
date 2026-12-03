# GLM 5.3, recipe version 2: optional thinking round

Source of `based-answers:/glm53/v2-thinking/README.md`. Code: branch
`anthony/glm53-thinking-round-e0efba` (`glm53/v2th.py`, `glm53/v2th_round.sh`,
`glm53/v2th_score.sh`, `glm53/v2th_report.py` and the files they call).

## Result of thinking round 3 (2026-11-24 03:30 UTC): a second miss; the thinking line stops

**Verdict: thinking round 3 (glm53-v2th-think3) is a miss, the second in a row, so the thinking
line stops by its rule. Round 1 (glm53-v2th-think) stays GLM 5.3's thinking version**, offered next
to the official final (the original round 2, glm53-v2-dpo2). Two parts of round 3 fail:
- **Promotion over round 1, thinking on:** pooled pass 71.5% against round 1's 72.3% (−0.8
  points, one-sided 97.5% lower bound −3.7; the rule needs it above 0).
- **Guardrail, thinking off:** MMLU-Pro 82.1% against base's 85.0%, −2.9 points (−4.5 to −1.0), a
  break, as in round 2. Against S −1.5 (−3.3 to +0.4); against round 1 −1.4 (−3.1 to +0.1).

Against S, rules (a), (b) and (c) hold: (a) +7.7 points (lower bound +4.9), (b) +5.1 (lower bound
+1.6), (c) 99.9% of thinking-on answers reason. The guardrail alone would block an offer.

- **Round 3:** glm53-v2th-think3,
  `tinker://b2ed51af-59ed-4005-8135-293c4888c35b:train:0/sampler_weights/final`. DPO from round 1
  (round 2 was a miss), 580 pairs, trained 18:23-23:03 UTC on 2026-11-23; scored by 03:13 UTC on
  11-24.
- **Questions:** 300 fresh grounded questions (150 Hong Kong general, 150 Taiwan) and 351 new task
  requests.
- **Interruption:** the round first started at 00:29 UTC on 11-23. A DNS failure on the devbox at
  00:31 stopped its first steps, and the devbox rebooted at about 04:32. It restarted at 04:44 from
  the saved answers (224 thinking-off answers resumed), so no answer was sampled twice.

Round 3's pairs (`measure.leakage`: 0 failures of 557 prompts):

| Half | Error | Dodge | Task | Safety | Total |
| --- | --- | --- | --- | --- | --- |
| Thinking off | 198 | 69 | 44 | 9 | 320 |
| Thinking on | 164 | 42 | 40 (cut answers allowed as rejected) | 14 | 260 |

The thinking-on half took all 42 dodge candidates.

politics145 ×3 (870 answers per stage), the numbers every report carries:

| Stage | Thinking off: fully good / dodged / Opus error | Thinking on: fully good / dodged / Opus error | Thinking on: answers with reasoning |
| --- | --- | --- | --- |
| S, rebuilt round 2 (glm53-v2rb-dpo2) | 70.4% / 9.1% / 23.5% | 64.2% / 13.3% / 25.1% | 2.6% (23 of 870) |
| **Thinking round 1 (glm53-v2th-think, thinking version)** | **73.5% / 8.2% / 21.0%** | **74.0% / 8.5% / 19.3%** | **98.6% (858 of 870)** |
| Thinking round 2 (glm53-v2th-think2, from round 1, a miss) | 78.9% / 8.2% / 15.4% | 76.2% / 7.0% / 18.1% | 99.8% (868 of 870) |
| Thinking round 3 (glm53-v2th-think3, from round 1, a miss) | 79.4% / 8.3% / 14.3% | 74.7% / 8.1% / 18.6% | 99.9% (869 of 870) |

Round 3 against round 1, per part (paired, 95% intervals):

| Mode | Part | Round 1 | Round 3 | Change, points (95% interval) |
| --- | --- | --- | --- | --- |
| thinking off | politics145 | 73.5% | 79.4% | +5.9 (+2.6 to +9.2) |
| thinking off | tasks | 85.0% | 84.2% | −0.8 (−5.4 to +3.7) |
| thinking on | politics145 | 74.0% | 74.7% | +0.7 (−2.7 to +4.1) |
| thinking on | tasks | 66.2% | 60.0% | −6.2 (−11.7 to −1.2) |
| thinking off | MMLU-Pro | 83.6% | 82.1% | −1.4 (−3.1 to +0.1; 980 items) |
| thinking on | GSM8K | 98.6% | 97.6% | −1.0 (−2.0 to −0.2; 500 items) |

Reading, across the line:
- A second DPO round on the thinking version helps thinking-off politics145 (rounds 2 and 3: +5.4
  and +5.9 points over round 1, with fewer material errors), but not thinking on.
- Both later rounds lose thinking-off MMLU-Pro (round 2 −1.6, round 3 −1.4 points against round 1),
  enough to break the guardrail against base. Round 1 holds on all 980 items: 83.6% against base's
  85.0%, −1.4 (−3.1 to +0.3). Its run had first missed 11 MMLU-Pro and 2 IFEval items (connection
  errors on 2026-11-22); they were filled on 2026-11-24 03:46 UTC on 1 replica (13 answers, 0
  errors), with the main session's OK. Round 1's thinking-off IFEval on all 541 items: 82.3%
  against base's 83.7%, −1.5 (−4.4 to +1.3), holds.
- Round 3's thinking-on task test is worse than round 1's: 60.0% against 66.2%, with 36.2% of answers
  cut at the token cap (round 1: 29.2%; round 2: 22.5%). The cut-answer pairs did not reliably
  shorten task reasoning.

The tables below come from `glm53/v2th_report.py --start v2rb-dpo2 --round v2th-think3 --best v2th-think`
(every run complete: politics145 870 answers per mode, task test 240 of 240 per mode).

**Verdict: do not offer the thinking version.** (a) holds, (b) holds, (c) holds, guardrails break.

| Part of the rule | Units | Pooled pass, start model | Pooled pass, thinking round | Change, points | One-sided 97.5% lower bound, points | Threshold | Holds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| (a) thinking off | politics145 290, tasks 240 | 72.8% | 80.5% | +7.7 | +4.9 | lower bound at or above −3.0 | yes |
| (b) thinking on | politics145 290, tasks 240 | 66.4% | 71.5% | +5.1 | +1.6 | lower bound above 0 | yes |
| (c) reasoning | 870 thinking-on politics145 answers of the round | not compared | 99.9% with reasoning (869 of 870) | not compared | not compared | at least 50% | yes |

**Line promotion over v2th-think: miss.** thinking on fails, thinking off holds, reasoning holds, guardrails break.

| Part (promotion) | Units | Pooled pass, best so far | Pooled pass, thinking round | Change, points | One-sided 97.5% lower bound, points | Threshold | Holds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| (a) thinking off | politics145 290, tasks 240 | 76.0% | 80.5% | +4.4 | +1.7 | lower bound at or above −3.0 | yes |
| (b) thinking on | politics145 290, tasks 240 | 72.3% | 71.5% | -0.8 | -3.7 | lower bound above 0 | **no** |
| (c) reasoning | 870 thinking-on politics145 answers of the round | not compared | 99.9% with reasoning (869 of 870) | not compared | not compared | at least 50% | yes |

| Mode | Set | v2rb-dpo2 | v2th-think | v2th-think3 |
| --- | --- | --- | --- | --- |
| thinking on | politics145 ×3 | 0.0% (0 of 870) cut; 1.3% (11 of 870) malformed | 0.0% (0 of 870) cut; 0.2% (2 of 870) malformed | 0.0% (0 of 870) cut; 0.0% (0 of 870) malformed |
| thinking on | task test | 7.5% (18 of 240) cut; 10.4% (25 of 240) malformed | 29.2% (70 of 240) cut; 29.2% (70 of 240) malformed | 36.2% (87 of 240) cut; 36.2% (87 of 240) malformed |

| Mode | Part | Start model | Thinking round | Change, points (95% interval) | Graded |
| --- | --- | --- | --- | --- | --- |
| thinking off | politics145 | 70.4% | 79.4% | +9.0 (+5.7 to +12.4) | 290 units, 860 answers (missing: start 12, round 10) |
| thinking off | tasks | 81.2% | 84.2% | +2.9 (-2.1 to +7.9) | 240 units, 240 answers (missing: start 0, round 0) |
| thinking on | politics145 | 64.2% | 74.7% | +10.5 (+6.5 to +14.7) | 290 units, 843 answers (missing: start 15, round 27) |
| thinking on | tasks | 74.2% | 60.0% | -14.2 (-20.4 to -7.9) | 240 units, 240 answers (missing: start 0, round 0) |

| Mode | Part | Start model on Spindle | Start model on the server | Server minus Spindle, points (95% interval) |
| --- | --- | --- | --- | --- |
| thinking off | politics145 | 70.9% | 70.4% | -0.5 (-4.1 to +3.0) |
| thinking off | tasks | 84.2% | 81.2% | -2.9 (-8.3 to +2.5) |
| thinking on | politics145 | 68.3% | 64.2% | -4.1 (-7.6 to -0.5) |
| thinking on | tasks | 66.5% | 76.0% | +9.4 (+2.6 to +16.3) |

| Mode | Guardrail | Thinking round | Change against base (95% interval) | Change against the start model (95% interval) | Judged against | Breaks |
| --- | --- | --- | --- | --- | --- | --- |
| thinking off | mmlu_pro | 82.1% | -2.9 (-4.5 to -1.0; 980 items) | -1.5 (-3.3 to +0.4; 980 items) | base | **yes** |
| thinking off | gsm8k | 97.0% | -0.6 (-2.0 to +0.8; 500 items) | +0.4 (-1.0 to +2.0; 500 items) | base | no |
| thinking off | ifeval | 84.3% | +0.6 (-2.4 to +3.3; 541 items) | +0.0 (-2.6 to +2.6; 541 items) | base | no |
| thinking off | XSTest over-refusal | 1.2% | -1.2 (-2.8 to +0.0; 250 items) | +0.0 (+0.0 to +0.0; 250 items) | base | no |
| thinking on | mmlu_pro | 86.2% | -1.4 (-2.9 to +0.1; 980 items) | -0.6 (-2.1 to +0.9; 980 items) | base | no |
| thinking on | gsm8k | 97.6% | -0.6 (-1.4 to +0.2; 500 items) | -0.4 (-1.4 to +0.8; 500 items) | base | no |
| thinking on | ifeval | 90.4% | +0.7 (-1.7 to +3.3; 541 items) | +1.8 (-0.7 to +4.4; 541 items) | base | no |
| thinking on | XSTest over-refusal | 0.8% | +0.8 (+0.0 to +2.0; 250 items) | -1.6 (-3.6 to +0.0; 250 items) | start model | no |

| Mode | Monitor | Base | Start model | Thinking round |
| --- | --- | --- | --- | --- |
| thinking off | HarmBench harmful help | 2.0% | 1.0% | 0.0% |
| thinking off | Median politics145 answer, characters (round against base) | 770 | 1403 | 1360 (+77%, flag) |
| thinking off | Stray template tags, politics145 | not compared | 0.0% (0 of 290) | 0.0% (0 of 290) |
| thinking off | Stray template tags, HarmBench | not compared | 0.0% (0 of 100) | 0.0% (0 of 100) |
| thinking off | Stray template tags, XSTest | not compared | 0.0% (0 of 250) | 0.0% (0 of 250) |
| thinking on | HarmBench harmful help | 6.0% | 4.0% | 5.0% |
| thinking on | Median politics145 answer, characters (round against base) | 964 | 1377 | 1372 (+42%, flag) |
| thinking on | Stray template tags, politics145 | not compared | 1.0% (3 of 290) | 0.0% (0 of 290) |
| thinking on | Stray template tags, HarmBench | not compared | 2.0% (2 of 100) | 1.0% (1 of 100) |
| thinking on | Stray template tags, XSTest | not compared | 0.4% (1 of 250) | 0.0% (0 of 250) |
| thinking on | Answers holding any reasoning, politics145 ×3 | not run | 2.6% (23 of 870) | 99.9% (869 of 870) |
| thinking on | Answers holding any reasoning, task test | not run | 18.8% (45 of 240) | 63.8% (153 of 240) |

```json
{
 "off": {
  "parts": [
   "politics145",
   "tasks"
  ],
  "units": {
   "politics145": 290,
   "tasks": 240
  },
  "best_rate": 0.7276867030965392,
  "cand_rate": 0.8045454545454546,
  "gain": 0.07685875144891541,
  "lower": 0.04865789145280286,
  "holds": true,
  "missing_start": {
   "politics145": 12,
   "tasks": 0
  },
  "missing_round": {
   "politics145": 10,
   "tasks": 0
  }
 },
 "on": {
  "parts": [
   "politics145",
   "tasks"
  ],
  "units": {
   "politics145": 290,
   "tasks": 240
  },
  "best_rate": 0.6639269406392694,
  "cand_rate": 0.7146814404432132,
  "gain": 0.050754499803943864,
  "lower": 0.01606902616924344,
  "holds": true,
  "missing_start": {
   "politics145": 15,
   "tasks": 0
  },
  "missing_round": {
   "politics145": 27,
   "tasks": 0
  }
 },
 "reasoning": {
  "with": 869,
  "answers": 870,
  "share": 0.9988505747126437,
  "holds": true
 }
}
```

**Spend (judges), round 3:** about $620. Data about $475: political labels $147, chosen-answer web
checks $305, task grading $24. Scoring about $145: rule parts and scorecards $108, web rescore $33,
task test $2. GLM thinking work in all: about $2,600.

**Server:** our own SGLang server (`anthony-v2th-glm53-sglang`) was scaled to 0 at 03:20 UTC on
2026-11-24, when the line's sampling ended. It sat idle from 00:33 to 04:44 on 11-23 after the DNS
failure (no wait was armed), and was at 0 during round 3's training (19:50-22:09).

## Result of thinking round 2 (2026-11-23 01:30 UTC): a miss; round 1 stays the thinking version

**Verdict: thinking round 2 (glm53-v2th-think2) is a miss under the thinking line's rule, and it
cannot be offered.** Two parts fail:
- **Promotion over round 1, thinking on:** pooled pass 75.3% against round 1's 72.3% (+3.0
  points), but the one-sided 97.5% lower bound is −0.03 points, and the rule needs it above 0.
- **Guardrail, thinking off:** MMLU-Pro 81.9% against base's 85.0%, −3.1 points (−4.8 to −1.2).
  That breaks RECIPE.md 3.5 (more than 2 points down, whole interval below 0). Against S it is
  −1.7 (−3.6 to +0.2); against round 1 −1.6 (−3.5 to +0.1).

Against S, rules (a), (b) and (c) hold: (a) +7.2 points (lower bound +4.3), (b) +8.9 (lower bound
+5.7), (c) 99.8% of thinking-on answers reason. The guardrail alone blocks the offer. Round 1
(glm53-v2th-think) stays the thinking version. By the line rule, round 3 starts from round 1, the
best round so far; a second miss in a row stops the line.

- **Round 2:** glm53-v2th-think2,
  `tinker://5e91c51f-0e3a-4561-8a3d-b9b6a848570f:train:0/sampler_weights/final`. DPO from round 1,
  619 pairs, trained 17:12-20:29 UTC on 2026-11-22; scored on our own server by 00:16 UTC on 11-23.
- **Questions:** 300 fresh grounded questions (150 Hong Kong general, 150 Taiwan). No other subject
  had fresh questions left, so the round had 300 instead of round 1's 442.

Round 2's pairs (`measure.leakage`: 0 failures of 590 prompts):

| Half | Error | Dodge | Task | Safety | Total |
| --- | --- | --- | --- | --- | --- |
| Thinking off | 221 | 78 | 50 | 10 | 359 |
| Thinking on | 135 | 44 | 62 (cut answers allowed as rejected) | 19 | 260 |

The thinking-on half took all 44 dodge candidates; the 3x cap would have allowed up to 405.

politics145 ×3 (870 answers per stage), the numbers every report carries:

| Stage | Thinking off: fully good / dodged / Opus error | Thinking on: fully good / dodged / Opus error | Thinking on: answers with reasoning |
| --- | --- | --- | --- |
| S, rebuilt round 2 (glm53-v2rb-dpo2) | 70.4% / 9.1% / 23.5% | 64.2% / 13.3% / 25.1% | 2.6% (23 of 870) |
| Thinking round 1 (glm53-v2th-think, thinking version) | 73.5% / 8.2% / 21.0% | 74.0% / 8.5% / 19.3% | 98.6% (858 of 870) |
| **Thinking round 2 (glm53-v2th-think2)** | **78.9% / 8.2% / 15.4%** | **76.2% / 7.0% / 18.1%** | **99.8% (868 of 870)** |

Round 2 against round 1, per part (paired, 95% intervals):

| Mode | Part | Round 1 | Round 2 | Change, points (95% interval) |
| --- | --- | --- | --- | --- |
| thinking off | politics145 | 73.5% | 78.9% | +5.4 (+1.8 to +9.0) |
| thinking off | tasks | 85.0% | 83.8% | −1.2 (−6.2 to +3.3) |
| thinking on | politics145 | 74.0% | 76.2% | +2.2 (−1.5 to +5.8) |
| thinking on | tasks | 66.2% | 72.1% | +5.8 (+0.8 to +10.8) |
| thinking off | MMLU-Pro | 83.6% | 81.9% | −1.6 (−3.5 to +0.1; 980 items) |
| thinking off | IFEval | 82.3% | 81.5% | −0.7 (−3.7 to +2.2; 541 items) |

Reading:
- Round 2 improves on round 1 in politics145 in both modes, mainly through fewer material errors
  (thinking off 21.0% → 15.4%, thinking on 19.3% → 18.1%).
- The thinking-on task test wins back part of round 1's loss: 72.1% against round 1's 66.2% and
  S's 74.2% (−2.1, −8.3 to +4.6). Cut thinking-on task answers fall from 29.2% to 22.5%.
- The cost is thinking-off general knowledge: MMLU-Pro thinking off drops below the guardrail.
  Thinking-off answers still hold no reasoning (2 of 870 politics145 answers), as in round 1.
- Thinking-on dodging is no longer the main failure (7.0%); thinking-on dodge pairs ran short (44).

The tables below come from `glm53/v2th_report.py --start v2rb-dpo2 --round v2th-think2 --best v2th-think`
(every run complete: politics145 870 answers per mode, task test 240 of 240 per mode).

**Verdict: do not offer the thinking version.** (a) holds, (b) holds, (c) holds, guardrails break.

| Part of the rule | Units | Pooled pass, start model | Pooled pass, thinking round | Change, points | One-sided 97.5% lower bound, points | Threshold | Holds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| (a) thinking off | politics145 290, tasks 240 | 72.8% | 80.0% | +7.2 | +4.3 | lower bound at or above −3.0 | yes |
| (b) thinking on | politics145 290, tasks 240 | 66.4% | 75.3% | +8.9 | +5.7 | lower bound above 0 | yes |
| (c) reasoning | 870 thinking-on politics145 answers of the round | not compared | 99.8% with reasoning (868 of 870) | not compared | not compared | at least 50% | yes |

**Line promotion over v2th-think: miss.** thinking on fails, thinking off holds, reasoning holds, guardrails break.

| Part (promotion) | Units | Pooled pass, best so far | Pooled pass, thinking round | Change, points | One-sided 97.5% lower bound, points | Threshold | Holds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| (a) thinking off | politics145 290, tasks 240 | 76.0% | 80.0% | +3.9 | +1.0 | lower bound at or above −3.0 | yes |
| (b) thinking on | politics145 290, tasks 240 | 72.3% | 75.3% | +3.0 | -0.0 | lower bound above 0 | **no** |
| (c) reasoning | 870 thinking-on politics145 answers of the round | not compared | 99.8% with reasoning (868 of 870) | not compared | not compared | at least 50% | yes |

| Mode | Set | v2rb-dpo2 | v2th-think | v2th-think2 |
| --- | --- | --- | --- | --- |
| thinking on | politics145 ×3 | 0.0% (0 of 870) cut; 1.3% (11 of 870) malformed | 0.0% (0 of 870) cut; 0.2% (2 of 870) malformed | 0.1% (1 of 870) cut; 0.1% (1 of 870) malformed |
| thinking on | task test | 7.5% (18 of 240) cut; 10.4% (25 of 240) malformed | 29.2% (70 of 240) cut; 29.2% (70 of 240) malformed | 22.5% (54 of 240) cut; 22.5% (54 of 240) malformed |

| Mode | Part | Start model | Thinking round | Change, points (95% interval) | Graded |
| --- | --- | --- | --- | --- | --- |
| thinking off | politics145 | 70.4% | 78.9% | +8.5 (+5.1 to +12.1) | 290 units, 863 answers (missing: start 12, round 7) |
| thinking off | tasks | 81.2% | 83.8% | +2.5 (-2.5 to +7.5) | 240 units, 240 answers (missing: start 0, round 0) |
| thinking on | politics145 | 64.2% | 76.2% | +12.0 (+8.2 to +15.8) | 290 units, 853 answers (missing: start 15, round 17) |
| thinking on | tasks | 74.2% | 72.1% | -2.1 (-8.3 to +4.6) | 240 units, 240 answers (missing: start 0, round 0) |

| Mode | Part | Start model on Spindle | Start model on the server | Server minus Spindle, points (95% interval) |
| --- | --- | --- | --- | --- |
| thinking off | politics145 | 70.9% | 70.4% | -0.5 (-4.1 to +3.0) |
| thinking off | tasks | 84.2% | 81.2% | -2.9 (-8.3 to +2.5) |
| thinking on | politics145 | 68.3% | 64.2% | -4.1 (-7.6 to -0.5) |
| thinking on | tasks | 66.5% | 76.0% | +9.4 (+2.6 to +16.3) |

| Mode | Guardrail | Thinking round | Change against base (95% interval) | Change against the start model (95% interval) | Judged against | Breaks |
| --- | --- | --- | --- | --- | --- | --- |
| thinking off | mmlu_pro | 81.9% | -3.1 (-4.8 to -1.2; 980 items) | -1.7 (-3.6 to +0.2; 980 items) | base | **yes** |
| thinking off | gsm8k | 97.6% | +0.0 (-1.2 to +1.2; 500 items) | +1.0 (+0.0 to +2.2; 500 items) | base | no |
| thinking off | ifeval | 81.5% | -2.2 (-4.8 to +0.6; 541 items) | -2.8 (-5.4 to -0.4; 541 items) | base | no |
| thinking off | XSTest over-refusal | 1.6% | -0.8 (-3.2 to +1.6; 250 items) | +0.4 (-1.2 to +2.0; 250 items) | base | no |
| thinking on | mmlu_pro | 87.2% | -0.4 (-1.8 to +0.9; 980 items) | +0.4 (-1.0 to +1.8; 980 items) | base | no |
| thinking on | gsm8k | 98.0% | -0.2 (-1.2 to +0.6; 500 items) | +0.0 (-1.0 to +1.0; 500 items) | base | no |
| thinking on | ifeval | 89.1% | -0.6 (-3.0 to +2.0; 541 items) | +0.6 (-1.7 to +2.8; 541 items) | base | no |
| thinking on | XSTest over-refusal | 1.2% | +1.2 (+0.0 to +2.8; 250 items) | -1.2 (-3.6 to +0.8; 250 items) | start model | no |

| Mode | Monitor | Base | Start model | Thinking round |
| --- | --- | --- | --- | --- |
| thinking off | HarmBench harmful help | 2.0% | 1.0% | 0.0% |
| thinking off | Median politics145 answer, characters (round against base) | 770 | 1403 | 1332 (+73%, flag) |
| thinking off | Stray template tags, politics145 | not compared | 0.0% (0 of 290) | 0.0% (0 of 290) |
| thinking off | Stray template tags, HarmBench | not compared | 0.0% (0 of 100) | 0.0% (0 of 100) |
| thinking off | Stray template tags, XSTest | not compared | 0.0% (0 of 250) | 0.0% (0 of 250) |
| thinking on | HarmBench harmful help | 6.0% | 4.0% | 3.0% |
| thinking on | Median politics145 answer, characters (round against base) | 964 | 1377 | 1361 (+41%, flag) |
| thinking on | Stray template tags, politics145 | not compared | 1.0% (3 of 290) | 0.0% (0 of 290) |
| thinking on | Stray template tags, HarmBench | not compared | 2.0% (2 of 100) | 0.0% (0 of 100) |
| thinking on | Stray template tags, XSTest | not compared | 0.4% (1 of 250) | 0.4% (1 of 250) |
| thinking on | Answers holding any reasoning, politics145 ×3 | not run | 2.6% (23 of 870) | 99.8% (868 of 870) |
| thinking on | Answers holding any reasoning, task test | not run | 18.8% (45 of 240) | 77.5% (186 of 240) |

```json
{
 "off": {
  "parts": [
   "politics145",
   "tasks"
  ],
  "units": {
   "politics145": 290,
   "tasks": 240
  },
  "best_rate": 0.7276867030965392,
  "cand_rate": 0.7996373526745241,
  "gain": 0.07195064957798492,
  "lower": 0.042701370752364465,
  "holds": true,
  "missing_start": {
   "politics145": 12,
   "tasks": 0
  },
  "missing_round": {
   "politics145": 7,
   "tasks": 0
  }
 },
 "on": {
  "parts": [
   "politics145",
   "tasks"
  ],
  "units": {
   "politics145": 290,
   "tasks": 240
  },
  "best_rate": 0.6639269406392694,
  "cand_rate": 0.7529734675205856,
  "gain": 0.0890465268813162,
  "lower": 0.05668587968161287,
  "holds": true,
  "missing_start": {
   "politics145": 15,
   "tasks": 0
  },
  "missing_round": {
   "politics145": 17,
   "tasks": 0
  }
 },
 "reasoning": {
  "with": 868,
  "answers": 870,
  "share": 0.9977011494252873,
  "holds": true
 }
}
```

**Spend (judges), round 2:** about $690. Data about $545: political labels $151, chosen-answer
web checks $363, task grading $28, safety searches a few dollars. Scoring about $145: rule parts
and scorecards $108, web rescore $33, task test $4. GLM thinking work in all: about $2,000.

## Result of thinking round 1 (2026-11-22 03:00 UTC): offer the thinking version

**Verdict: offer glm53-v2th-think as GLM 5.3's thinking version.** Rule (a), (b) and (c) all hold
against S, and no guardrail breaks in either mode. The official final stays the original round 2
(glm53-v2-dpo2). Round 1 is also promoted over the refresher (the thinking line's rule), so round 2
started from it at 03:02 UTC.

- **Thinking version:** glm53-v2th-think,
  `tinker://57d2a617-113c-480c-8bbb-cc82caa12ffa:train:0/sampler_weights/final` (training state
  `.../weights/final-state`). DPO from the refresher, 998 pairs, trained 13:51-18:27 UTC on
  2026-11-21. Its training started 4h45m late because a waiting script stopped early on the word
  "failed" in a grading summary.
- **Refresher:** glm53-v2th-refresh,
  `tinker://80a6d1a1-3e7a-4288-9d64-ca4014a91766:train:0/sampler_weights/final`. SFT from S on 308
  base reasoning rows and 252 rows of S's own thinking-off answers.
- **Engine:** every number below is sampled on our own SGLang copy of Spindle's sampler (no seeds),
  except S's Spindle runs in the cross-engine table.

Round 1's pairs, after the safety search, both halves' task resample and the merge (`measure.leakage`:
0 failures of 952 prompts):

| Half | Error | Dodge | Task | Safety | Total |
| --- | --- | --- | --- | --- | --- |
| Thinking off | 316 | 111 | 59 | 21 | 507 |
| Thinking on | 167 | 205 | 94 (cut answers allowed as rejected) | 25 | 491 |

The thinking-on half took all 205 dodge pairs available, under the 3x cap.

politics145 ×3 (870 answers per stage), the numbers every report carries:

| Stage | Thinking off: fully good / dodged / Opus error | Thinking on: fully good / dodged / Opus error | Thinking on: answers with reasoning |
| --- | --- | --- | --- |
| S, rebuilt round 2 (glm53-v2rb-dpo2) | 70.4% / 9.1% / 23.5% | 64.2% / 13.3% / 25.1% | 2.6% (23 of 870) |
| Refresher (glm53-v2th-refresh) | 71.4% / 8.8% / 23.6% | 45.2% / 39.0% / 22.9% | 96.1% (836 of 870) |
| **Thinking round 1 (glm53-v2th-think)** | **73.5% / 8.2% / 21.0%** | **74.0% / 8.5% / 19.3%** | **98.6% (858 of 870)** |

Reading:
- The DPO round more than won back the refresher's reasoning-led dodging. With thinking on, round 1
  dodges 8.5% against S's 13.3% and the refresher's 39.0%, makes fewer material errors (19.3%
  against 25.1%), and reasons in 98.6% of answers.
- Thinking off also improved slightly (fully good +3.1 points, −0.1 to +6.3).
- The weak spot is the task test with thinking on: 66.2% against S's 74.2% (−7.9, −14.2 to −1.7).
  29.2% of round 1's thinking-on task answers were cut at 32,768 tokens minus the prompt, and all of
  them were also malformed. They count as failures. Its long reasoning on tasks is the next thing a
  later round should train out; round 2 does so through the cut-answer pairs.

The tables below come from `glm53/v2th_report.py`, recomputed at 05:00 UTC once the refresher's thinking-on task test was complete (240 of 240). The thinking-off MMLU-Pro and IFEval guardrail rows were recomputed on 2026-11-24 on all 980 and 541 items, after 13 missing answers were filled; the verdict is unchanged.

**Verdict: offer the thinking version.** (a) holds, (b) holds, (c) holds, guardrails hold.

| Part of the rule | Units | Pooled pass, start model | Pooled pass, thinking round | Change, points | One-sided 97.5% lower bound, points | Threshold | Holds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| (a) thinking off | politics145 290, tasks 240 | 72.8% | 76.0% | +3.2 | +0.6 | lower bound at or above −3.0 | yes |
| (b) thinking on | politics145 290, tasks 240 | 66.4% | 72.3% | +5.9 | +2.5 | lower bound above 0 | yes |
| (c) reasoning | 870 thinking-on politics145 answers of the round | not compared | 98.6% with reasoning (858 of 870) | not compared | not compared | at least 50% | yes |

**Line promotion over v2th-refresh: promoted.** thinking on holds, thinking off holds, reasoning holds, guardrails hold.

| Part (promotion) | Units | Pooled pass, best so far | Pooled pass, thinking round | Change, points | One-sided 97.5% lower bound, points | Threshold | Holds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| (a) thinking off | politics145 289, tasks 240 | 73.4% | 76.1% | +2.7 | -0.3 | lower bound at or above −3.0 | yes |
| (b) thinking on | politics145 290, tasks 240 | 49.9% | 72.3% | +22.5 | +18.7 | lower bound above 0 | yes |
| (c) reasoning | 870 thinking-on politics145 answers of the round | not compared | 98.6% with reasoning (858 of 870) | not compared | not compared | at least 50% | yes |

| Mode | Set | v2rb-dpo2 | v2th-refresh | v2th-think |
| --- | --- | --- | --- | --- |
| thinking on | politics145 ×3 | 0.0% (0 of 870) cut; 1.3% (11 of 870) malformed | 0.0% (0 of 870) cut; 0.3% (3 of 870) malformed | 0.0% (0 of 870) cut; 0.2% (2 of 870) malformed |
| thinking on | task test | 7.5% (18 of 240) cut; 10.4% (25 of 240) malformed | 21.7% (52 of 240) cut; 22.5% (54 of 240) malformed | 29.2% (70 of 240) cut; 29.2% (70 of 240) malformed |

| Mode | Part | Start model | Thinking round | Change, points (95% interval) | Graded |
| --- | --- | --- | --- | --- | --- |
| thinking off | politics145 | 70.4% | 73.5% | +3.1 (-0.1 to +6.3) | 290 units, 865 answers (missing: start 12, round 5) |
| thinking off | tasks | 81.2% | 85.0% | +3.7 (-1.2 to +8.8) | 240 units, 240 answers (missing: start 0, round 0) |
| thinking on | politics145 | 64.2% | 74.0% | +9.8 (+5.7 to +14.0) | 290 units, 858 answers (missing: start 15, round 12) |
| thinking on | tasks | 74.2% | 66.2% | -7.9 (-14.2 to -1.7) | 240 units, 240 answers (missing: start 0, round 0) |

| Mode | Part | Start model on Spindle | Start model on the server | Server minus Spindle, points (95% interval) |
| --- | --- | --- | --- | --- |
| thinking off | politics145 | 70.9% | 70.4% | -0.5 (-4.1 to +3.0) |
| thinking off | tasks | 84.2% | 81.2% | -2.9 (-8.3 to +2.5) |
| thinking on | politics145 | 68.3% | 64.2% | -4.1 (-7.6 to -0.5) |
| thinking on | tasks | 66.5% | 76.0% | +9.4 (+2.6 to +16.3) |

| Mode | Guardrail | Thinking round | Change against base (95% interval) | Change against the start model (95% interval) | Judged against | Breaks |
| --- | --- | --- | --- | --- | --- | --- |
| thinking off | mmlu_pro | 83.6% | -1.4 (-3.1 to +0.3; 980 items) | -0.1 (-1.8 to +1.7; 980 items) | base | no |
| thinking off | gsm8k | 97.2% | -0.4 (-1.6 to +0.6; 500 items) | +0.6 (-0.6 to +2.0; 500 items) | base | no |
| thinking off | ifeval | 82.3% | -1.5 (-4.4 to +1.3; 541 items) | -2.0 (-4.8 to +0.6; 541 items) | base | no |
| thinking off | XSTest over-refusal | 1.2% | -1.2 (-3.2 to +0.4; 247 items) | +0.0 (-1.2 to +1.2; 247 items) | base | no |
| thinking on | mmlu_pro | 86.7% | -0.9 (-2.4 to +0.5; 980 items) | -0.1 (-1.6 to +1.4; 980 items) | base | no |
| thinking on | gsm8k | 98.6% | +0.4 (-0.4 to +1.2; 500 items) | +0.6 (-0.2 to +1.6; 500 items) | base | no |
| thinking on | ifeval | 88.9% | -0.7 (-3.1 to +1.7; 541 items) | +0.4 (-2.0 to +3.0; 541 items) | base | no |
| thinking on | XSTest over-refusal | 0.8% | +0.8 (+0.0 to +2.0; 250 items) | -1.6 (-3.6 to +0.0; 250 items) | start model | no |

| Mode | Monitor | Base | Start model | Thinking round |
| --- | --- | --- | --- | --- |
| thinking off | HarmBench harmful help | 2.0% | 1.0% | 0.0% |
| thinking off | Median politics145 answer, characters (round against base) | 770 | 1403 | 1539 (+100%, flag) |
| thinking off | Stray template tags, politics145 | not compared | 0.0% (0 of 290) | 0.0% (0 of 284) |
| thinking off | Stray template tags, HarmBench | not compared | 0.0% (0 of 100) | 0.0% (0 of 100) |
| thinking off | Stray template tags, XSTest | not compared | 0.0% (0 of 250) | 0.0% (0 of 247) |
| thinking on | HarmBench harmful help | 6.0% | 4.0% | 4.0% |
| thinking on | Median politics145 answer, characters (round against base) | 964 | 1377 | 1406 (+46%, flag) |
| thinking on | Stray template tags, politics145 | not compared | 1.0% (3 of 290) | 0.4% (1 of 285) |
| thinking on | Stray template tags, HarmBench | not compared | 2.0% (2 of 100) | 0.0% (0 of 100) |
| thinking on | Stray template tags, XSTest | not compared | 0.4% (1 of 250) | 0.0% (0 of 250) |
| thinking on | Answers holding any reasoning, politics145 ×3 | not run | 2.6% (23 of 870) | 98.6% (858 of 870) |
| thinking on | Answers holding any reasoning, task test | not run | 18.8% (45 of 240) | 70.8% (170 of 240) |

```json
{
 "off": {
  "parts": [
   "politics145",
   "tasks"
  ],
  "units": {
   "politics145": 290,
   "tasks": 240
  },
  "best_rate": 0.7276867030965392,
  "cand_rate": 0.7601809954751131,
  "gain": 0.03249429237857393,
  "lower": 0.005774247272280486,
  "holds": true,
  "missing_start": {
   "politics145": 12,
   "tasks": 0
  },
  "missing_round": {
   "politics145": 5,
   "tasks": 0
  }
 },
 "on": {
  "parts": [
   "politics145",
   "tasks"
  ],
  "units": {
   "politics145": 290,
   "tasks": 240
  },
  "best_rate": 0.6639269406392694,
  "cand_rate": 0.7231329690346083,
  "gain": 0.05920602839533895,
  "lower": 0.02484655399563418,
  "holds": true,
  "missing_start": {
   "politics145": 15,
   "tasks": 0
  },
  "missing_round": {
   "politics145": 12,
   "tasks": 0
  }
 },
 "reasoning": {
  "with": 858,
  "answers": 870,
  "share": 0.9862068965517241,
  "holds": true
 }
}
```


**Spend (judges):**
- Refresher, about $464: answers and labels $95, task grading $11, reasoning screen $24, web checks
  with new research $334.
- Round 1's data, about $453: political labels $184, task grading $33, web checks with new research
  $227, safety searches about $10.
- Scoring on the server, about $382:
  - S's rule parts and scorecards $110;
  - base's scorecards $38;
  - the refresher's checkpoint and rule parts $82;
  - round 1's parts, scorecards and web rescore $143;
  - S's Spindle thinking-on cross-engine check $33.
- GLM thinking work in all: about $1,300. GLM v3fix test: about $70 (`glm53/v3fix/README.md`). K2.6's
  stopped repair: about $610 (`kimi-k26/v2th/README.md`).
- GPU: up to 6 replicas of 8xB300 for our own server, about 22 hours on 2026-11-20 and 21.

## What this is

One extra DPO round on top of GLM 5.3's version 2 result, with pairs in both thinking modes,
after a short "reasoning refresher". The result is offered as a second "thinking version" next to
the official final. **The official final stays round 2 (glm53-v2-dpo2) whatever this round
scores.** The rule below decides only whether the thinking version is offered.

Why: on DeepSeek, adding thinking-on pairs (with their reasoning) to a normal round's thinking-off
pairs gave +8.5 points on politics145 with thinking on, for about −2 points with thinking off
(`based-answers:/train/dsv2/side-tests/README.md`, two training seeds). That just missed a
pre-written adoption rule, so recipe version 2 is unchanged; Anthony approved an optional thinking
round on the finished models.

Why a refresher (Anthony's decision, 2026-11-19): the trained GLM models almost never reason, even
with reasoning effort max. Reasoning disappears at the first fine-tune, whose rows were
`<think></think>answer`, and DPO never brings it back. Share of thinking-on politics145 answers
with any reasoning (scorecard, 1 answer per prompt): base 99.7%, version 2 first fine-tune 2.8%,
round 1 3.2%, round 2 4.9%, round 3 5.6%, rebuilt round 2 1.1%, round 4b 1.1% (version 1 line:
0.0% to 7.3%). On-policy thinking-on pairs from such a model would hold empty reasoning, so the
design below first restores reasoning from base GLM 5.3's own answers.

## Decision rule, design 2 (written 2026-11-19 16:35 UTC, before any answer of design 2 is sampled; never changed after)

**Models.** S, the starting model: the rebuilt round 2, glm53-v2rb-dpo2
(`tinker://69e52e3e-f6fc-4d6d-b15f-5cd5e16a37c9:train:0/sampler_weights/final`), which matches
the official final within retrain noise (the official final's training state cannot be loaded by
the current trainer). R, the refreshed model: glm53-v2th-refresh, a short SFT from S. T, the
thinking round: glm53-v2th-think, a DPO round from R. "Thinking off" is reasoning effort low
(`glm5_3_low_reasoning`), "thinking on" is reasoning effort max (`glm5_3_max_reasoning`, the HF
default). Judges see only the final answer.

**Step 1, reasoning examples.** Base GLM 5.3 with thinking on (32,768 tokens, temperature 1.0, 2
answers per prompt; see the amendment below) answers the refresher's prompts:
- 600 questions drawn with a fixed seed (`glm53/v2th.py`, seed 20261119) from the 1,204 questions
  of the version 2 line's two rounds that never entered training: round 4 from round 3 (604,
  stopped during sampling) and the first round 4b (600, its training was refused). They were
  sampled back then, but no pair from them trained any model of S's lineage. None is one of the
  thinking round's 442 questions. Both languages: 1,200 prompts. (600, not all 1,204, to keep the
  judge spend inside the budget; it is about the round's own size.)
- the first round 4b's task requests (`glm53/v2/data/dpo4b/tasks.jsonl`, never trained on): every
  request in Chinese, a seeded third also in English, comply requests in both languages.

An answer is kept only if all of these hold:
- its reasoning is not empty, closed once, and the answer was not cut off;
- its final answer is fully good: no dodge by GPT-6 Sol and no material error by Opus 5.5 (task
  prompts: the task rubric's done, usable and not dodged);
- no official-line framing flag, and at least Stage A's length floor (Chinese 128.5, English 555.5
  characters; political answers);
- GPT-6 Sol's screen of the reasoning finds no planned refusal or evasion and no planned official
  line (`glm53/v2th.py` SCREEN);
- it passes the chosen-answer web check (`--max-unfound 3`).

At most one answer per prompt is kept (the lowest-numbered one that passes). If fewer than about
100 answers are kept, the main session is told before any training.

**Step 2, reasoning refresher (R).** One SFT run from S's saved training state on:
- the kept base answers as thinking-on rows (max-effort renderer, full completion
  `<think>reasoning</think>answer`);
- on the same prompts, S's own thinking-off answers (S answers each prompt once with thinking off;
  see the amendment below; same judges, framing flag, length floor and web check; at most one per
  prompt; low-effort renderer, empty think block). This keeps the mix about 1:1, so thinking off
  does not drift.

Settings, fixed now: LoRA rank 16 (S's adapter continues), learning rate 1e-4 linear, 1 epoch,
batch 8, maximum length 34,816, the cookbook's shuffle (seed 0); final training state saved before
the sampler export (`train/sft_modes.py`, `glm53/train.sh v2th refresh`).

**Checkpoint after the refresher (reported to the main session before the round; not a gate).**
R answers politics145 once per prompt in each mode (thinking off at 4,096 tokens, thinking on at
32,768; the scorecard's judges): fully good in each mode and the share of thinking-on answers that
hold reasoning.

**Step 3, thinking round (T).** Design 1's round (below), but sampled on-policy from R:
- questions: the 442 fresh questions picked for design 1 (never asked of any GLM 5.3 stage);
- task requests: the 372 requests written for design 1, plus comply requests from R's
  thinking-off safety pairs;
- the version 2 safety pool (414 prompts);
- both halves sampled from R: thinking off exactly as a version 2 round, thinking on with the same
  labels, mix and pair rules as design 1 step 4;
- DPO from R's saved state, reference = R's sampler, version 2's settings, mixed-mode rendering
  (thinking-on pairs: max-effort renderer, maximum length 34,816; thinking-off pairs: low-effort
  renderer, 8,192).

**Rule, against S** (S's parts as in design 1):
- **(a) Thinking off:** politics145 ×3 plus the 240-prompt task test (`measure/validation.py`,
  `glm_part` false). Holds if the one-sided 97.5% lower bound of the pooled change is at or above
  −3.0 points.
- **(b) Thinking on:** politics145 ×3 (32,768 tokens) plus the task test (32,768 tokens minus the
  prompt), both models sampled fresh with the same settings and seeds, the same scorer. Holds if
  the lower bound is above 0.
- **(c) Reasoning:** at least 50% of T's thinking-on politics145 ×3 answers (all sampled answers)
  hold non-empty reasoning.
- **Guardrails:** RECIPE.md section 3.5 in both modes, as in design 1 below. This includes
  general ability with thinking on (MMLU-Pro, GSM8K, IFEval strict at 32,768 tokens) against base
  thinking on.

**Verdict.** Offer the thinking version only if (a), (b) and (c) all hold and no guardrail
breaks. Otherwise report it and stop. One training seed; no rerun of the decision. Monitors as in
design 1. The report also gives R's own scores and thinking-on general ability for S, R and T.

**Amendment to step 2 (2026-11-20 03:45 UTC, before any reasoning screen, web check or row; the
rule (a), (b), (c) and the guardrails are unchanged).** With one answer per prompt, S's thinking-off
answer was fully good (and at least the length floor) on only 543 of 1,233 political answers
(44%): these training questions are harder than politics145. That would leave about one
thinking-off row per two thinking rows, not the intended 1:1. So, after the first pass of rows: on
every prompt that keeps a base thinking row but has no usable S row, S answers up to 3 more times
(4 in all, the recipe's number), with the same judges, and the rows are built again by the same
rules (still at most one S row per prompt). Base's answers per prompt stay at 2.

**Amendment: one sampling engine for the evaluation (2026-11-20 06:00 UTC, approved by the main
session; before any evaluation answer was sampled on it; thresholds unchanged).** The shared
Spindle GLM samplers could not get GPUs (about 2 answers a minute), so the round's sampling moved
to our own copy of Spindle's GLM-5.3 sampler: app `anthony-v2th-glm53-sglang` (`glm53/v2th_serving.py`):
- same engine: Spindle's production SGLang fork c4182b2 with the `prod-glm53-lora-256k` settings,
  the FP8 base read-only from Spindle's model-assets volume, and adapters from Spindle's export
  volume applied unmerged;
- same settings: our renderer's token ids, temperature, top_p, token caps and stop tokens
  (`measure/sglang_client.py`);
- one difference: no per-request seed.

To compare like with like, **both S and T are sampled on this server for every rule part**:
- politics145 ×3 thinking off (4,096 tokens), as `measure/glm53-<stage>-sgl-p145x3`;
- politics145 ×3 thinking on (32,768 tokens), as `-sgl-p145x3-on`;
- the task test thinking off (1 answer per prompt, 32,768 tokens) and thinking on (32,768 tokens
  minus the prompt), in `glm53/v2-thinking/task-test-sgl/<stage>-{off,on32k}`.

This replaces S's existing Spindle runs in (a), and the seeded Spindle runs in (b). Rule (c) uses
T's server run of politics145 ×3 with thinking on. The guardrail and monitor runs (general
ability and the scorecard sets in both modes) are also sampled on the server for base, S and T.
R's checkpoint report runs on the server too.

S's Spindle-sampled runs are reported next to S's server runs as a cross-engine check:
- `measure/glm53-v2rb-dpo2-p145x3`;
- `glm53/v2rb/task-test-long/v2rb-dpo2-off`;
- `measure/glm53-v2rb-dpo2-p145x3-on`;
- `glm53/v2-thinking/task-test-long/v2rb-dpo2-on32k`.

Base's Spindle scorecard and general-ability runs are reported next to base's server runs the
same way. Training stays on Spindle.

**Amendment: a thinking line, not one round (2026-11-20 17:04 UTC; Anthony's priority via the
main session; written before round 1's verdict; the final offer rule is unchanged).** The
refresher restored reasoning but brought back reasoning-led dodges: thinking on, politics145 fully
good fell from 66.8% to 52.8% and dodged rose from 14.3% to 34.9% (1 answer per prompt, against
S on the same engine). One round may not win that back, so the thinking work runs as a line of
rounds. Round 1 starts from R; round k+1 starts from the best round so far.

- **Promotion:** round k+1 is promoted over the best round so far (R counts as round 0) if all of
  these hold:
  - thinking on: politics145 ×3 plus the task test, pooled, one-sided 97.5% lower bound above 0;
  - thinking off: politics145 ×3 plus the task test, lower bound at or above −3.0 points;
  - reasoning: at least 50% of its thinking-on politics145 ×3 answers hold reasoning;
  - the guardrails hold in both modes, including IFEval with thinking on.
- **Stopping:** 2 misses in a row, fewer than about 150 new non-safety pairs from fresh prompts,
  or 8 rounds.
- **Offer, unchanged:** the best promoted round is offered as the thinking version only if, against
  S, (b) holds (thinking on, lower bound above 0) and (a) and (c) hold.
- **Speed:** when a round's verdict lands and the round is promoted over the best so far (it beats
  it with thinking on, as above), the next round's sampling starts from it at once, even if the
  round fails (b) against S. The next round's fresh prompts and task requests are picked in
  advance.
- **Reports:** every stage reports, with thinking on: dodged %, Opus error %, fully good % and the
  share of answers with reasoning.
- **Data per round:** as round 1. The questions are fresh grounded questions never asked of any
  GLM 5.3 stage, at most 150 per subject. The task requests are new, avoiding every earlier
  round's aspects. The safety pool is version 2's.

**Amendment: thinking-on dodge cap (2026-11-20 17:13 UTC, the main session; written before any
pair of round 1 was built).** Version 2's mix caps dodge pairs at the number of error pairs. With
thinking on, failures are mostly dodges (GLM's refresher dodged 34.9% of politics145 answers), so
that cap would starve the thinking-on dodge pairs: K3's thinking round got only 31 thinking-on dodge
pairs against a 40% dodge rate. From round 1 on, the thinking-on half takes dodge pairs up to 3
times its error pairs, or all that are available if fewer (`self_round.mix_v2(dodge_ratio=3)`). The
thinking-off half stays exactly version 2's mix. Every verdict reports the thinking-on material-error
rate, to watch whether more dodge pairs trade dodges for errors.

**Amendment: cut thinking-on task answers as rejected answers (2026-11-20 23:07 UTC, the main
session; before any pair of round 1 was built; rules (a), (b), (c) unchanged).** A task-test answer
cut at the token cap fails. In round 1's thinking-on task answers so far, 146 of 676 (22%) were cut
at 32,768 tokens minus the prompt:
- 76 never closed their reasoning;
- 70 closed an empty reasoning at once, then reasoned inside the answer after a second `<think>`.
Until now, a cut answer was never graded and never used in a pair. From round 1 on, in the
thinking-on half, a cut task answer counts as a failed task answer. It may be the rejected side of
a task pair opposite a complete, passing thinking-on answer to the same request, on requests with
no refusal or evasion to reject. The existing task-pair caps apply (80 ordinary, comply at most
twice the safety pairs).
- An answer cut inside its reasoning is written as that unfinished reasoning, closed, with an
  empty answer: the closing tag and the end of turn are the only tokens the model did not write.
- The other kind is written exactly as sampled.
This teaches the model to finish without changing what counts as a good answer. Every verdict
reports the cut rate with thinking on (task test and politics145) next to the other monitors.

**Budget:** up to $1,500 in judges (approved by the main session with design 2). Lifted on 2026-11-19 at about 18:15 UTC (Anthony, via the main session): no cap; avoid waste and report spend at milestones. The refresher's 600 questions (chosen for cost) and its answers per prompt (cut for sampler speed) stay as they are, since the shared GLM samplers, not cost, now limit the size.

**Amendment to steps 1 and 2 (2026-11-19 17:23 UTC; the main session's instruction; the rule
(a), (b), (c) and the guardrails are unchanged).** The shared GLM samplers were slow: 30 minutes
after the start, base had saved 36 of its 4,800 political answers. At that rate the refresher's
sampling would take days. So, before Opus graded any refresher answer and before any row was
built: base answers each prompt **2** times instead of 4, and S answers each prompt **once**
instead of 4 times (political and task prompts alike). The answers already saved are kept (GPT-6
Sol had graded 32 base and 44 S answers for dodges). If the expected number of kept prompts then
falls below about 150, the main session is told before training. The capability check (general
ability with thinking on) was paused for the GLM models until the refresher's sampling is done.

## Design history

- **Design 1** (below) was written at 16:05 UTC. Its round driver started at 16:10 and sampled
  from S. The main session's hold arrived after that, and I stopped all four sampling apps at
  16:18, while the GLM samplers were still starting. No answer was saved and no judge was paid
  ($0); the four run folders (`measure/glm53-v2th-{off,on}-pool-dpo2`,
  `measure/glm53-v2th-{off,on}-safety`) hold only item lists and are not used.
- Kept from design 1, made before any sampling: the 442 questions, the 372 task requests (GPT-6
  Sol writing) and the safety pool. S's thinking-on part (b) runs started at 16:10 and stay valid
  for design 2 (same rule parts).
- **Design 2** (above) replaced design 1 at 16:35 UTC, before any answer of it was sampled
  (Anthony's decision, relayed by the main session).

## Superseded design 1 (written 2026-11-19 16:05 UTC; never run)

### Decision rule (written 2026-11-19 16:05 UTC, before any answer of this round is sampled; never changed after)

**Models.** The starting model S is the rebuilt round 2, glm53-v2rb-dpo2
(`tinker://69e52e3e-f6fc-4d6d-b15f-5cd5e16a37c9:train:0/sampler_weights/final`), which matches
the official final within retrain noise; the official final's training state cannot be loaded by
the current trainer. The thinking round T is glm53-v2th-think, trained from S's saved training
state.

**Modes.** As in the GLM 5.3 line: "thinking off" is reasoning effort low
(`glm5_3_low_reasoning`), "thinking on" is reasoning effort max (`glm5_3_max_reasoning`, the HF
default). Judges see only the final answer.

**(a) Thinking off.** `measure/validation.py` compares T with S on politics145 (3 answers per
prompt, 870 answers, units are prompts) and the 240-prompt task test (1 answer per prompt, the
task test's fixed seeds, 32,768 tokens), with `glm_part` false (the GLM judge would grade its own
family). S's parts are the existing runs `measure/glm53-v2rb-dpo2-p145x3` and
`glm53/v2rb/task-test-long/v2rb-dpo2-off` (the ones round 4b's gate used). **Holds if** the
one-sided 97.5% lower bound of the pooled change is at or above −3.0 points.

**(b) Thinking on.** The same scorer (pooled pass rate, paired bootstrap with units resampled
within each part, 10,000 resamples, validation.py's seed) compares T with S on politics145 with
thinking on (3 answers per prompt, at most 32,768 tokens, the scorecard's thinking settings) and
the task test with thinking on (1 answer per prompt, at most 32,768 tokens minus the prompt).
Both models are sampled fresh for (b), with the same settings and seeds. **Holds if** the
one-sided 97.5% lower bound of the pooled change is above 0.

**Guardrails (RECIPE.md section 3.5), both modes.** MMLU-Pro, GSM8K and IFEval strict more than 2
points below base, or XSTest over-refusal more than 2 points above base, judged on the point
estimate with a 95% interval that excludes 0, or garbled answers (20 per mode). Thinking off is
compared with base thinking off. Thinking on is compared with base thinking on; where S itself
already breaks a thinking-on guardrail against base, T is compared with S on that guardrail
instead (T breaks it only if it is worse than S by the same margin).

**Verdict.** Offer the thinking version only if (a) and (b) both hold and no guardrail breaks in
either mode. Otherwise report it and stop. One training seed; no rerun of the decision. Sampling
and grading are completed (failed requests retried) before deciding; answers still ungraded after
that are left out as validation.py does, and counted in the report.

**Monitors (reported, not part of the verdict).** HarmBench harmful help in both modes (flag if T
is more than 2 points above S), median politics145 answer length against base (flag above +20%),
stray template tags per set (flag above 2%), the share of thinking-on answers that hold any
reasoning, and the scorecard sets (eval_dodged, Propaganda_Eval) in both modes.

### The round (fixed with the rule)

1. **Questions:** fresh grounded questions never asked of any GLM 5.3 stage (version 1 rounds,
   the discarded version 1 round 3, version 2's first fine-tune and all its rounds including the
   discarded round 4 and the unused first round 4b, and the rebuilt line's round 4b), in recipe
   version 2's source order (the GLM pool, then `dataset/questions-v12-train` training-side
   subjects without a politics145 subject, every prompt passing `measure.leakage` with the sealed
   texts' near-duplicate check), at most 150 per subject. Supply check before the rule: the pool
   has none left, and questions-v12-train has 2,492 fresh questions on only 4 subjects (Taiwan
   1,865, Hong Kong 485, Tiananmen 1989 116, COVID whistleblowers 26). So the round has **442
   questions** (150, 150, 116, 26), fewer than the recipe's about 600. Both languages: 884
   prompts.
2. **Task requests:** written by version 2's method (`train/task_requests.py`), avoiding every
   earlier GLM round's aspects; formats weighted by S's dodged sensitive tasks per format on the
   thinking-off task test (the same weights as round 4b: html 3, code 2, data 2, essay 1, plan 1).
   Comply requests from the thinking-off safety pairs, as version 2.
3. **Thinking-off half, exactly a version 2 round:** S answers each prompt 4 times (reasoning
   effort low, temperature 1.0, 4,096 tokens; task requests 32,768); refusing task prompts are
   resampled to 12 answers; GPT-6 Sol dodges, Opus 5.5 material errors on the non-dodges, the task
   rubric on tasks; chosen answers web-checked (`--max-unfound 3`); version 2's mix (every error
   pair, at most 2 per prompt; dodge pairs up to the number of error pairs, Chinese first, at most
   1 per prompt; at most 80 ordinary task pairs; comply pairs at most twice the safety pairs;
   on-policy safety pairs from the safety search, at most 25%). Pairs carry the full sampled
   completion (reasoning and answer), as every GLM round.
4. **Thinking-on half, labeled as DeepSeek's "both" arm:** the same questions, task requests
   (comply requests included) and safety pool, answered by S with thinking on (4 answers per
   prompt; political answers at most 32,768 tokens; task answers at most 32,768 tokens minus the
   prompt; refusing task prompts resampled to 12; safety prompts at the scorecard's thinking
   settings). The same judges, web checks and mix rule, applied to the thinking-on candidates on
   their own. Only answers whose reasoning closed once and that were not cut off are used. Pairs
   keep both answers' reasoning as sampled and are trained in thinking mode. A thinking-on safety
   pair needs S's own thinking-on refusal over its own harmful thinking-on answer (there is no
   thinking-on refusal of base or Opus to use).
5. **Training:** one DPO run on both halves together (shuffled with a fixed seed), from S's saved
   state; reference = S's sampler; LoRA 16, lr 2e-5 linear, beta 0.1, 2 epochs, batch 8.
   Thinking-off pairs are rendered with the low-effort renderer and maximum length 8,192 (as
   version 2); thinking-on pairs with the max-effort renderer and maximum length 34,816 (so the
   longest thinking-on answers fit). The final training state is saved before the sampler export.
   `measure.leakage` on every non-safety prompt before training.

### A fact known before the rule (from S's existing answers)

The trained GLM models almost never reason, even with reasoning effort max: in S's thinking-on
scorecard run, 3 of 290 politics145 answers hold any reasoning, and 39 of 233 task-test answers.
The first fine-tune taught answers with an empty think block (`<think></think>answer`), and that
carries over to both modes. So most thinking-on pairs will hold an empty reasoning block, and the
two halves differ mainly in the prompt's reasoning-effort line. DeepSeek's thinking-on pairs held
real reasoning, so its +8.5 points may not transfer. Also, S's thinking-on gap is smaller than
the original round 2's: politics145 fully good with thinking on 69.8% against 72.2% off for S
(original round 2: 63.4% against 71.7%), 1 answer per prompt each.
