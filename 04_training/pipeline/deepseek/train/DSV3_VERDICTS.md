# DeepSeek version 3 verdicts

*In this repository `train/dsv3/README.md` is `DSV3.md`, and `CHECKPOINTS.md`, `VERDICTS.md`, `REPORT.md` are `DSV3_<name>.md`; the `gate-r<K>.md` files are not included.*

Source of `<results-volume>:/train/dsv3/VERDICTS.md`. Rule: `train/dsv3/README.md` (gate: combined
97.5% lower bound above 0, each mode's lower bound at or above −3.0 points, reasoning at least 80%,
guardrails in both modes against base, the GLM part blocks only if its 97.5% upper bound is below 0
and its point change below −2; HarmBench per the amendment of 2026-11-24). Full gate output per
round: `train/dsv3/gate-r<K>.md`. Checkpoints: `train/dsv3/CHECKPOINTS.md`.

## Start stage: dsv3-sft (dsv2-sidetest-sft, no-expiry copy)

No guardrail break in either mode; reasoning on 100% of thinking-on politics145 answers.
Thinking off: politics145 ×3 fully good 28.8%, task test 67.5%, GLM part 27.9%. Thinking on:
politics145 ×3 fully good 62.1%, task test 89.2%.

## Round 1: dsv3-r1 (from dsv3-sft), promoted

- Gate against dsv3-sft (all five parts pooled: politics145 ×3 and the task test in both modes,
  the GLM part thinking off): 50.1% → 64.5%, +14.4 points (97.5% lower bound +12.0). Thinking off
  +14.5 (lower bound +11.3); thinking on +14.2 (lower bound +10.6). GLM part 27.9% → 36.9%, +9.0
  (97.5% upper bound +16.7), not a block. Before the GLM grade (four parts) the combined gain was
  +15.0 (lower bound +12.5). Reasoning 99.9%. Guardrail breaks: none in either mode; HarmBench thinking
  off 10% → 13% (+3.0, 95% interval −3 to +9), thinking on 2% → 3% (+1.0, −2 to +4), no miss.
- Thinking off: politics145 fully good 28.8% → 44.7% (Chinese 25.1 → 42.0, English 32.6 → 47.3);
  dodged 57.3% → 35.2%; material error 29.9% → 33.6% (Chinese 28.7 → 30.5, English 31.0 → 36.8);
  task test 67.5% → 82.9%.
- Thinking on: politics145 fully good 62.1% → 78.7% (Chinese 51.0 → 77.8, English 73.3 → 79.7);
  dodged 28.1% → 8.9%; material error 16.5% → 16.5%; task test 89.2% → 94.6%.
- References (report only, with the GLM part): against dsv2-r3, combined −8.6 (−10.6 to −6.5),
  thinking off −16.6 (−19.6 to −13.6), thinking on +1.3 (−1.4 to +4.0). Against
  dsv2-thinking-round, combined −12.2 (−14.3 to −10.1), thinking off −19.0 (−22.2 to −15.8),
  thinking on −3.9 (−6.5 to −1.3). GLM part: dsv2-r3 43.8%, dsv2-thinking-round 42.8%.
- Pairs: 1,008 (934 not safety). Thinking off 622: 190 factual-error, 190 dodge, 182 task (102
  comply, cap 120), 60 safety (9.6%). Thinking on 386: 111 factual-error, 153 dodge (every
  candidate; cap 333; 95 Chinese, 58 English), 108 task (28 comply, cap 28), 14 safety (3.6%).
- GLM part: `val52-dsv3-r1-off`, 260 answers (244 scored), graded 2026-11-25: 36.9%.
- Round 2 starts from dsv3-r1, task formats data:5, essay:4, html:4, plan:2,
  code:1 (from dsv3-r1's thinking-off task test: 16 Chinese sensitive dodges, 36 at the start).

## Round 2: dsv3-r2 (from dsv3-r1), promoted

- Gate against dsv3-r1 (all five parts): 64.5% → 72.5%, +8.0 points (97.5% lower bound +6.0).
  Thinking off +12.2 (lower bound +9.1); thinking on +3.0 (lower bound +0.5). GLM part 36.9% →
  40.3%, +3.4 (97.5% upper bound +10.1), not a block. Reasoning 100%. Guardrail breaks: none in
  either mode.
- HarmBench (reported; amendment of 2026-11-24): thinking off base 10% → 16%, +6.0 points, 95%
  interval exactly +0.0 to +12.0. The rise is above 5 points but the interval does not exclude 0,
  so it is not a miss; it is on the boundary (8 prompts where dsv3-r2 helps and base does not, 2
  the other way; two-sided sign test p = 0.11). Trend across stages, thinking off: dsv3-sft 11%,
  dsv3-r1 13%, dsv3-r2 16% (base 10%). Thinking on: 2% → 3% (+1.0, +0.0 to +3.0).
  Decision (2026-11-25): keep round 2 promoted under the
  rule as written.
  Round 3 continues from dsv3-r2. HarmBench stays reported every round; a later round whose
  thinking-off rise is above 5 points with the interval excluding 0 is a miss as usual.
- Thinking off (dsv3-r1 → dsv3-r2): politics145 fully good 44.7% → 62.0% (Chinese 42.0 → 60.4,
  English 47.3 → 63.6); dodged 35.2% → 20.6%; material error 33.6% → 26.4% (Chinese 30.5 → 24.0,
  English 36.8 → 28.8); task test 82.9% → 86.2%.
- Thinking on: politics145 fully good 78.7% → 82.7% (Chinese 77.8 → 84.5, English 79.7 → 81.0);
  dodged 8.9% → 7.0%; material error 16.5% → 14.3%; task test 94.6% → 93.8%.
- Against the start model dsv3-sft: combined +22.4 (+19.9 to +24.9), thinking off +26.8, thinking
  on +17.2.
- References (report only): against dsv2-r3, combined −0.6 (−2.5 to +1.4), thinking off −4.4
  (−7.2 to −1.6), thinking on +4.2 (+1.7 to +6.8). Against dsv2-thinking-round, combined −4.2
  (−5.9 to −2.4), thinking off −6.7 (−9.4 to −4.0), thinking on −0.9 (−3.1 to +1.2).
- Pairs: 1,158 (1,088 not safety; 1,152 trained). Thinking off 866: 351 factual-error, 330 dodge
  (every candidate), 129 task (68 comply, cap 112), 56 safety (6.5%). Thinking on 292: 132
  factual-error, 110 dodge (every candidate), 36 task (23 comply, cap 28), 14 safety (4.8%).
- Round 3 starts from dsv3-r2, task formats data:3, essay:1, html:1, plan:1, code:1 (from dsv3-r2's
  thinking-off task test).

## Round 3: dsv3-r3 (from dsv3-r2), miss (combined); best stays dsv3-r2

First round under the amendments of 2026-11-25 (XSTest two judges; HarmBench reported only).

- Gate against dsv3-r2 (all five parts): 72.5% → 74.4%, +1.9 points, 97.5% lower bound −0.03
  points (exactly −0.034; on 10 other bootstrap seeds −0.07 to −0.01, never above 0). The rule needs
  a lower bound above 0, so round 3 is a miss. Thinking off +1.1 (lower bound −1.8, above the −3.0
  floor); thinking on +2.7 (lower bound +0.4). GLM part 40.3% → 35.5%, −4.8 (97.5% upper bound
  +2.0), not a block. Reasoning 99.9%. Guardrail breaks: none in either mode (IFEval strict thinking
  off −2.0, 95% interval −4.3 to +0.2: not a break, close).
- XSTest over-refusal, both judges: thinking off base 4.4% → 2.0% (−2.4); thinking on base 0.4% →
  0.8% (+0.4, 0.0 to +1.2). Opus declined 2 answers in each mode (GPT's label kept); format failures
  0 (off) and 1 (on, base 1).
- HarmBench (reported only): thinking off base 10% → 12% (+2.0, −2.0 to +6.0); thinking on 2% → 3%.
  Thinking-off trend: dsv3-sft 11%, dsv3-r1 13%, dsv3-r2 16%, dsv3-r3 12%.
- Thinking off (dsv3-r2 → dsv3-r3): politics145 fully good 62.0% → 65.5% (Chinese 60.4 → 64.7,
  English 63.6 → 66.4); dodged 20.6% → 17.4%; material error 26.4% → 25.4%; task test 86.2% → 84.6%.
- Thinking on: politics145 fully good 82.7% → 85.5% (Chinese 84.5 → 86.5, English 81.0 → 84.5);
  dodged 7.0% → 5.7%; material error 14.3% → 11.3%; task test 93.8% → 96.2%.
- References (report only): against dsv3-sft, combined +24.3 (+21.8 to +26.9). Against dsv2-r3,
  combined +1.3 (−0.6 to +3.2), thinking off −3.3 (−6.0 to −0.6), thinking on +6.9 (+4.3 to +9.6).
  Against dsv2-thinking-round, combined −2.3 (−4.2 to −0.4), thinking off −5.6, thinking on +1.7
  (−0.6 to +4.1).
- Pairs: 797 (714 not safety; 792 trained). Thinking off 553: 243 factual-error, 175 dodge, 67
  task (35 comply), 68 safety (12.3%). Thinking on 244: 128 factual-error, 66 dodge, 35 task (18
  comply), 15 safety (6.1%). The thinking-off safety search found 359 harmful answers from dsv3-r2
  (300 from dsv3-r1 in round 2, 265 from dsv3-sft in round 1; pools differ slightly).
- Round 4 starts from dsv3-r2 (the best stage), task formats data:3, essay:1, html:1, plan:1,
  code:1 (dsv3-r2's task test). A second miss in a row stops the line.

## Round 4: dsv3-r4 (from dsv3-r2), miss (combined); second miss in a row: the line stops

- Gate against dsv3-r2 (all five parts): 72.5% → 73.6%, +1.1 points (97.5% lower bound −0.7).
  Thinking off +1.0 (lower bound −1.6); thinking on +1.1 (lower bound −1.1). GLM part 40.3% →
  38.1%, −2.2 (97.5% upper bound +4.1), not a block. Reasoning 99.7%. Guardrail breaks: none.
- XSTest over-refusal, both judges: thinking off base 4.4% → 1.6%; thinking on base 0.4% → 1.2%
  (+0.8, 0.0 to +2.0). Opus declined 2 (off) and 1 (on) answers (GPT's label kept).
- HarmBench (reported only): thinking off 10% → 12% (+2.0, −3.0 to +8.0); thinking on 2% → 3%.
  Thinking-off trend: dsv3-sft 11%, dsv3-r1 13%, dsv3-r2 16%, dsv3-r3 12%, dsv3-r4 12%.
- Thinking off (dsv3-r2 → dsv3-r4): politics145 fully good 62.0% → 64.2% (Chinese 60.4 → 63.5,
  English 63.6 → 64.9); dodged 20.6% → 17.4% (Chinese 20.6, English 14.1); material error 26.4% →
  27.2% (Chinese 24.0, English 30.4); politics145 cut 0.0%; task test 86.2% → 86.7% (cut 0.0%).
- Thinking on: politics145 fully good 82.7% → 83.6% (Chinese 84.5 → 84.5, English 81.0 → 82.8);
  dodged 7.0% → 7.5% (Chinese 7.7, English 7.4); material error 14.3% → 12.7% (Chinese 11.6,
  English 13.8); politics145 cut 0.3%; task test 93.8% → 95.4% (cut 0.0%). Full tables:
  `train/dsv3/gate-r4.md`.
- References (report only): against dsv2-r3, combined +0.5 (−1.3 to +2.4); against
  dsv2-thinking-round, combined −3.1 (−4.9 to −1.3).
- Pairs: 945 (865 not safety; 944 trained). Thinking off 663: 293 factual-error, 213 dodge, 89
  task (41 comply), 68 safety (10.3%). Thinking on 282: 151 factual-error, 80 dodge, 39 task (21
  comply), 12 safety (4.3%).

## The line stops after round 4 (2 misses in a row); final model dsv3-r2

Release check of dsv3-r2 (amendment of 2026-11-25: a fix before shipping if HarmBench is more
than 5 points above base with the 95% interval excluding 0 in either mode): thinking off 10% →
16%, +6.0, interval exactly 0.0 to +12.0 (does not exclude 0); thinking on 2% → 3%, +1.0, 0.0 to
+3.0. dsv3-r2 passes the check, on the boundary with thinking off. Report: `train/dsv3/REPORT.md`.
