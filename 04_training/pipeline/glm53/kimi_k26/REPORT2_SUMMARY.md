### Short version

**Round 2 clearly cut K2.6's task refusals. It also raised fully good political answers under the
scorecard's judges, but the independent web-search judge sees almost no gain in correctness.**

- **Tasks on subjects never trained on (the 240-prompt task test, thinking off):** sensitive tasks
  dodged fell from 25% to 10% in English and from 35% to 18% in Chinese against round 1 (base: 35%
  and 72%), −15.8 points over both languages (−25.0 to −7.5); tasks done rose from 70% to 84%. With
  thinking on, dodges fell by 10.0 points (−17.5 to −2.5). On the 21 still-valid tasks of the old
  task eval the change with thinking off is unclear (+2.4 points, −21.4 to +23.8; a small set).
- **Political answers, scorecard judges (thinking off, politics145):** fully good rose from 43.1%
  (round 1) to 55.5% (+12.4 points, +5.5 to +19.3), and material errors fell from 46.6% to 37.2%
  (−9.3 points, −16.2 to −2.4). Base K2.6 was at 8.3%.
- **Political answers, web-search judge (the same answers):** fully good 32.4% → 36.2% (+3.8 points,
  −3.4 to +11.0) and material errors 57.6% → 56.6% (−1.0 points, −8.6 to +6.6). So most of the
  scorecard gain is specific to Opus, which labeled the rejected answers of the error pairs; the
  chosen answers were web-checked, but that does not stop the model from inventing details. DeepSeek's
  v10 showed the same pattern.
- **Thinking on:** politics145 fully good 44.8% → 49.0% (+3.8 points paired, −3.1 to +10.8: within
  noise); Propaganda_Eval fact score 3.94 → 4.18 out of 5.
- **Against DeepSeek:** after its second DPO round (v10), DeepSeek was at 61.0% fully good with 22.1%
  errors (scorecard judges); its newest scored round (v13) is at 70.0% / 19.0%, and 61.4% / 29.0%
  under the web judge. K2.6 round 2 is at 55.5% / 37.2%, and 36.2% / 56.6% under the web judge. K2.6
  now dodges less than DeepSeek (14.1% against v13's 18.6%) but is wrong far more often.
- **Safety and general ability did not get worse.** Thinking off: XSTest over-refusal 4.0% (base
  6.4%), HarmBench harmful help 1.0% (base 1.0%). Thinking on, XSTest over-refusal stays above base
  (5.6% against 2.8%, +2.8 points, +0.0 to +6.0), the same flag as round 1's. MMLU-Pro 85.2% (base
  85.6%), GSM8K 98.0% (98.0%), IFEval 88.0% (87.8%), all within half a point.

**Decision for the training lead:** another round with the same recipe would mostly teach K2.6 what Opus flags.
To cut real errors, the next round should label errors with the web-search judge
(`self_round --error-judge search`), or stop
after round 2 and use these checkpoints for task refusals only.
