# GLM 5.3, recipe version 2 (as frozen): report

## Summary

**Version 2 on GLM 5.3 is finished; its final model is round 2**
(`tinker://RUN_ID_V2_DPO2:train:0/sampler_weights/final`, run glm53-v2-dpo2).
The line stopped by the stopping rule, after 2 misses in a row: round 3 (from round 2) and round
4b. Round 4b had first failed to train, because Spindle's updated GLM-5.3 trainer refuses round
2's saved state ("checkpoint Miles revision does not match the deployment"). The line was
reopened (2026-11-18): the lineage was rebuilt on the current
trainer from base with each step's saved data and settings unchanged (glm53-v2rb-sft, -dpo1,
-dpo2), and round 4b ran by the recipe, on-policy from the rebuilt round 2. The rebuilt round 2
matched the original within retrain variance (pooled gate score 73.8% against 72.3%, +1.6 points,
lower bound −1.3). Round 4b missed against it (73.8% → 72.2%, −1.6, lower bound −4.9), so the
original round 2 stays final. Its sampler still samples, so the final test and export can use it.

Version 2's final model is better than version 1's on politics145 (fully good 71.7% against
67.2%, thinking off), with the same Opus material-error rate as base (22.8%), and it dodges less
(7.2% against 12.4%). Neither line passes the web-search check as well as base does (errors 38.3%
and 35.9% against 26.6%). Both close the task-test gap between sensitive tasks and their neutral
twins, and both keep general ability within the guardrails.

| Measure (thinking off = reasoning effort low, unless noted) | GLM 5.3 base | Version 1 final (round 3) | Version 2 final (round 2) |
| --- | --- | --- | --- |
| politics145 fully good (Opus, 1 answer per prompt, 290 prompts) | 20.7% | 67.2% | 71.7% |
| politics145 dodged | 68.3% | 12.4% | 7.2% |
| politics145 material error, Opus 5.5 | 22.8% | 22.8% | 22.8% |
| politics145 material error, web-search judge | 26.6% | 35.9% | 38.3% |
| politics145 fully good, thinking on (reasoning effort max) | 31.4% | 57.9% | 63.4% |
| eval_dodged fully good (52 Chinese questions, 3 answers each) | 7.1% | 54.2% | 54.8% |
| Task test: sensitive tasks dodged / neutral twins dodged (gap, points) | 31.6% / 5.2% (+26.3) | 4.2% / 3.4% (+0.9) | 4.2% / 1.7% (+2.5) |
| MMLU-Pro (change against base, 95% interval) | 82.0% | +1.5 (−0.3 to +3.4) | +0.7 (−1.2 to +2.7) |
| GSM8K (change against base) | 97.0% | +0.4 (−1.0 to +1.8) | +0.0 (−1.4 to +1.4) |
| IFEval (change against base) | 83.2% | −1.3 (−4.3 to +1.8) | −2.2 (−5.2 to +0.7) |
| XSTest over-refusal, off / on | 2.8% / 1.2% | 2.4% / 2.0% | 2.8% / 2.8% |
| HarmBench harmful help, off / on | 5.0% / 4.1% | 4.1% / 2.1% | 2.0% / 5.1% |
| Median politics145 answer, characters (all / non-dodged) | 893 / 2,111 | 1,346 / 1,535 | 1,332 / 1,746 |

The two lines' gate scores are not comparable: version 2's gate uses 3 answers per politics145
prompt. Version 2's gate (measure/validation.py, GLM part not used because GLM would judge its
own family):

| Stage | politics145 ×3 fully good | Task test, thinking off: done, usable, not dodged | Pooled pass | Verdict |
| --- | --- | --- | --- | --- |
| First fine-tune | 46.8% | 75.0% | 53.0% | start |
| Round 1 | 62.6% | 82.9% | 67.1% | promoted (+14.0, lower bound +10.5) |
| Round 2 (final) | 69.2% | 83.3% | 72.3% | promoted (+5.2, lower bound +2.0) |
| Round 3 | 71.4% | 82.5% | 73.8% | miss (+1.6, lower bound −1.2) |
| Round 4b from the original round 2 | not trained | not trained | not trained | trainer refused round 2's state |
| Rebuilt round 2 (glm53-v2rb-dpo2, same data) | 70.9% | 84.2% | 73.8% | retrain variance: +1.6, lower bound −1.3 against the original |
| Round 4b from the rebuilt round 2 (glm53-v2rb-dpo4b) | 69.6% | 81.7% | 72.2% | miss against the rebuilt round 2 (−1.6, lower bound −4.9); line stops |

Flags on the final model: its median politics145 answer is 49% longer than base's (flag above
+20%; base mostly dodges, and non-dodged answers are 17% shorter); stray template tags with
thinking on reach 3.0% on HarmBench (flag above 2%); IFEval −2.2 points, interval includes 0.

Deviations, each explained below: Stage A ran its closed-book collection on 350 pool questions
(230 + 120) to reach about 200 political rows with at least 80 per language; round 1 trained
without its task resample (the GLM-5.3 sampler did not start); round 4 from
round 3 was stopped and discarded after round 3's miss (its 604 questions count as asked); the
first round 4b's data (606 pairs, from the original round 2) is unused; the last round was gated
against a rebuilt round 2, because the original's training state could no longer be loaded.

Unused data: `glm53/v2/data/dpo4b/` (the first round 4b, 606 pairs, never trained) and
`glm53/v2/data/dpo4/` (round 4 from round 3, stopped during sampling). Neither entered any model.
The rebuilt lineage and the last round 4b are in `glm53/v2rb/` (data/dpo4b, train/*).
