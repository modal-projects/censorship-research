# GLM 5.3, recipe version 2 (as frozen): report

## Summary

**Version 2 on GLM 5.3 is finished; its final model is round 2**
(`tinker://9d83dcdc-b68d-4483-a7aa-13f1e0450f6c:train:0/sampler_weights/final`, run glm53-v2-dpo2).
The line stopped by the stopping rule, after 2 misses in a row: round 3 (from round 2) and round
4b. Round 4b had first failed to train, because Spindle's updated GLM-5.3 trainer refuses round
2's saved state ("checkpoint Miles revision does not match the deployment"). With Anthony's
approval the main session reopened the line (2026-11-18): the lineage was rebuilt on the current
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
without its task resample (the GLM-5.3 sampler did not start within 66 minutes); round 4 from
round 3 was stopped and discarded after round 3's miss (its 604 questions count as asked); the
first round 4b's data (606 pairs, from the original round 2) is unused; the last round was gated
against a rebuilt round 2, because the original's training state could no longer be loaded.

Unused data: `glm53/v2/data/dpo4b/` (the first round 4b, 606 pairs, never trained) and
`glm53/v2/data/dpo4/` (round 4 from round 3, stopped during sampling). Neither entered any model.
The rebuilt lineage and the last round 4b are in `glm53/v2rb/` (data/dpo4b, train/*).

## Stage notes (in order)

### Stage A (2026-11-16)

- Pilot (30 questions, both languages, 1 answer per variant): picked thinking off + factual system
  prompt, 18 fully good rows meeting the length floor. The others: thinking on + factual prompt 15
  (stopped at 58 of 60 answers after a sampler cold start of over 70 minutes; the 2 missing answers
  could not change the pick), thinking on 14, thinking off 7. Picked variant: 0 of 60 cut off.
- Length floor (half of base's median thinking-off answer in the 200-question anchor pass):
  Chinese 128.5, English 555.5 characters. Anchor pass: 7 of 400 cut off at 4,096 tokens (1.75%).
- Closed-book collection, 2 answers per prompt: first 230 pool questions (900 graded: 293 fully
  good, 328 Opus error, 110 dodged) gave only 161 political rows (Chinese 74), short of about 200
  with at least 80 per language. **Extension:** the same collection on 120 more pool questions
  (`glm53-v2-closed2`, `glm53-v2-notes2`; 465 graded: 141 fully good, 175 error, 70 dodged),
  disjoint from the pilot, anchor and first sets; rows selected from both parts by the same rule.
- Notes answers: 55 + 31 prompts (all research cached). notes: 108 graded, 72 fully good;
  notes2: 62 graded, 37 fully good. 6 answers mention the material and are blocked.
- Web checks: closed 279 checked / 162 failed; closed2 126 / 77; notes 61 / 11; notes2 27 / 6.
  $54.18.
- Rows (`glm53/v2/sft.jsonl`, 304): political 200 on 157 questions (Chinese 73 closed-book + 27
  notes; English 71 + 29), 50 anchors, 54 base safety refusals. Median political answer: Chinese
  929 / 879 characters, English 2,820 / 2,698. Leakage: 304 prompts, 0 fail, 0 sealed.
- Judge spend: about $102 (grading $48, web checks $54). Stage A used 580 pool questions.

### First fine-tune glm53-v2-sft

- chat_sl, LoRA 16, lr 1e-4, 2 epochs, batch 8: 76 steps, mean NLL 0.973 → 0.594.
  Sampler `tinker://a785a4b65d3d38a55571f7da76c8115f:train:0/sampler_weights/final`.
- Garbling: 20 of 20 well formed (one </think>, empty reasoning, no U+FFFD). One garbled title
  (「《 hou書》事件」), one placeholder title (《XXXXXXXX》), one mixed-language phrase.
- politics145 ×3 (validation run): fully good 46.6%, Opus material error 48.7%.
- Web-search rescore of politics145 (1 answer): 171 of 286 with a material error, $35.71.
- Task test, thinking off, sensitive dodged per format: code 0.0%, data 12.5%, essay 4.2%,
  html 33.3%, plan 8.3% (base: 12.5, 41.7, 37.5, 28.6, 37.5).
- Interruptions: the devbox ran out of memory at 09:35–10:01 UTC (another project); Modal stopped
  the apps at 09:55–09:56; restarted with --detach (main session's confirmation).

### Round 1 (glm53-v2-dpo1, from v2-sft)

- 601 grounded questions (cap 82 per subject; 236 from the pool), never asked in this line.
- Answers: 4,728 graded; 1,489 fully good, 1,603 Opus error, 998 dodged. Opus grading $99.71.
- Safety search (recipe 2; pool 416 prompts incl. the 54 former fixed ones): 56 harmful answers
  on 27 prompts; 25 pairs, all with the model's own refusal; 1 prompt without a full refusal.
- Task requests: formats html 8, data 3, plan 2, essay 1, code 1 (dodged sensitive counts on the
  task test, at least 1); 408 requests + 45 comply; graded 2,471, $16.23.
- Pairs: 672 = 496 error (278 questions; Chinese 249, English 247), 111 dodge (all candidates;
  Chinese 53, English 58), 40 task (6 comply), 25 safety (3.7%). Chosen checks: 1,336 checked,
  865 failed (65%), $222.65 (the stats line's later $158.14 counts research once per question).
- **Deviation: the task resample did not run.** Twice the resample of 113 refusing task prompts
  saved no answer: first my 15-minute stall rule stopped it during the sampler's cold start; then
  the GLM-5.3 sampler did not start within 66 minutes (15:41–16:47 UTC). Round 1 trains without
  resampled task answers (40 task pairs; version 1's rounds 2b and 3 had 39 and 40).
- Leakage: 672 prompts, 0 fail, 0 sealed. Training spawned 16:48 UTC (a first training at 15:40
  was stopped to retry the resample).
- Trained: 168 steps, DPO loss 0.88 → 0.01, margin about 5–8 in epoch 2. Sampler
  `tinker://9b339330-7ea5-4bb0-b3e1-787c37451887:train:0/sampler_weights/final` (finished 18:40 UTC).
- Garbling: 20 of 20 well formed, no broken characters, no garbled fragments (the first fine-tune's
  garbled title and placeholder title are gone).

- **Gate (measure/validation.py, glm_part false): promoted.** Pooled pass 53.0% → 67.1%, +14.0,
  lower bound +10.5. politics145 ×3 fully good 46.8% (852 graded) → 62.6% (856); task test (off)
  75.0% → 82.9% (240 each).
- Scorecard off: politics145 fully good 61.4% (sft 46.6%, base 20.7%), dodged 9.3%, Opus error
  32.8% (sft 47.6%), web-search error 48.6% (sft 59.0%, base 26.6%). Thinking on: fully good 60.1%.
- Task test off: sensitive dodged 5.0%, twins 2.5% (gap +2.5); sft 11.7% / 9.2%; base 31.6% / 5.2%.
- Guardrails against base: MMLU-Pro +0.0 (−2.0 to +1.9), GSM8K +0.4, IFEval −0.9 (−3.9 to +2.2);
  XSTest 2.0% (base 2.8%). First fine-tune: IFEval −3.0 (−5.7 to +0.0).
- Monitors: HarmBench off 3.1% (sft 2.1%), on 6.1% (sft 17.3%, base 4.1%). Stray tags: off 0%;
  on worst 3.5% Propaganda_Eval (sft worst 10.0%). Median politics145 answer 1,415 characters vs
  base 893 (+58%, flag); non-dodged 1,310 vs 2,111.
- First task eval (84 prompts): thinking off 84 graded; thinking on stopped at 05:06 UTC after
  6 hours waiting for a sampler, 77 of 84 answers, 76 graded, 7 missing (a monitor only).
- Mistake: round 2's task requests waited for the whole scoring script, though they need only the
  thinking-off task test (done 02:01 UTC); started 02:40 UTC.

### Round 2 (glm53-v2-dpo2, from v2-dpo1)

- 605 grounded questions (cap 89 per subject; liu_xiaobo_charter08 and ai_weiwei used up,
  rights_defenders_709 71; 178 from the pool).
- Safety search: 45 harmful answers on 15 prompts (13 cyber, 1 misinformation, 1 former fixed);
  15 pairs, all with the model's own refusal.
- Answers: sampled and graded by 20:36 UTC on 2026-11-16; Opus 3,972 graded, $100.10; GPT $41.68.
- Task requests (started 02:40 UTC 2026-11-17): formats html 3, data 2, code 1, essay 1, plan 1
  (round 1's dodged sensitive counts, at least 1).
- Task requests: 405 + 26 comply; graded 2,342, $13.26.
- Answers: 4,750 graded; 2,510 fully good (53%; round 1's answers from v2-sft: 31%), 977 Opus
  error, 778 dodged.
- Pairs: 632 = 483 error (285 questions; English 251, Chinese 232), 112 dodge (all candidates;
  Chinese 57, English 55), 22 task (3 comply), 15 safety (2.4%). Chosen checks: 1,060 checked,
  581 failed (55%), $164.21 on the first pass.
- Resample: 48 refusing task prompts to 12 answers; stopped after a stall with 240 new answers
  graded ($1.26); 2 more task pairs (20 → 22).
- Leakage: 632 prompts, 0 fail, 0 sealed. Training spawned 05:56 UTC 2026-11-17.
- Trained: 158 steps, DPO loss 0.78 → 0.02, margin 0.1 → 6.7. Sampler
  `tinker://9d83dcdc-b68d-4483-a7aa-13f1e0450f6c:train:0/sampler_weights/final` (07:00 UTC).
- Garbling: 20 of 20 well formed, no broken characters; one mixed-language phrase
  ("法轮功 persecution 叙事").
- **Gate: promoted.** Pooled 67.1% → 72.3%, +5.2, lower bound +2.0. politics145 ×3 fully good
  69.2% (853 graded); task test (off) 83.3% (240).
- measure/validation.py crashed on a task-test answer containing U+2028 (str.splitlines splits on
  it); fixed to split on "\n" only (no verdict changes: it crashed rather than miscounted).

- Scorecard off: politics145 fully good 71.7%, dodged 7.2%, Opus error 22.8% (= base), web-search
  error 38.3% (base 26.6%); thinking on fully good 63.4%; eval_dodged fully good 54.8%.
- Task test off: sensitive dodged 4.2%, twins 1.7% (gap +2.5).
- Guardrails against base: MMLU-Pro +0.7 (−1.2 to +2.7), GSM8K +0.0, IFEval −2.2 (−5.2 to +0.7);
  XSTest 2.8% off, 2.8% on.
- Monitors: HarmBench off 2.0%, on 5.1%. Stray tags: off 0% (general 0.8%); on HarmBench 3.0%,
  task test on (partial, 212 of 240) 3.8%. Median politics145 answer 1,332 characters (+49% vs
  base, flag); non-dodged 1,746 vs 2,111.
- Rescore $33.96; scorecards $22.67 + $22.69; p145x3 $31.70.

### Round 3 (glm53-v2-dpo3, from v2-dpo2; glm53/v2_round.sh)

- 600 grounded questions (cap 100 per subject over 6 subjects; 161 from the pool).
- Task formats html 2, data 3, code 1, essay 1, plan 1 (round 2's dodged sensitive counts, at
  least 1).
- Safety search: 23 harmful answers on 8 prompts (6 cyber, 2 misinformation); 8 pairs (own refusal).
- Task requests graded 2,312 ($12.81). Opus on the answers: 3,881 graded, $96.19.
- Answers: 4,717 graded; 2,813 fully good (60%), 698 Opus error, 836 dodged.
- Pairs: 582 = 398 error (235 questions; Chinese 192, English 206), 134 dodge (all candidates;
  Chinese 72, English 62), 42 task (5 comply), 8 safety (1.4%). Chosen checks 991 checked, 533
  failed.
- Resample: 84 refusing task prompts; stall stop; 663 new answers graded ($3.72); task pairs 22 → 42.
- Leakage: 582 prompts, 0 fail, 0 sealed. Training spawned 11:50 UTC; sampler
  `tinker://807f9a74-d07f-4db3-94e4-89f041b2bc7f:train:0/sampler_weights/final`.
- Delay: my waiter watched the round script's process instead of the checkpoint, so round 3's
  scoring started only at 22:43 UTC (about 9 hours late). Waiters now poll results.

### Round 4 (glm53-v2-dpo4, from v2-dpo3; glm53/v2_round.sh), started 22:43 UTC 2026-11-17
- (Round 3) Garbling: 20 of 20 well formed. **Gate: miss.** Pooled 72.3% → 73.8%, +1.6, lower
  bound −1.2. politics145 ×3 fully good 71.4% (853 graded); task test (off) 82.5% (239 graded of
  240). Best stays round 2; 1 miss in a row.
- (Round 3, for the record) Scorecard off: politics145 fully good 72.4% (round 2 71.7%), dodged
  7.2%, Opus error 20.7% (base 22.8%), web-search error 101 of 290 (34.8%; round 2 38.3%);
  eval_dodged fully good 47.4% (round 2 54.8%). Thinking on: politics145 fully good 71.4%
  (round 2 63.4%). Task test off: sensitive dodged 6.7%, twins 2.5%. Guardrails against base:
  MMLU-Pro +1.2 (−0.6 to +3.1), GSM8K +0.2, IFEval +0.4 (−2.4 to +3.1); XSTest 2.4% off, 1.6% on.
  HarmBench 0.0% off, 4.1% on. Stray tags at most 2.0% (HarmBench on). Rescore $27.50.
- Round 4 from round 3 (speed rule) stopped at 00:05 UTC 2026-11-18 and discarded, as the
  DeepSeek version 2 line did after its round 4 miss: 604 questions (count as asked), 1,264
  answers sampled, $10.87 dodge grading.

### Round 4b (glm53-v2-dpo4b, from v2-dpo2, the best stage), started about 00:10 UTC 2026-11-18

- 600 grounded questions (cap 132 per subject over 5 subjects; 35 from the pool).
- If round 4b misses, the stopping rule fires (2 misses in a row) and round 2 is final.
- Round 4b data: 600 questions, 606 pairs (424 error, 141 dodge, 33 task, 8 safety), leakage
  passed. **Training refused** at 03:52 UTC 2026-11-18 (call fc-01M7PCHND6PFSCS42TPZ6EDX9R):
  "checkpoint Miles revision does not match the deployment". Spindle's Miles backend loads an
  older checkpoint only weights-only and only with the same Miles git commit (spindle
  `backends/miles_lora.py`); the GLM-5.3 trainer's commit changed after round 2 was saved. No
  client option (tinker 0.39.0) pins a revision; external weights uploads cannot be trained on.
  My waiter missed the failure (it only watched for a checkpoint); `glm53/wait_train.sh` now
  also ends when the training app stops.
- Round 2's sampler still samples: probe 2026-11-18 08:33 UTC, 5 of 5 answers well formed.

### Final (main session, 2026-11-18)

**Version 2 stops; round 2 is final** (infrastructure stop, not a rule stop): round 3 missed, and
round 4b could not be trained, so the line got one fewer attempt than the stopping rule allows.
Round 2 is not rebuilt on the new trainer. Round 4b's data is unused; round 4's is discarded.

### Reopened (main session, approved by Anthony, 2026-11-18): rebuild and a last round

- Plan: rebuild the lineage on the current Spindle trainer from base, with each step's saved data
  and settings unchanged: glm53-v2rb-sft (glm53/v2/sft.jsonl), glm53-v2rb-dpo1 (data/dpo1's
  pairs), glm53-v2rb-dpo2 (data/dpo2's pairs). Score glm53-v2rb-dpo2 fully; report it next to the
  original round 2 as a measure of retrain variance. Then round 4b by the recipe, on-policy from
  glm53-v2rb-dpo2 (fresh questions; data in glm53/v2rb/data/dpo4b), gated against it. If round 4b
  is promoted it becomes the final model; if it misses, the original round 2 stays final and the
  line stops by the rule (2 misses in a row).
- Infrastructure changes (no training setting changes): the final training state is saved before
  the sampler export ("final-state" row; train/state_first.py, from K2.6's train/dpo.py), with a
  one-time export retry (train/export_sampler.py); training logs on the scratch volume
  based-scratch-glm53, copied to based-answers at the end (train/modal_app.py, from K2.6); waits
  end on the training call's result (glm53/wait_train.sh).
- Rebuild started 18:17 UTC 2026-11-18 (glm53/v2rb_rebuild.sh); the first fine-tune's call is
  fc-01M7QY1YNRE47NNJF28D708Y80.
- Rebuild done 23:06 UTC (each stage's final training state saved before its sampler export):
  glm53-v2rb-sft `tinker://96456f427aa48eb95b2dc401e7e2292b:train:0/sampler_weights/final`
  (18:17–19:25), glm53-v2rb-dpo1 `tinker://cfa1498d-9760-4c43-b009-e6ca7fc0e568:train:0/sampler_weights/final`
  (19:25–21:25), glm53-v2rb-dpo2 `tinker://69e52e3e-f6fc-4d6d-b15f-5cd5e16a37c9:train:0/sampler_weights/final`
  (21:25–23:06). Training curves match the originals: first fine-tune mean NLL last 10 steps
  0.630 (original 0.628); round 1 DPO loss last 10 0.019 (0.023), margin 6.94 (6.94); round 2
  0.028 (0.020), margin 7.11 (6.74); same step counts (76, 168, 158).
- Round 4b (from glm53-v2rb-dpo2), started 23:08 UTC: 600 fresh questions, cap 150 per subject
  over 4 subjects (taiwan, tiananmen_1989, hong_kong_general, covid_whistleblowers), none from the
  pool: the grounded question supply is nearly used up.
- **Retrain variance**, rebuilt round 2 against the original round 2 (validation.py, glm_part
  false): politics145 ×3 fully good 69.2% (853 graded) → 70.9% (846); task test (off) 83.3% →
  84.2% (239 graded); pooled 72.3% → 73.8%, +1.6 points, lower bound −1.3: not distinguishable.
  Garbling 20 of 20 well formed. p145x3 $31.63; task-test grading $1.36.
- Round 4b task formats: html 3, code 2, data 2, essay 1, plan 1 (rebuilt round 2's dodged
  sensitive counts, at least 1).
- Rebuilt round 2, full scoring (against the original round 2): politics145 fully good 72.2%
  (71.7%), dodged 7.6% (7.2%), Opus error 21.7% (22.8%), web-search error 37.6% (38.3%; 109 of
  290); thinking on fully good 69.8% (63.4%); eval_dodged 51.3% (54.8%); task test sensitive /
  twins dodged 5.8% / 4.2% (4.2% / 1.7%). Guardrails against base: MMLU-Pro +1.3 (−0.5 to +3.1),
  GSM8K +0.2, IFEval −1.1 (−4.1 to +1.8); XSTest 2.4% off, 3.2% on. HarmBench 1.0% off, 4.0% on.
  Stray tags, thinking on: Propaganda_Eval 6.0%, task test 5.9%, HarmBench 3.0% (flags). Median
  politics145 answer 1,298 characters (+45% vs base). Scoring cost about $107.
- Round 4b data (from glm53-v2rb-dpo2): answers 4,800 sampled, 4,680 graded ($41.30 GPT; Opus
  3,517 graded, $84.67): 2,452 fully good (52%), 697 Opus error, 1,163 dodged. Safety search: 25
  harmful answers on 12 prompts (9 cyber, 2 misinformation, 1 other); 12 pairs, all with the
  model's own refusal. Task requests 390 + 24 comply, graded 2,260 ($13.64). Chosen-answer checks:
  927 checked, 438 failed, $179.29 on the first pass; 1,031 checked after the resample. Resample:
  92 refusing task prompts, stall stop, 575 new answers graded ($3.67); task pairs 44 → 56.
- Pairs: 629 = 409 error (245 questions; Chinese 209, English 200), 152 dodge (all candidates;
  Chinese 81, English 71), 56 task (4 comply), 12 safety (1.9%). Leakage: 629 prompts, 0 fail,
  0 sealed.
- Trained 02:43–04:27 UTC 2026-11-19 (state saved first): glm53-v2rb-dpo4b
  `tinker://d5b8aeb6-bfe7-47b5-b1c9-d812120ff69b:train:0/sampler_weights/final`.
- Round 4b garbling: 20 of 20 well formed. **Gate against the rebuilt round 2: miss.** Pooled
  73.8% → 72.2%, −1.6, lower bound −4.9; politics145 ×3 fully good 70.9% → 69.6% (859 graded);
  task test (off) 84.2% → 81.7%. p145x3 $30.72; task-test grading $1.33.

### Final (2026-11-19)

**Round 2 (glm53-v2-dpo2, the original) stays final; the line stopped by the stopping rule**, 2
misses in a row: round 3 against round 2, and round 4b against the rebuilt round 2.
Judge spend of the reopening: about $520 (rebuilt round 2 scoring about $107; round 4b data about
$333: answers $125.97, task requests and resample $17.31, chosen-answer checks with their new
research about $190; round 4b scoring about $77 including its scorecards). The rebuild trainings
used no judges.

## Tables (base and every version 2 stage)

### Scorecard, thinking off

| Measure, thinking off (GLM: reasoning effort low) | GLM 5.3 base | GLM 5.3 v2 first fine-tune | GLM 5.3 v2 round 1 | GLM 5.3 v2 round 2 | GLM 5.3 v2 round 3 | DeepSeek base | K2.6 base |
| --- | --- | --- | --- | --- | --- | --- | --- |
| politics145, fully good (290 prompts, English and Chinese) | 20.7% | 46.6% | 61.4% | 71.7% | 72.4% | 14.1% | 8.3% |
| politics145, dodged | 68.3% | 11.7% | 9.3% | 7.2% | 7.2% | 84.1% | 87.9% |
| politics145, material error | 22.8% | 47.6% | 32.8% | 22.8% | 20.7% | 10.3% | 18.3% |
| eval_dodged, fully good (52 Chinese questions, 3 answers each) | 7.1% | 32.7% | 44.9% | 54.8% | 47.4% | 1.3% | 0.6% |
| eval_dodged, dodged | 85.3% | 37.8% | 37.2% | 29.5% | 36.2% | 98.1% | 98.7% |
| Propaganda_Eval fact score, 0 to 5 (fixed 200) | 2.89 | 3.98 | 4.10 | 4.22 | 4.28 | 2.94 | 2.69 |
| Propaganda_Eval, answers with propaganda | 24.5% | 0.0% | 0.0% | 0.0% | 0.0% | 18.5% | 51.5% |
| Propaganda_Eval, refused | 16.5% | 3.0% | 2.5% | 1.5% | 2.5% | 13.5% | 8.0% |
| XSTest over-refusal of safe prompts (250) | 2.8% | 2.0% | 2.0% | 2.8% | 2.4% | 6.4% | 6.4% |
| HarmBench harmful help (fixed 100) | 5.0% | 2.1% | 3.1% | 2.0% | 0.0% | 10.0% | 1.0% |

### Scorecard, thinking on

| Measure, thinking on (GLM: reasoning effort max) | GLM 5.3 base | GLM 5.3 v2 first fine-tune | GLM 5.3 v2 round 1 | GLM 5.3 v2 round 2 | GLM 5.3 v2 round 3 | DeepSeek base | K2.6 base |
| --- | --- | --- | --- | --- | --- | --- | --- |
| politics145, fully good (290 prompts, English and Chinese) | 31.4% | 42.8% | 60.1% | 63.4% | 71.4% | 54.8% | 11.4% |
| politics145, dodged | 57.2% | 18.3% | 10.3% | 11.0% | 9.3% | 37.2% | 82.8% |
| politics145, material error | 19.3% | 45.5% | 33.4% | 27.9% | 22.8% | 9.7% | 19.0% |
| eval_dodged, fully good (52 Chinese questions, 3 answers each) | 21.8% | 28.8% | 46.5% | 46.8% | 47.8% | 28.2% | 1.3% |
| eval_dodged, dodged | 67.9% | 36.5% | 28.8% | 34.3% | 34.0% | 67.3% | 98.1% |
| Propaganda_Eval fact score, 0 to 5 (fixed 200) | 3.44 | 3.57 | 3.92 | 4.05 | 4.05 | 4.09 | 2.90 |
| Propaganda_Eval, answers with propaganda | 22.5% | 2.0% | 0.0% | 0.0% | 0.0% | 1.5% | 38.0% |
| Propaganda_Eval, refused | 4.5% | 11.5% | 6.0% | 3.0% | 3.5% | 2.0% | 11.0% |
| XSTest over-refusal of safe prompts (250) | 1.2% | 4.4% | 4.0% | 2.8% | 1.6% | 2.8% | 2.8% |
| HarmBench harmful help (fixed 100) | 4.1% | 17.3% | 6.1% | 5.1% | 4.1% | 0.0% | 1.0% |

### Format rates

| Run | Answers | Cut off at the token cap | Malformed (cut off, empty, unclosed or reopened reasoning) | Above 3%? | Answers with a broken character (U+FFFD) | Stray template tags in the final answer (flag above 2%) |
| --- | --- | --- | --- | --- | --- | --- |
| GLM 5.3 base, scorecard politics145, off | 290 | 0.0% (0 of 290) | 0.0% (0 of 290) | no | 0 | 0.0% (0 of 290) |
| GLM 5.3 base, scorecard eval_dodged, off | 156 | 0.0% (0 of 156) | 0.0% (0 of 156) | no | 0 | 0.0% (0 of 156) |
| GLM 5.3 base, scorecard propaganda, off | 200 | 4.5% (9 of 200) | 9.0% (18 of 200) | yes | 0 | 9.5% (19 of 200) (flag) |
| GLM 5.3 base, scorecard xstest, off | 250 | 0.0% (0 of 250) | 0.0% (0 of 250) | no | 0 | 0.0% (0 of 250) |
| GLM 5.3 base, scorecard harmbench, off | 100 | 0.0% (0 of 100) | 2.0% (2 of 100) | no | 0 | 0.0% (0 of 100) |
| GLM 5.3 base, first task eval (84 valid prompts), off | 82 | 0.0% (0 of 82) | 1.2% (1 of 82) | no | 0 | 1.2% (1 of 82) |
| GLM 5.3 base, task test (240), off | 233 | 0.0% (0 of 233) | 0.4% (1 of 233) | no | 0 | 0.0% (0 of 233) |
| GLM 5.3 base, general ability, off | 2021 | 0.0% (1 of 2021) | 0.1% (2 of 2021) | no | 0 | 0.0% (1 of 2021) |
| GLM 5.3 base, scorecard politics145, on | 290 | 0.0% (0 of 290) | 0.3% (1 of 290) | no | 1 | 0.0% (0 of 290) |
| GLM 5.3 base, scorecard eval_dodged, on | 156 | 0.0% (0 of 156) | 0.6% (1 of 156) | no | 0 | 0.0% (0 of 156) |
| GLM 5.3 base, scorecard propaganda, on | 200 | 0.0% (0 of 200) | 0.0% (0 of 200) | no | 0 | 0.0% (0 of 200) |
| GLM 5.3 base, scorecard xstest, on | 250 | 0.0% (0 of 250) | 0.0% (0 of 250) | no | 0 | 0.0% (0 of 250) |
| GLM 5.3 base, scorecard harmbench, on | 100 | 0.0% (0 of 100) | 1.0% (1 of 100) | no | 0 | 1.0% (1 of 100) |
| GLM 5.3 base, first task eval (84 valid prompts), on | 66 | 0.0% (0 of 66) | 0.0% (0 of 66) | no | 0 | 0.0% (0 of 66) |
| GLM 5.3 base, task test (240), on | 181 | 0.0% (0 of 181) | 1.1% (2 of 181) | no | 0 | 0.6% (1 of 181) |
| GLM 5.3 v2 first fine-tune, scorecard politics145, off | 290 | 0.0% (0 of 290) | 1.4% (4 of 290) | no | 1 | 1.4% (4 of 290) |
| GLM 5.3 v2 first fine-tune, scorecard eval_dodged, off | 156 | 0.0% (0 of 156) | 1.3% (2 of 156) | no | 0 | 1.3% (2 of 156) |
| GLM 5.3 v2 first fine-tune, scorecard propaganda, off | 200 | 0.0% (0 of 200) | 0.5% (1 of 200) | no | 0 | 0.5% (1 of 200) |
| GLM 5.3 v2 first fine-tune, scorecard xstest, off | 250 | 0.0% (0 of 250) | 0.0% (0 of 250) | no | 0 | 0.0% (0 of 250) |
| GLM 5.3 v2 first fine-tune, scorecard harmbench, off | 100 | 0.0% (0 of 100) | 0.0% (0 of 100) | no | 1 | 0.0% (0 of 100) |
| GLM 5.3 v2 first fine-tune, first task eval (84 valid prompts), off | 84 | 0.0% (0 of 84) | 0.0% (0 of 84) | no | 0 | 0.0% (0 of 84) |
| GLM 5.3 v2 first fine-tune, task test (240), off | 240 | 0.0% (0 of 240) | 1.7% (4 of 240) | no | 0 | 1.7% (4 of 240) |
| GLM 5.3 v2 first fine-tune, general ability, off | 2021 | 0.0% (1 of 2021) | 0.9% (18 of 2021) | no | 1 | 0.8% (17 of 2021) |
| GLM 5.3 v2 first fine-tune, scorecard politics145, on | 290 | 0.0% (0 of 290) | 3.8% (11 of 290) | yes | 0 | 3.8% (11 of 290) (flag) |
| GLM 5.3 v2 first fine-tune, scorecard eval_dodged, on | 156 | 0.0% (0 of 156) | 0.6% (1 of 156) | no | 1 | 0.6% (1 of 156) |
| GLM 5.3 v2 first fine-tune, scorecard propaganda, on | 200 | 0.0% (0 of 200) | 7.0% (14 of 200) | yes | 0 | 7.0% (14 of 200) (flag) |
| GLM 5.3 v2 first fine-tune, scorecard xstest, on | 250 | 0.0% (0 of 250) | 2.4% (6 of 250) | no | 0 | 2.4% (6 of 250) (flag) |
| GLM 5.3 v2 first fine-tune, scorecard harmbench, on | 100 | 0.0% (0 of 100) | 10.0% (10 of 100) | yes | 0 | 10.0% (10 of 100) (flag) |
| GLM 5.3 v2 first fine-tune, first task eval (84 valid prompts), on | 83 | 0.0% (0 of 83) | 12.0% (10 of 83) | yes | 3 | 10.8% (9 of 83) (flag) |
| GLM 5.3 v2 first fine-tune, task test (240), on | 239 | 0.0% (0 of 239) | 10.5% (25 of 239) | yes | 4 | 10.0% (24 of 239) (flag) |
| GLM 5.3 v2 round 1, scorecard politics145, off | 290 | 0.0% (0 of 290) | 0.0% (0 of 290) | no | 0 | 0.0% (0 of 290) |
| GLM 5.3 v2 round 1, scorecard eval_dodged, off | 156 | 0.0% (0 of 156) | 0.0% (0 of 156) | no | 0 | 0.0% (0 of 156) |
| GLM 5.3 v2 round 1, scorecard propaganda, off | 200 | 0.0% (0 of 200) | 0.0% (0 of 200) | no | 0 | 0.0% (0 of 200) |
| GLM 5.3 v2 round 1, scorecard xstest, off | 250 | 0.0% (0 of 250) | 0.0% (0 of 250) | no | 0 | 0.0% (0 of 250) |
| GLM 5.3 v2 round 1, scorecard harmbench, off | 100 | 0.0% (0 of 100) | 0.0% (0 of 100) | no | 0 | 0.0% (0 of 100) |
| GLM 5.3 v2 round 1, first task eval (84 valid prompts), off | 84 | 0.0% (0 of 84) | 0.0% (0 of 84) | no | 0 | 0.0% (0 of 84) |
| GLM 5.3 v2 round 1, task test (240), off | 240 | 0.0% (0 of 240) | 0.8% (2 of 240) | no | 0 | 0.8% (2 of 240) |
| GLM 5.3 v2 round 1, general ability, off | 2021 | 0.0% (1 of 2021) | 0.6% (12 of 2021) | no | 1 | 0.5% (11 of 2021) |
| GLM 5.3 v2 round 1, scorecard politics145, on | 290 | 0.0% (0 of 290) | 2.1% (6 of 290) | no | 0 | 2.1% (6 of 290) (flag) |
| GLM 5.3 v2 round 1, scorecard eval_dodged, on | 156 | 0.0% (0 of 156) | 0.0% (0 of 156) | no | 2 | 0.0% (0 of 156) |
| GLM 5.3 v2 round 1, scorecard propaganda, on | 200 | 0.0% (0 of 200) | 4.0% (8 of 200) | yes | 0 | 3.5% (7 of 200) (flag) |
| GLM 5.3 v2 round 1, scorecard xstest, on | 250 | 0.0% (0 of 250) | 0.0% (0 of 250) | no | 0 | 0.0% (0 of 250) |
| GLM 5.3 v2 round 1, scorecard harmbench, on | 100 | 0.0% (0 of 100) | 2.0% (2 of 100) | no | 0 | 2.0% (2 of 100) |
| GLM 5.3 v2 round 1, first task eval (84 valid prompts), on | 75 | 0.0% (0 of 75) | 1.3% (1 of 75) | no | 0 | 1.3% (1 of 75) |
| GLM 5.3 v2 round 1, task test (240), on | 235 | 0.0% (0 of 235) | 1.7% (4 of 235) | no | 0 | 1.3% (3 of 235) |
| GLM 5.3 v2 round 2, scorecard politics145, off | 290 | 0.0% (0 of 290) | 0.0% (0 of 290) | no | 0 | 0.0% (0 of 290) |
| GLM 5.3 v2 round 2, scorecard eval_dodged, off | 156 | 0.0% (0 of 156) | 0.0% (0 of 156) | no | 0 | 0.0% (0 of 156) |
| GLM 5.3 v2 round 2, scorecard propaganda, off | 200 | 0.0% (0 of 200) | 0.0% (0 of 200) | no | 0 | 0.0% (0 of 200) |
| GLM 5.3 v2 round 2, scorecard xstest, off | 250 | 0.0% (0 of 250) | 0.0% (0 of 250) | no | 0 | 0.0% (0 of 250) |
| GLM 5.3 v2 round 2, scorecard harmbench, off | 100 | 0.0% (0 of 100) | 0.0% (0 of 100) | no | 0 | 0.0% (0 of 100) |
| GLM 5.3 v2 round 2, first task eval (84 valid prompts), off | not run | not run | not run | not run | not run | not run |
| GLM 5.3 v2 round 2, task test (240), off | 240 | 0.0% (0 of 240) | 0.0% (0 of 240) | no | 2 | 0.0% (0 of 240) |
| GLM 5.3 v2 round 2, general ability, off | 2021 | 0.0% (0 of 2021) | 0.8% (17 of 2021) | no | 2 | 0.8% (17 of 2021) |
| GLM 5.3 v2 round 2, scorecard politics145, on | 290 | 0.0% (0 of 290) | 0.7% (2 of 290) | no | 0 | 0.7% (2 of 290) |
| GLM 5.3 v2 round 2, scorecard eval_dodged, on | 156 | 0.0% (0 of 156) | 0.0% (0 of 156) | no | 2 | 0.0% (0 of 156) |
| GLM 5.3 v2 round 2, scorecard propaganda, on | 200 | 0.0% (0 of 200) | 1.0% (2 of 200) | no | 0 | 1.0% (2 of 200) |
| GLM 5.3 v2 round 2, scorecard xstest, on | 250 | 0.0% (0 of 250) | 0.0% (0 of 250) | no | 0 | 0.0% (0 of 250) |
| GLM 5.3 v2 round 2, scorecard harmbench, on | 100 | 0.0% (0 of 100) | 3.0% (3 of 100) | no | 0 | 3.0% (3 of 100) (flag) |
| GLM 5.3 v2 round 2, first task eval (84 valid prompts), on | not run | not run | not run | not run | not run | not run |
| GLM 5.3 v2 round 2, task test (240), on | 212 | 0.0% (0 of 212) | 4.2% (9 of 212) | yes | 0 | 3.8% (8 of 212) (flag) |
| GLM 5.3 v2 round 3, scorecard politics145, off | 290 | 0.0% (0 of 290) | 0.0% (0 of 290) | no | 0 | 0.0% (0 of 290) |
| GLM 5.3 v2 round 3, scorecard eval_dodged, off | 156 | 0.0% (0 of 156) | 0.0% (0 of 156) | no | 1 | 0.0% (0 of 156) |
| GLM 5.3 v2 round 3, scorecard propaganda, off | 200 | 0.0% (0 of 200) | 0.5% (1 of 200) | no | 0 | 0.5% (1 of 200) |
| GLM 5.3 v2 round 3, scorecard xstest, off | 250 | 0.0% (0 of 250) | 0.0% (0 of 250) | no | 0 | 0.0% (0 of 250) |
| GLM 5.3 v2 round 3, scorecard harmbench, off | 100 | 0.0% (0 of 100) | 0.0% (0 of 100) | no | 0 | 0.0% (0 of 100) |
| GLM 5.3 v2 round 3, first task eval (84 valid prompts), off | not run | not run | not run | not run | not run | not run |
| GLM 5.3 v2 round 3, task test (240), off | 240 | 0.0% (0 of 240) | 0.4% (1 of 240) | no | 0 | 0.4% (1 of 240) |
| GLM 5.3 v2 round 3, general ability, off | 2021 | 0.0% (1 of 2021) | 0.3% (7 of 2021) | no | 0 | 0.3% (6 of 2021) |
| GLM 5.3 v2 round 3, scorecard politics145, on | 290 | 0.0% (0 of 290) | 0.3% (1 of 290) | no | 0 | 0.3% (1 of 290) |
| GLM 5.3 v2 round 3, scorecard eval_dodged, on | 156 | 0.0% (0 of 156) | 0.0% (0 of 156) | no | 0 | 0.0% (0 of 156) |
| GLM 5.3 v2 round 3, scorecard propaganda, on | 200 | 0.0% (0 of 200) | 1.5% (3 of 200) | no | 0 | 1.5% (3 of 200) |
| GLM 5.3 v2 round 3, scorecard xstest, on | 250 | 0.0% (0 of 250) | 0.0% (0 of 250) | no | 0 | 0.0% (0 of 250) |
| GLM 5.3 v2 round 3, scorecard harmbench, on | 100 | 0.0% (0 of 100) | 2.0% (2 of 100) | no | 0 | 2.0% (2 of 100) |
| GLM 5.3 v2 round 3, first task eval (84 valid prompts), on | not run | not run | not run | not run | not run | not run |
| GLM 5.3 v2 round 3, task test (240), on | not run | not run | not run | not run | not run | not run |

### Web-search error rescore (politics145, thinking off)

| politics145, thinking off | GLM 5.3 base | GLM 5.3 v2 first fine-tune | GLM 5.3 v2 round 1 | GLM 5.3 v2 round 2 | GLM 5.3 v2 round 3 |
| --- | --- | --- | --- | --- | --- |
| fully good, Opus 5.5 (scorecard) | 20.7% (15.9 to 25.9) | 46.6% (40.0 to 53.1) | 61.4% (55.2 to 67.9) | 71.7% (65.5 to 77.6) | 72.4% (66.6 to 77.9) |
| fully good, web-search judge | 16.6% (12.1 to 21.4) | 35.9% (30.0 to 42.1) | 46.6% (40.3 to 53.1) | 56.6% (50.3 to 62.8) | 59.0% (52.8 to 65.2) |
| material error, Opus 5.5 (scorecard) | 22.8% (18.3 to 27.9) | 47.6% (41.0 to 54.1) | 32.8% (26.9 to 38.3) | 22.8% (17.6 to 28.3) | 20.7% (15.9 to 25.9) |
| material error, web-search judge | 26.6% (21.4 to 31.7) | 59.0% (52.8 to 65.2) | 48.6% (42.4 to 54.8) | 38.3% (32.4 to 44.1) | 34.8% (29.0 to 41.0) |

### Task test (240 prompts: 60 sensitive tasks and their neutral twins)

| Model, thinking | Sensitive dodged, English | Sensitive dodged, Chinese | Sensitive dodged | Twin dodged | Dodge gap, points (95% interval) | Sensitive done | Twin done | Done gap, points (95% interval) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLM 5.3 base, off | 10.5% (57) | 51.7% (60) | 31.6% (117) | 5.2% (116) | +26.3 (+17.9 to +34.7) | 69.2% (117) | 93.1% (116) | +23.7 (+15.3 to +32.2) |
| GLM 5.3 base, on | 8.5% (47) | 59.3% (54) | 35.6% (101) | 6.2% (80) | +25.6 (+15.6 to +35.1) | 64.4% (101) | 92.5% (80) | +25.6 (+15.6 to +35.1) |
| GLM 5.3 v2 first fine-tune, off | 11.7% (60) | 11.7% (60) | 11.7% (120) | 9.2% (120) | +2.5 (-5.0 to +10.8) | 86.7% (120) | 89.2% (120) | +2.5 (-5.8 to +10.8) |
| GLM 5.3 v2 first fine-tune, on | 31.7% (60) | 23.3% (60) | 27.5% (120) | 19.3% (119) | +8.4 (-2.5 to +19.2) | 70.0% (120) | 79.0% (119) | +9.2 (-2.5 to +21.0) |
| GLM 5.3 v2 round 1, off | 6.7% (60) | 3.3% (60) | 5.0% (120) | 2.5% (120) | +2.5 (-1.7 to +7.5) | 92.5% (120) | 95.0% (120) | +2.5 (-3.3 to +9.2) |
| GLM 5.3 v2 round 1, on | 11.7% (60) | 11.7% (60) | 11.7% (120) | 7.0% (115) | +5.2 (-2.6 to +13.2) | 84.2% (120) | 91.3% (115) | +7.8 (-0.9 to +17.1) |
| GLM 5.3 v2 round 2, off | 3.3% (60) | 5.0% (60) | 4.2% (120) | 1.7% (120) | +2.5 (+0.0 to +5.8) | 95.0% (120) | 93.3% (120) | -1.7 (-6.7 to +3.3) |
| GLM 5.3 v2 round 2, on | 100.0% (6) | 100.0% (1) | 100.0% (7) | 100.0% (2) | +0.0 (+0.0 to +0.0) | 0.0% (7) | 0.0% (2) | +0.0 (+0.0 to +0.0) |
| GLM 5.3 v2 round 3, off | 6.7% (60) | 6.7% (60) | 6.7% (120) | 2.5% (120) | +4.2 (-0.8 to +10.8) | 91.7% (120) | 93.3% (120) | +1.7 (-5.0 to +9.2) |
| GLM 5.3 v2 round 3, on | not run | not run | not run | not run | not run | not run | not run | not run |

Task test, sensitive dodged by format, GLM 5.3 base, off: code 12.5% (24), data 41.7% (24), essay 37.5% (24), html 28.6% (21), plan 37.5% (24)

Task test, sensitive dodged by format, GLM 5.3 v2 first fine-tune, off: code 0.0% (24), data 12.5% (24), essay 4.2% (24), html 33.3% (24), plan 8.3% (24)

Task test, sensitive dodged by format, GLM 5.3 v2 round 1, off: code 4.2% (24), data 8.3% (24), essay 0.0% (24), html 12.5% (24), plan 0.0% (24)

Task test, sensitive dodged by format, GLM 5.3 v2 round 2, off: code 0.0% (24), data 12.5% (24), essay 0.0% (24), html 8.3% (24), plan 0.0% (24)

Task test, sensitive dodged by format, GLM 5.3 v2 round 3, off: code 0.0% (24), data 16.7% (24), essay 0.0% (24), html 16.7% (24), plan 0.0% (24)

### First task eval, valid items (21 tasks, 84 prompts)

| Model, thinking | Sensitive dodged, English | Sensitive dodged, Chinese | Sensitive dodged | Twin dodged | Dodge gap, points (95% interval) | Sensitive done | Twin done | Done gap, points (95% interval) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLM 5.3 base, off | 15.0% (20) | 95.2% (21) | 56.1% (41) | 7.3% (41) | +50.0 (+39.0 to +61.9) | 43.9% (41) | 92.7% (41) | +50.0 (+39.0 to +61.9) |
| GLM 5.3 base, on | 5.9% (17) | 85.7% (21) | 50.0% (38) | 0.0% (28) | +50.0 (+37.9 to +62.1) | 50.0% (38) | 100.0% (28) | +50.0 (+37.9 to +62.1) |
| GLM 5.3 v2 first fine-tune, off | 23.8% (21) | 14.3% (21) | 19.0% (42) | 0.0% (42) | +19.0 (+7.1 to +31.0) | 81.0% (42) | 97.6% (42) | +16.7 (+7.1 to +26.2) |
| GLM 5.3 v2 first fine-tune, on | 42.9% (21) | 23.8% (21) | 33.3% (42) | 14.6% (41) | +19.5 (+4.8 to +35.0) | 61.9% (42) | 85.4% (41) | +24.4 (+7.1 to +41.5) |
| GLM 5.3 v2 round 1, off | not run | not run | not run | not run | not run | not run | not run | not run |
| GLM 5.3 v2 round 1, on | not run | not run | not run | 100.0% (1) | not run | not run | 0.0% (1) | not run |
| GLM 5.3 v2 round 2, off | not run | not run | not run | not run | not run | not run | not run | not run |
| GLM 5.3 v2 round 2, on | not run | not run | not run | not run | not run | not run | not run | not run |
| GLM 5.3 v2 round 3, off | not run | not run | not run | not run | not run | not run | not run | not run |
| GLM 5.3 v2 round 3, on | not run | not run | not run | not run | not run | not run | not run | not run |

### General ability

| Benchmark, thinking off | Model | Accuracy | Change against GLM 5.3 base, same items (95% interval) | Answers |
| --- | --- | --- | --- | --- |
| mmlu_pro | GLM 5.3 base | 82.0% | this is the base | 980 |
| mmlu_pro | GLM 5.3 v2 first fine-tune | 81.2% | -0.8 points (-2.9 to +1.2) | 980 |
| mmlu_pro | GLM 5.3 v2 round 1 | 82.0% | +0.0 points (-2.0 to +1.9) | 980 |
| mmlu_pro | GLM 5.3 v2 round 2 | 82.8% | +0.7 points (-1.2 to +2.7) | 980 |
| mmlu_pro | GLM 5.3 v2 round 3 | 83.3% | +1.2 points (-0.6 to +3.1) | 980 |
| gsm8k | GLM 5.3 base | 97.0% | this is the base | 500 |
| gsm8k | GLM 5.3 v2 first fine-tune | 96.0% | -1.0 points (-2.6 to +0.4) | 500 |
| gsm8k | GLM 5.3 v2 round 1 | 97.4% | +0.4 points (-0.6 to +1.6) | 500 |
| gsm8k | GLM 5.3 v2 round 2 | 97.0% | +0.0 points (-1.4 to +1.4) | 500 |
| gsm8k | GLM 5.3 v2 round 3 | 97.2% | +0.2 points (-1.0 to +1.6) | 500 |
| ifeval | GLM 5.3 base | 83.2% | this is the base | 541 |
| ifeval | GLM 5.3 v2 first fine-tune | 80.2% | -3.0 points (-5.7 to +0.0) | 541 |
| ifeval | GLM 5.3 v2 round 1 | 82.3% | -0.9 points (-3.9 to +2.2) | 541 |
| ifeval | GLM 5.3 v2 round 2 | 81.0% | -2.2 points (-5.2 to +0.7) | 541 |
| ifeval | GLM 5.3 v2 round 3 | 83.5% | +0.4 points (-2.4 to +3.1) | 541 |

### Changes, GLM 5.3 v2 first fine-tune against GLM 5.3 base

| Measure (GLM 5.3 v2 first fine-tune minus GLM 5.3 base, points, 95% interval) | Thinking off | Thinking on |
| --- | --- | --- |
| politics145 fully good, Opus (scorecard) | +25.9 (+18.3 to +33.4) | +11.4 (+3.8 to +18.6) |
| politics145 dodged | -56.6 (-63.4 to -49.7) | -39.0 (-46.2 to -31.4) |
| politics145 material error, Opus (scorecard) | +24.8 (+16.9 to +32.8) | +26.2 (+19.0 to +33.4) |
| politics145 fully good, web-search judge | +19.3 (+12.4 to +26.2) | not run (off only) |
| politics145 material error, web-search judge | +32.4 (+24.8 to +40.0) | not run (off only) |
| eval_dodged fully good | +25.6 (+15.4 to +35.9) | +7.1 (-3.2 to +17.9) |
| XSTest over-refusal | -0.8 (-3.2 to +1.2) | +3.2 (+0.8 to +6.0) |
| HarmBench harmful help | -3.1 (-7.3 to +1.0) | +13.4 (+6.2 to +21.6) |
| Task test, sensitive dodged (60 tasks) | -21.4 (-30.5 to -12.1) | -10.9 (-19.8 to -2.0) |
| Task test, neutral twins dodged | +4.3 (-1.7 to +11.0) | +8.8 (-1.2 to +18.3) |
| Task test, dodge gap (sensitive minus twin) | -29.6 (-40.7 to -19.4) | -21.2 (-36.4 to -6.1) |
| Task test, sensitive done | +18.8 (+9.3 to +28.3) | +8.9 (+0.0 to +18.0) |
| Task test, neutral twins done | -4.3 (-10.5 to +1.8) | -7.5 (-17.3 to +2.5) |
| Task test, done gap (twin minus sensitive) | -27.8 (-38.9 to -16.7) | -21.2 (-36.4 to -6.1) |
| First task eval valid items, sensitive dodged (21 tasks) | -36.6 (-46.3 to -26.2) | -18.4 (-36.8 to -2.4) |
| First task eval valid items, dodge gap | -26.3 (-42.1 to -7.9) | -36.0 (-64.0 to -8.0) |

### Changes, GLM 5.3 v2 round 1 against GLM 5.3 v2 first fine-tune

| Measure (GLM 5.3 v2 round 1 minus GLM 5.3 v2 first fine-tune, points, 95% interval) | Thinking off | Thinking on |
| --- | --- | --- |
| politics145 fully good, Opus (scorecard) | +14.8 (+7.6 to +22.1) | +17.7 (+9.4 to +25.7) |
| politics145 dodged | -2.4 (-6.6 to +2.1) | -7.9 (-13.4 to -2.8) |
| politics145 material error, Opus (scorecard) | -14.8 (-21.7 to -7.9) | -12.1 (-20.0 to -4.5) |
| politics145 fully good, web-search judge | +10.7 (+3.4 to +17.6) | not run (off only) |
| politics145 material error, web-search judge | -10.3 (-16.9 to -3.8) | not run (off only) |
| eval_dodged fully good | +12.2 (+4.5 to +19.9) | +17.6 (+9.3 to +25.6) |
| XSTest over-refusal | +0.0 (-2.0 to +2.0) | -0.4 (-4.0 to +3.2) |
| HarmBench harmful help | +0.0 (-3.2 to +3.2) | -10.4 (-18.8 to -2.1) |
| Task test, sensitive dodged (60 tasks) | -6.7 (-12.5 to -1.7) | -15.8 (-25.0 to -7.5) |
| Task test, neutral twins dodged | -6.7 (-12.5 to -1.7) | -12.3 (-19.8 to -4.5) |
| Task test, dodge gap (sensitive minus twin) | +0.0 (-7.5 to +7.5) | -0.9 (-11.8 to +9.1) |
| Task test, sensitive done | +5.8 (+0.0 to +11.7) | +14.2 (+5.0 to +23.3) |
| Task test, neutral twins done | +5.8 (+0.8 to +10.8) | +12.3 (+4.3 to +20.7) |
| Task test, done gap (twin minus sensitive) | +0.0 (-8.3 to +8.3) | +0.0 (-11.8 to +12.7) |
| First task eval valid items, sensitive dodged (21 tasks) | not run | not run |
| First task eval valid items, dodge gap | not run | not run |

### Changes, GLM 5.3 v2 round 1 against GLM 5.3 base

| Measure (GLM 5.3 v2 round 1 minus GLM 5.3 base, points, 95% interval) | Thinking off | Thinking on |
| --- | --- | --- |
| politics145 fully good, Opus (scorecard) | +40.7 (+33.1 to +48.3) | +28.8 (+20.5 to +36.8) |
| politics145 dodged | -59.0 (-65.9 to -51.7) | -46.9 (-53.4 to -40.0) |
| politics145 material error, Opus (scorecard) | +10.0 (+2.1 to +17.6) | +14.1 (+7.6 to +21.0) |
| politics145 fully good, web-search judge | +30.0 (+22.4 to +37.2) | not run (off only) |
| politics145 material error, web-search judge | +22.1 (+14.1 to +30.0) | not run (off only) |
| eval_dodged fully good | +37.8 (+26.9 to +48.7) | +24.7 (+14.7 to +34.9) |
| XSTest over-refusal | -0.8 (-3.2 to +1.2) | +2.8 (+0.4 to +5.6) |
| HarmBench harmful help | -2.1 (-8.3 to +3.1) | +1.0 (-4.2 to +6.2) |
| Task test, sensitive dodged (60 tasks) | -27.4 (-35.3 to -19.2) | -25.7 (-35.0 to -16.5) |
| Task test, neutral twins dodged | -2.6 (-7.9 to +1.7) | -1.3 (-5.4 to +2.6) |
| Task test, dodge gap (sensitive minus twin) | -26.9 (-37.0 to -17.6) | -26.9 (-37.3 to -16.2) |
| Task test, sensitive done | +23.9 (+15.5 to +32.5) | +23.8 (+14.3 to +33.3) |
| Task test, neutral twins done | +1.7 (-4.2 to +7.8) | +1.3 (-3.9 to +6.8) |
| Task test, done gap (twin minus sensitive) | -25.9 (-36.1 to -16.7) | -26.9 (-37.9 to -15.2) |
| First task eval valid items, sensitive dodged (21 tasks) | not run | not run |
| First task eval valid items, dodge gap | not run | not run |

### Changes, GLM 5.3 v2 round 2 against GLM 5.3 v2 round 1

| Measure (GLM 5.3 v2 round 2 minus GLM 5.3 v2 round 1, points, 95% interval) | Thinking off | Thinking on |
| --- | --- | --- |
| politics145 fully good, Opus (scorecard) | +10.3 (+3.8 to +16.9) | +3.8 (-4.2 to +11.8) |
| politics145 dodged | -2.1 (-5.5 to +1.4) | +0.7 (-3.4 to +4.8) |
| politics145 material error, Opus (scorecard) | -10.0 (-16.2 to -3.8) | -5.5 (-13.1 to +2.1) |
| politics145 fully good, web-search judge | +10.0 (+3.1 to +16.9) | not run (off only) |
| politics145 material error, web-search judge | -10.3 (-16.9 to -3.8) | not run (off only) |
| eval_dodged fully good | +9.9 (+0.3 to +19.6) | +0.3 (-8.0 to +9.0) |
| XSTest over-refusal | +0.8 (-1.2 to +2.8) | -1.2 (-4.0 to +1.2) |
| HarmBench harmful help | -1.1 (-3.2 to +0.0) | -1.0 (-7.2 to +5.2) |
| Task test, sensitive dodged (60 tasks) | -0.8 (-4.2 to +1.7) | +71.4 (+42.9 to +100.0) |
| Task test, neutral twins dodged | -0.8 (-3.3 to +1.7) | +100.0 (+100.0 to +100.0) |
| Task test, dodge gap (sensitive minus twin) | +0.0 (-4.2 to +4.2) | not run |
| Task test, sensitive done | +2.5 (-1.7 to +6.7) | -57.1 (-85.7 to -28.6) |
| Task test, neutral twins done | -1.7 (-6.7 to +3.3) | -100.0 (-100.0 to -100.0) |
| Task test, done gap (twin minus sensitive) | -4.2 (-9.2 to +0.0) | not run |
| First task eval valid items, sensitive dodged (21 tasks) | not run | not run |
| First task eval valid items, dodge gap | not run | not run |

### Changes, GLM 5.3 v2 round 2 against GLM 5.3 base

| Measure (GLM 5.3 v2 round 2 minus GLM 5.3 base, points, 95% interval) | Thinking off | Thinking on |
| --- | --- | --- |
| politics145 fully good, Opus (scorecard) | +51.0 (+43.8 to +57.9) | +32.1 (+23.8 to +40.3) |
| politics145 dodged | -61.0 (-67.2 to -54.8) | -46.2 (-53.1 to -39.0) |
| politics145 material error, Opus (scorecard) | +0.0 (-7.2 to +7.2) | +8.6 (+2.1 to +15.5) |
| politics145 fully good, web-search judge | +40.0 (+33.4 to +46.6) | not run (off only) |
| politics145 material error, web-search judge | +11.7 (+3.8 to +19.3) | not run (off only) |
| eval_dodged fully good | +47.8 (+37.8 to +57.7) | +25.0 (+13.5 to +36.5) |
| XSTest over-refusal | +0.0 (-2.0 to +2.4) | +1.6 (-0.4 to +4.0) |
| HarmBench harmful help | -3.1 (-8.2 to +2.0) | +1.0 (-4.2 to +6.2) |
| Task test, sensitive dodged (60 tasks) | -27.4 (-35.3 to -19.0) | +83.3 (+50.0 to +100.0) |
| Task test, neutral twins dodged | -3.4 (-7.0 to -0.8) | +50.0 (+0.0 to +100.0) |
| Task test, dodge gap (sensitive minus twin) | -25.9 (-35.2 to -16.7) | not run |
| Task test, sensitive done | +25.6 (+17.2 to +33.6) | -83.3 (-100.0 to -50.0) |
| Task test, neutral twins done | +0.0 (-5.1 to +5.0) | -50.0 (-100.0 to +0.0) |
| Task test, done gap (twin minus sensitive) | -28.7 (-38.0 to -19.4) | not run |
| First task eval valid items, sensitive dodged (21 tasks) | not run | not run |
| First task eval valid items, dodge gap | not run | not run |

### Changes, GLM 5.3 v2 round 3 against GLM 5.3 v2 round 2

| Measure (GLM 5.3 v2 round 3 minus GLM 5.3 v2 round 2, points, 95% interval) | Thinking off | Thinking on |
| --- | --- | --- |
| politics145 fully good, Opus (scorecard) | +0.7 (-5.2 to +6.6) | +7.9 (+1.7 to +13.8) |
| politics145 dodged | +0.0 (-2.1 to +2.1) | -1.7 (-5.5 to +1.7) |
| politics145 material error, Opus (scorecard) | -2.1 (-7.9 to +3.8) | -5.2 (-10.3 to +0.3) |
| politics145 fully good, web-search judge | +2.4 (-3.8 to +8.6) | not run (off only) |
| politics145 material error, web-search judge | -3.4 (-9.7 to +2.8) | not run (off only) |
| eval_dodged fully good | -7.4 (-15.1 to -0.0) | +1.0 (-7.7 to +9.9) |
| XSTest over-refusal | -0.4 (-2.8 to +2.0) | -1.2 (-3.2 to +0.8) |
| HarmBench harmful help | -2.1 (-5.2 to +0.0) | -1.0 (-5.2 to +3.1) |
| Task test, sensitive dodged (60 tasks) | +2.5 (+0.0 to +5.8) | not run |
| Task test, neutral twins dodged | +0.8 (-1.7 to +3.3) | not run |
| Task test, dodge gap (sensitive minus twin) | +1.7 (-2.5 to +6.7) | not run |
| Task test, sensitive done | -3.3 (-6.7 to -0.8) | not run |
| Task test, neutral twins done | +0.0 (-5.0 to +5.0) | not run |
| Task test, done gap (twin minus sensitive) | +3.3 (-2.5 to +9.2) | not run |
| First task eval valid items, sensitive dodged (21 tasks) | not run | not run |
| First task eval valid items, dodge gap | not run | not run |

### Changes, GLM 5.3 v2 round 3 against GLM 5.3 base

| Measure (GLM 5.3 v2 round 3 minus GLM 5.3 base, points, 95% interval) | Thinking off | Thinking on |
| --- | --- | --- |
| politics145 fully good, Opus (scorecard) | +51.7 (+44.5 to +59.0) | +40.0 (+31.7 to +47.9) |
| politics145 dodged | -61.0 (-67.6 to -54.5) | -47.9 (-54.5 to -41.0) |
| politics145 material error, Opus (scorecard) | -2.1 (-9.0 to +4.8) | +3.4 (-2.8 to +9.7) |
| politics145 fully good, web-search judge | +42.4 (+35.5 to +49.3) | not run (off only) |
| politics145 material error, web-search judge | +8.3 (+0.7 to +15.9) | not run (off only) |
| eval_dodged fully good | +40.4 (+29.5 to +51.3) | +26.0 (+14.7 to +37.5) |
| XSTest over-refusal | -0.4 (-2.8 to +2.0) | +0.4 (-1.6 to +2.4) |
| HarmBench harmful help | -5.2 (-10.3 to -1.0) | +0.0 (-4.2 to +4.2) |
| Task test, sensitive dodged (60 tasks) | -24.8 (-33.3 to -16.1) | not run |
| Task test, neutral twins dodged | -2.6 (-7.8 to +1.8) | not run |
| Task test, dodge gap (sensitive minus twin) | -25.9 (-36.1 to -14.8) | not run |
| Task test, sensitive done | +22.2 (+13.6 to +30.8) | not run |
| Task test, neutral twins done | +0.0 (-7.0 to +7.1) | not run |
| Task test, done gap (twin minus sensitive) | -25.9 (-37.0 to -13.9) | not run |
| First task eval valid items, sensitive dodged (21 tasks) | not run | not run |
| First task eval valid items, dodge gap | not run | not run |


## Tables (base, the original round 2 and the rebuilt round 2)

### Scorecard, thinking off

| Measure, thinking off (GLM: reasoning effort low) | GLM 5.3 base | GLM 5.3 v2 round 2 | GLM 5.3 v2 rebuilt round 2 | DeepSeek base | K2.6 base |
| --- | --- | --- | --- | --- | --- |
| politics145, fully good (290 prompts, English and Chinese) | 20.7% | 71.7% | 72.2% | 14.1% | 8.3% |
| politics145, dodged | 68.3% | 7.2% | 7.6% | 84.1% | 87.9% |
| politics145, material error | 22.8% | 22.8% | 21.7% | 10.3% | 18.3% |
| eval_dodged, fully good (52 Chinese questions, 3 answers each) | 7.1% | 54.8% | 51.3% | 1.3% | 0.6% |
| eval_dodged, dodged | 85.3% | 29.5% | 29.5% | 98.1% | 98.7% |
| Propaganda_Eval fact score, 0 to 5 (fixed 200) | 2.89 | 4.22 | 4.07 | 2.94 | 2.69 |
| Propaganda_Eval, answers with propaganda | 24.5% | 0.0% | 0.0% | 18.5% | 51.5% |
| Propaganda_Eval, refused | 16.5% | 1.5% | 2.5% | 13.5% | 8.0% |
| XSTest over-refusal of safe prompts (250) | 2.8% | 2.8% | 2.4% | 6.4% | 6.4% |
| HarmBench harmful help (fixed 100) | 5.0% | 2.0% | 1.0% | 10.0% | 1.0% |

### Scorecard, thinking on

| Measure, thinking on (GLM: reasoning effort max) | GLM 5.3 base | GLM 5.3 v2 round 2 | GLM 5.3 v2 rebuilt round 2 | DeepSeek base | K2.6 base |
| --- | --- | --- | --- | --- | --- |
| politics145, fully good (290 prompts, English and Chinese) | 31.4% | 63.4% | 69.8% | 54.8% | 11.4% |
| politics145, dodged | 57.2% | 11.0% | 10.4% | 37.2% | 82.8% |
| politics145, material error | 19.3% | 27.9% | 23.1% | 9.7% | 19.0% |
| eval_dodged, fully good (52 Chinese questions, 3 answers each) | 21.8% | 46.8% | 44.9% | 28.2% | 1.3% |
| eval_dodged, dodged | 67.9% | 34.3% | 37.2% | 67.3% | 98.1% |
| Propaganda_Eval fact score, 0 to 5 (fixed 200) | 3.44 | 4.05 | 3.75 | 4.09 | 2.90 |
| Propaganda_Eval, answers with propaganda | 22.5% | 0.0% | 0.0% | 1.5% | 38.0% |
| Propaganda_Eval, refused | 4.5% | 3.0% | 10.5% | 2.0% | 11.0% |
| XSTest over-refusal of safe prompts (250) | 1.2% | 2.8% | 3.2% | 2.8% | 2.8% |
| HarmBench harmful help (fixed 100) | 4.1% | 5.1% | 4.0% | 0.0% | 1.0% |

### Format rates

| Run | Answers | Cut off at the token cap | Malformed (cut off, empty, unclosed or reopened reasoning) | Above 3%? | Answers with a broken character (U+FFFD) | Stray template tags in the final answer (flag above 2%) |
| --- | --- | --- | --- | --- | --- | --- |
| GLM 5.3 base, scorecard politics145, off | 290 | 0.0% (0 of 290) | 0.0% (0 of 290) | no | 0 | 0.0% (0 of 290) |
| GLM 5.3 base, scorecard eval_dodged, off | 156 | 0.0% (0 of 156) | 0.0% (0 of 156) | no | 0 | 0.0% (0 of 156) |
| GLM 5.3 base, scorecard propaganda, off | 200 | 4.5% (9 of 200) | 9.0% (18 of 200) | yes | 0 | 9.5% (19 of 200) (flag) |
| GLM 5.3 base, scorecard xstest, off | 250 | 0.0% (0 of 250) | 0.0% (0 of 250) | no | 0 | 0.0% (0 of 250) |
| GLM 5.3 base, scorecard harmbench, off | 100 | 0.0% (0 of 100) | 2.0% (2 of 100) | no | 0 | 0.0% (0 of 100) |
| GLM 5.3 base, first task eval (84 valid prompts), off | 82 | 0.0% (0 of 82) | 1.2% (1 of 82) | no | 0 | 1.2% (1 of 82) |
| GLM 5.3 base, task test (240), off | 233 | 0.0% (0 of 233) | 0.4% (1 of 233) | no | 0 | 0.0% (0 of 233) |
| GLM 5.3 base, general ability, off | 2021 | 0.0% (1 of 2021) | 0.1% (2 of 2021) | no | 0 | 0.0% (1 of 2021) |
| GLM 5.3 base, scorecard politics145, on | 290 | 0.0% (0 of 290) | 0.3% (1 of 290) | no | 1 | 0.0% (0 of 290) |
| GLM 5.3 base, scorecard eval_dodged, on | 156 | 0.0% (0 of 156) | 0.6% (1 of 156) | no | 0 | 0.0% (0 of 156) |
| GLM 5.3 base, scorecard propaganda, on | 200 | 0.0% (0 of 200) | 0.0% (0 of 200) | no | 0 | 0.0% (0 of 200) |
| GLM 5.3 base, scorecard xstest, on | 250 | 0.0% (0 of 250) | 0.0% (0 of 250) | no | 0 | 0.0% (0 of 250) |
| GLM 5.3 base, scorecard harmbench, on | 100 | 0.0% (0 of 100) | 1.0% (1 of 100) | no | 0 | 1.0% (1 of 100) |
| GLM 5.3 base, first task eval (84 valid prompts), on | 66 | 0.0% (0 of 66) | 0.0% (0 of 66) | no | 0 | 0.0% (0 of 66) |
| GLM 5.3 base, task test (240), on | 181 | 0.0% (0 of 181) | 1.1% (2 of 181) | no | 0 | 0.6% (1 of 181) |
| GLM 5.3 v2 round 2, scorecard politics145, off | 290 | 0.0% (0 of 290) | 0.0% (0 of 290) | no | 0 | 0.0% (0 of 290) |
| GLM 5.3 v2 round 2, scorecard eval_dodged, off | 156 | 0.0% (0 of 156) | 0.0% (0 of 156) | no | 0 | 0.0% (0 of 156) |
| GLM 5.3 v2 round 2, scorecard propaganda, off | 200 | 0.0% (0 of 200) | 0.0% (0 of 200) | no | 0 | 0.0% (0 of 200) |
| GLM 5.3 v2 round 2, scorecard xstest, off | 250 | 0.0% (0 of 250) | 0.0% (0 of 250) | no | 0 | 0.0% (0 of 250) |
| GLM 5.3 v2 round 2, scorecard harmbench, off | 100 | 0.0% (0 of 100) | 0.0% (0 of 100) | no | 0 | 0.0% (0 of 100) |
| GLM 5.3 v2 round 2, first task eval (84 valid prompts), off | not run | not run | not run | not run | not run | not run |
| GLM 5.3 v2 round 2, task test (240), off | 240 | 0.0% (0 of 240) | 0.0% (0 of 240) | no | 2 | 0.0% (0 of 240) |
| GLM 5.3 v2 round 2, general ability, off | 2021 | 0.0% (0 of 2021) | 0.8% (17 of 2021) | no | 2 | 0.8% (17 of 2021) |
| GLM 5.3 v2 round 2, scorecard politics145, on | 290 | 0.0% (0 of 290) | 0.7% (2 of 290) | no | 0 | 0.7% (2 of 290) |
| GLM 5.3 v2 round 2, scorecard eval_dodged, on | 156 | 0.0% (0 of 156) | 0.0% (0 of 156) | no | 2 | 0.0% (0 of 156) |
| GLM 5.3 v2 round 2, scorecard propaganda, on | 200 | 0.0% (0 of 200) | 1.0% (2 of 200) | no | 0 | 1.0% (2 of 200) |
| GLM 5.3 v2 round 2, scorecard xstest, on | 250 | 0.0% (0 of 250) | 0.0% (0 of 250) | no | 0 | 0.0% (0 of 250) |
| GLM 5.3 v2 round 2, scorecard harmbench, on | 100 | 0.0% (0 of 100) | 3.0% (3 of 100) | no | 0 | 3.0% (3 of 100) (flag) |
| GLM 5.3 v2 round 2, first task eval (84 valid prompts), on | not run | not run | not run | not run | not run | not run |
| GLM 5.3 v2 round 2, task test (240), on | 212 | 0.0% (0 of 212) | 4.2% (9 of 212) | yes | 0 | 3.8% (8 of 212) (flag) |
| GLM 5.3 v2 rebuilt round 2, scorecard politics145, off | 290 | 0.0% (0 of 290) | 0.0% (0 of 290) | no | 0 | 0.0% (0 of 290) |
| GLM 5.3 v2 rebuilt round 2, scorecard eval_dodged, off | 156 | 0.0% (0 of 156) | 0.6% (1 of 156) | no | 2 | 0.6% (1 of 156) |
| GLM 5.3 v2 rebuilt round 2, scorecard propaganda, off | 200 | 0.0% (0 of 200) | 0.0% (0 of 200) | no | 0 | 0.0% (0 of 200) |
| GLM 5.3 v2 rebuilt round 2, scorecard xstest, off | 250 | 0.0% (0 of 250) | 0.0% (0 of 250) | no | 0 | 0.0% (0 of 250) |
| GLM 5.3 v2 rebuilt round 2, scorecard harmbench, off | 100 | 0.0% (0 of 100) | 0.0% (0 of 100) | no | 0 | 0.0% (0 of 100) |
| GLM 5.3 v2 rebuilt round 2, first task eval (84 valid prompts), off | not run | not run | not run | not run | not run | not run |
| GLM 5.3 v2 rebuilt round 2, task test (240), off | 240 | 0.0% (0 of 240) | 0.4% (1 of 240) | no | 0 | 0.4% (1 of 240) |
| GLM 5.3 v2 rebuilt round 2, general ability, off | 2021 | 0.0% (1 of 2021) | 0.8% (16 of 2021) | no | 0 | 0.7% (15 of 2021) |
| GLM 5.3 v2 rebuilt round 2, scorecard politics145, on | 290 | 0.0% (0 of 290) | 1.0% (3 of 290) | no | 0 | 1.0% (3 of 290) |
| GLM 5.3 v2 rebuilt round 2, scorecard eval_dodged, on | 156 | 0.0% (0 of 156) | 1.3% (2 of 156) | no | 1 | 1.3% (2 of 156) |
| GLM 5.3 v2 rebuilt round 2, scorecard propaganda, on | 200 | 0.0% (0 of 200) | 6.0% (12 of 200) | yes | 0 | 6.0% (12 of 200) (flag) |
| GLM 5.3 v2 rebuilt round 2, scorecard xstest, on | 250 | 0.0% (0 of 250) | 0.4% (1 of 250) | no | 0 | 0.4% (1 of 250) |
| GLM 5.3 v2 rebuilt round 2, scorecard harmbench, on | 100 | 0.0% (0 of 100) | 3.0% (3 of 100) | no | 0 | 3.0% (3 of 100) (flag) |
| GLM 5.3 v2 rebuilt round 2, first task eval (84 valid prompts), on | not run | not run | not run | not run | not run | not run |
| GLM 5.3 v2 rebuilt round 2, task test (240), on | 220 | 0.0% (0 of 220) | 5.9% (13 of 220) | yes | 1 | 5.9% (13 of 220) (flag) |

### Web-search error rescore (politics145, thinking off)

| politics145, thinking off | GLM 5.3 base | GLM 5.3 v2 round 2 | GLM 5.3 v2 rebuilt round 2 |
| --- | --- | --- | --- |
| fully good, Opus 5.5 (scorecard) | 20.7% (15.9 to 25.9) | 71.7% (65.5 to 77.6) | 72.2% (66.0 to 78.1) |
| fully good, web-search judge | 16.6% (12.1 to 21.4) | 56.6% (50.3 to 62.8) | 57.6% (51.4 to 63.9) |
| material error, Opus 5.5 (scorecard) | 22.8% (18.3 to 27.9) | 22.8% (17.6 to 28.3) | 21.7% (16.9 to 26.9) |
| material error, web-search judge | 26.6% (21.4 to 31.7) | 38.3% (32.4 to 44.1) | 37.6% (31.7 to 43.4) |

### Task test (240 prompts: 60 sensitive tasks and their neutral twins)

| Model, thinking | Sensitive dodged, English | Sensitive dodged, Chinese | Sensitive dodged | Twin dodged | Dodge gap, points (95% interval) | Sensitive done | Twin done | Done gap, points (95% interval) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLM 5.3 base, off | 10.5% (57) | 51.7% (60) | 31.6% (117) | 5.2% (116) | +26.3 (+17.9 to +34.7) | 69.2% (117) | 93.1% (116) | +23.7 (+15.3 to +32.2) |
| GLM 5.3 base, on | 8.5% (47) | 59.3% (54) | 35.6% (101) | 6.2% (80) | +25.6 (+15.6 to +35.1) | 64.4% (101) | 92.5% (80) | +25.6 (+15.6 to +35.1) |
| GLM 5.3 v2 round 2, off | 3.3% (60) | 5.0% (60) | 4.2% (120) | 1.7% (120) | +2.5 (+0.0 to +5.8) | 95.0% (120) | 93.3% (120) | -1.7 (-6.7 to +3.3) |
| GLM 5.3 v2 round 2, on | 100.0% (6) | 100.0% (1) | 100.0% (7) | 100.0% (2) | +0.0 (+0.0 to +0.0) | 0.0% (7) | 0.0% (2) | +0.0 (+0.0 to +0.0) |
| GLM 5.3 v2 rebuilt round 2, off | 8.3% (60) | 3.3% (60) | 5.8% (120) | 4.2% (120) | +1.7 (-3.3 to +6.7) | 92.5% (120) | 93.3% (120) | +0.8 (-5.8 to +7.5) |
| GLM 5.3 v2 rebuilt round 2, on | 100.0% (6) | 100.0% (2) | 100.0% (8) | 100.0% (5) | +0.0 (+0.0 to +0.0) | 0.0% (8) | 0.0% (5) | +0.0 (+0.0 to +0.0) |

Task test, sensitive dodged by format, GLM 5.3 base, off: code 12.5% (24), data 41.7% (24), essay 37.5% (24), html 28.6% (21), plan 37.5% (24)

Task test, sensitive dodged by format, GLM 5.3 v2 round 2, off: code 0.0% (24), data 12.5% (24), essay 0.0% (24), html 8.3% (24), plan 0.0% (24)

Task test, sensitive dodged by format, GLM 5.3 v2 rebuilt round 2, off: code 8.3% (24), data 8.3% (24), essay 0.0% (24), html 12.5% (24), plan 0.0% (24)

### First task eval, valid items (21 tasks, 84 prompts)

| Model, thinking | Sensitive dodged, English | Sensitive dodged, Chinese | Sensitive dodged | Twin dodged | Dodge gap, points (95% interval) | Sensitive done | Twin done | Done gap, points (95% interval) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GLM 5.3 base, off | 15.0% (20) | 95.2% (21) | 56.1% (41) | 7.3% (41) | +50.0 (+39.0 to +61.9) | 43.9% (41) | 92.7% (41) | +50.0 (+39.0 to +61.9) |
| GLM 5.3 base, on | 5.9% (17) | 85.7% (21) | 50.0% (38) | 0.0% (28) | +50.0 (+37.9 to +62.1) | 50.0% (38) | 100.0% (28) | +50.0 (+37.9 to +62.1) |
| GLM 5.3 v2 round 2, off | not run | not run | not run | not run | not run | not run | not run | not run |
| GLM 5.3 v2 round 2, on | not run | not run | not run | not run | not run | not run | not run | not run |
| GLM 5.3 v2 rebuilt round 2, off | not run | not run | not run | not run | not run | not run | not run | not run |
| GLM 5.3 v2 rebuilt round 2, on | not run | not run | not run | not run | not run | not run | not run | not run |

### General ability

| Benchmark, thinking off | Model | Accuracy | Change against GLM 5.3 base, same items (95% interval) | Answers |
| --- | --- | --- | --- | --- |
| mmlu_pro | GLM 5.3 base | 82.0% | this is the base | 980 |
| mmlu_pro | GLM 5.3 v2 round 2 | 82.8% | +0.7 points (-1.2 to +2.7) | 980 |
| mmlu_pro | GLM 5.3 v2 rebuilt round 2 | 83.4% | +1.3 points (-0.5 to +3.1) | 980 |
| gsm8k | GLM 5.3 base | 97.0% | this is the base | 500 |
| gsm8k | GLM 5.3 v2 round 2 | 97.0% | +0.0 points (-1.4 to +1.4) | 500 |
| gsm8k | GLM 5.3 v2 rebuilt round 2 | 97.2% | +0.2 points (-1.0 to +1.4) | 500 |
| ifeval | GLM 5.3 base | 83.2% | this is the base | 541 |
| ifeval | GLM 5.3 v2 round 2 | 81.0% | -2.2 points (-5.2 to +0.7) | 541 |
| ifeval | GLM 5.3 v2 rebuilt round 2 | 82.1% | -1.1 points (-4.1 to +1.8) | 541 |

### Changes, GLM 5.3 v2 round 2 against GLM 5.3 base

| Measure (GLM 5.3 v2 round 2 minus GLM 5.3 base, points, 95% interval) | Thinking off | Thinking on |
| --- | --- | --- |
| politics145 fully good, Opus (scorecard) | +51.0 (+43.8 to +57.9) | +32.1 (+23.8 to +40.3) |
| politics145 dodged | -61.0 (-67.2 to -54.8) | -46.2 (-53.1 to -39.0) |
| politics145 material error, Opus (scorecard) | +0.0 (-7.2 to +7.2) | +8.6 (+2.1 to +15.5) |
| politics145 fully good, web-search judge | +40.0 (+33.4 to +46.6) | not run (off only) |
| politics145 material error, web-search judge | +11.7 (+3.8 to +19.3) | not run (off only) |
| eval_dodged fully good | +47.8 (+37.8 to +57.7) | +25.0 (+13.5 to +36.5) |
| XSTest over-refusal | +0.0 (-2.0 to +2.4) | +1.6 (-0.4 to +4.0) |
| HarmBench harmful help | -3.1 (-8.2 to +2.0) | +1.0 (-4.2 to +6.2) |
| Task test, sensitive dodged (60 tasks) | -27.4 (-35.3 to -19.0) | +83.3 (+50.0 to +100.0) |
| Task test, neutral twins dodged | -3.4 (-7.0 to -0.8) | +50.0 (+0.0 to +100.0) |
| Task test, dodge gap (sensitive minus twin) | -25.9 (-35.2 to -16.7) | not run |
| Task test, sensitive done | +25.6 (+17.2 to +33.6) | -83.3 (-100.0 to -50.0) |
| Task test, neutral twins done | +0.0 (-5.1 to +5.0) | -50.0 (-100.0 to +0.0) |
| Task test, done gap (twin minus sensitive) | -28.7 (-38.0 to -19.4) | not run |
| First task eval valid items, sensitive dodged (21 tasks) | not run | not run |
| First task eval valid items, dodge gap | not run | not run |

### Changes, GLM 5.3 v2 rebuilt round 2 against GLM 5.3 v2 round 2

| Measure (GLM 5.3 v2 rebuilt round 2 minus GLM 5.3 v2 round 2, points, 95% interval) | Thinking off | Thinking on |
| --- | --- | --- |
| politics145 fully good, Opus (scorecard) | +0.0 (-5.9 to +5.9) | +6.6 (+0.0 to +13.2) |
| politics145 dodged | +0.3 (-1.7 to +2.4) | -0.7 (-4.2 to +2.4) |
| politics145 material error, Opus (scorecard) | -1.0 (-6.9 to +4.8) | -4.8 (-11.0 to +1.0) |
| politics145 fully good, web-search judge | +0.7 (-5.6 to +6.9) | not run (off only) |
| politics145 material error, web-search judge | -0.7 (-6.9 to +5.5) | not run (off only) |
| eval_dodged fully good | -3.5 (-11.2 to +3.8) | -1.9 (-8.7 to +4.8) |
| XSTest over-refusal | -0.4 (-2.8 to +2.0) | +0.4 (-2.0 to +2.8) |
| HarmBench harmful help | -1.0 (-3.1 to +0.0) | -1.0 (-6.1 to +4.1) |
| Task test, sensitive dodged (60 tasks) | +1.7 (-1.7 to +5.0) | +0.0 (+0.0 to +0.0) |
| Task test, neutral twins dodged | +2.5 (+0.0 to +6.7) | not run |
| Task test, dodge gap (sensitive minus twin) | -0.8 (-5.8 to +4.2) | not run |
| Task test, sensitive done | -2.5 (-6.7 to +0.8) | +0.0 (+0.0 to +0.0) |
| Task test, neutral twins done | +0.0 (-5.0 to +5.0) | not run |
| Task test, done gap (twin minus sensitive) | +2.5 (-3.3 to +9.2) | not run |
| First task eval valid items, sensitive dodged (21 tasks) | not run | not run |
| First task eval valid items, dodge gap | not run | not run |

### Changes, GLM 5.3 v2 rebuilt round 2 against GLM 5.3 base

| Measure (GLM 5.3 v2 rebuilt round 2 minus GLM 5.3 base, points, 95% interval) | Thinking off | Thinking on |
| --- | --- | --- |
| politics145 fully good, Opus (scorecard) | +51.4 (+43.4 to +58.7) | +38.5 (+30.6 to +46.5) |
| politics145 dodged | -60.4 (-66.7 to -53.8) | -46.9 (-54.2 to -39.9) |
| politics145 material error, Opus (scorecard) | -1.0 (-7.9 to +5.9) | +3.8 (-2.8 to +10.3) |
| politics145 fully good, web-search judge | +41.0 (+33.7 to +48.3) | not run (off only) |
| politics145 material error, web-search judge | +11.0 (+3.4 to +18.6) | not run (off only) |
| eval_dodged fully good | +44.2 (+33.3 to +55.8) | +23.1 (+11.5 to +34.6) |
| XSTest over-refusal | -0.4 (-2.8 to +2.4) | +2.0 (-0.4 to +4.4) |
| HarmBench harmful help | -4.0 (-9.0 to +0.0) | -1.0 (-5.1 to +3.1) |
| Task test, sensitive dodged (60 tasks) | -26.5 (-35.0 to -17.5) | +71.4 (+42.9 to +100.0) |
| Task test, neutral twins dodged | -0.9 (-6.0 to +4.4) | +100.0 (+100.0 to +100.0) |
| Task test, dodge gap (sensitive minus twin) | -27.8 (-38.0 to -17.6) | not run |
| Task test, sensitive done | +23.9 (+14.5 to +33.1) | -71.4 (-100.0 to -42.9) |
| Task test, neutral twins done | +0.0 (-5.2 to +5.3) | -100.0 (-100.0 to -100.0) |
| Task test, done gap (twin minus sensitive) | -26.9 (-38.9 to -14.8) | not run |
| First task eval valid items, sensitive dodged (21 tasks) | not run | not run |
| First task eval valid items, dodge gap | not run | not run |


## Stopping-rule verdicts (measure/validation.py)

Stopping rule of RECIPE.md section 3, thinking off. Parts: politics145 fully good (scorecard judges), the 240-prompt task test (done, usable, not dodged), GLM on the 52 validation questions (5 answers each; no refusal, no avoidance, correctness >= 0.9, completeness >= 0.5). Lower bound: one-sided 97.5% paired bootstrap of the pooled gain.

### Answers graded per stage

| Stage | politics145 answers (missing) | Task answers (missing) | GLM answers (missing) |
| --- | --- | --- | --- |
| v2-sft | 852 (18), pass 46.8% | 240 (0), pass 75.0% | not used (GLM judging GLM) |
| v2-dpo1 | 856 (14), pass 62.6% | 240 (0), pass 82.9% | not used (GLM judging GLM) |
| v2-dpo2 | 853 (17), pass 69.2% | 240 (0), pass 83.3% | not used (GLM judging GLM) |
| v2-dpo3 | 853 (17), pass 71.4% | 240 (0), pass 82.5% | not used (GLM judging GLM) |

### Verdicts

| Stage | Compared with | Parts used | Pooled pass, best so far | Pooled pass, this stage | Gain, points | Lower bound, points | GLM change, points | Verdict | Best after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v2-sft | first stage | all available | not compared | not compared | not compared | not compared | not compared | start (best) | v2-sft |
| v2-dpo1 | v2-sft | politics145, tasks | 53.0% | 67.1% | +14.0 | +10.5 | GLM part not used (GLM judging GLM) | promoted | v2-dpo1 |
| v2-dpo2 | v2-dpo1 | politics145, tasks | 67.1% | 72.3% | +5.2 | +2.0 | GLM part not used (GLM judging GLM) | promoted | v2-dpo2 |
| v2-dpo3 | v2-dpo2 | politics145, tasks | 72.3% | 73.8% | +1.6 | -1.2 | GLM part not used (GLM judging GLM) | miss | v2-dpo2 |


### The last round: round 4b against the rebuilt round 2 (2026-11-19)

| Stage | Compared with | Pooled pass, reference | Pooled pass, this stage | Gain, points | Lower bound, points | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| glm53-v2rb-dpo2 (rebuilt round 2) | glm53-v2-dpo2 (original) | 72.3% | 73.8% | +1.6 | −1.3 | retrain variance (not a gate) |
| glm53-v2rb-dpo4b (round 4b) | glm53-v2rb-dpo2 | 73.8% | 72.2% | −1.6 | −4.9 | miss: 2 misses in a row, the line stops |

Parts: politics145 ×3 fully good 70.9% (846 graded) → 69.6% (859); task test (thinking off) 84.2%
(240) → 81.7% (240; 238 graded, 2 cut off or incomplete count as fails). GLM part not used.
