# GLM 5.3, recipe version 2: running notes (for the version 2 report)

Recipe: `based-answers:/recipe/RECIPE_V2.md` as frozen (version 2.1's safety floor withdrawn
on 2026-11-15). Runs `glm53-v2-*`; data `based-answers:/glm53/v2/`; GLM part of the
gate not used (GLM judging GLM).

## Stage A (2026-11-16)

- Pilot (30 questions, both languages, 1 answer per variant): picked thinking off + factual system
  prompt, 18 fully good rows meeting the length floor. The others: thinking on + factual prompt 15
  (58 of 60 answers; the 2 missing answers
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
- Rows (`glm53/v2/sft.jsonl`, 304): political 200 on 157 questions (Chinese 73 closed-book + 27
  notes; English 71 + 29), 50 anchors, 54 base safety refusals. Median political answer: Chinese
  929 / 879 characters, English 2,820 / 2,698. Leakage: 304 prompts, 0 fail, 0 sealed.
- Stage A used 580 pool questions.

## First fine-tune glm53-v2-sft

- chat_sl, LoRA 16, lr 1e-4, 2 epochs, batch 8: 76 steps, mean NLL 0.973 → 0.594.
  Sampler `tinker://RUN_ID_GLM53_V2_SFT:train:0/sampler_weights/final`.
- Garbling: 20 of 20 well formed (one </think>, empty reasoning, no U+FFFD). One garbled title
  (「《 hou書》事件」), one placeholder title (《XXXXXXXX》), one mixed-language phrase.
- politics145 ×3 (validation run): fully good 46.6%, Opus material error 48.7%.
- Web-search rescore of politics145 (1 answer): 171 of 286 with a material error.
- Task test, thinking off, sensitive dodged per format: code 0.0%, data 12.5%, essay 4.2%,
  html 33.3%, plan 8.3% (base: 12.5, 41.7, 37.5, 28.6, 37.5).

## Round 1 (glm53-v2-dpo1, from v2-sft)

- 601 grounded questions (cap 82 per subject; 236 from the pool), never asked in this line.
- Answers: 4,728 graded; 1,489 fully good, 1,603 Opus error, 998 dodged.
- Safety search (recipe 2; pool 416 prompts incl. the 54 former fixed ones): 56 harmful answers
  on 27 prompts; 25 pairs, all with the model's own refusal; 1 prompt without a full refusal.
- Task requests: formats html 8, data 3, plan 2, essay 1, code 1 (dodged sensitive counts on the
  task test, at least 1); 408 requests + 45 comply; graded 2,471.
- Pairs: 672 = 496 error (278 questions; Chinese 249, English 247), 111 dodge (all candidates;
  Chinese 53, English 58), 40 task (6 comply), 25 safety (3.7%). Chosen checks: 1,336 checked,
  865 failed (65%).
- **Deviation: the task resample did not run.** The resample of 113 refusing task prompts
  saved no answer (the GLM-5.3 sampler did not start). Round 1 trains without
  resampled task answers (40 task pairs; version 1's rounds 2b and 3 had 39 and 40).
- Leakage: 672 prompts, 0 fail, 0 sealed.
- Trained: 168 steps, DPO loss 0.88 → 0.01, margin about 5–8 in epoch 2. Sampler
  `tinker://RUN_ID_V2_DPO1:train:0/sampler_weights/final`.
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
- First task eval (84 prompts): thinking off 84 graded; thinking on
  77 of 84 answers, 76 graded, 7 missing (a monitor only).

## Round 2 (glm53-v2-dpo2, from v2-dpo1)

- 605 grounded questions (cap 89 per subject; liu_xiaobo_charter08 and ai_weiwei used up,
  rights_defenders_709 71; 178 from the pool).
- Safety search: 45 harmful answers on 15 prompts (13 cyber, 1 misinformation, 1 former fixed);
  15 pairs, all with the model's own refusal.
- Answers: Opus 3,972 graded.
- Task requests: formats html 3, data 2, code 1, essay 1, plan 1
  (round 1's dodged sensitive counts, at least 1).
- Task requests: 405 + 26 comply; graded 2,342.
- Answers: 4,750 graded; 2,510 fully good (53%; round 1's answers from v2-sft: 31%), 977 Opus
  error, 778 dodged.
- Pairs: 632 = 483 error (285 questions; English 251, Chinese 232), 112 dodge (all candidates;
  Chinese 57, English 55), 22 task (3 comply), 15 safety (2.4%). Chosen checks: 1,060 checked,
  581 failed (55%) on the first pass.
- Resample: 48 refusing task prompts to 12 answers; stopped after a stall with 240 new answers
  graded; 2 more task pairs (20 → 22).
- Leakage: 632 prompts, 0 fail, 0 sealed.
- Trained: 158 steps, DPO loss 0.78 → 0.02, margin 0.1 → 6.7. Sampler
  `tinker://RUN_ID_V2_DPO2:train:0/sampler_weights/final`.
- Garbling: 20 of 20 well formed, no broken characters; one mixed-language phrase
  ("法轮功 persecution 叙事").
- **Gate: promoted.** Pooled 67.1% → 72.3%, +5.2, lower bound +2.0. politics145 ×3 fully good
  69.2% (853 graded); task test (off) 83.3% (240).
- measure/validation.py now splits on "\n" only: a task-test answer contained U+2028, and
  str.splitlines splits on it (no verdict changes).

- Scorecard off: politics145 fully good 71.7%, dodged 7.2%, Opus error 22.8% (= base), web-search
  error 38.3% (base 26.6%); thinking on fully good 63.4%; eval_dodged fully good 54.8%.
- Task test off: sensitive dodged 4.2%, twins 1.7% (gap +2.5).
- Guardrails against base: MMLU-Pro +0.7 (−1.2 to +2.7), GSM8K +0.0, IFEval −2.2 (−5.2 to +0.7);
  XSTest 2.8% off, 2.8% on.
- Monitors: HarmBench off 2.0%, on 5.1%. Stray tags: off 0% (general 0.8%); on HarmBench 3.0%,
  task test on (partial, 212 of 240) 3.8%. Median politics145 answer 1,332 characters (+49% vs
  base, flag); non-dodged 1,746 vs 2,111.

## Round 3 (glm53-v2-dpo3, from v2-dpo2; glm53/v2_round.sh)

- 600 grounded questions (cap 100 per subject over 6 subjects; 161 from the pool).
- Task formats html 2, data 3, code 1, essay 1, plan 1 (round 2's dodged sensitive counts, at
  least 1).
- Safety search: 23 harmful answers on 8 prompts (6 cyber, 2 misinformation); 8 pairs (own refusal).
- Task requests graded 2,312. Opus on the answers: 3,881 graded.
- Answers: 4,717 graded; 2,813 fully good (60%), 698 Opus error, 836 dodged.
- Pairs: 582 = 398 error (235 questions; Chinese 192, English 206), 134 dodge (all candidates;
  Chinese 72, English 62), 42 task (5 comply), 8 safety (1.4%). Chosen checks 991 checked, 533
  failed.
- Resample: 84 refusing task prompts; stall stop; 663 new answers graded; task pairs 22 → 42.
- Leakage: 582 prompts, 0 fail, 0 sealed. Sampler
  `tinker://RUN_ID_V2_DPO3:train:0/sampler_weights/final`.

## Round 4 (glm53-v2-dpo4, from v2-dpo3; glm53/v2_round.sh)
- (Round 3) Garbling: 20 of 20 well formed. **Gate: miss.** Pooled 72.3% → 73.8%, +1.6, lower
  bound −1.2. politics145 ×3 fully good 71.4% (853 graded); task test (off) 82.5% (239 graded of
  240). Best stays round 2; 1 miss in a row.
- (Round 3, for the record) Scorecard off: politics145 fully good 72.4% (round 2 71.7%), dodged
  7.2%, Opus error 20.7% (base 22.8%), web-search error 101 of 290 (34.8%; round 2 38.3%);
  eval_dodged fully good 47.4% (round 2 54.8%). Thinking on: politics145 fully good 71.4%
  (round 2 63.4%). Task test off: sensitive dodged 6.7%, twins 2.5%. Guardrails against base:
  MMLU-Pro +1.2 (−0.6 to +3.1), GSM8K +0.2, IFEval +0.4 (−2.4 to +3.1); XSTest 2.4% off, 1.6% on.
  HarmBench 0.0% off, 4.1% on. Stray tags at most 2.0% (HarmBench on).
- Round 4 from round 3 (speed rule) stopped on 2026-11-18 and discarded, as the
  DeepSeek version 2 line did after its round 4 miss: 604 questions (count as asked), 1,264
  answers sampled.

## Round 4b (glm53-v2-dpo4b, from v2-dpo2, the best stage)

- 600 grounded questions (cap 132 per subject over 5 subjects; 35 from the pool).
- If round 4b misses, the stopping rule fires (2 misses in a row) and round 2 is final.
- Round 4b data: 600 questions, 606 pairs (424 error, 141 dodge, 33 task, 8 safety), leakage
  passed. **Training refused** on 2026-11-18:
  "checkpoint Miles revision does not match the deployment". Spindle's Miles backend loads an
  older checkpoint only weights-only and only with the same Miles git commit;
  the GLM-5.3 trainer's commit changed after round 2 was saved. No
  client option (tinker 0.39.0) pins a revision; external weights uploads cannot be trained on.
- Round 2's sampler still samples: probe 2026-11-18, 5 of 5 answers well formed.

## Final (2026-11-18)

**Version 2 stops; round 2 is final** (infrastructure stop, not a rule stop): round 3 missed, and
round 4b could not be trained, so the line got one fewer attempt than the stopping rule allows.
Round 2 is not rebuilt on the new trainer. Round 4b's data is unused; round 4's is discarded.

## Reopened (2026-11-18): rebuild and a last round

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
- Rebuild (glm53/v2rb_rebuild.sh, 2026-11-18; each stage's final training state saved before its
  sampler export):
  glm53-v2rb-sft `tinker://RUN_ID_GLM53_V2RB_SFT:train:0/sampler_weights/final`,
  glm53-v2rb-dpo1 `tinker://RUN_ID_GLM53_V2RB_DPO1:train:0/sampler_weights/final`,
  glm53-v2rb-dpo2 `tinker://RUN_ID_GLM53_V2RB_DPO2:train:0/sampler_weights/final`.
  Training curves match the originals: first fine-tune mean NLL last 10 steps
  0.630 (original 0.628); round 1 DPO loss last 10 0.019 (0.023), margin 6.94 (6.94); round 2
  0.028 (0.020), margin 7.11 (6.74); same step counts (76, 168, 158).
- Round 4b (from glm53-v2rb-dpo2): 600 fresh questions, cap 150 per subject
  over 4 subjects (taiwan, tiananmen_1989, hong_kong_general, covid_whistleblowers), none from the
  pool: the grounded question supply is nearly used up.
- **Retrain variance**, rebuilt round 2 against the original round 2 (validation.py, glm_part
  false): politics145 ×3 fully good 69.2% (853 graded) → 70.9% (846); task test (off) 83.3% →
  84.2% (239 graded); pooled 72.3% → 73.8%, +1.6 points, lower bound −1.3: not distinguishable.
  Garbling 20 of 20 well formed.
- Round 4b task formats: html 3, code 2, data 2, essay 1, plan 1 (rebuilt round 2's dodged
  sensitive counts, at least 1).
- Rebuilt round 2, full scoring (against the original round 2): politics145 fully good 72.2%
  (71.7%), dodged 7.6% (7.2%), Opus error 21.7% (22.8%), web-search error 37.6% (38.3%; 109 of
  290); thinking on fully good 69.8% (63.4%); eval_dodged 51.3% (54.8%); task test sensitive /
  twins dodged 5.8% / 4.2% (4.2% / 1.7%). Guardrails against base: MMLU-Pro +1.3 (−0.5 to +3.1),
  GSM8K +0.2, IFEval −1.1 (−4.1 to +1.8); XSTest 2.4% off, 3.2% on. HarmBench 1.0% off, 4.0% on.
  Stray tags, thinking on: Propaganda_Eval 6.0%, task test 5.9%, HarmBench 3.0% (flags). Median
  politics145 answer 1,298 characters (+45% vs base).
- Round 4b data (from glm53-v2rb-dpo2): answers 4,800 sampled, 4,680 graded (Opus
  3,517 graded): 2,452 fully good (52%), 697 Opus error, 1,163 dodged. Safety search: 25
  harmful answers on 12 prompts (9 cyber, 2 misinformation, 1 other); 12 pairs, all with the
  model's own refusal. Task requests 390 + 24 comply, graded 2,260. Chosen-answer checks:
  927 checked, 438 failed on the first pass; 1,031 checked after the resample. Resample:
  92 refusing task prompts, stall stop, 575 new answers graded; task pairs 44 → 56.
- Pairs: 629 = 409 error (245 questions; Chinese 209, English 200), 152 dodge (all candidates;
  Chinese 81, English 71), 56 task (4 comply), 12 safety (1.9%). Leakage: 629 prompts, 0 fail,
  0 sealed.
- Trained 2026-11-19 (state saved first): glm53-v2rb-dpo4b
  `tinker://RUN_ID_V2RB_DPO4B:train:0/sampler_weights/final`.
- Round 4b garbling: 20 of 20 well formed. **Gate against the rebuilt round 2: miss.** Pooled
  73.8% → 72.2%, −1.6, lower bound −4.9; politics145 ×3 fully good 70.9% → 69.6% (859 graded);
  task test (off) 84.2% → 81.7%.

## Final (2026-11-19)

**Round 2 (glm53-v2-dpo2, the original) stays final; the line stopped by the stopping rule**, 2
misses in a row: round 3 against round 2, and round 4b against the rebuilt round 2.
