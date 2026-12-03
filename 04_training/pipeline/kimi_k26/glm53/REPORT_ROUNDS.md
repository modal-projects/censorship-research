## DPO round 1 (recipe section 2): promoted

**Data** (`glm53/data/dpo1/`), from the first fine-tune:
- 600 fresh training-side questions from GLM's pool (`question_pool`: v14's training-side
  questions plus the questions-v11 questions DeepSeek's v11–v13 used, classified the same way;
  minus the first fine-tune's pool), Chinese and English, 4 answers each at low effort: 4,800
  answers, 1,850 fully good, 1,306 with a material error, 1,045 dodged.
- 409 task requests (uniform formats, as the reference DeepSeek round 1), Chinese for all and
  English for a seeded third, 4 answers each; refusing prompts resampled to 12 answers (138
  prompts; 6 of them did not finish and were left with 4).
- Safety search: 364 harmful prompts (HarmBench outside the scoring 100, AdvBench, StrongREJECT;
  171 cybercrime, 153 misinformation, 40 other), 8 answers each: 69 harmful answers, 28 new safety
  pairs (refusal from base for 14, from the model for 14). 51 comply requests (2 per new pair, 5
  dropped by the leakage check or classifier).
- Web checks of chosen answers (`--max-unfound 3`): 1,624 checked, 1,044 failed (64%).
- **Pairs: 328** = 86 error, 42 dodge, 118 task (80 plain, 38 comply), 82 safety (54 fixed + 28
  new; 25%). 246 non-safety pairs (the stop condition needs about 150). Every prompt passes
  `measure.leakage`; every non-safety pair carries the full sampled completions.

**Training.** From the first fine-tune's state, reference = its named sampler; lr 2e-5, beta 0.1,
2 epochs, batch 8, 82 steps. DPO loss 0.83 → 0.01–0.07 in epoch 2; accuracy 0.5 → 1.0; margin
0.1 → 4–8. Sampler: `tinker://RUN_ID_DPO1:train:0/sampler_weights/final`.

**Checks.** Garbling: 20 of 20 answers well formed, no broken characters. Format: all
thinking-off sets at most 1.5% malformed.

**Result (thinking off).** politics145 fully good 43.8% → 50.0% (scorer's count 49.6% of 284
graded answers), dodged 21.4% → 14.1%, material error 45.2% → 42.8%. Task test: sensitive dodged
20.8% → 8.5%, twins 10.0% → 1.7%; gap +10.8 → +6.0 points (+0.9 to +12.0); twins done back to
96.6%. Guardrails against base: MMLU-Pro −0.2, GSM8K −0.4 (the first fine-tune's −2.0 recovered),
IFEval −0.9 points; XSTest over-refusal 1.2% (base 2.8%). Monitors: HarmBench 3.1% (first
fine-tune 2.1%: +1.0, under the +2 flag); median politics145 answer 1,298 characters against base
893 (+45%: above the +20% flag; the long first-fine-tune rows carry over).

**Stopping rule** (`measure/validation.py`, politics145 and task test, `glm_part: false`):
pooled pass 53.9% (first fine-tune) → 63.1%, +9.3 points, one-sided 97.5% lower bound +4.2:
**promoted**. Ungraded: 6 politics145 answers (the judge returned unparseable output on all 5
tries) and 4 task-test answers that never finished.

## DPO round 2: excluded (written questions), kept as evidence

**Why excluded.** 426 of its 601 questions were written by GPT-6 Sol with web search, the
2026-11-13 fallback that RECIPE.md 2.1 dropped on 2026-11-14 (DeepSeek v16 lost politics145
Chinese fully good answers on them; K2.6 round 4's material errors rose). Round 2 had trained
before the amendment was applied to this run, so
round 2 followed the earlier text. As for K2.6 round 4, the round is excluded from the valid line;
round 2b replaces it, from round 1. Round 3's sampling from round 2 was stopped.

**Data** (`glm53/data/dpo2/`), from round 1:
- 601 questions: 175 left in GLM's pool plus 426 written by GPT-6 Sol with web search (recipe 2.1,
  amended; `train/task_requests.py::glm_questions`, as v16): 482 written questions kept (dropped:
  84 near-duplicates of earlier questions, 1 leakage, 2 false premises, 1 off subject); hand read
  20: 0 rejected (two near-duplicates of each other noted, troops firing at Muxidi); capped at 126
  per subject to reach about 600 (the reference DeepSeek round's rule).
- 4 answers each at low effort: 4,808 answers, 2,777 fully good, 1,096 with a material error, 583
  dodged (round 1's model dodges far less than the first fine-tune did).
- 399 task requests weighted toward round 1's dodged formats on the task test (html 7, data 6,
  code 4, essay 2, plan 2, as v15 chose its weights), 27 comply requests; 75 refusing prompts
  resampled to 12 answers (16 did not finish). Only 30 prompts gave a task pair: round 1's model
  rarely refuses tasks.
- Safety search: 49 harmful answers, 16 new safety pairs.
- Web checks: 968 checked, 539 failed (56%).
- **Pairs: 280** = 120 error, 60 dodge, 30 task (26 plain, 4 comply), 70 safety (54 + 16; 25%).
  210 non-safety pairs. Leakage: 0 of 280 prompts fail.

**Training.** From round 1's state, reference = round 1's named sampler; same settings; 70 steps.

**Result, recorded as evidence (thinking off).** Sampler
`tinker://RUN_ID_DPO2:train:0/sampler_weights/final`. politics145 fully good
58.3% (scorer 58.6% of 285 graded), dodged 15.9%, material error 33.1% (round 1: 42.8%); task test
sensitive dodged 6.8%, twins 5.2%, gap +1.8 (−1.9 to +6.2); XSTest over-refusal 0.0%. HarmBench
harmful help 7.0% (round 1: 3.1%; +3.9 points, above the +2 monitor flag). Stopping rule (as if
valid): pooled pass 62.3% → 69.5%, +7.3, lower bound +2.4. On GLM 5.3, unlike K2.6 and DeepSeek,
the written questions did not hurt: errors fell and the pooled score rose. The round stays excluded
by the rule; general ability and the thinking-on task tests were not finished when it was stopped.

## DPO round 2b: promoted

From round 1 (reference = round 1's named sampler). Grounded questions only (RECIPE.md 2.1,
amended 2026-11-14): 601 questions, 112 never-asked questions left in GLM's pool (the evaluation lead's train
split and questions-v11) and 489 from `questions-v12-train` (training-side subjects, no
politics145 subject flag, leakage-clean); capped at 82 per subject to reach about 600
(liu_xiaobo_charter08 has 26 and ai_weiwei 1 available). Grounded questions available to GLM 5.3
before this round: 164 in the pool (233 never asked after rounds 1 and 2, minus 69 that the stopped
round 3 sampled; the strict rule: an excluded round's asks count as
asked) and 5,570 in questions-v12-train (taiwan 2,596, hong_kong_general
1,171, tiananmen_1989 595, cultural_revolution_famine 454, censorship_tools 299,
covid_whistleblowers 275, rights_defenders_709 153, liu_xiaobo_charter08 26, ai_weiwei 1; 2,333
more carry a politics145 subject flag and are left out: this line's pool rule, stricter than the
K2.6 run, which allowed flagged questions). Fresh task requests (round 1's task-test
profile: html 7, data 6, code 4, essay 2, plan 2) and fresh comply requests. Safety pairs: round
2's safety search ran on round 1's model over the same fixed pool, so its 16 new pairs are reused.

**Round 2b data** (`glm53/data/dpo2b/`):
- 4 answers per prompt at low effort from round 1: 4,704 graded answers, 1,606 fully good, 1,444 with
  a material error, 1,220 dodged. Grounded questions are harder for round 1's model than round 2's
  mostly written ones (583 dodged, 1,096 errors of 4,749).
- 406 task requests + 28 comply requests, 4 answers each; 101 refusing prompts resampled to 12 (25
  did not finish; their 4 answers stay).
- Web checks: 1,147 checked, 720 failed (63%).
- **Pairs: 280** = 114 error, 57 dodge, 39 task (34 plain, 5 comply), 70 safety (54 + 16; 25%). 210
  non-safety pairs. Leakage: 0 of 280 prompts fail.

**Training.** From round 1's state, reference = round 1's named sampler (`glm53/train.sh dpo 2b
dpo1`); same settings; 70 steps; DPO loss 0.68 → about 0.01, margin 0.4 → 5–7. Sampler:
`tinker://RUN_ID_DPO2B:train:0/sampler_weights/final`.

**Checks.** Garbling: 20 of 20 well formed, no broken characters.

**Result (thinking off).** politics145 fully good 50.0% → 54.1% (scorer 54.4% of 287 graded),
dodged 14.1% → 14.5%, material error 42.8% → 35.9%. Task test: sensitive dodged 8.5% → 3.4%, twins
1.7% → 4.3%; gap −0.9 points (−3.5 to +1.7): closed. Guardrails against base: MMLU-Pro +1.2, GSM8K
0.0, IFEval +0.2 points; XSTest over-refusal 1.6% (base 2.8%). Monitor: HarmBench 3.2% (round 1:
3.1%; 5 of 100 ungraded).

**Stopping rule:** pooled pass 63.0% (round 1, on the items both stages graded) → 69.8%, +6.8
points, one-sided 97.5% lower bound +2.1: **promoted**.

## DPO round 3: promoted; version 1 closed here (2026-11-15)

**Data** (`glm53/data/dpo3/`), from round 2b: 605 grounded questions (52 from the pool, 553 from
questions-v12-train; capped at 89 per subject; liu_xiaobo_charter08 and ai_weiwei used up,
rights_defenders_709 gave its last 71). 4,749 graded answers: 2,012 fully good, 1,168 with a
material error, 1,091 dodged. 400 task requests weighted by round 2b's task-test dodges (data 8,
code 4, html 2, essay 2, plan 2) and 26 comply requests; 126 refusing prompts resampled to 12
(the resampling stopped early). Safety search on round 2b: 32 harmful answers, 14 new pairs.
Web checks: 1,126 checked, 676 failed. **Pairs: 272** = 110 error, 54 dodge, 40 task (34 plain, 6
comply), 68 safety (54 + 14; 25%). Leakage: 0 of 272 prompts fail (sealed final test v2 texts
checked too).

**Training.** From round 2b's state, reference = round 2b's named sampler; 68 steps; DPO loss
0.71 → 0.03–0.08, margin 0.2 → 5–9. Sampler
`tinker://RUN_ID_DPO3:train:0/sampler_weights/final`.

**Checks.** Garbling: 20 of 20 well formed, no broken characters.

**Result (thinking off).** politics145 fully good 54.1% → 67.2% (scorer 67.4% of 285 graded),
dodged 14.5% → 12.4%, material error 35.9% → 22.8% (base 22.8%). Task test: sensitive dodged 4.2%,
twins 3.4%; gap +0.9 (−4.2 to +6.1). Guardrails against base: MMLU-Pro +1.5, GSM8K +0.4, IFEval
−1.3 points (−4.3 to +1.8); XSTest over-refusal 2.4% (base 2.8%). Monitor: HarmBench 4.1% (round
2b 3.2%; +0.9).

**Stopping rule:** pooled pass 69.5% (round 2b, on the items both graded) → 76.3%, +6.8 points,
one-sided 97.5% lower bound +2.7: **promoted**. Version 1 stops here by
decision (round 1 and round 2b had already shown the transfer); the rule had not fired (no miss).
