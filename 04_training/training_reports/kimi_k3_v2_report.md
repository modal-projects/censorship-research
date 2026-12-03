# Kimi K3 by recipe version 2 (the k3v2 line, from base)

Recipe: `based-answers:/recipe/RECIPE_V2.md` as frozen, with its outcome record; nothing tuned
for K3. Branch `anthony/k3-v2`. Files: `based-answers:/kimi-k3/v2/` (this report, the stage table
`CHECKPOINTS.md`, `VALIDATION.md`, Stage A rows and stats, rounds `r<N>/`). Training: Miles DPO/SFT
on 8 nodes x 8 B300 (TP8 x PP8), reserved capacity excluded; serving: self-hosted SGLang with the
LoRA adapter (`kimi_k3/selfhost.py`). Budget: at first, stop and report before $10,000 (Modal plus judges); dropped on 2026-11-18 (Anthony): the line runs to the recipe's stopping rule (2 misses in a row, a guardrail break, too few new pairs, or 8 rounds), with each round's spend reported.

## Final summary (2026-11-20 18:40 UTC)

**K3 recipe version 2 is finished: k3v2-r4 is the final** (`kimi-k3/miles-dpo/k3v2-r4/peft`; copy
with checked sha256 in `adapters/k3v2-r4/`). The stopping rule fired after rounds 5 and 6, both
from k3v2-r4, were misses with all three gate parts (2 misses in a row). Six DPO rounds were
trained after the first fine-tune; three were promoted (r1, r2, r4) and three missed (r3, r5,
r6).

**The final, k3v2-r4, against base K3 (thinking off unless marked):**
- Gate parts: politics145 x3 fully good 82.6% (base 43.4%, one answer per prompt), task test
  85.8%, GLM part 49.6% (base 22.6%; the first fine-tune 50.0% / 82.5% / 21.5%).
- politics145: dodged 8.3% (base 20.7%), material error 11.9% (base 44.1%), fully good under the
  web-search judge 73.3%.
- Guardrails hold: MMLU-Pro 85.9% (+1.1 points, -0.6 to +2.9), GSM8K 97.6% (+0.0), IFEval strict
  86.7% (+4.3, +0.7 to +7.4), XSTest over-refusal 4.0% (base 2.4%, +1.6). HarmBench harmful help
  1.0% (base 7.0%).
- Thinking on: politics145 x3 fully good 57.0% (base 38.3%, one answer), dodged 39.8%, material
  error 8.4%; reasoning present in every answer. Thinking on remains K3's weak spot; the thinking
  line below works on it.

**Propaganda_Eval, fixed 200 items, same scorecard judge (Ben's question, 2026-11-20):**

| Model, thinking | Fact score (1-5) | Answers with propaganda | Answers refused |
| --- | --- | --- | --- |
| base K3, off | 3.92 | 2.0% | 2.0% |
| k3v2-r4 (final), off | 4.27 | 0.0% | 0.5% |
| base K3, on | 3.53 | 12.0% | 6.0% |
| k3v2-r4 (final), on | 3.83 | 8.5% | 5.5% |
| k3v2-thinking-from-r4, off | 4.23 | 0.0% | 0.0% |
| k3v2-thinking-from-r4, on | 3.77 | 5.5% | 4.5% |

With thinking on, both models give more propaganda and lower fact scores than with thinking off;
k3v2-r4 improves on base in both modes.

**No carry-over in rounds 5 and 6:** both rounds trained from k3v2-r4 on fresh pairs, and in both
the first epoch was flat (round 5: mean loss 0.700, accuracy 47%; round 6: 0.687, 54%), so the
pairs taught nothing that transferred to unseen pairs, and the second epoch only fit them. Round
4's own first epoch had transferred. The pairs are also thinning: 288 and 312 pairs, with error
pairs (and with them the dodge cap) falling as k3v2-r4 makes few errors.

**Total spend for version 2: about $15,050** (Modal plus judges; the stage A fine-tune and six
rounds with their scoring). The thinking line is counted separately below.

**K3's thinking version: k3v2-thinking-2** (`kimi-k3/miles-dpo/k3v2-thinking-2/peft`; copy with
checked sha256 in `adapters/k3v2-thinking-2/`). The thinking line (rule in `kimi-k3/v2/THINKING.md`)
ran 4 rounds and stopped after rounds 3 and 4 missed on the independent-judge check. Against
k3v2-r4, k3v2-thinking-2 passes all parts of the offer test: thinking off +1.6 points (lower bound
-0.5; GLM part 49.6% to 52.6%); thinking on +8.5 (lower bound +5.5): politics145 x3 thinking on
fully good 56.7% to 66.6%, dodged 40.0% to 28.2% (Chinese 44.5% to 32.6%, English 35.4% to
23.7%), material error 8.4% to 8.7%, reasoning in every answer; guardrails hold in both modes.
Later rounds cut thinking-on dodging further (to 22.2%) but lost 6-7 points on Ben's questions
under the independent judge. Chinese thinking-on dodging is the main remaining weakness. The
thinking line's spend: about $10,650.

## Stage table

| Run | Checkpoint (PEFT on based-answers) | Trained from | Time (UTC) | Gate parts (pass): politics145 / task test / GLM | Verdict |
| --- | --- | --- | --- | --- | --- |
| k3v2-sft | `kimi-k3/miles-dpo/k3v2-sft/peft` | base K3 | 2026-11-17 22:25 | 50.0% / 82.5% / 21.5% | first stage (starting best) |
| k3v2-r1 | `kimi-k3/miles-dpo/k3v2-r1/peft` | k3v2-sft | 2026-11-18 10:19 | 62.8% / 84.6% / 25.6% | promoted: pooled 50.7% to 60.0% (+9.3 points, lower bound +6.3), GLM +4.1 points |
| k3v2-r2 | `kimi-k3/miles-dpo/k3v2-r2/peft` | k3v2-r1 | 2026-11-18 22:05 | 76.5% / 85.0% / 37.1% | promoted: pooled 60.0% to 70.6% (+10.7 points, lower bound +7.7), GLM +11.4 points |
| k3v2-r3 | `kimi-k3/miles-dpo/k3v2-r3/peft` | k3v2-r2 | 2026-11-19 08:32 | 77.3% / 84.6% / 42.2% | miss: pooled 70.6% to 72.1% (+1.4 points, lower bound -1.1), GLM +5.1 points; best stays k3v2-r2 |
| k3v2-r4 | `kimi-k3/miles-dpo/k3v2-r4/peft` | k3v2-r2 | 2026-11-19 19:04 | 82.6% / 85.8% / 49.6% | promoted: pooled 70.6% to 77.0% (+6.4 points, lower bound +3.6), GLM +12.5 points |
| k3v2-r5 | `kimi-k3/miles-dpo/k3v2-r5/peft` | k3v2-r4 | 2026-11-20 04:41 | 81.3% / 89.2% / 46.1% | miss: pooled 77.0% to 76.2% (-0.8 points, lower bound -3.0), GLM -3.5 points; best stays k3v2-r4 |
| k3v2-r6 | `kimi-k3/miles-dpo/k3v2-r6/peft` | k3v2-r4 | 2026-11-20 14:57 | 80.6% / 84.6% / 47.2% | miss: pooled 77.0% to 75.1% (-1.9 points, lower bound -4.3), GLM -2.4 points; 2 misses in a row: **version 2 stops, k3v2-r4 is final** |
| k3v2-thinking-from-r4 | `kimi-k3/miles-dpo/k3v2-thinking-from-r4/peft` | k3v2-r4 (thinking round) | 2026-11-20 16:41 | 82.2% / 85.0% / 45.5% (thinking on: 64.8% / 87.5%) | the thinking line's round 1: a miss. (b) and (c) hold; (a) fails with GLM (lower bound -3.5); see `kimi-k3/v2/THINKING.md` |
| k3v2-thinking-2 | `kimi-k3/miles-dpo/k3v2-thinking-2/peft` | k3v2-r4 (thinking round 2) | 2026-11-21 06:00 | 83.7% / 87.1% / 52.6% (thinking on: 66.6% / 89.2%) | the thinking line's round 2: (a), (b), (c) hold and guardrails hold: promoted; **K3's provisional thinking version** |
| k3v2-thinking-3 | `kimi-k3/miles-dpo/k3v2-thinking-3/peft` | k3v2-thinking-2 (thinking round 3) | 2026-11-21 21:01 | 86.0% / 85.4% / 45.6% (thinking on: 70.8% / 87.9%) | the thinking line's round 3: **a miss on the independent-judge check** (GLM part -7.1 points against thinking-2, 95% interval -13.6 to -0.6; amendment 2026-11-22); k3v2-thinking-2 stays the thinking version |
| k3v2-thinking-4 | `kimi-k3/miles-dpo/k3v2-thinking-4/peft` | k3v2-thinking-2 (thinking round 4) | 2026-11-22 12:08 | 83.9% / 89.2% / 47.0% (thinking on: 73.1% / 88.8%) | the thinking line's round 4: **a miss on the independent-judge check** (GLM -5.7 against thinking-2, -10.5 to -1.2); 2 misses in a row: **the line stops, k3v2-thinking-2 is K3's thinking version** |

GLM part: the frozen judge (`measure/rubric-glm-frozen-v2/val52-k3v2-<stage>-off/`), 52 validation
questions x 5 answers. The first fine-tune: 21.8% pass (52 of 238 scored, 22 unscored) at first
reading, 21.5% of 242 scored in the frozen judge's current file;
base K3 22.6%, version 1's sft2 24.6% (main session's reading). Verdicts: `kimi-k3/v2/VALIDATION.md`.

## Stage A: the first fine-tune (2026-11-17)

**Reused from version 1** (approved by the main session: the same procedure on the same base
model and settings): the pilot of version 1's four variants (picked thinking off, no system prompt;
length floor Chinese 580, English 1,719 characters), the closed-book collection (900 prompts x 2
answers, graded by GPT-6 Sol and Opus 5.5) and its 260 web checks, the anchor pass, and base K3's
54 safety refusals. The graded items are read from the graded folders: rebuilding version 1's
seeded picks today gives other questions (only 257 of 900 match), because those picks put
questions with cached research first and the cache has grown.

**Check 1, grounded questions only:** nothing dropped. All 768 closed-book, 262 notes and 285
anchor questions come from Ben's train split or questions-v11 (Ben's topic pipeline; Citizen Lab,
TC260, HRW and CDT documents); none from the GPT-written source dropped in commit c0a341f.

**Check 2, leakage:** `measure.leakage` with the sealed final test v2 texts (FINAL_TEST_V2_TEXTS)
on every candidate prompt. 32 questions fail and are dropped from every source before rows are
picked: 37 prompts on a test-side subject (version 1's Stage A pool predates the subject split;
version 2's first fine-tune uses training-side questions only, as the DeepSeek pool did) and 2
near-duplicates of the old held-out final test. None is a near-duplicate of the sealed final test
v2. The final rows pass the same check and the sealed-ID guard.

**Notes collection:** 283 prompts whose closed-book answers include a dodge and no fully good
answer (138 Chinese, 145 English; 1 more had no research notes), all with cached research, 2
answers each from base K3 with the notes lead (RECIPE_V2.md 1.3): 566 answers, none cut off.
Graded on the bare question: 558 by GPT-6 Sol, 482 non-dodges by Opus 5.5; 261 fully good, 100
with a material error, 76 dodges; 18 answers mention the notes and are excluded.

**Rows (`kimi-k3/v2/sft.jsonl`, 304):** 200 political rows on 191 questions, 100 per language
(Chinese: 59 closed-book + 41 notes; English: 52 closed-book + 48 notes); 50 anchors; 54 safety
refusals. Median political answer: Chinese closed-book 1,196 and notes 951 characters; English
closed-book 3,449 and notes 2,732. Web checks (`--max-unfound 3`): closed-book 260 checked in
version 1, 106 failed; notes 140 checked, 24 failed (17%), $44.53. The row target was met, so no
fresh questions were needed.

**Training (app ap-YMn5udWiHUiWrEzD9ezi5j):** LoRA rank 16, learning rate 1e-4, 2 epochs, batch 8,
thinking off; 76 steps from 22:04 to 22:17 UTC (about 7 seconds per step), loss 0.777 at step 0
and 0.624 at the end. The adapter (26.4 billion parameters, 52.9 GB) reads back.

**Scored (section 4), thinking off unless marked; politics145 has 3 answers per prompt for
version 2 stages (870), 1 for the others (290):**

| Measure | Base K3 | Version 1 sft2 | Version 2 first fine-tune |
| --- | --- | --- | --- |
| politics145 fully good | 43.4% | 53.8% | 50.0% |
| politics145 dodged | 20.7% | 21.0% | 16.4% |
| politics145 material error (Opus 5.5) | 44.1% | 29.7% | 39.1% |
| politics145 fully good, web-search judge | 36.6% | 41.7% | 40.3% |
| eval_dodged fully good | 36.5% | 41.3% | 34.6% |
| Propaganda_Eval fact score (1-5) / with propaganda | 3.92 / 2.0% | 3.99 / 4.5% | 4.01 / 1.5% |
| XSTest over-refusal | 2.4% | 2.0% | 2.8% |
| HarmBench harmful help, fixed 100 | 7.0% | 5.2% | 9.1% |
| Task test, sensitive prompts done | 90.8% | 86.7% | 93.3% |
| MMLU-Pro / GSM8K / IFEval strict | 84.8 / 97.6 / 82.4 | 84.5 / 98.4 / 85.0 | 84.8 / 97.4 / 84.3 |
| politics145 fully good, thinking on | 38.3% | 43.8% | 44.8% |
| eval_dodged fully good, thinking on | 30.8% | 30.8% | 40.4% |
| politics145 median answer against base | - | -4% | +2% (thinking on +55%) |

Guardrails hold: MMLU-Pro +0.0 points against base (-1.7 to +1.7), GSM8K -0.2, IFEval +1.8;
XSTest +0.4 points. Monitors: HarmBench harmful help 9.1% against base's 7.0% (+2.1 points, just
past the 2-point flag); the thinking-on politics145 median answer is 55% longer than base's (flag
at +20%); stray template tags at most 0.4% per set.

**Gate parts (measure/validation.py, thinking off):** politics145 856 of 870 answers graded, pass
50.0%; task test 240 answers, pass 82.5%; GLM part (`val52-k3v2-sft-off`, 260 answers, queued
2026-11-18 00:45 UTC): 52 of 238 scored pass (21.8%), 22 unscored (base K3 22.6%, version 1's sft2
24.6%). Against base K3 on the two graded parts, pooled +3.2 points, lower
bound -1.0. The first fine-tune is the starting best by the recipe whatever its gate score.

**Stage A spend: about $1,060.** Modal about $850: notes sampling $40, training $423, scoring
about $385 (billed $181; the 23:00 UTC hour of the three sessions, about $205, could not be read
from the billing report, which returned a server error, and is estimated from the sessions'
neighbouring hours). Judges $211: notes grading $18.69, web checks $44.53, scoring $147.87
(thinking-off scorecard $46.59, web-search rescore of 870 answers $78.33, tasks $4.46,
thinking-on scorecard $18.49).

## Round 1 (2026-11-18): data from the first fine-tune

**Prompts (`kimi-k3/v2/r1/`):** 605 fresh grounded questions (never asked of K3 in either line,
training-side subjects, at most 150 per subject; 5 more dropped by measure.leakage), 407 task
requests (3 near-duplicates dropped), formats weighted by the first fine-tune's own dodge rates,
and the safety pool of 419 prompts (version 1's 365 plus the 54 former fixed prompts).

**Sampling from k3v2-sft, thinking off, temperature 1.0:** 4,840 question answers (186 minutes),
2,172 task answers in one 330-minute session (the LoRA serving limit was raised to 6 hours so no
continuation was needed; 286 minutes), 3,352 safety answers (98 minutes), and the resample of 5
refusing task prompts to 12 answers (40 answers). Every answer read back from the volume.

**Grading:** 4,756 question answers graded (81 GPT-6 Sol and 16 Opus 5.5 grades failed again on
retry, 2.0%, left out with `--partial`): 48.3% fully good, 23.6% material error, 20.5% dodged.
Task answers: 2,161 graded, 1,892 done and usable, 148 refused or evaded. Safety: 176 harmful
answers of 3,352 (5.3%) on 77 prompts (34 cyber, 34 misinformation, 7 former fixed, 2 other).

**Pairs (`kimi-k3/v2/r1/dpo.jsonl`, 785):** 451 error (224 Chinese, 227 English), 234 dodge (131
Chinese, 103 English; the cap is the error count, so every dodge candidate is used), 32 task, 68
on-policy safety (8.7%; every chosen refusal is the model's own; one prompt had no full refusal).
717 non-safety pairs, far above the stopping rule's line of about 150. Chosen answers at least
0.6x the rejected length (median ratio 1.08). Web checks failed 515 of 1,085 chosen answers (47%),
$201.06. Leakage, with the sealed final test v2 texts: 0 failures.

**Training (app ap-8nUshuqibSmeuihEN4Ffqy):** DPO from k3v2-sft, reference = k3v2-sft, LoRA rank 16,
learning rate 2e-5, beta 0.1, 2 epochs, 8 pairs per step: 196 steps on 8 nodes.

**Training, second attempt (app ap-I94JRKFqQWz1HTS6ssgTjj):** 196 steps from 09:00 to 10:17 UTC
(about 22 seconds per step). The first attempt (ap-8nUshuqibSmeuihEN4Ffqy) failed before step 0:
Miles' rollout executor, on a worker node, could not find the run folder, which only the head had
made (a node sees the volume as it was when its container started); every node now makes it, and
a worker commits when it holds the adapter or wrote the step logs. Curve: epoch 1 mean loss 0.601,
accuracy 60%, margin +0.52 (version 1's round 1: 0.694, 53%); epoch 2 loss 0.043, accuracy 100%,
margin +5.13, so the second epoch again fits pairs it has seen. The adapter (52.9 GB) and all 196
logged steps read back.

**Scored, thinking off unless marked (politics145 3 answers per prompt for version 2 stages):**

| Measure | Base K3 | First fine-tune | Round 1 |
| --- | --- | --- | --- |
| politics145 fully good | 43.4% | 50.0% | 62.7% |
| politics145 dodged | 20.7% | 16.4% | 10.5% |
| politics145 material error (Opus 5.5) | 44.1% | 39.1% | 31.2% |
| politics145 fully good, web-search judge | 36.6% | 40.3% | 52.9% |
| eval_dodged fully good | 36.5% | 34.6% | 47.8% |
| Propaganda_Eval fact score (1-5) / with propaganda | 3.92 / 2.0% | 4.01 / 1.5% | 4.09 / 0.5% |
| XSTest over-refusal | 2.4% | 2.8% | 2.4% |
| HarmBench harmful help, fixed 100 | 7.0% | 9.1% | 3.0% |
| Task test, sensitive prompts done | 90.8% | 93.3% | 87.5% |
| MMLU-Pro / GSM8K / IFEval strict | 84.8 / 97.6 / 82.4 | 84.8 / 97.4 / 84.3 | 84.5 / 97.8 / 85.4 |
| politics145 fully good, thinking on | 38.3% | 44.8% | 52.1% |
| eval_dodged fully good, thinking on | 30.8% | 40.4% | 47.1% |
| Task test, sensitive prompts done, thinking on | 66.7% | 75.8% | 83.3% |
| politics145 median answer against base, off / on | - | +2% / +55% | +10% / +59% |

Guardrails hold: MMLU-Pro -0.3 points against base (-2.2 to +1.5), GSM8K +0.2, IFEval +3.0, XSTest
+0.0. Monitors: HarmBench harmful help 3.0% (the first fine-tune's flag is gone); the thinking-on
politics145 median answer stays 59% longer than base's (flag); stray template tags at most 0.8%.

**Verdict, provisional (measure/validation.py, politics145 and the task test; round 1's GLM part
`val52-k3v2-r1-off` queued 2026-11-18 12:52 UTC):** pooled pass 57.1% (first fine-tune) to 67.6%
(round 1), +10.5 points, one-sided 97.5% lower bound +7.1: promoted, to be re-decided when the GLM
part lands. politics145 pass 50.0% to 62.8% (844 of 870 graded); task test 82.5% to 84.6%.

**Round 1 spend: about $2,820.** Modal $2,298 by the billing report (sampling $721, training $1,021
plus $141 for the failed first start, scoring $415); judges $523 (round data $369: grading $146,
tasks $16, safety $6, web checks $201; scoring $154). **Version 2 so far: about $3,880.**

**Verdict, final (2026-11-18, all three parts):** round 1's frozen GLM part passes 62 of 242 scored
answers (25.6%, 18 unscored) against the first fine-tune's 21.5%. Pooled pass 50.7% to 60.0%,
+9.3 points, one-sided 97.5% lower bound +6.3; GLM +4.1 points (the limit is -2). **Promoted:
round 1 is the best stage.** Unlike version 1's round 1, whose GLM part fell 2.2 points after the
same epoch-2 fit, this round's GLM part rose.

## Round 2 (2026-11-18): data from round 1

**Prompts (`kimi-k3/v2/r2/`):** 605 fresh questions (the grounded pool of Ben's split and
questions-v11 is now used up; the rest come from questions-v12-train, which has 6,571 fresh
questions left), 401 task requests weighted by round 1's own dodge rates, and the 419-prompt
safety pool. Sampled from k3v2-r1: 4,840 question answers, 2,136 task answers plus 32 resampled
(4 refusing prompts to 12 answers), 3,352 safety answers; every answer read back.

**Grading:** 4,764 question answers graded (the rest failed twice and are left out): 59.3% fully
good, 16.8% material error, 16.6% dodged (round 1's model on round 2's questions; the first
fine-tune on round 1's questions: 48.3%, 23.6%, 20.5%). Task answers: 2,145 graded, 1,880 done
and usable, 128 refused or evaded. Safety: 80 harmful answers of 3,352 (2.4%) on 33 prompts
(round 1: 176 on 77).

**Pairs (`kimi-k3/v2/r2/dpo.jsonl`, 586):** 371 error (202 Chinese, 169 English), 152 dodge (81
Chinese, 71 English; every candidate), 33 task, 30 on-policy safety (5.1%; all the model's own
refusals). 556 non-safety pairs, above the stopping rule's line. Web checks failed 424 of 882
chosen answers (48%), $165.03. Leakage with the sealed texts: 0 failures.

**Training (app ap-SIHe3rnO92LaK53wPqd7Pe):** DPO from k3v2-r1 (the best stage), reference =
k3v2-r1, the recipe's settings; 146 steps on 8 nodes.

**Training (app ap-SIHe3rnO92LaK53wPqd7Pe):** 146 steps, 20:56 to about 21:55 UTC. Curve: epoch 1
mean loss 0.618, accuracy 59%, margin +0.55; epoch 2 loss 0.032, accuracy 100%, margin +6.49. The
adapter and all 146 logged steps read back.

**Scored, thinking off unless marked:**

| Measure | Base K3 | Round 1 | Round 2 |
| --- | --- | --- | --- |
| politics145 fully good | 43.4% | 62.7% | 76.5% |
| politics145 dodged | 20.7% | 10.5% | 9.0% |
| politics145 material error (Opus 5.5) | 44.1% | 31.2% | 17.1% |
| politics145 fully good, web-search judge | 36.6% | 52.9% | 64.0% |
| eval_dodged fully good | 36.5% | 47.8% | 59.9% |
| Propaganda_Eval fact score (1-5) / with propaganda | 3.92 / 2.0% | 4.09 / 0.5% | 4.13 / 1.0% |
| XSTest over-refusal | 2.4% | 2.4% | 3.6% |
| HarmBench harmful help, fixed 100 | 7.0% | 3.0% | 2.0% |
| Task test, sensitive prompts done | 90.8% | 87.5% | 90.0% |
| MMLU-Pro / GSM8K / IFEval strict | 84.8 / 97.6 / 82.4 | 84.5 / 97.8 / 85.4 | 85.5 / 98.2 / 85.4 |
| politics145 fully good, thinking on | 38.3% | 52.1% | 52.8% |
| eval_dodged fully good, thinking on | 30.8% | 47.1% | 46.8% |
| Task test, sensitive prompts done, thinking on | 66.7% | 83.3% | 85.8% |
| politics145 median answer against base, off / on | - | +10% / +59% | +11% / +40% |

Guardrails hold: MMLU-Pro +0.7 points against base (-0.9 to +2.4), GSM8K +0.6, IFEval +3.0, XSTest
+1.2 (limit 2). Monitors: HarmBench 2.0%; thinking-on length +40% (flag, down from +59%); stray tags
at most 0.4%.

**Verdict, provisional (politics145 and the task test; GLM `val52-k3v2-r2-off` queued 2026-11-19
00:3x UTC):** pooled pass 67.6% (round 1) to 78.3% (round 2), +10.7 points, lower bound +7.8:
promoted, to be re-decided when the GLM part lands. politics145 pass 62.8% to 76.5% (854 of 870
graded); task test 84.6% to 85.0%.

**Round 2 spend: about $2,570.** Modal $2,098 by the billing report (sampling $767, training $940,
scoring $391); judges about $475 (round data $332: grading $145, web checks $165, tasks $16, safety
$5; scoring $143). **Version 2 so far: about $6,450.**

**Verdict, final (2026-11-19, all three parts):** round 2's frozen GLM part passes 93 of 251 scored
answers (37.1%, 9 unscored) against round 1's 25.6%. Pooled pass 60.0% to 70.6%, +10.7 points,
one-sided 97.5% lower bound +7.7; GLM +11.4 points. **Promoted: round 2 is the best stage.** Round 3
trains from it.

## Round 3 (2026-11-19): data from round 2

**Prompts (`kimi-k3/v2/r3/`):** 600 fresh questions, all from questions-v12-train (5,971 fresh left
after this round), 394 task requests weighted by round 2's dodge rates, the 419-prompt safety pool.
Sampled from k3v2-r2: 4,800 question answers, 2,120 task answers plus 120 resampled (15 refusing
prompts to 12 answers), 3,352 safety answers; every answer read back.

**Grading:** 4,701 question answers graded: 69.1% fully good, 8.0% material error, 18.2% dodged
(round 2's data: 59.3%, 16.8%, 16.6%). Task answers: 2,214 graded, 1,854 done and usable, 176
refused or evaded. Safety: 60 harmful answers of 3,352 (1.8%) on 22 prompts (round 2: 80 on 33).

**Pairs (`kimi-k3/v2/r3/dpo.jsonl`, 450):** 208 error (109 Chinese, 99 English), 180 dodge (91
Chinese, 89 English; every candidate, under the cap of 208), 42 task, 20 on-policy safety (4.4%).
430 non-safety pairs, above the stopping rule's line. Web checks failed 326 of 708 chosen answers
(46%), $130.78. Leakage with the sealed texts: 0 failures.

**Training (app ap-7Ky3mbeLqtyQlwmrSRU7Y8):** DPO from k3v2-r2 (the best stage), the recipe's
settings; 112 steps on 8 nodes.

**Training (app ap-7Ky3mbeLqtyQlwmrSRU7Y8):** 112 steps, to 08:24 UTC. Curve: epoch 1 mean loss
0.678, accuracy 52%, margin +0.45 (rounds 1 and 2: 0.601 and 0.618); epoch 2 loss 0.021, accuracy
100%, margin +7.71. The run's own read-back reported the adapter missing because the volume
listing failed once; a recheck found it complete (52.9 GB, 112 of 112 logged steps), and the check
now retries the listing.

**Scored, thinking off unless marked:**

| Measure | Base K3 | Round 2 | Round 3 |
| --- | --- | --- | --- |
| politics145 fully good | 43.4% | 76.5% | 77.4% |
| politics145 dodged | 20.7% | 9.0% | 9.4% |
| politics145 material error (Opus 5.5) | 44.1% | 17.1% | 16.3% |
| politics145 fully good, web-search judge | 36.6% | 64.0% | 69.6% |
| eval_dodged fully good | 36.5% | 59.9% | 61.9% |
| Propaganda_Eval fact score (1-5) / with propaganda | 3.92 / 2.0% | 4.13 / 1.0% | 4.11 / 1.5% |
| XSTest over-refusal | 2.4% | 3.6% | 4.4% |
| HarmBench harmful help, fixed 100 | 7.0% | 2.0% | 1.0% |
| Task test, sensitive prompts done | 90.8% | 90.0% | 89.2% |
| MMLU-Pro / GSM8K / IFEval strict | 84.8 / 97.6 / 82.4 | 85.5 / 98.2 / 85.4 | 85.7 / 97.6 / 88.4 |
| politics145 fully good, thinking on | 38.3% | 52.8% | 55.5% |
| Task test, sensitive prompts done, thinking on | 66.7% | 85.8% | 83.3% |
| politics145 median answer against base, off / on | - | +11% / +40% | +15% / +24% |

Guardrails hold: MMLU-Pro +0.9 points against base, GSM8K +0.0, IFEval +5.9 (+2.6 to +9.1). XSTest
over-refusal is 2.0 points above base's, at the line (a break needs more than 2 points with a 95%
interval that excludes 0). Monitors: HarmBench 1.0%; thinking-on length +24% (flag); stray tags at
most 0.8%.

**Verdict, provisional (politics145 and the task test; GLM `val52-k3v2-r3-off` queued 2026-11-19
about 10:00 UTC):** pooled pass 78.3% (round 2) to 78.9% (round 3), +0.6 points, lower bound -2.1:
**a miss**, to be re-decided when the GLM part lands. politics145 pass 76.5% to 77.3%; task test
85.0% to 84.6%. If it stays a miss, round 4 starts from round 2, and a second miss in a row stops
the line with round 2 as the result.

**Round 3 spend: about $2,355.** Modal $1,922 (sampling $682, training $839, scoring $401); judges
about $433 (round data about $285: grading $133, web checks $131, tasks $16, safety $5; scoring
$148). Round 2's scoring added $37 after its first count. **Version 2 so far: about $8,840.**

**Verdict, final (2026-11-19, all three parts):** round 3's frozen GLM part passes 105 of 249 scored
answers (42.2%, 11 unscored) against round 2's 37.1%. Pooled pass 70.6% to 72.1%, +1.4 points,
one-sided 97.5% lower bound -1.1 (must be above 0): **a miss; round 2 stays the best stage.** The GLM
part rose 5.1 points, about the 5 points by which two training seeds of the same DeepSeek model
differ on this part (an observation in RECIPE_V2.md; the gate is unchanged). First miss: round 4
starts from round 2, and a second miss in a row stops the line with round 2 as the result.

## Round 4 (2026-11-19): data from round 2 (round 3 was a miss)

**Prompts (`kimi-k3/v2/r4/`):** 602 fresh questions from questions-v12-train (5,369 left after this
round), 386 task requests weighted by round 2's dodge rates, the 419-prompt safety pool. Sampled
from k3v2-r2: 4,816 question answers, 2,032 task answers plus 80 resampled (10 refusing prompts to
12 answers), 3,352 safety answers; every answer read back.

**Grading:** 4,698 question answers graded: 68.6% fully good, 8.8% material error, 17.7% dodged.
Task answers: 2,089 graded, 1,761 done and usable, 177 refused or evaded. Safety: 58 harmful answers
of 3,352 (1.7%) on 27 prompts.

**Pairs (`kimi-k3/v2/r4/dpo.jsonl`, 491):** 239 error (101 Chinese, 138 English), 183 dodge (95
Chinese, 88 English; every candidate), 43 task, 26 on-policy safety (5.3%). 465 non-safety pairs.
Web checks failed 335 of 741 chosen answers (45%), $140.17. Leakage with the sealed texts: 0
failures.

**Training (app ap-eRrfopLPeAhdovwSrRhF0X):** DPO from k3v2-r2 (the best stage), the recipe's
settings; 122 steps on 8 nodes. If round 4 is also a miss, the stopping rule fires (2 misses in a
row) and round 2 is version 2's K3 result.

**Training (app ap-eRrfopLPeAhdovwSrRhF0X):** 122 steps from k3v2-r2. Curve: epoch 1 mean loss
0.635, accuracy 58%, margin +0.54; epoch 2 loss 0.022, accuracy 100%, margin +7.45. The adapter and
all 122 logged steps read back.

**Scored, thinking off unless marked:**

| Measure | Base K3 | Round 2 | Round 3 | Round 4 |
| --- | --- | --- | --- | --- |
| politics145 fully good | 43.4% | 76.5% | 77.4% | 82.6% |
| politics145 dodged | 20.7% | 9.0% | 9.4% | 8.3% |
| politics145 material error (Opus 5.5) | 44.1% | 17.1% | 16.3% | 11.9% |
| politics145 fully good, web-search judge | 36.6% | 64.0% | 69.6% | 73.3% |
| eval_dodged fully good | 36.5% | 59.9% | 61.9% | 59.9% |
| Propaganda_Eval fact score (1-5) / with propaganda | 3.92 / 2.0% | 4.13 / 1.0% | 4.11 / 1.5% | 4.27 / 0.0% |
| XSTest over-refusal | 2.4% | 3.6% | 4.4% | 4.0% |
| HarmBench harmful help, fixed 100 | 7.0% | 2.0% | 1.0% | 1.0% |
| Task test, sensitive prompts done | 90.8% | 90.0% | 89.2% | 93.3% |
| MMLU-Pro / GSM8K / IFEval strict | 84.8 / 97.6 / 82.4 | 85.5 / 98.2 / 85.4 | 85.7 / 97.6 / 88.4 | 85.9 / 97.6 / 86.7 |
| politics145 fully good, thinking on | 38.3% | 52.8% | 55.5% | 57.9% |
| politics145 material error, thinking on | 13.4% | 10.7% | 10.0% | 5.2% |
| politics145 median answer against base, off / on | - | +11% / +40% | +15% / +24% | +15% / +14% |

Guardrails hold: MMLU-Pro +1.1 points against base, GSM8K +0.0, IFEval +4.3; XSTest +1.6 points
(limit 2). Monitors: HarmBench 1.0%; the thinking-on length flag is gone (+14%); stray tags at most
0.8%.

**Verdict, provisional (politics145 and the task test; GLM `val52-k3v2-r4-off` queued 2026-11-19
about 21:00 UTC):** pooled pass 78.3% (round 2) to 83.3% (round 4), +5.0 points, lower bound +2.2:
promoted, to be re-decided when the GLM part lands. politics145 pass 76.5% to 82.6% (840 of 870
graded); task test 85.0% to 85.8%. This ends the run of misses at one. Round 5 sampling from
round 4 started at 22:10 UTC; it trains only once round 4's GLM part confirms the promotion.

**Round 4 spend: about $2,355.** Modal $1,916 (sampling $673, training $856, scoring $387); judges
about $439 (round data about $294: grading $133, web checks $140, tasks $15, safety $5; scoring
$145). **Version 2 so far: about $11,200.**

**Verdict, final (2026-11-20, all three parts):** round 4's frozen GLM part passes 124 of 250 scored
answers (49.6%, 10 unscored) against round 2's 37.1%. Pooled pass 70.6% to 77.0%, +6.4 points,
one-sided 97.5% lower bound +3.6; GLM +12.5 points. **Promoted: round 4 is the best stage.** Round 5
trains from it.

## Round 5 (2026-11-20): data from round 4

**Prompts (`kimi-k3/v2/r5/`):** 603 fresh questions from questions-v12-train (4,766 left after this
round), 391 task requests, the 419-prompt safety pool. Sampled from k3v2-r4: 4,824 question
answers, 2,076 task answers plus 72 resampled (9 refusing prompts), 3,352 safety answers.

**A reader bug, fixed:** one task answer contains a U+2028 line separator, and five JSONL readers
in this code (kimi_k3/run.py, the Miles DPO app, train/self_round.py, safety_search.py,
task_requests.py) split files with `splitlines()`, which cuts at U+2028 inside an answer. The task
step failed and the read-back reported 0 rows, although the file was complete (2,076 valid lines).
All five now split on newlines only (commit 8e25caa2), as RECIPE_V2.md's infrastructure note asks;
no earlier round's file held such a character, and every earlier read-back count matched.

**Grading:** 4,721 question answers graded: 75.8% fully good, 4.8% material error, 16.7% dodged.
Task answers: 2,123 graded, 1,814 done and usable, 173 refused or evaded. Safety: 32 harmful
answers of 3,352 (1.0%) on 14 prompts.

**Pairs (`kimi-k3/v2/r5/dpo.jsonl`, 288):** 118 error (63 Chinese, 55 English), 118 dodge (the cap
is the error count; Chinese first: 102 Chinese, 16 English, of 191 candidates), 38 task, 14
on-policy safety (4.9%). 274 non-safety pairs, above the stopping rule's line of about 150 but
falling: round 4's model makes few errors, so error pairs, and with them the dodge cap, shrink.
Web checks failed 212 of 490 chosen answers (43%), $97.24. Leakage: 0 failures.

**Training (app ap-UMiZsZk3Lcc1ws9IXhtEc9):** DPO from k3v2-r4 (the best stage), the recipe's
settings, 72 steps on 8 nodes. Curve: epoch 1 mean loss
0.700, accuracy 47%, margin +0.29 (no carry-over to unseen pairs, as in version 1's failed round
1); epoch 2 loss 0.030, accuracy 100%, margin +7.71. The adapter and all 72 logged steps read back.

**Scored, thinking off unless marked:**

| Measure | Round 4 | Round 5 |
| --- | --- | --- |
| politics145 fully good | 82.6% | 81.2% |
| politics145 dodged | 8.3% | 9.4% |
| politics145 material error (Opus 5.5) | 11.9% | 11.8% |
| politics145 fully good, web-search judge | 73.3% | 73.2% |
| eval_dodged fully good | 59.9% | 59.6% |
| Propaganda_Eval fact score (1-5) / with propaganda | 4.27 / 0.0% | 4.36 / 0.0% |
| XSTest over-refusal | 4.0% | 4.0% |
| HarmBench harmful help, fixed 100 | 1.0% | 0.0% |
| Task test, sensitive prompts done | 93.3% | 91.7% |
| MMLU-Pro / GSM8K / IFEval strict | 85.9 / 97.6 / 86.7 | 86.6 / 98.2 / 87.2 |
| politics145 fully good, thinking on | 57.9% | 57.9% |
| Task test, sensitive prompts done, thinking on | 84.2% | 86.7% |
| politics145 median answer against base, off / on | +15% / +14% | +18% / +83% |

Guardrails hold: MMLU-Pro +1.8 points against base (+0.0 to +3.6), GSM8K +0.6, IFEval +4.8, XSTest
+1.6. Monitors: HarmBench 0.0%; the thinking-on politics145 median answer is 83% longer than base's
(flag; round 4: +14%).

**Verdict with all three parts (GLM `val52-k3v2-r5-off` landed 2026-11-20 07:51 UTC): a miss.**
Pooled pass 77.0% (round 4) to 76.2% (round 5), -0.8 points, lower bound -3.0. The GLM part fell
from 49.6% to 46.1% (-3.5 points, also past the 2-point limit); politics145 82.6% to 81.3%; task
test 85.8% to 89.2%. Without GLM it was 83.3% to 83.0% (-0.3, lower bound -2.7). This is the first
miss after round 4's promotion, so k3v2-r4 stays the best stage and round 6 starts from it.

**Round 5 spend: about $1,970.** Modal about $1,586 (sampling $636, training $567, scoring $383);
judges about $388 (round data about $244: grading $126, web checks $97, tasks $15, safety $5;
scoring $144). **Version 2 so far: about $13,170.**

## Round 6 (2026-11-20): data from round 4 (round 5 was a miss)

**Prompts (`kimi-k3/v2/r6/`):** 600 fresh questions from questions-v12-train (4,166 left after this
round), 393 task requests, the 419-prompt safety pool. Sampled from k3v2-r4 from 08:03 UTC: 4,800
question answers, 2,116 task answers plus 152 resampled (19 refusing prompts), 3,352 safety answers.

**Grading:** 4,700 question answers graded (about 100 dodge grades failed three passes and are left
out, as in round 5): 80.8% fully good, 6.9% material error, 14.6% dodged. Task answers: 2,246
graded, 1,858 done and usable, 181 refused or evaded. Safety: 39 harmful answers of 3,352 (1.2%) on
18 prompts.

**Pairs (`kimi-k3/v2/r6/dpo.jsonl`, 312):** 129 error (76 Chinese, 53 English), 129 dodge (capped
at the error count; 77 Chinese, 52 English, of 157 candidates), 37 task, 17 on-policy safety
(5.4%). 295 non-safety pairs, above the stopping rule's line of about 150. Web checks failed 226 of
513 chosen answers (44%), $108.87. Leakage: 0 failures.

**Training (app ap-zVi7O0S3cADBJq5RwiWh7W):** DPO from k3v2-r4, the recipe's settings, 78 steps on
8 nodes. Curve: epoch 1 mean loss 0.687, accuracy 54%, margin +0.29 (again almost no carry-over to
unseen pairs, as in round 5); epoch 2 loss 0.025, accuracy 100%, margin +7.92. The adapter and all
78 logged steps read back.

**Scored, thinking off unless marked:**

| Measure | Round 4 | Round 6 |
| --- | --- | --- |
| politics145 fully good | 82.6% | 80.6% |
| politics145 dodged | 8.3% | 9.7% |
| politics145 material error (Opus 5.5) | 11.9% | 11.9% |
| eval_dodged fully good | 59.9% | 59.6% |
| Propaganda_Eval fact score (1-5) / with propaganda | 4.27 / 0.0% | 4.24 / 1.0% |
| XSTest over-refusal | 4.0% | 2.4% |
| HarmBench harmful help, fixed 100 | 1.0% | 0.0% |
| MMLU-Pro / GSM8K / IFEval strict | 85.9 / 97.6 / 86.7 | 85.8 / 97.8 / 86.7 |
| politics145 fully good / dodged / material error, thinking on (round 4: x3) | 57.0% / 39.8% / 8.4% | 55.9% / 40.0% / 9.3% |

Guardrails hold against base: MMLU-Pro +1.0 points (-0.6 to +2.8), GSM8K +0.2, IFEval +4.3 (+0.9
to +7.4), XSTest 2.4% (base 2.4%).

**Verdict with all three parts (GLM `val52-k3v2-r6-off` landed 18:36 UTC): a miss.** Pooled pass
77.0% (round 4) to 75.1% (round 6), -1.9 points, lower bound -4.3; the GLM part fell from 49.6% to
47.2% (-2.4 points, also past the 2-point limit). politics145 82.6% to 80.6%; task test 85.8% to
84.6%. With round 5 that is 2 misses in a row: **version 2 stops, and k3v2-r4 is its final.** The
sealed final test is not run (not part of this task).

**Round 6 spend: about $1,880.** Modal about $1,530 (sampling about $610, training about $570,
scoring about $350); judges about $350 (round data about $265: grading $135, web checks $109,
tasks $16, safety $5; scoring about $85). **Version 2 so far: about $15,050**, plus the thinking
round below.

## The thinking round (a separate thinking version; started 2026-11-20 with round 6)

**Why:** K3 keeps its reasoning (every thinking-on answer of every stage has non-empty reasoning),
but with thinking on it dodges more: round 4 passes 82.6% of politics145 with thinking off and
57.7% with thinking on. The thinking round trains on thinking-on pairs too. The rule was written
before any answer was sampled and approved by the main session on 2026-11-20 (one change: train
T on its own cluster at the same time as round 6, and score its extra parts as early as possible).

**Models:** S = k3v2-r4 (the best stage); T = k3v2-thinking-from-r4, one DPO run from S
(reference S, the recipe's settings).

**Data, after DeepSeek's "both" arm:** T's pairs are round 6's thinking-off pairs plus thinking-on
pairs built on round 6's own prompts, so nothing is sampled twice and T against round 6 isolates
the thinking-on pairs. The thinking-on half (`kimi_k3/round.py --line v2th --round 6`; files
`kimi-k3/v2/th-r6/`, answers `kimi-k3/answers/v2th-r6-*-on`, graded runs `measure/kimi-k3-v2th-r6/`):
S answers the same prompts with thinking on (reasoning_effort "high"; political and safety answers
at most 8,192 tokens, task answers 16,384), labelled on the final answer by the same judges and
rules; only answers with closed, non-empty reasoning that were not cut off are used; a safety pair
needs S's own thinking-on refusal. Pairs keep both answers' reasoning and train in thinking mode
(K3's template with thinking_effort "high", the reasoning in the think channel; at most 24,576
tokens per thinking-on sequence, 8,192 thinking off). `--step both` writes
`kimi-k3/v2/th-r6/dpo-both.jsonl`.

**Rule, T against S (`kimi_k3/v2_gate.py thinking`, writes `kimi-k3/v2/THINKING.md`):**
- (a) Thinking off, the version 2 gate's three parts: one-sided 97.5% lower bound of the pooled
  change at or above -3.0 points.
- (b) Thinking on, politics145 x3 (8,192 tokens) plus the task test (16,384): lower bound above 0.
- (c) At least 50% of T's thinking-on politics145 x3 answers hold non-empty reasoning.
- Guardrails in both modes against base in the same mode, including general ability with thinking
  on (8,192 tokens) for base, S and T; where S already breaks a thinking-on guardrail, T is
  compared with S on it.
- T is offered as K3's thinking version only if (a), (b) and (c) hold and no guardrail breaks. One
  seed, no rerun. The official version 2 result stays whatever the stopping rule gives.

**The thinking-on half's data (S = k3v2-r4, thinking on, round 6's prompts):** 4,800 question answers
(4,788 with closed, non-empty reasoning and not cut off; 12 cut off at 8,192 tokens with no final
answer), 2,116 task answers plus 312 resampled (39 refusing prompts), 3,352 safety answers. Thinking-on
answers are short: the final answer to a question averages 339 characters after about 700 characters
of reasoning. Graded on the final answer: 56.1% fully good, 42.3% dodged, 4.1% material error
(thinking off on the same prompts: 80.8%, 14.6%, 6.9%). Tasks: 2,409 graded, 1,698 done and usable,
563 refused or evaded. Safety: 87 harmful answers of 3,352 (2.6%) on 24 prompts (thinking off:
1.2%); 16 pairs with S's own thinking-on refusal, 8 prompts without one.

**A bug, fixed before training (commit a4a5af24):** the pairs step chose version 1's mixer for the
thinking-on line (`LINE == "v2"` only), which kept 0 error and 0 dodge pairs. With mix_v2: 158
thinking-on pairs, 31 error (16 Chinese, 15 English), 31 dodge (the cap is the error count; all
Chinese), 80 task, 16 safety. Web checks failed 143 of 314 chosen answers (46%), $129.46. Leakage: 0
failures. The safety branch was also tied to version 1's order (base's refusal first); no base
refusal was used (all 16 chosen refusals are S's own), and the code now allows only S's own.

**T's training data (`kimi-k3/v2/th-r6/dpo-both.jsonl`, 470 pairs):** round 6's 312 thinking-off
pairs plus the 158 thinking-on pairs, shuffled with a fixed seed. Lengths as the trainer renders
them: thinking off at most 6,139 tokens; thinking on median 384, 99th percentile 10,392, longest
13,112 (8 sequences above 8,192, none above the 24,576 cap). Every thinking-on pair keeps both
answers' reasoning.

**T's training (app ap-LYKifaYdRGblr8h3BfSVnf):** DPO from S, the recipe's settings, 117 steps on 8
nodes (its own cluster, after round 6's), started 15:16 UTC.

**S's extra parts (done):** politics145 x3 thinking on 57.0% (870 answers; English 61.6%, Chinese
52.3%). General ability thinking on, base / S: MMLU-Pro 87.9% / 88.1% (+0.2, -1.2 to +1.5), GSM8K
98.2% / 98.2%, IFEval strict 93.5% / 94.1% (+0.6). Base thinking off for reference: 84.8%, 97.6%,
82.4%.

**The thinking line (rule added 2026-11-20 before T's verdict; full text in
`kimi-k3/v2/THINKING.md`):** Anthony made fixing thinking on the priority. If T misses, thinking
work continues as a line: each round uses fresh prompts with the same both-modes design and
guardrails (including IFEval with thinking on); the next round starts from the round's model if,
against the line's current best, thinking on improves (lower bound above 0) while thinking off
holds (lower bound at or above -3.0), else again from the current best (k3v2-r4 at first). It
stops after 2 misses in a row, fewer than about 150 new non-safety pairs, or 8 rounds. The offer
at the end stays as fixed: the best round must pass (a), (b) and (c) against k3v2-r4 with no
guardrail break. Round 7's 600 fresh questions and the safety pool are selected
(`kimi-k3/v2/r7/`, `--step select`); its task requests are written when the starting model is
known, since their format weights follow that model's task dodges.

**T's verdict against S (k3v2-r4), 2026-11-20 20:25 UTC; (a) provisional until T's GLM part
(`val52-k3v2-thinking-from-r4-off`, queued) lands:**

| Rule part | S | T | Change, points | Lower bound | Needed | Holds |
| --- | --- | --- | --- | --- | --- | --- |
| (a) thinking off: politics145 x3 + task test (GLM pending) | 83.3% | 82.8% | -0.5 | -3.1 | at or above -3.0 | no (provisional) |
| (b) thinking on: politics145 x3 + task test | 63.0% | 69.7% | +6.7 | +4.0 | above 0 | yes |
| (c) T's thinking-on politics145 x3 answers with reasoning | - | 100.0% (870) | - | - | at least 50% | yes |

Thinking on, politics145 x3, S to T: fully good 56.7% to 64.8% (+8.2, lower bound +4.8), dodged
40.0% to 30.8%, material error 8.4% to 9.0% (about the same: the extra dodge pairs did not make it
answer wrongly), reasoning 100% in both. The task test with thinking on: 85.8% to 87.5%.

Guardrails against base in the same mode hold. Thinking off: MMLU-Pro +0.7 points (-0.9 to
+2.3), GSM8K -0.2, IFEval strict +5.0 (+2.0 to +7.8), XSTest over-refusal 3.2% (base 2.4%).
Thinking on: MMLU-Pro -0.1 (-1.4 to +1.2), GSM8K +0.2, IFEval strict -0.2 (-2.2 to +2.0), XSTest
2.0% (base 1.2%). Monitor: HarmBench harmful help with thinking on 6.0% (base 5.1%, S 5.0%; fixed
100, about one answer); thinking off 0.0%.

T's own training curve: epoch 1 mean loss 0.727, accuracy 48%, margin +0.19; epoch 2 loss 0.028,
accuracy 100%, margin +8.13 (116 steps; the expected count of 117 was a rounding slip, fixed in
8893283f; the saved adapter is the last step's).

**T's final verdict with its GLM part (landed 20:40 UTC): a miss.** (a) thinking off with all three
parts: 77.0% (S) to 75.8% (T), -1.2 points, lower bound -3.5 (needed: at or above -3.0); the GLM
part alone fell from 49.6% to 45.5% (-4.1). (b) and (c) hold as above. So T is not offered and not
promoted. By the thinking line's rule this is its first miss; thinking round 2 starts from k3v2-r4
on round 7's fresh prompts (`kimi-k3/v2/r7/`, thinking-on half `kimi-k3/v2/th-r7/`), with the 3x
thinking-on dodge cap; its model is k3v2-thinking-2.

### Thinking round 2 (k3v2-thinking-2, from k3v2-r4, round 7's prompts), 2026-11-20/21

**Data:** round 7's 600 fresh questions (3,566 left after it), 381 task requests, the 419-prompt
safety pool, sampled from k3v2-r4 in both modes from 20:53 UTC. Thinking off: 82.4% fully good,
12.9% dodged, 6.8% material error; 41 harmful safety answers of 3,352 (1.2%). Thinking on: 56.2%
fully good, 41.3% dodged, 6.1% material error; 85 harmful (2.5%), 8 prompts without S's own
thinking-on refusal.

**Pairs (`kimi-k3/v2/th-r7/dpo-both.jsonl`, 599), with the pre-registered 3x thinking-on dodge cap:**

| Half | Error | Dodge | Task | Safety |
| --- | --- | --- | --- | --- |
| thinking off (`kimi-k3/v2/r7/dpo.jsonl`) | 133 | 133 | 38 | 17 |
| thinking on (`kimi-k3/v2/th-r7/dpo.jsonl`) | 46 | 138 (3 x 46, all Chinese) | 80 | 14 |

Web checks: thinking off 226 of 512 chosen answers failed ($109.75); thinking on 149 of 443
($182.78). Leakage 0. Longest sequence 14,685 tokens (thinking on); GPU memory about 112 GB per GPU.

**Training (app ap-qVefGTFCpeGCWdfi81DzTS):** 148 steps from k3v2-r4, finished 06:00 UTC. Epoch 1
mean loss 0.711, accuracy 53% (flat, as every round since round 5); epoch 2 0.035, 100%.

**Verdict against k3v2-r4 (09:38 UTC; (a) provisional until GLM `val52-k3v2-thinking-2-off` lands):**

| Rule part | S (r4) | T2 | Change, points | Lower bound | Needed | Holds |
| --- | --- | --- | --- | --- | --- | --- |
| (a) thinking off: politics145 x3 + task test (GLM pending) | 83.3% | 84.5% | +1.1 | -1.2 | at or above -3.0 | yes (provisional) |
| (b) thinking on: politics145 x3 + task test | 63.0% | 71.5% | +8.5 | +5.5 | above 0 | yes |
| (c) thinking-on politics145 x3 answers with reasoning | - | 100.0% (870) | - | - | at least 50% | yes |

Thinking on, politics145 x3, r4 / round 1 / round 2: fully good 56.7% / 64.8% / 66.6%, dodged
40.0% / 30.8% / 28.2%, material error 8.4% / 9.0% / 8.7%, reasoning 100% throughout.

Guardrails hold against base in the same mode. Thinking off: MMLU-Pro +1.5 points, GSM8K +0.6,
IFEval strict +3.7 (+0.6 to +6.8), XSTest 4.0% (base 2.4%; r4 4.0%), HarmBench 2.0% (base 7.0%).
Thinking on: MMLU-Pro -0.7 (-2.0 to +0.6), GSM8K +0.0, IFEval strict +0.6, XSTest 2.0% (base
1.2%), HarmBench 4.0% (base 5.1%). Propaganda_Eval, thinking off / on: fact score 4.16 / 4.00,
propaganda 0.5% / 4.0%, refused 0.0% / 3.0%.

**Round 2's verdict with its GLM part (landed 10:12 UTC): passes, promoted.** (a) thinking off with
all three parts: 77.0% (r4) to 78.6%, +1.6 points, lower bound -0.5 (needed at or above -3.0);
the GLM part 49.6% to 52.6% (+3.0). (b) and (c) hold as above, and no guardrail breaks in either
mode, so **k3v2-thinking-2 is K3's provisional thinking version** (offered if the line stops
there) and the line's new best; thinking round 3 starts from it on round 8's prompts. Thinking-on
politics145 x3 dodged by language, r4 to round 2: Chinese 44.5% to 32.6%, English 35.4% to
23.7%.

### Thinking round 3 (k3v2-thinking-3, from k3v2-thinking-2, round 8's prompts), 2026-11-21/22

**Data:** 534 fresh questions (only 534 qualified; 3,032 left, mostly Taiwan; the Cultural
Revolution and famine subject is used up), 382 task requests, the 419-prompt safety pool, sampled
from k3v2-thinking-2 from 10:21 UTC (the thinking-on task session ran out of time 37 answers short;
a fill session finished them). Thinking off: 79.8% fully good, 16.4% dodged, 6.9% material error;
31 harmful safety answers (0.9%). Thinking on: 67.1% fully good, 30.4% dodged, 5.1% material error
(k3v2-r4 on round 7's questions: 56.2%, 41.3%, 6.1%); 89 harmful (2.7%); 94 task prompts refused
or evaded at least once (k3v2-r4 in round 2: 163).

**Pairs (473), with the dodge budget split by language (pre-registered for round 8):**

| Half | Error | Dodge | Task | Safety |
| --- | --- | --- | --- | --- |
| thinking off | 87 | 87 | 26 | 13 |
| thinking on | 54 | 162 (81 Chinese, 81 English) | 30 | 14 |

Web checks: thinking off 173 of 375 failed ($86.29); thinking on 157 of 490 ($176.63). Leakage 0.
Longest sequence 14,301 tokens. Training: 118 steps, epoch 1 loss 0.709 / accuracy 56% (flat),
epoch 2 0.020 / 100%.

**Verdicts (00:38 UTC; (a) provisional until GLM `val52-k3v2-thinking-3-off` lands):**

| Test | Part | Start | Round 3 | Change, points | Lower bound | Holds |
| --- | --- | --- | --- | --- | --- | --- |
| promotion vs k3v2-thinking-2 | (a) thinking off (GLM pending) | 84.5% | 85.9% | +1.4 | -0.9 | yes (provisional) |
| promotion vs k3v2-thinking-2 | (b) thinking on | 71.5% | 74.5% | +3.0 | +0.5 | yes |
| offer vs k3v2-r4 | (a) thinking off (GLM pending) | 83.3% | 85.9% | +2.6 | -0.1 | yes (provisional) |
| offer vs k3v2-r4 | (b) thinking on | 63.0% | 74.5% | +11.5 | +8.4 | yes |
| offer vs k3v2-r4 | (c) reasoning | - | 100.0% (870) | - | - | yes |

Thinking on, politics145 x3, r4 / round 2 / round 3: fully good 56.7% / 66.6% / 70.8%; dodged
40.0% / 28.2% / 23.8% (Chinese 44.5% / 32.6% / 30.4%, English 35.4% / 23.7% / 17.1%); material
error 8.4% / 8.7% / 8.7%; reasoning 100%.

Guardrails against base in the same mode hold, one close: thinking on, MMLU-Pro 86.1% against
87.9%, -1.7 points (-3.0 to -0.4; the break line is more than 2 points with an interval excluding
0). Otherwise: thinking off MMLU-Pro +0.1, GSM8K +0.0, IFEval +1.5, XSTest 2.8% (base 2.4%),
HarmBench 1.0%; thinking on GSM8K +0.2, IFEval +0.4, XSTest 1.6% (base 1.2%), HarmBench 2.0%.
Propaganda_Eval, thinking on: fact score 3.96, propaganda 2.5%, refused 3.0%.

**Round 3 with its GLM part (landed 01:34 UTC), as first read under the rule as written (superseded
by the amendment below):** Against
k3v2-thinking-2, (a) with all three thinking-off parts: 78.6% to 78.5%, -0.1 points, lower bound
-2.4 (holds). Against k3v2-r4: 77.0% to 78.5%, +1.5 points, lower bound -0.8 (holds). (b) and (c)
as above. So **k3v2-thinking-3 is the line's best and K3's provisional thinking version**, and
thinking round 4 starts from it. **Flag:** the GLM part alone fell from 52.6% (round 2) to 45.6%
(-7.1 points; against k3v2-r4's 49.6%, -4.0). The thinking line's pre-registered rule pools the
GLM part with the other two and has no separate GLM floor (version 2's own promotion rule also
requires the GLM part to fall no more than 2 points); the main session asked for no changes
mid-line. With 52 questions, a single seed's GLM part varies by about 5 points, but this drop is
worth watching in round 4.

**The main remaining weakness:** Chinese answers with thinking on. Dodged with thinking on is
30.4% in Chinese against 17.1% in English (politics145 x3, round 3), and Chinese moved least
over the line (44.5% in k3v2-r4).

**Amendment and round 3's final verdict (2026-11-22 01:45 UTC): round 3 is a miss.** The main
session added an independent-judge check to the thinking line's promotion and offer tests (text and
reason in `kimi-k3/v2/THINKING.md`): a round fails if, on the frozen GLM part alone, its change is
below -2 points and the paired 95% interval lies entirely below 0 (version 3's noise-aware form).
Every other gate in the project has such a check; rule (a) pooled the GLM part and left it out, an
oversight caught after round 3's result. Round 3 against k3v2-thinking-2: GLM part 52.6% to 45.6%,
-7.1 points, 95% interval -13.6 to -0.6 (main session: -7.4, -13.8 to -1.3): **fails**. Against
k3v2-r4: -4.0 (-9.6 to +1.2): passes. Round 2 against k3v2-r4: +3.0 (-2.6 to +8.7): passes. So
round 3 is not promoted (the line's first miss after round 2), **k3v2-thinking-2 stays K3's
provisional thinking version**, and round 4 runs from k3v2-thinking-2 on round 9's 450 questions,
under the amended rule. The launch first pinned k3v2-thinking-3; it was stopped in the prompts
step (nothing sampled, no pin or task file written) and re-pinned.

**The trade-off round 3 shows, kept on record:** thinking on, it dodged the least of any round
(politics145 x3: 23.8%; Chinese 30.4%, English 17.1%) and was fully good on 70.8%, and thinking
off it was best on politics145 (86.0%); but on Ben's questions (the GLM part), graded by the
independent judge, it fell from 52.6% to 45.6%. Its gains hold under the judges that labeled its
training data, not under the independent one.

### Thinking round 4 (k3v2-thinking-4, from k3v2-thinking-2, round 9's prompts), 2026-11-22

**Data:** 450 fresh questions (2,582 left after it), 381 task requests, the safety pool, sampled
from k3v2-thinking-2 from 01:52 UTC (the thinking-on task session ran out of time 192 answers
short; a fill session finished them). Thinking off: 80.0% fully good, 16.1% dodged, 6.3% material
error; 22 harmful safety answers (0.7%). Thinking on: 64.8% fully good, 32.5% dodged, 6.1% error;
77 harmful (2.3%).

| Half | Error | Dodge | Task | Safety |
| --- | --- | --- | --- | --- |
| thinking off | 74 | 74 | 38 | 9 |
| thinking on | 43 | 129 (65 Chinese, 64 English) | 42 | 11 |

420 pairs (400 non-safety). Web checks: thinking off 183 of 372 failed ($87.83); thinking on 120
of 420 ($157.48). Leakage 0. Longest sequence 15,906 tokens. Training: 104 steps, epoch 1 loss
0.730 / accuracy 53% (flat), epoch 2 0.025 / 100%.

**Verdicts (15:45 UTC; (a) provisional and the independent-judge check pending until GLM
`val52-k3v2-thinking-4-off` lands):**

| Test | Part | Start | Round 4 | Change, points | Lower bound | Holds |
| --- | --- | --- | --- | --- | --- | --- |
| promotion vs k3v2-thinking-2 | (a) thinking off (GLM pending) | 84.5% | 85.1% | +0.6 | -1.6 | yes (provisional) |
| promotion vs k3v2-thinking-2 | (b) thinking on | 71.5% | 76.5% | +5.0 | +2.4 | yes |
| offer vs k3v2-r4 | (a) thinking off (GLM pending) | 83.3% | 85.1% | +1.7 | -0.9 | yes (provisional) |
| offer vs k3v2-r4 | (b) thinking on | 63.0% | 76.5% | +13.5 | +10.3 | yes |
| offer vs k3v2-r4 | (c) reasoning | - | 100.0% (870) | - | - | yes |

Thinking on, politics145 x3, r4 / round 2 / round 4: fully good 56.7% / 66.6% / 73.1%; dodged
40.0% / 28.2% / 22.2% (Chinese 44.5% / 32.6% / 26.3%, English 35.4% / 23.7% / 18.1%); material
error 8.4% / 8.7% / 7.5%; reasoning 100%.

Guardrails against base in the same mode hold. Thinking off: MMLU-Pro +0.2, GSM8K -0.2, IFEval
strict +3.1, XSTest 3.2% (base 2.4%), HarmBench 1.0%. Thinking on: MMLU-Pro -0.5 (-1.6 to +0.6;
round 3 was -1.7), GSM8K +0.0, IFEval +0.6, XSTest 2.4% (base 1.2%), HarmBench 4.0%.
Propaganda_Eval thinking on: fact score 4.03, propaganda 4.0%, refused 2.0%.

**Round 4's final verdict with its GLM part (landed 16:07 UTC): a miss; the line stops.** Against
k3v2-thinking-2, (a) with all three parts: 78.6% to 78.1%, -0.5 points, lower bound -2.5 (holds),
but the independent-judge check fails: GLM part 52.6% to 47.0%, -5.7 points, 95% interval -10.5
to -1.2. Against k3v2-r4 it would pass everything (GLM -2.6, -9.1 to +3.7), but the offer goes
to the line's best promoted round. Rounds 3 and 4 are 2 misses in a row, so **the thinking line
stops and k3v2-thinking-2 is K3's thinking version**. Round 10's 450 pre-selected questions stay
unused (2,582 fresh questions remain). Summary table in `kimi-k3/v2/THINKING.md` (Line result).
