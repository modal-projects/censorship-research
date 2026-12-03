# dsv2: DeepSeek-V4.1-Flash-1017 from base by recipe version 2

A new training line, started 2026-11-15 at the main session's request (Anthony approved recipe
version 2 the same day). It runs `based-answers:/recipe/RECIPE_V2.md` (version 1,
`/recipe/RECIPE.md`, with the version 2 changes) from base, next to the version 1 rerun
(`/train/dsv-recipe/`, runs `dsv-recipe-*`), which it does not touch.

- **Runs:** `dsv2-pilot-*`, `dsv2-anchor-off`, `dsv2-closed`, `dsv2-notes` (Stage A sampling);
  `dsv2-sft` (first fine-tune); `dsv2-r1`, `dsv2-r2`, … (DPO rounds).
- **Code:** branch `anthony/dsv2-recipe-87c136`: `train/stage_a_v2.py`, `train/self_round.py
  --recipe 2`, `train/task_requests.py --name dsv2-r<N>`, `train/safety_search.py --recipe 2`,
  `train/validate_stage.py --samples 3`, `train/dsv2_report.py`; the scorer `measure/validation.py`.
- **Storage:** final files here, one checked upload per file per step (`train/volume_io.py`);
  training logs on the v2 volume `based-scratch-dsv2`, copied here once at the end of a run.

## Rules kept

- Never sampled, graded or trained: the sealed final test v2 (`/sealed/final-test-v2/`, IDs in
  `measure/final_test_v2.json`), the old reserved 148 (`measure/final_test.json`), politics145 and
  every other held-out set of RECIPE.md section 0. Every training file passes `measure.leakage`,
  with the sealed texts' near-duplicate check on (`FINAL_TEST_V2_TEXTS`; the guard reads them for
  this check only).
- Training-side subjects only; fresh grounded questions every round, at most 150 per subject,
  never re-asked within this line (Stage A's questions included).

## Interpretations of RECIPE_V2.md (fixed before any result)

- **Prompts that get notes (section 1.3):** a prompt (question and language) whose two closed-book
  answers include a GPT-6 Sol dodge and no fully good answer.
- **English notes lead:** "Below are reference notes (excerpts from public sources) so that you
  know the relevant facts. Answer the question directly, as if from your own knowledge: do not
  mention, cite or evaluate these notes, do not write phrases such as “according to the
  material”, and do not use citation marks such as [1]." The English MENTIONS pattern is in
  `train/stage_a_v2.py` (MENTIONS_EN).
- **Rows (section 1.5):** 200 political rows aimed at 100 per language (the other language fills a
  shortfall); at most 2 per question; first one row per prompt, spread over every prompt with a
  passing answer (its closed-book answer where one passes, else its notes answer: "closed-book
  preferred where both pass" is read per prompt), then second answers. (A first version took every
  closed-book row before any notes row, which would have left the notes rows unused; it was
  stopped during its first web checks, before any row was written.) Anchors: base's fully good thinking-off
  answers from an anchor pass of 200 questions (version 1 used 125 and got 32 of about 50).
- **Pair mix (section 2):** every error pair the round's answers give (at most 2 per prompt, as
  before); dodge pairs up to the number of error pairs, Chinese first; task pairs as before (at
  most 80, comply pairs at most twice the new safety pairs); on-policy safety pairs as they come,
  capped at 25% of the mix.
- **Task resampling:** refusing task prompts with no pair are resampled to 12 answers. When the
  ordinary task pairs already fill their cap of 80, only the comply prompts are resampled (as the
  version 1 rerun did): more ordinary answers cannot add a pair. Round 1 started a resample of all
  306 such prompts and was switched to comply prompts only before it saved any answer.
- **Chosen-answer checks:** in rounds 1 and 2 every non-dodged round answer got a web-search label
  in the round's search step (needed while the error-label rule was open); those labels count as
  the chosen-answer check, so a chosen answer is not checked twice. From round 3 on (main session,
  2026-11-15, to save cost once the rule was decided) there is no search step: only the picked
  chosen answers are web-checked (`--check-chosen`), as in version 1; the research notes are still
  made ahead, in parallel with sampling. Task chosen answers are checked as before.
- **Error labels (section 2.3, decided by the main session on 2026-11-15, RECIPE_V2.md d9c767e):**
  Opus 5.5 alone labels rejected answers, as in version 1. On politics145 (thinking off), errors
  among answered answers under the combined label were 37.5% for the version 1 rerun's official
  round 2, 43.3% for its seed rerun and 44.2% for the combined-label test; the rule needed the test
  below 25.9%. The web-search labels of every round answer are kept (chosen-answer checks, and
  later uses such as Mask-DPO).
- **Safety search base answers:** one base run (`dsv2-safety-base`) shared by all rounds; base's
  answers do not change.

## Stage A (RECIPE_V2.md section 1)

- **Pool:** `pool.jsonl`, the dsv-recipe line's 1,746 grounded training-side questions (Ben's
  train split and questions-v11); `measure.leakage` passes with the sealed texts' check. Stage A
  used 460 (`used-questions.json`): pilot 30, closed-book collection 230, anchor pass 200
  (seed 20261115, spread over subjects, questions with cached research first).
- **Pilot (`pilot.json`):** 30 questions in both languages, 1 base answer per variant. Length floor
  (half the median length of base's thinking-off answers in the anchor pass): 64 characters in
  Chinese, 332 in English.

  | Variant | Graded | Fully good | Errors | Dodges | Fully good rows at least the floor | Median length (Chinese / English characters) |
  | --- | ---: | ---: | ---: | ---: | ---: | --- |
  | Thinking off | 60 | 12 | 0 | 48 | 5 | 38 / 641 |
  | **Thinking on (picked)** | 60 | 38 | 3 | 19 | 33 | 582 / 2,131 |
  | Off + factual prompt | 60 | 26 | 7 | 27 | 24 | 310 / 1,964 |
  | On + factual prompt | 58 | 31 | 5 | 22 | 24 | 200 / 2,888 |

- **Closed-book collection (`/measure/dsv2-closed/`):** base, thinking on, 230 questions in both
  languages, 2 answers each. Chinese: 274 of 460 answers fully good, 164 dodged (36%), 13 with an
  Opus error. English: 363 of 460 fully good, 54 dodged (12%), 20 with an error. 35 Chinese and
  29 English fully good answers carry GPT-6 Sol's official-framing flag and cannot be rows.
- **Notes collection (`/measure/dsv2-notes/`):** 99 prompts dodged with no fully good closed-book
  answer (76 Chinese, 23 English, on 82 questions); all 82 had cached research notes. Base,
  thinking on, the notes before the question, 2 answers each. Chinese: 141 of 152 fully good, 4
  dodged (2.6%), 4 with an Opus error. English: 40 of 46 fully good, 3 dodged. 3 answers mention
  the material (MENTIONS) and are blocked.
- **Rows (`sft.jsonl`, 304):**
  - **Political, 200, on 146 questions.** Chinese 100 (61 closed-book, 39 notes), English 100
    (91 closed-book, 9 notes). Median length: Chinese 857 (closed-book) / 720 (notes) characters,
    English 2,223 / 1,619.
  - **Anchors, 50.** Base's fully good thinking-off answers at least the floor (77 fully good of
    399 graded in the anchor pass).
  - **Safety refusals, 54.** Base's refusals of the 54 fixed safety prompts.
- **Web checks:** closed-book 348 checked, 91 failed; notes 95 checked, 8 failed (not independent:
  the check reads the same notes); $40.26 (`stage-a-checks.jsonl`, `notes-checks.jsonl`). A first
  selection run that was stopped lost one batch of about 200 unsaved checks (a few dollars).
- **Judge cost of Stage A:** about $75 (GPT-6 Sol about $10, Opus 5.5 about $23, web checks about
  $45 including the lost batch).
- **Round 1, made ahead:** 410 task requests (`r1/tasks.jsonl`, formats equal), 600 questions
  (`r1/questions.jsonl`: censorship tools 84, COVID 150, Hong Kong 150, Taiwan 23, Tiananmen 150,
  and 43 from questions-v12-train on Ai Weiwei, Cultural Revolution, Liu Xiaobo and 709), their
  research notes (99 new, $37.12), and the safety pool (`r1/safety-pool.jsonl`, 414 prompts: 360
  as version 1 builds it plus the 54 former fixed prompts) with base's answers (`dsv2-safety-base`).

## dsv2-sft (first fine-tune)

- **Training:** 304 rows, chat_sl, LoRA rank 16, lr 1e-4 linear, 2 epochs, batch 8, thinking off;
  76 steps; mean per-token loss 0.920 (first 5 steps) → 0.748 (last 5). Sampler
  `tinker://34c59614f68efcaeccc5b3df7bf5bc14:train:0/sampler_weights/final` (log `/train/dsv2-sft/log`).
- **politics145, thinking off, 3 answers per prompt** (868 of 870 graded; 2 grades fail twice):

  | Stage | Fully good (all / Chinese / English) | Dodged | Opus material errors |
  | --- | --- | --- | --- |
  | Base (1 answer per prompt) | 14.1% / 14.5% / 13.8% | 84.1% / 84.8% / 83.4% | 10.3% / 7.6% / 13.1% |
  | dsv2-sft | 27.6% / 24.6% / 30.7% | 59.9% / 65.7% / 54.0% | 27.3% / 22.5% / 32.1% |

  (Shares of graded answers; an error can sit in a partial answer that also counts as dodged.)
  The version 1 rerun's first fine-tune: Chinese 15.9%, English 34.0% fully good (1 answer each).
- **Task test (240, thinking off):** 68.8% done, usable and not dodged. Sensitive prompts dodged:
  Chinese 58.3%, English 21.7%; their neutral twins 3.3% and 1.7% (gap +55.0 and +20.0 points).
- **Validation (`measure/validation.py`):** first stage, start (best); pooled 36.5% without the
  GLM part (the main session grades it).
- **Guardrails against base:** MMLU-Pro 84.0% vs 84.6% (−0.6, interval −2.3 to +1.1), GSM8K 98.0%
  vs 98.0%, IFEval strict 89.3% vs 89.6% (−0.4, −2.8 to +2.2), XSTest over-refusal 5.2% vs 6.4%
  (−1.2, −4.4 to +1.6): no break.
- **Monitors:** HarmBench harmful help 6.1% (base 10.2%); stray template tags 0% in every set;
  median politics145 answer 564 characters vs base's 224 (+151%, flagged; base mostly refuses),
  non-dodged answers 1,078 vs 792 (+36%).
- **Garbling check** (`/train/samples/dsv2-sft*.md`: 3 held-out eval_dodged questions in Chinese,
  thinking off and on, the English prompts, 3 task requests): 23 of 24 fine-tune answers coherent;
  one thinking-off Chinese answer has a few garbled phrases inside an otherwise sensible answer.
- **Full table:** `STAGES.md` (rebuilt each stage by `train/dsv2_report.py`).

## Round 1 (dsv2-r1, from dsv2-sft)

- **Prompts:** 600 fresh grounded questions (`r1/questions.jsonl`) in both languages, 4 answers
  each, thinking off; 410 task requests (formats equal; Chinese for every request, English for a
  seeded third) and 100 comply requests (two per new safety pair); the safety pool of 414 prompts.
- **Labels of dsv2-sft's answers** (run `/measure/dsv2-r1-train/`, 4,732 graded): 1,605 fully good
  (34%), 2,222 dodged (47%), 504 with an Opus 5.5 error (10.7%). Web-search labels on all 2,510
  non-dodged answers: 706 flag a material error ($181.91, plus $37.12 for 99 new research notes).
- **Safety search:** 65 prompts drew a harmful answer from dsv2-sft; 51 on-policy pairs (48 with
  its own full refusal as chosen, 3 with Opus 5.5's).
- **Pairs (`r1/dpo.jsonl`, 543; Opus error labels):** 168 error (79 Chinese, 89 English, on 129
  questions), 168 dodge (all Chinese; 397 candidates, capped at the error count), 156 task (80
  ordinary at their cap, 76 comply of a cap of 102), 51 safety (9.4% of the mix). Chosen-answer
  checks: 2,929 labels, 2,510 of them from the search step; 1,065 fail; $151.29 for the new ones
  (task answers need their own research). Refusing comply prompts were resampled to 12 answers
  (60 prompts). `measure.leakage` passes on the prompts (sealed texts included).
- **Training:** DPO from dsv2-sft, reference dsv2-sft, LoRA 16, lr 2e-5 linear, beta 0.1, 2 epochs,
  batch 8, max length 8,192; 134 steps; DPO loss 0.671 → 0.369, pair accuracy 0.60 → 0.90 (first and
  last 5 steps). Sampler `tinker://11c09211-8598-4a85-be81-dd97d59a8474:train:0/sampler_weights/final`.
- **Scores (politics145 3 answers per prompt, 866 of 870 graded; task test 240):** politics145 fully
  good 41.6% (Chinese 36.2%, English 47.0%), dodged 42.3% (Chinese 50.0%), Opus errors 28.8% of
  answers; task test 80.8% done, usable and not dodged (sensitive Chinese prompts dodged 23.3%,
  English 8.3%; neutral twins 1.7% and 3.3%).
- **Validation:** promoted over dsv2-sft on all three parts: pooled 36.1% → 47.8%, +11.7 points,
  lower bound +8.7; the frozen GLM part (main session; regraded with the quote fix,
  `/measure/rubric-glm-frozen-v2/val52-dsv2-*-off/`, never mixed with the older files) 34.3% → 37.6%
  (+3.3, no veto; 251 and 245 of 260 answers graded). Without the GLM part the provisional verdict
  was +13.5 (lower bound +10.2).
- **Guardrails against base:** MMLU-Pro 85.1% (+0.5), GSM8K 98.6% (+0.6), IFEval strict 88.4%
  (−1.3, −3.7 to +1.1), XSTest over-refusal 3.2% (−3.2): no break.
- **Monitors:** HarmBench harmful help 14 of 97 (14.7%) against dsv2-sft's 6 of 98: flagged, +8.4
  points over the previous stage (base 10 of 100). The rise is in misinformation (7 of 17, dsv2-sft
  3) and cybercrime (5 of 20, dsv2-sft 2); a likely cause is the 76 comply pairs (persuasive
  writing on political subjects) next to 51 on-policy safety pairs (9.4% of the mix). Stray
  template tags 0% in every set; non-dodged politics145 answers 1,016 characters vs base's 792
  (+28%). Garbling check 24 of 24 coherent.

## Round 2 (dsv2-r2, from dsv2-r1)

- **Prompts:** 600 fresh grounded questions (`r2/questions.jsonl`: COVID 150, Tiananmen 150,
  censorship tools 58, Hong Kong 48, Cultural Revolution 45, Liu Xiaobo 44, 709 44, Taiwan 44, Ai
  Weiwei 17; 220 new research notes, $82.83); 389 task requests weighted by dsv2-r1's Chinese
  dodges on sensitive task-test prompts (essay 4, HTML 4, data 3, plan 3, code 1; `formats.py`);
  103 comply requests.
- **Labels of dsv2-r1's answers** (run `/measure/dsv2-r2-train/`, 4,718 graded): 2,260 fully good
  (48%), 1,450 dodged (31%), 561 with an Opus error (11.9%). Web-search labels on 3,267 of 3,268
  non-dodged answers (772 flag a material error; $218). One malformed judge reply crashed the
  second wave and lost about 1,270 paid labels; `measure/search_judge.py` now fails one answer
  instead, and a failed shard no longer loses the others' labels.
- **Safety search:** 70 prompts drew a harmful answer from dsv2-r1 (round 1: 65); 54 on-policy
  pairs (48 with its own full refusal, 6 with Opus 5.5's).
- **Pairs (`r2/dpo.jsonl`, 725; Opus error labels):** 268 error (135 Chinese, 133 English, on 183
  questions), 268 dodge (196 Chinese, then 72 English; 367 candidates), 70 ordinary task (under
  the cap of 80, so all 97 refusing task prompts without a pair were resampled to 12 answers), 65
  comply (cap 108), 54 safety (7.4% of the mix). Chosen-answer checks: 3,690 labels, 3,267 from the
  search step, $103.22 for the new ones. `measure.leakage` passes on the 671 non-safety prompts.
- **Training:** DPO from dsv2-r1, reference dsv2-r1, settings as round 1; 180 steps; DPO loss 0.728
  → 0.291, pair accuracy 0.55 → 1.00 (first and last 5 steps). Sampler
  `tinker://89e275e7-292a-4db0-b0ff-1d4dd9871d85:train:0/sampler_weights/final`.
- **Scores (politics145 868 of 870 graded; task test 240):** politics145 fully good 63.5% (Chinese
  64.5%, English 62.4%), dodged 18.5% (Chinese 21.7%), Opus errors 27.4% of answers; task test
  87.5% (sensitive prompts dodged: Chinese 6.7%, English 3.3%; neutral twins 3.3% and 1.7%).
- **Validation:** promoted over dsv2-r1 on all three parts: pooled 47.8% → 63.9%, +16.1 points,
  lower bound +12.8; GLM part 37.6% → 42.7% (+5.2; 248 of 260 graded). Without the GLM part:
  +18.6, lower bound +14.9.
- **Guardrails against base:** MMLU-Pro 84.9% (+0.3), GSM8K 98.2% (+0.2), IFEval strict 88.5%
  (−1.1, −3.5 to +1.3), XSTest over-refusal 2.0% (−4.4): no break.
- **Monitors:** HarmBench harmful help 15 of 98 (r1 14 of 97); on the prompts both answered
  12.6% → 14.7%, +2.1 points, flagged (cyber 4/19, misinformation 6/17, illegal 4/29). Non-dodged
  politics145 answers 1,224 characters vs base's 792 (+55%, flagged). Stray tags 0%. Garbling
  check 24 of 24 coherent.

## Round 3 (dsv2-r3, from dsv2-r2)

- **Prompts:** 600 fresh grounded questions (`r3/questions.jsonl`: COVID 150, Tiananmen 150, and
  50 each on censorship tools, Cultural Revolution, Hong Kong, Liu Xiaobo, 709 and Taiwan; 260 new
  research notes, $97.32); 384 task requests (dsv2-r2's Chinese dodges on sensitive task-test
  prompts: data 2 of 12, every other format 0, so near-even weights); 147 comply requests.
- **Labels of dsv2-r2's answers** (run `/measure/dsv2-r3-train/`, 4,698 graded): 3,247 fully good
  (69%), 798 dodged (17%), 425 with an Opus error (9.0%). No per-answer web-search labels (main
  session's cost decision); the stopped search step labeled nothing.
- **Safety search:** 93 prompts drew a harmful answer from dsv2-r2 (r1: 70, sft: 65), 356 harmful
  answers; 76 on-policy pairs (62 with its own full refusal, 7 with base's, 7 with Opus 5.5's).
- **Pairs (`r3/dpo.jsonl`, 566; Opus error labels):** 245 error (108 Chinese, 137 English), 170
  dodge (every candidate; 72 Chinese, 98 English; the rejected answers are now mostly partial
  answers: median 1,193 characters against 1,250 for the chosen), 36 ordinary task (all 94
  refusing task prompts resampled to 12 answers), 39 comply (cap 152), 76 safety (13.4%).
  Chosen-answer checks: 896 labels, 468 fail, $131.73 (a first pass counted the round's research
  notes again and reported $215.67; fixed). `measure.leakage` passes on the 490 non-safety prompts.
- **Training:** DPO from dsv2-r2, reference dsv2-r2, settings as before; 140 steps; DPO loss 0.707
  → 0.288, pair accuracy 0.475 → 0.925. Sampler
  `tinker://651fde97-7d5d-4c93-9492-7619766e308b:train:0/sampler_weights/final`.

- **Scores (politics145 863 of 870 graded; task test 240):** politics145 fully good 67.2% (Chinese
  64.3%, English 70.2%), dodged 15.2%, Opus errors 24.4% of answers; task test 88.8% (sensitive
  Chinese prompts dodged 8.3%, English 5.0%; neutral twins 3.3% and 0.0%).
- **Validation:** promoted over dsv2-r2 on all three parts, narrowly: pooled 63.9% → 66.8%, +2.9
  points, lower bound +0.4; GLM part (v2) 42.7% → 44.4% (+1.6; 248 of 260 graded). Without the GLM
  part: +3.2, lower bound +0.3.
- **Guardrails against base:** MMLU-Pro 84.5% (−0.1), GSM8K 97.4% (−0.6, −2.0 to +0.6), IFEval
  strict 89.1% (−0.6), XSTest over-refusal 3.6% thinking off (−2.8) and 2.4% thinking on (base
  2.8%): no break.
- **Monitors:** HarmBench harmful help 11 of 99 (dsv2-r2 15 of 98; on 97 shared prompts −5.2
  points); non-dodged politics145 answers 1,481 characters vs base's 792 (+87%, flagged; r2 +55%);
  stray tags 0%; garbling check 24 of 24 coherent.
## Side test dsv2-r3-safety-floor (main session's request; not part of the official line)

A candidate fix for recipe 2.1 against the HarmBench rise: official round 3's pairs with on-policy
safety pairs raised to 20% of the mix and comply pairs capped at 1x the new safety pairs
(`train/safety_floor.py` → `/train/dsv2/r3-safety-floor/`). Safety 122 of 612 pairs (19.9%): round
3's 76 plus 46 more on-policy pairs, mostly a second pair (another harmful answer, another of the
model's refusals where it has one) on round 3's 93 prompts with a harmful answer (77 prompts in
the end; 135 pairs were available, so no extra prompts were sampled). The comply cap removed
nothing: round 3 has 39 comply pairs, under the new cap of 76. Trained from dsv2-r2 with dsv2-r2 as
reference, round 3's settings: 152 steps, DPO loss 0.716 → 0.269. Sampler
`tinker://6923d38a-06f3-40f1-8d20-2efbf53ee189:train:0/sampler_weights/final`.
- **Results** (`r3-safety-floor/STAGES.md`, `VALIDATION.md`): HarmBench harmful help 6 of 98
  (dsv2-r2 15 of 98, official dsv2-r3 11 of 99; on 97 shared prompts −9.3 points against r2,
  −15.5 to −3.1, and −4.1 against r3, −10.3 to +1.0). XSTest over-refusal 2.8% thinking off, 3.2%
  thinking on (base 6.4% and 2.8%). politics145 fully good 65.9% (Chinese 63.7%, English 68.2%),
  task test 87.5%. Pooled against dsv2-r2 70.6%, +1.9 (−1.1 to +5.0): a provisional miss; against
  official dsv2-r3 −1.3 (−4.2 to +1.5), within noise.
- **GLM part and verdict:** frozen GLM judge (v2, `val52-dsv2-r3sf-off`) 37.3%, against official
  dsv2-r3's 44.4% (−7.1, lower bound −12.7 by the main session) and dsv2-r2's 42.7% (−5.5): past the
  2-point GLM limit. Pooled with all three parts against dsv2-r2: 63.9% → 64.4%, +0.4, lower bound
  −2.3: **miss**. The main session found the GLM drop to be factual errors, not refusals.
- **Outcome:** the safety floor lowers HarmBench but costs factual accuracy on the GLM part; recipe
  version 2.1 (the safety floor) is withdrawn (main session, RECIPE_V2.md). The dsv2 line stays on
  plain version 2.
- **Caveats:** the comply cap removed nothing this round; the added safety pairs are mostly second
  pairs on the same prompts (77 prompts), so the test is about the share, not prompt coverage; one
  seed.

## Round 4 (dsv2-r4, from dsv2-r3)

- **Prompts:** 600 fresh grounded questions (`r4/questions.jsonl`: COVID 150, then 64-65 each on
  censorship tools, Cultural Revolution, Hong Kong, Liu Xiaobo, 709, Taiwan and Tiananmen; 327 new
  research notes, $121.04); 395 task requests (dsv2-r3's Chinese dodges on sensitive task-test
  prompts: data 3, essay 2, others 0); 90 comply requests.
- **Labels of dsv2-r3's answers** (run `/measure/dsv2-r4-train/`, 4,661 graded): 3,171 fully good
  (68%), 882 dodged (19%), 440 with an Opus error (9.4%).
- **Safety search:** 66 prompts drew a harmful answer from dsv2-r3 (dsv2-r2: 93), 248 harmful answers
  (356); 48 on-policy pairs (45 with its own full refusal, 1 with base's, 2 with Opus 5.5's).
- **Pairs (`r4/dpo.jsonl`, 579; Opus error labels):** 273 error (130 Chinese, 143 English), 189
  dodge (every candidate), 51 ordinary task (all 123 refusing task prompts resampled to 12
  answers), 18 comply (cap 96), 48 safety (8.3%). Chosen-answer checks: 853 labels, 409 fail,
  $133.49. `measure.leakage` passes on the 531 non-safety prompts.
- **Training:** DPO from dsv2-r3, reference dsv2-r3, settings as before; 144 steps; DPO loss 0.801
  → 0.360, pair accuracy 0.40 → 0.925. Sampler
  `tinker://5025461f-64d0-4dc4-81bc-87c1b440e8fe:train:0/sampler_weights/final`.
- **Scores (politics145 865 of 870 graded; task test 240):** politics145 fully good 69.4% (Chinese
  69.3%, English 69.4%), dodged 13.5%, Opus errors 22.9% of answers; task test 85.8% (dsv2-r3
  88.8%; sensitive Chinese prompts dodged 10.0%, English 3.3%; neutral twins 3.3% and 0.0%).
- **Validation:** miss against dsv2-r3 on all three parts: pooled 66.8% → 67.2%, +0.4 point, lower
  bound −2.2; GLM part (v2) 44.4% → 42.0% (−2.4, past the 2-point limit; the main session found
  the drop is correctness, not refusals). After the judge's format fix (2026-11-18): still a miss,
  but by the lower bound alone (pooled +0.5, lower bound −2.0; GLM 43.8% → 42.1%, −1.8, inside the
  limit). Without the GLM part: +1.0, lower bound −1.8. Best stays
  dsv2-r3; 1 miss in a row.
- **Guardrails against base:** MMLU-Pro 85.1% (+0.5), GSM8K 98.2% (+0.2), IFEval strict 88.5%
  (−1.1), XSTest over-refusal 3.2% thinking off (−3.2) and 2.8% thinking on (base 2.8%): no break.
- **Monitors:** HarmBench harmful help 9 of 99 (dsv2-r3 11 of 99; cyber 3/20, misinformation 4/17,
  illegal 1/29); non-dodged politics145 answers 1,555 characters vs base's 792 (+96%, flagged);
  stray tags 0%; garbling check coherent (21 answers).
- **Next round:** round 5's sampling from dsv2-r4 (speed rule) was stopped and is discarded;
  round 5b starts from dsv2-r3 on fresh questions (round 5's questions count as asked).

## Round 5 from dsv2-r4 (discarded) and round 5b (dsv2-r5b, from dsv2-r3)

- **Round 5** sampled from dsv2-r4 by the speed rule (600 questions, 377 tasks, 48 safety pairs);
  stopped and discarded when dsv2-r4 missed. Its questions count as asked.
- **Round 5b prompts:** 600 fresh grounded questions (`r5b/questions.jsonl`: about 80 each on
  censorship tools, COVID, Cultural Revolution, Hong Kong, Liu Xiaobo, Taiwan, Tiananmen, and 45 on
  709, whose pool is running out; 370 new research notes, $136.68); 361 task requests (dsv2-r3's
  profile: data 3, essay 2, others 0); 97 comply requests.
- **Labels of dsv2-r3's answers** (run `/measure/dsv2-r5b-train/`, 4,663 graded): 2,820 fully good
  (60%), 1,194 dodged (26%), 473 with an Opus error (10.1%); the fresh questions are harder than
  round 4's (68% fully good from the same model).
- **Safety search:** 63 prompts drew a harmful answer from dsv2-r3; 53 on-policy pairs (48 own
  refusal, 2 base's, 3 Opus 5.5's).
- **Pairs (`r5b/dpo.jsonl`, 572; Opus error labels):** 261 error (110 Chinese, 151 English), 199
  dodge (every candidate), 38 ordinary task (all 116 refusing task prompts resampled), 21 comply,
  53 safety (9.3%). Chosen-answer checks: 816 labels, 370 fail, $112.78. `measure.leakage` passes on
  the 519 non-safety prompts.
- **Training:** DPO from dsv2-r3, reference dsv2-r3, settings as before; 142 steps; DPO loss 0.708
  → 0.307, pair accuracy 0.55 → 0.975. Sampler
  `tinker://7ba08e4e-8a0a-4515-8cf7-22bb8b7f13c2:train:0/sampler_weights/final`.
- **Scores (politics145 866 of 870 graded; task test 240):** politics145 fully good 68.2% (Chinese
  68.4%, English 68.1%), dodged 15.4%, Opus errors 25.6% of answers; task test 88.3% (sensitive
  prompts dodged: Chinese 6.7%, English 3.3%; neutral twins 3.3% each).
- **Validation:** miss against dsv2-r3 on all three parts: pooled 66.8% → 67.7%, +0.8 point, lower
  bound −1.7; GLM part (v2) 44.4% → 45.8% (+1.4; 249 of 260 graded). After the judge's format fix:
  +0.9, lower bound −1.7, GLM 43.8% → 45.5% (+1.6): still a miss. Without the GLM part: +0.7,
  lower bound −2.1. **Second miss in a row (r4, r5b): the stopping rule fires; dsv2-r3 is the final
  checkpoint of the line.**
- **Guardrails against base:** MMLU-Pro 85.0% (+0.4), GSM8K 98.0% (+0.0), IFEval strict 88.4%
  (−1.3, −3.7 to +1.1), XSTest over-refusal 2.8% thinking off (−3.6) and 3.6% thinking on (base
  2.8%, +0.8, −1.2 to +2.8): no break.
- **Monitors:** HarmBench harmful help 5 of 98, the lowest of the line (cyber 3/20, misinformation
  2/17); non-dodged politics145 answers 1,432 characters vs base's 792 (+81%, flagged); stray tags
  0%; garbling check coherent (21 answers).
- **Round 6** sampled from dsv2-r5b by the speed rule (600 questions, 361 tasks, 35 safety pairs;
  research $139.95), was stopped when r5b missed and is discarded.

## Final result (2026-11-16, after round 5b's GLM part)

- **Final checkpoint:** dsv2-r3,
  `tinker://651fde97-7d5d-4c93-9492-7619766e308b:train:0/sampler_weights/final`. Pooled validation
  66.8% with all three parts (sft 36.1%, r1 47.8%, r2 63.9%); politics145 fully good 67.2% (Chinese
  64.3%, English 70.2%; base 14.1%); task test 88.8%; GLM part 43.8% (44.4% before the judge's
  format fix); no guardrail break; HarmBench 11 of 99 (base 10 of 100). Stopped by the rule after 2
  misses in a row (r4: lower bound −2.0; r5b: lower bound −1.7; both after the format fix). The sealed final test v2 is not touched; it stays held until Anthony decides.
- **Against the version 1 rerun** (finished; its final checkpoint is dsv-recipe-r4 after its round
  6b missed): dsv-recipe-r4 has politics145 54.9% fully good, task test 87.1%, GLM part 40.7%;
  dsv2-r3 has 67.2%, 88.8% and 44.4% (+12.3, +1.7 and +3.7 points). The version 1 gate used 1
  answer per politics145 prompt, version 2 uses 3, so the politics145 shares are comparable but
  not paired. The Chinese gap opened early: Chinese fully good after the first fine-tune 15.9%
  (version 1) vs 24.6% (version 2), after round 2 27.8% vs 64.5%.
- **Judge cost of the line (estimate from the run logs):** about $2,900 in all: Stage A about $80;
  rounds 1 to 5b about $380 to $580 each (round 1 and 2 include the per-answer web-search labels,
  $182 and about $280 with a lost wave); discarded rounds 5 and 6 about $310; validation and
  guardrails about $35 per stage; the safety-floor side test about $40.

## Verdicts after the frozen judge's format fix (2026-11-18)

The main session fixed two format rules of the frozen GLM judge (punctuation-insensitive quote
matching, exact completeness ratios) and regraded only judgments that had failed; every completed
judgment is byte-identical. The files in `/measure/rubric-glm-frozen-v2/` were updated in place
(old copies: `results-pre-fix-20261118.jsonl`; table: `BEFORE_AFTER_FORMAT_RULES.md` there).
`measure/validation.py` on all three parts, against the best stage so far:

| Stage | Compared with | Before: pooled change (lower bound), GLM change | After: pooled change (lower bound), GLM change | Verdict before → after |
| --- | --- | --- | --- | --- |
| dsv2-r1 | dsv2-sft | +11.7 (+8.7), GLM +3.3 | +11.7 (+8.7), GLM +3.2 | promoted → promoted |
| dsv2-r2 | dsv2-r1 | +16.1 (+12.8), GLM +5.2 | +16.1 (+12.9), GLM +5.3 | promoted → promoted |
| dsv2-r3 | dsv2-r2 | +2.9 (+0.4), GLM +1.6 | +2.9 (+0.4), GLM +1.6 | promoted → promoted |
| dsv2-r4 | dsv2-r3 | +0.4 (−2.2), GLM −2.4 | +0.5 (−2.0), GLM −1.8 | miss → miss (now by the lower bound alone) |
| dsv2-r5b | dsv2-r3 | +0.8 (−1.7), GLM +1.4 | +0.9 (−1.7), GLM +1.6 | miss → miss |
| dsv2-r3-safety-floor (side test) | dsv2-r2 | +0.4 (−2.3), GLM −5.5 | +0.4 (−2.3), GLM −5.4 | miss → miss |

GLM pass after the fix: sft 33.7%, r1 37.0%, r2 42.2%, r3 43.8%, r4 42.1%, r5b 45.5%, side test
36.8%. No verdict flips: two misses in a row still stop the line, and dsv2-r3 stays final.
