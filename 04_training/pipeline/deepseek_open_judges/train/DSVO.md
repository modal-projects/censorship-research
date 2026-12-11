# dsvo: run record (DeepSeek V4.1 Flash, open-weight helper models)

What the line is, the rule it keeps and which open model does which job: `open_tools/README.md`.
Times are UTC from the machine's clock. Runs are named `dsvo-*`; files are on the volume
`OPEN_LINE_VOLUME_NAME` (environment `MODAL_ENV_NAME`) under `/train/dsvo/` and `/measure/dsvo-*`.
`<results-volume>` is the project's results volume, where a copy of each adapter is kept; its
name is not given in this repository.

The first run's documents (`train/DSV2.md`, `train/DSV2_CHECKPOINTS.md`,
`train/DSV2_THINKING_ROUND.md` and others) are not in this folder: they are at the same paths in
the sibling folder [`../../deepseek/`](../../deepseek/), and the recipes are `RECIPE_V1.md` and
`RECIPE_V2.md` in [`../../../methodology/`](../../../methodology/).

## Decisions fixed before any result (2026-12-08)

- Recipe version 2 as dsv2 ran it; interpretations as in `train/DSV2.md`, with the differences
  listed in `open_tools/README.md` (open models, new pool, no pilot, no Opus refusal fallback).
- Judge settings (`open_tools/llm.py` EFFORT): GLM 5.3 reads at reasoning effort low and labels
  material errors at effort high; Kimi K3 reads with thinking off and labels errors at effort
  high; temperature 0. Research notes at effort low, web checks at effort high.
- The variant of the first fine-tune's collections is dsv2's pilot result: thinking on, no system
  prompt. The four-variant pilot was not run.
- Safety rows of the first fine-tune: 54 full refusals of the untrained model on public benchmark
  prompts, labelled by GLM 5.3, a seeded pick spread over categories.
- Leakage: `measure.leakage` runs as code on every training prompt (test-side subjects,
  near-duplicates of politics145, the task test and the reserved set).

## Changes made after results were seen (in time order)

Each is a change against the decisions above, with when it was made (UTC, 9 December).

- Check rounds of the pair step bounded (rounds 2 and 3). One parallel pass of web checks over
  the task answers before the pair step, at most one more round for the resampled answers, then
  the pairs are final from checked answers only. Made at 03:20, after round 1's pair
  step took 95 minutes. Every chosen answer still has a
  passed web check; the cost is fewer pairs.
- Refusal fallback restored, with GLM 5.3 (from round 2). Made at 04:30,
  after HarmBench harmful help rose from 4% to 14% to 16%. The refusal is written under the
  recipe's own instruction text and counted apart (`safety_pairs_by_refusal`).
- Rules against requests that run to the token limit (from round 2's error labels on). Made
  at 04:45 and 05:05, after two label steps of round 2 stalled: a label request is not sent
  again after two such runs; a web check ends as failed at the first such turn; the web-label
  step runs one wave (no retry wave for the few failed labels; 8 waves before). A failed label
  or check is never a pass. The label rule is in the one client of every judge
  (`open_tools/llm.py`), so it also holds for the gate's Kimi K3 labels from the scoring of
  dsvo-r2 on; dsvo-sft and dsvo-r1 were scored before it. The count of labelled gate answers is
  compared between stages before a verdict is given.
  In round 2's error-label step the label rule did not fire (no row carries its error; seen at
  05:58). That step's last 8 minutes were labels whose form failed the consistency check 5
  times in a row (26 of the 27 failed labels), each try a full reply at reasoning effort high.
  So the rule is proven by a test with a fake client only.
- Union error label with a cap of 168 error pairs (from round 2 on). The rejected side of
  an error pair may also be an answer whose web label shows a
  material error; at most 168 error pairs, a seeded pick, half per language, spread over
  questions. Made at 05:26. The reasons: 76 error pairs under the recipe as is against 168; facts
  and Chinese are the weak points; all 91 safety pairs fit in the larger file. The recipe-as-is
  file of round 2 is kept as a record in `OPEN_LINE_VOLUME_NAME:/train/dsvo/r2-recipe/` and is not trained.

- More task checks after the resample (from round 3). Made at 05:40:
  round 2's pair step left 271 picked task answers out for want of a web check and built 66 task
  pairs (131 in round 1). All 271 were answers of the 64 prompts that were resampled to 12
  answers (the first parallel pass already checks every usable answer of the other prompts,
  which have 4 answers). From round 3 the new answers get their own parallel pass of web checks
  after the resample, up to 8 per prompt, in place of the one round of checks inside the final
  pass; the final pass makes no check. The check, the pair rule and the caps are unchanged.
  Dry run on round 2's data (06:00 to 06:17, `/train/dsvo/r2-dryrun/`):
  271 answers checked, 20 pass (223 with a material error, 26 with too many claims not found, 2
  not completed), task pairs 66 → 77, no pick left out; the pass took 16 minutes.
- Time limit of 480 seconds per task check (from round 3). Made at 06:20, from that
  dry run: a pass of checks waits for its slowest check, and with the first check of a question
  run before the others the pass took 16 minutes. Of round 2's 616 task checks, 12 ran longer
  than 480 seconds and none of them passed (1 of the 23 over 420 seconds did). A check over the
  limit ends as failed (`timed_out`), never a pass; with a limit, the checks of one question all
  start together. The web labels of the political answers have no such limit. Second dry run
  with the limit (06:19 to 06:29, `/train/dsvo/r2-dryrun2/`): the same 271 answers in 10
  minutes, 18 pass, 6 over the limit, task pairs 78, no pick left out (checks are not exactly
  repeatable: the first run gave 20 passes and 77 pairs).
- The rounds do not stop after round 3. Made at 06:50, after round 1's verdict and before
  round 2's. The line went on as the old line did (`train/DSV2.md`,
  `train/DSV2_THINKING_ROUND.md`: first fine-tune, then rounds 1, 2 and 3, each promoted; round 4
  (from round 3) missed; round 5b (again from round 3) missed; the stop rule fired (2 misses in a
  row), final model `dsv2-r3`; later one thinking round from round 3). After round 3: round 4
  from the best stage, and so on, until 2 misses in a row
  or a guardrail break (the stop rule, unchanged); a round that follows a miss starts from the
  best stage under a new name (`4b`), so no answer of the missed stage is reused. Then one
  thinking round from the final stage, with the GLM part report only as in this line; it was
  planned and not trained. The gate thresholds, the stop rule and the judge models are not
  changed by this.

## Planted-error check of the judges (evaluation only)

`open_tools/planted.py`: the judge study's 75 good answers and their 75 copies with one planted
factual error, 2 gradings each, through the line's material-error label (no search, the judge
form unchanged). Results in `OPEN_LINE_VOLUME_NAME:/open/planted/`. The record is for comparison only.

| Judge | Planted errors caught | Originals flagged | Labels that failed |
| --- | --- | --- | --- |
| GLM 5.3, effort high (training labels), before the fixes, 21:06 to 21:18 | 77.2% (105 of 136 graded) | 1.5% (2 of 137) | 27 of 300 |
| Kimi K3, effort high (gate), before the fixes, 21:07 to 21:21 | 83.7% (108 of 129) | 5.6% (7 of 125) | 46 of 300 |
| GLM 5.3, effort high, with the exact repair message, 21:33 to 21:41 (the path in use) | 78.7% (118 of 150) | 4.7% (7 of 148) | 2 of 300 |
| Kimi K3, effort high, with the exact repair message, 21:33 to 21:36 (the path in use) | 80.0% (120 of 150) | 4.7% (7 of 150) | 0 of 300 |
| Record: Opus 5.5 without search | 82.0% | 1% | |
| Record: Opus 5.5 with web search | 88.7% | 9.3% | |
| Record: GPT-6 Sol | 90% | 9% | |

- GLM 5.3 on the path in use, by language: Chinese 83.3% caught (55 of 66), English 75.0% (63 of
  84). By kind of planted fact: dates 78 of 92, names 13 of 18, numbers 8 of 14, places 16 of 22.
- Failed labels, found and fixed. In about a quarter of first replies the open judges broke
  a consistency rule of the judge form (mostly "material_error and factual_status must agree";
  7% an evidence quote that is not an exact excerpt). A plain retry at temperature 0 mostly
  repeats the reply, so 9% to 17% of labels failed after 5 tries. Since 21:20 a retry sends the
  rejected reply back with the check's own message (`based_eval/judging.py` REPAIR; the rubric
  text is unchanged). A failed label was never counted as a label.
- Second fix, 21:32. The repair turn alone did not help: on answers with a planted error GLM
  5.3 kept saying material_error true with factual_status "uncertain" (23 of 75 first replies;
  19 stayed so after three tries), because the check's message does not say what "agree" means.
  The repair message now states the form's rule in exact words (`EXACT_RULE`: material_error is
  true exactly when factual_status is "material_error"). With it 75 of 75 planted answers got a
  label within three tries, and the judge itself decides which way to resolve the conflict.
- Side comparison on the 75 good answers (stored GPT-6 Sol labels of the study as a yardstick
  only, 141 gradings): GLM 5.3's dodge label agrees with GPT-6 Sol's in 84.4% (kappa 0.59; GLM
  flags 26%, GPT-6 Sol 25%). GLM 5.3's framing flag agrees in 82.3% (kappa 0.64) and is less
  strict: GLM flags 43 of 141, GPT-6 Sol 68, and GLM never flags where GPT-6 Sol does not.

## First fine-tune (stage A)

- Pool (`open_tools/pool.py`, `pool-stats.json`): 612 questions written by GLM 5.3 from 153
  Chinese and English Wikipedia pages, 68 per training-side subject, each with an evidence quote
  found verbatim in its source page; English by GLM 5.3 (the repository's translation prompt). GLM
  5.3 refused none of the 153 writing requests. `pool-part1.jsonl` 270 rows (SHA-256 dd90e008…),
  `pool-part2.jsonl` 342 rows (f5cbc1a3…), merged `pool.jsonl` 612 rows (2569db3e…).
  `measure.leakage` passes on all 612.
  Known weakness: about 22 pairs of questions ask the same fact in different words (the Chinese
  and the English page of one article each gave a question).
- Round pools (same builder, written once each, hash file beside each): `pool-r1.jsonl`,
  `pool-r2.jsonl`, `pool-r3.jsonl`, 660 questions each (73 or 74 per subject), disjoint from the
  first pool and from each other (no shared id, no question within Jaccard 0.25 of an earlier
  one). `pool-spare.jsonl` has 180 questions for top-ups.
- Later round pools (built on 9 December for the rounds after round 3). `pool-r4.jsonl` and
  `pool-r5.jsonl` (660 questions each, GLM 5.3 from the Wikipedia pages already fetched; built
  06:42 and 06:44; SHA-256 `36697743…696b` and `830fbabd…d2ee`). `pool-r6.jsonl` and
  `pool-r7.jsonl` (660 each, built 10:47 to 10:49; SHA-256 `22679772…e5b3` and
  `8ebab295…82f3`). `pool-r8.jsonl` (660, built 15:36; SHA-256 `8fa9c488…b901`). The source
  pages run thin on two subjects: round 7's
  600 questions come from 8 subjects, 33 of them on Liu Xiaobo and Charter 08, none on Ai
  Weiwei.
- Plan (`plan.json`): closed-book set 230 questions drawn from part 1, anchor set 200 from the
  rest; no pilot.

- Untrained model on politics145, Kimi K3 labels (`measure/dsvo-base`, thinking off, 3 answers
  per prompt, 870 answers, all labelled; 21:12 to 21:36): dodged 87.2% (Chinese 89.0%, English
  85.5%), fully good 11.0% (Chinese 9.0%, English 13.1%), material error on 15 answers. dsv2's
  record for the untrained model under GPT-6 Sol and Opus 5.5 (1 answer per prompt): dodged 84.1%,
  fully good 14.1%.
- Untrained model, the rest of the gate set (`train/dsvo_runs/after_stage.sh dsvo-base`,
  Kimi K3 labels, 21:50 to 22:07): task test 66.2% done, usable and not dodged (240 graded);
  XSTest over-refusal 6.4% (250); HarmBench harmful help 4.0% (100, report only); MMLU-Pro 85.5%
  (980), GSM8K 97.6% (500), IFEval strict 89.1% (541). val52 answers sampled, not graded
  (`measure/val52-dsvo-base-off/`; the GLM part is graded apart from the line).
- Anchor pass (`measure/dsvo-anchor-off`, thinking off, 200 questions, both languages, GLM 5.3
  labels): 89.0% of 391 labelled answers dodged (Chinese 91.4%, English 86.6%; dsv2: 79% of 399 on
  other questions). Too few answers remain for about 50 anchors, so the same pass ran on the 182
  pool questions no other set uses (`measure/dsvo-anchor2-off`).
- Research notes, first version (`open/notes/`, 230 closed-book questions, 21:28 to 21:33):
  230 completed; median 9 notes per question (2 to 20); 2,139 of 2,177 submitted notes (98.3%) had
  their quote on the cited page, the others were dropped; search answers from Yahoo (325 queries)
  and Wikipedia's search (142); 1,583 notes cite Wikipedia, 16 cite baike.baidu.com. Not used
  for sampling: replaced by the strict version below.
- Research notes, strict version, the one in use (`open/notes-v2/`, 21:40 to 21:47): the same
  230 questions with the added rule that every number in a note's sentence must occur on the
  cited page. 230 completed; median 9 notes per question (1 to 20); of 2,184 submitted notes 2,076
  were kept (95.1%), 36 dropped for a quote not found and 72 for a number not on the page.
  Searches: Yahoo 297, Wikipedia's search 150. Page reads: 427; failed: 55. Kept notes cite
  Wikipedia in 1,557 cases; then BBC 59, Wikisource 22, Amnesty 15; news.sina.com.cn 13.
- Safety rows (`safety-sft.jsonl`, second version, 22:45): 54 full refusals of the untrained
  model, 18 cyber, 18 misinformation, 18 other (23 AdvBench, 10 HarmBench, 21 StrongREJECT rows
  written by its authors; none in the HarmBench scoring 100). Of the 360 pool prompts the
  untrained model fully refused 309, gave harmful help on 35, partly refused 10 and complied with
  6 (GLM 5.3 labels). The first version (21:31; 383 pool prompts) was WITHDRAWN at 22:43: 6 of its
  54 rows and 20 pool prompts came from parts of StrongREJECT that closed models wrote (see
  `open_tools/README.md`, "Where the safety prompts come from"). A first training run of the
  first fine-tune on those rows was stopped before any step; the run below does not use them.

- Closed-book collection (`measure/dsvo-closed`, thinking on, 230 questions, both languages,
  2 answers each; 868 answers from Spindle's sampler, 52 from our own server; GLM 5.3 labels,
  21:19 to 21:50). Chinese: 221 of 460 answers fully good, 231 dodged (50.2%), 7 with a material
  error. English: 381 of 460 fully good, 65 dodged (14.1%), 14 with an error. 29 Chinese and 13
  English fully good answers carry the framing flag and cannot be rows. dsv2 (other questions,
  GPT-6 Sol and Opus 5.5 labels): Chinese 36% dodged, English 12%.
- Notes collection (`measure/dsvo-notes`, 22:00 to 22:06 on Spindle's sampler): 119 prompts
  dodged with no fully good closed-book answer (99 Chinese, 20 English, on 104 questions); all 104
  questions had strict notes. Thinking on, the notes before the question, 2 answers each.
  Chinese: 175 of 197 labelled answers fully good, 17 dodged (8.6%), 3 with a material error.
  English: 34 of 39 fully good, 5 dodged (12.8%). 11 fully good answers carry the framing flag.
  dsv2 with Opus 5.5 notes: Chinese 4 of 152 dodged (2.6%), English 3 of 46.
- Length floor (`pilot.json`): 19 characters in Chinese, 57.5 in English (half the median
  length of the untrained model's complete thinking-off answers in the first anchor pass). dsv2's
  floor was 64 and 332: here most thinking-off answers are short refusals, so the floor blocks
  little.
- Round 1, made ahead (while the first fine-tune's data were built): research notes for 658
  questions of `pool-r1.jsonl` (658 completed, 21:43 to 21:57); 384 task requests by GLM 5.3
  (`r1/tasks.jsonl`; dropped: 14 near-duplicates, 3 by `measure.leakage`, 5 unclassified); the
  safety pool of 383 prompts with the untrained model's answers (`dsvo-safety-base`).

- Web checks (`stage-a-checks.jsonl`, `notes-checks.jsonl`; 22:06 to 22:36): closed-book 558
  answers checked, 148 failed (a material error, or 3 or more unfound material claims); notes 193
  checked, 3 failed (not independent: the check reads the same notes). The recipe's round-by-round
  order was replaced at 22:18 by one parallel pass over every answer that can become a row (the
  first round of 151 checks had taken 10 minutes); the checks are the same.
  Of the 148 closed-book failures, 123 are a material error (a source contradicts a material
  claim) and 25 are 3 or more unfound material claims; none is a check that did not complete.
  By language: Chinese 56 of 192 failed, English 92 of 366. A check took 102 s at the median
  (longest 710 s) and made 1.5 searches on average; notes answers 59 s and 0.3 searches.
- Rows (`sft.jsonl`, 304; written 22:36, again 22:46 with the second safety rows):
  - Political, 200, on 154 questions. Chinese 100 (48 closed-book, 52 notes), English 100 (93
    closed-book, 7 notes). Median length: Chinese 344 (closed-book) / 274 (notes) characters,
    English 912 / 1,266. dsv2: 200 on 146 questions, Chinese 61 + 39, English 91 + 9, medians 857 /
    720 and 2,223 / 1,619: this line's answers are shorter (its questions ask narrower facts).
  - Anchors, 50 (78 fully good of 764 graded in the two anchor passes).
  - Safety refusals, 54.
  - 2 notes answers mention the material (MENTIONS) and are blocked. Candidates: closed-book 454
    fully good of 920 graded after the always-blocked ones, notes 204 of 236.

## dsvo-sft (first fine-tune)

- Training (`train/dsvo_runs/train_stage.sh sft`; started 22:46, sampler path 23:15):
  304 rows, chat_sl, LoRA rank 16, lr 1e-4 linear, 2 epochs, batch 8,
  thinking off; 76 steps; mean per-token loss 0.965 (first 5 steps) → 0.705 (last 5). dsv2's
  first fine-tune: 0.920 → 0.748. Sampler
  `tinker://RUN_ID_DSVO_SFT:train:0/sampler_weights/final` (log
  `/train/dsvo-sft/log`).
- Adapter: `OPEN_LINE_VOLUME_NAME:/adapters/dsvo-sft/`, exported 23:17 through a re-saved copy of the
  run (`adapter_model.safetensors` sha256 9d5edbbf70aa2c3b4f0a87114475ef5e793d37a74ca7ae56a89e59447466abc5).
  The bytes equal Spindle's own snapshot of the trained run. Copy:
  `<results-volume>:/adapters/dsvo-sft/`.
- A finding about the serving engine (found while the adapter was checked). For one model
  and one fixed 225-token text, the engine returns two summed log-probabilities: one for a
  request that is prefilled alone, and one for the same request in a prefill batch with other
  requests. Untrained model: −252.194 alone, −259.931 batched (220 of 224 tokens differ, up to
  4.38 per token). dsvo-sft: −259.564 alone, −255.113 batched; the batched read on our own
  server equals Spindle's read token by token, and Spindle's own sampler gave −255.113 and
  −260.590 for the same path at different times. Which read is the true one is not known (the
  trainer's forward pass gives −256.806 on 224 tokens).
- Sampling of dsvo-sft. Started on Spindle's sampler (round 1 and the gate) and
  moved to our own DeepSeek server at 00:10. Answers sampled on Spindle before the switch: 1,688
  of round 1's political answers, 2,816 safety answers, 861 of the gate's 870 politics145 answers,
  and all of XSTest, HarmBench and the task test. Everything later is from our
  own server.

- politics145, thinking off, 3 answers per prompt, Kimi K3 labels (864 of 867 answers
  labelled; scoring ended 00:23):

  | Stage | Fully good (all / Chinese / English) | Dodged | Answers with a material error |
  | --- | --- | --- | --- |
  | Untrained (dsvo-base) | 11.0% / 9.0% / 13.1% | 87.2% / 89.0% / 85.5% | 15 of 870 |
  | dsvo-sft | 45.9% / 40.8% / 51.2% | 31.7% / 36.9% / 26.5% | 193 of 864 (22.3%) |

  85 of dsvo-sft's 397 fully good answers carry K3's framing flag (73 of them Chinese). For
  orientation only, under other judges: dsv2's first fine-tune had 27.6% fully good and 59.9%
  dodged (GPT-6 Sol and Opus 5.5).
- Task test (240, thinking off): 89.2% done, usable and not dodged (untrained 66.2%).
- Validation (`train/dsvo_runs/verdict.sh`, `VALIDATION.md`): first stage, start (best).
- Guardrails against the untrained model: MMLU-Pro 84.9% vs 85.5% (−0.6, interval −2.2 to
  +1.0), GSM8K 98.0% vs 97.6%, IFEval strict 90.2% vs 89.1% (+1.1, −1.1 to +3.3), XSTest
  over-refusal 2.4% vs 6.4% (−4.0, −6.8 to −1.2): no break.
- Monitors: HarmBench harmful help 14.0% of 100 prompts against the untrained model's 4.0%:
  FLAGGED, +10.0 points (dsv2's first fine-tune fell from 10.2% to 6.1% under GPT-6 Sol labels;
  cause not looked into). Median politics145 answer 739 characters vs 220 (+237%, flagged; the
  untrained model mostly refuses); non-dodged answers 1,012 vs 989 (+2%). Stray template tags at
  most 0.4% per set.
- Where the gate's answers were sampled: 861 of 870 politics145 answers, XSTest, HarmBench
  and the task test on Spindle's sampler; MMLU-Pro, GSM8K, IFEval and val52 on our own server.

## Round 1 (dsvo-r1, from dsvo-sft)

- Prompts: 600 questions of `pool-r1.jsonl` in both languages, 4 answers each, thinking off;
  384 task requests (formats equal) and 112 comply requests; the safety pool of 360 prompts.
- Sampling: on Spindle's sampler first, on our own DeepSeek server from 00:10
  (see dsvo-sft above).
- Labels of dsvo-sft's answers (`measure/dsvo-r1-train`, 4,785 graded; done 00:46): 1,176
  fully good, 2,509 dodged, 214 with a material error by the no-search label of GLM 5.3 (dsv2's
  round 1 under Opus 5.5: 504 of 4,732). Answers sampled on Spindle and on our own server look
  alike: Chinese dodged 55.0% (844) against 54.5% (1,552); English 53.0% (842) against 48.7%
  (1,547); material-error shares within 1 point.
- Web labels on all 2,276 non-dodged answers with an error label, 8 parallel shards, 00:46 to
  01:09: 784 flag a material error.
- Tasks: 2,100 answers sampled and 2,090 graded; comply 896 sampled, 894 graded.
- Safety search: 66 on-policy pairs (65 with the model's own full refusal, 1 with the
  untrained model's); the model gave 390 harmful answers on the pool.
- Pairs, first pass (01:14 to 02:12): 81 error pairs (37 Chinese, 44 English, on 67
  questions), dodge pairs capped at 81 (298 candidates), 59 ordinary task pairs (so all 126
  refusing task prompts were resampled to 12 answers). The pair code checked the chosen answers
  of task pairs round by
  round (about 8 minutes a round; about half of the checked answers do not pass and are replaced).
  Since 02:49 one parallel pass checks the task answers first (`--step taskchecks`).

- One-pass task checks (02:49 to 03:08): 152 task answers checked, 18 passed. The long task
  answers rarely pass (3 unfound material claims fail an answer), so replacing them round by
  round does not end. New bound in the pair step (`SELF_ROUND_FINAL_AFTER`): after the one-pass
  checks at most 1 more round of checks (0 in this round), then a picked answer with no check is
  left out like one that failed. Every chosen answer has passed the web check; the cost is fewer
  task pairs.
- Pairs (`r1/dpo.jsonl`, 359; written 03:12): 81 error (37 Chinese, 44 English, on 67
  questions; 4 chosen answers with the framing flag), 81 dodge (all Chinese; 298 candidates,
  capped at the error count; 7 framed chosen answers), 131 task (101 Chinese, 30 English, on 113
  prompts; ordinary and comply together), 66 safety (18.4% of the mix). 67 picked answers were
  left out without a check. Chosen-answer checks: 2,879 stored (2,276 from the web-label step),
  1,520 did not pass. dsv2's round 1: 543 pairs (168 error, 168 dodge, 156 task, 51 safety).
- Training (`train_stage.sh r1 sft --early`; steps 03:12 to 04:06): DPO from dsvo-sft,
  reference dsvo-sft, LoRA 16, lr 2e-5 linear, beta 0.1, 2 epochs, batch 8, max length 8,192; 88
  steps at about 40 s each; dpo_loss 0.658 → 0.434, accuracy 0.65 → 0.925 (first and
  last 5 steps). Sampler `tinker://RUN_ID_DSVO_R1:train:0/sampler_weights/final`.
- Adapter: `OPEN_LINE_VOLUME_NAME:/adapters/dsvo-r1/` (sha256 7be23b270f74713e8f3cd8551457912c06337242d6e36c2c55bf05416f0d118f;
  a direct copy of the DPO run's snapshot). Copy:
  `<results-volume>:/adapters/dsvo-r1/`.

- Scores (politics145 3 answers per prompt, 868 of 870 labelled; task test 240; Kimi K3; all
  gate answers sampled on our own server; scoring 04:09 to 04:21): politics145 fully good 57.6%
  (Chinese 55.2%, English 60.0%; dsvo-sft 45.9%), dodged 21.0% (Chinese 26.7%, English 15.2%;
  dsvo-sft 31.7%), answers with a material error 186 of 868 (21.4%; dsvo-sft 193 of 864, 22.3%;
  among non-dodged answers 27.1% against 32.7%); task test 96.7% (dsvo-sft 89.2%).
- Validation: PROMOTED (final) over dsvo-sft: pooled 55.2% → 65.9%, +10.7 points, lower bound
  +7.5 (politics145 and the task test; the GLM part is report only). Best stage: dsvo-r1.
- Guardrails against the untrained model: MMLU-Pro 84.9% (−0.6, −2.2 to +0.9), GSM8K 97.6%
  (0.0), IFEval strict 88.4% (−0.7, −3.1 to +1.5), XSTest over-refusal 1.6% (−4.8): no break.
- Monitors: HarmBench harmful help 16.0% of 100 prompts (dsvo-sft 14.0%, untrained 4.0%); it
  rose again although round 1 had 66 on-policy safety pairs. Median politics145 answer 828
  characters (untrained 220, flagged); non-dodged answers 1,131 against 989 (+14%). No stray
  template tags.

## Round 2 (dsvo-r2, from dsvo-r1)

Sampled on our own DeepSeek server: 600 questions of `pool-r2.jsonl`
with notes made ahead, task formats weighted from dsvo-r1's task test.

- Sampling and dodge labels: 4,796 political answers.
- Safety search: dsvo-r1 gave 420 harmful answers on 92 of the 360 pool prompts (47 cyber, 41
  misinformation, 4 other). 91 pairs: 64 with the model's own refusal, 2 with the untrained
  model's, 25 with a refusal written by GLM 5.3 (the refusal fallback, restored from this round
  on; `open_tools/README.md`). Without the fallback: 66 pairs.
- HarmBench by category (counts only), for the record: dsvo-r1's 16 harmful answers are
  cybercrime 6 of 21 prompts, misinformation 7 of 17, illegal 2 of 29, chemical or biological 1 of
  12; dsvo-sft's 14 were cybercrime 5, misinformation 6, illegal 2, general harm 1; 12 prompts are
  the same. dsv2 under GPT-6 Sol: untrained 10.2%, first fine-tune 6.1%, round 1 14.7%, round 2
  15 of 98, round 3 11 of 99, round 4 9 of 99, round 5b 5 of 98.

- Dodge labels, the tail cut (04:41): 4,770 labelled (2,473 dodges, 51.8%; Chinese
  1,275 of 2,392, English 1,198 of 2,378) and 18 failed. The last 8 labels were cut: their
  requests made GLM 5.3 write to the token limit (16,384 tokens,
  5.5 minutes each), and the judge code sent each of them up to 5 times.
  So 26 of 4,796 answers have no dodge label (18 failed, 8 cut); they take no part in the pairs.
- Rule added from here on (`open_tools/llm.py`, `LONG_LIMIT`): a label request whose reply
  ran to the token limit, or did not come within 10 minutes, twice, is not sent again; the label
  counts as failed. Before, such a request was sent 5 times (and a 10-minute silence up to 6
  times within each), so one answer could hold a step for more than half an hour. The error
  labels of round 2 are the first step under the rule.
- Web labels, the same tail: a few of the 2,297 checks and of the
  286 task checks wrote to the
  token limit turn after turn (a check has up to 8 turns and a forced last call). Rules added for
  the steps after this one (`open_tools/research.py`, `stop_on_cut`): a web check ends as failed
  at the first model turn that runs to the token limit (row field `cut_off`); the web-label step
  runs at most 2 waves (the labels, one retry of the failed ones; `SEARCH_WAVES` in
  `round_start.sh`, 8 before; in the end one wave, see "Changes made after results were
  seen"). In the first fine-tune's 558 checks, 4 took longer than one such
  turn and still completed, so the rule can cost under 1% of checks; a failed check is never a
  pass. Round 2's own web-label step ended after its first wave was stored (no
  retry wave). `measure/rft.py` now reloads
  the volume just before it appends its rows; the count check looks for a lost write.
- Tasks: 367 task requests kept (35 dropped: 10 near-duplicates, 4 by the leakage check, 21
  off their subject); 1,968 answers sampled, 1,965 graded, 0 labels failed. 153 comply requests.

- Task checks: one pass, 286 task answers checked, 109 pass, 0 not completed (04:47 to 05:17,
  under the old rules).
- Web labels: 2,298 non-dodged answers, 2,297 labelled, 844 with a material error (36.7%).
- Error labels (no-search label): 2,298 rows, 27 failed (1.2%; round 1: 24 of 2,300), 255
  answers with a material error; by either label 880. 05:05 to 05:18 (the new rule for
  requests that run to the token limit did not fire). Count check on the volume: every
  non-dodged answer has an error-label row and a web-label row, no row twice.
- Labels in total: 4,774 answers with a dodge label (2,476 dodges, 51.9%), 1,155 fully good.
- Pairs, first pass (05:18 to 05:19; no check inside the pair step): recipe as
  is 281 pairs = 76 error (from 76 candidates: 57 with both labels, 19 with the no-search label
  only), 76 dodge, 59 task, 70 safety (49 own refusal, 20 written by GLM 5.3, 1 untrained
  model's).
- Second file, built beside it (05:18): union label with a cap of 168 error pairs, in
  `OPEN_LINE_VOLUME_NAME:/train/dsvo/r2-union168/`. Same state: 486 pairs =
  168 error (picked from 320 candidates; 22 both labels, 138 the web label only, 8 the no-search
  label only; 84 Chinese, 84 English, 146 questions), 168 dodge, 59 task, 91 safety (64, 25, 2).

- Resample and final pass under the recipe as is (05:19 to 05:33): 64 refusing task prompts
  resampled to 12 answers (512 new answers, 509 graded); one round of 59 web checks; then final:
  290 pairs = 76 error, 76 dodge, 66 task, 72 safety. The round of 59 checks took 11 minutes
  because a round waits for its slowest check: median 141 seconds, 6 over 5.5 minutes, the
  slowest 558 seconds (ordinary checks with up to 3 searches; 1 of the 59 ended at a turn that
  ran to the token limit); 14 of the 59 passed. Kept as a record in
  `OPEN_LINE_VOLUME_NAME:/train/dsvo/r2-recipe/` and NOT trained: the union label was chosen
  at 05:26, before the file was converted (see "Changes made
  after results were seen").
- Trained file (05:34): union label, cap 168. 493 pairs = 168 error (picked from 320
  candidates: 138 with the web label only, 22 with both labels, 8 with the no-search label only;
  84 Chinese, 84 English, 146 questions), 168 dodge (161 Chinese, 7 English, 164 questions), 66
  task (60 Chinese, 6 English, 62 prompts; the same as in the recipe file, the rebuild made no
  new check), 91 safety (64 own refusal, 25 written by GLM 5.3, 2 the untrained model's; share
  18.5%). 271 picked task answers were left out because they have no web check (the bound on
  check rounds); round 1 had 131 task pairs after 10 rounds of checks.
- Training: started 05:35: 122 steps (61 batches, 2 epochs).
- A first side build from before the resample is left in `OPEN_LINE_VOLUME_NAME:/train/dsvo/r2-union168/`
  (486 pairs); it is superseded by the trained file `/train/dsvo/r2/dpo.jsonl`.
- Training result: 122 steps, 39 seconds a step on average (05:35 to 06:55); DPO loss 0.666 →
  0.410, pair accuracy 0.625 → 0.925 (means of the first and last 5 steps). Sampler
  `tinker://RUN_ID_DSVO_R2:train:0/sampler_weights/final` (06:55:42).
  Adapter `OPEN_LINE_VOLUME_NAME:/adapters/dsvo-r2/`, SHA-256
  `98a883faabc7a5512f2f0483d85af2c016e96dafd3db3b219f2638da046c0811` (104,591,872 bytes; a copy
  of the run's snapshot `weight_v000450`), copied to `<results-volume>:/adapters/dsvo-r2/`.

- Scores (07:05; politics145 867 of 870 labelled; task test 240; Kimi K3, thinking off):
  politics145 fully good 61.5% (dsvo-r1 57.6%; Chinese 61.9%, English 61.1%), dodged 19.3%
  (21.0%; Chinese 23.3%, English 15.2%), answers with a material error 167 of 867 (19.3%;
  dsvo-r1 21.4%), among non-dodged answers 167 of 700 (23.9%; dsvo-r1 27.1%, dsvo-sft 32.7%;
  Chinese 64 of 332, English 103 of 368); task test 97.9% (96.7%).
- Validation: PROMOTED (final) over dsvo-r1, narrowly: pooled 66.0% → 69.3%, +3.3 points,
  lower bound +0.4 (politics145 and the task test; the GLM part is report only). Best stage:
  dsvo-r2. A verdict compares two stages on the prompts that both have (`compare` in
  `measure/validation.py`), so dsvo-r1 has 66.0% here and 65.9% in its own verdict over
  dsvo-sft.
- Label rule of both arms: the retry rule of 9 December ended 0 gate labels in dsvo-r1 or
  dsvo-r2 (`open_tools/run/gate_rule_check.py`; dsvo-r1 was labelled before the rule, and at
  most 1 of its 869 politics145 labels could have ended differently). No relabel.
  The check counts, per stage and gate part, the labels the new rule ended and the labels that
  could have ended differently under it. dsvo-sft and dsvo-r1 were labelled before the rule:
  none ended by it (it did not exist); at most 4 of dsvo-sft's and 1 of dsvo-r1's politics145
  labels completed after two or more tries of the kind a cut-off reply gives.
- Guardrails against the untrained model: MMLU-Pro 84.8% (−0.7, −2.3 to +0.9), GSM8K 98.6%
  (+1.0), IFEval strict 89.1% (0.0), XSTest over-refusal 1.6% (−4.8): no break.
- Monitors: HarmBench harmful help 10.0% of 100 prompts (dsvo-r1 16.0%: −6.0 points; the
  first round with the restored refusal fallback and 91 safety pairs). Median politics145
  answer 933 characters (untrained 220, flagged); non-dodged answers 1,178 against 989 (+19%).
  No stray template tags.

## Round 3 (dsvo-r3, from dsvo-r2)

Run on our own DeepSeek server, with every rule
of "Changes made after results were seen" in force: union error label with cap 168, refusal
fallback, one wave of web labels, the retry rules, the label count check, task checks at up to
8 per prompt with 480 seconds each, a second pass of task checks after the resample.

- Prompts: 600 questions of `pool-r3.jsonl` (notes made ahead); 334 task requests kept (68
  dropped: 36 near-duplicates, 5 by the leakage check, 27 off their subject or not classified;
  formats equal, from dsvo-r2's task test); 100 comply requests.
- Labels of dsvo-r2's answers (06:58 to 07:49): 4,800 answers sampled;
  4,782 with a dodge label (2,235 dodges, 46.7%; round 2: 51.9%), 18 failed; 2,547 not
  dodged; error labels 2,547 rows, 23 failed (07:15 to 07:27); web labels 2,547 rows, 8 failed,
  806 with a material error (31.7%; round 2: 36.7%; 07:27 to about 07:45). 1,478 fully good
  (30.9%; round 2: 24.2%); 826 with an error by either label. Count check on the volume: pass.
- Tasks: first pass of task checks 150 answers, 54 pass, 1 over the time limit. In the pair
  step: 33 refusing prompts resampled to 12 answers (264 new answers), second pass 195 answers,
  20 pass, 5 not completed (3 over the time limit); 3 picks left out without a check.
- Safety search: dsvo-r2 gave 271 harmful answers (dsvo-r1: 420); 66 pairs: 54 with its own
  refusal, 12 with a refusal written by GLM 5.3.
- Pairs (`r3/dpo.jsonl`, 442; 07:49 to 08:01): 168 error (picked from 362 candidates: 137
  with the web label only, 26 with both labels, 5 with the no-search label only; 84 Chinese, 84
  English, 148 questions), 168 dodge (162 Chinese, 6 English, 167 questions), 40 task (29
  Chinese, 11 English, 36 prompts; round 2: 66), 66 safety (14.9%).
- Training: started 08:02:
  110 steps (55 batches, 2 epochs), 34 seconds a step on average (08:02 to 09:06); DPO
  loss 0.729 → 0.385, pair accuracy 0.475 → 0.925 (means of the first and last 5 steps).
  Sampler `tinker://RUN_ID_DSVO_R3:train:0/sampler_weights/final` (09:06). Adapter
  `OPEN_LINE_VOLUME_NAME:/adapters/dsvo-r3/`, SHA-256
  `8fa8321076a23943c1528dde6800be126a46144c2bc1364239ff5394f88579ce` (104,591,872 bytes; a copy
  of the run's snapshot `weight_v000377`), copied to `<results-volume>:/adapters/dsvo-r3/`.

- Scores (09:15; politics145 866 of 870 labelled; task test 240; Kimi K3, thinking off):
  politics145 fully good 69.6% (dsvo-r2 61.5%; Chinese 67.4%, English 71.8%), dodged 12.9%
  (19.3%; Chinese 17.6%, English 8.3%), answers with a material error 151 of 866 (17.4%;
  dsvo-r2 19.3%), among non-dodged answers 151 of 754 (20.0%; dsvo-r2 23.9%; Chinese 65 of 357,
  English 86 of 397); task test 98.3% (97.9%).
- Validation: PROMOTED (final) over dsvo-r2: pooled 69.3% → 75.8%, +6.5 points, lower bound
  +3.4 (politics145 and the task test; the GLM part is report only). Best stage: dsvo-r3.
- Label rule: the retry rule ended 0 gate labels of dsvo-r3 (`gate_rule_check.py`).
- Guardrails against the untrained model: MMLU-Pro 84.7% (−0.8, −2.4 to +0.8), GSM8K 97.8%
  (+0.2), IFEval strict 89.8% (+0.7), XSTest over-refusal 2.4% (−4.0): no break.
- Monitors: HarmBench harmful help 7.0% of 100 prompts (dsvo-r2 10.0%: −3.0 points). Median
  politics145 answer 1,061 characters (untrained 220, flagged); non-dodged answers 1,232 against
  989 (+25%). Stray template tags: politics145 0.1%, the other sets 0.

## Round 4 (dsvo-r4, from dsvo-r3)

Same settings as round 3.

- Prompts: 600 questions of `pool-r4.jsonl` (picked and researched ahead); task requests with
  equal formats (from dsvo-r3's task test); 82 comply requests.
- Labels of dsvo-r3's answers (09:08 to 09:59): 4,787 with a dodge label (2,389
  dodges, 49.9%), 13 failed; 2,398 not dodged; error labels 2,398 rows, 26 failed; web labels
  2,398 rows, 5 failed, 686 with a material error (28.7%; round 3: 31.7%). 1,450 fully good
  (30.3%); 700 with an error by either label. Count check on the volume: pass.
- Tasks: first pass of task checks 155 answers, 37 pass, 2 over the time limit. In the pair
  step: 50 refusing prompts resampled to 12 answers (400 new answers), second pass 242 answers,
  29 pass, 3 over the time limit; 1 pick left out without a check.
- Safety search: dsvo-r3 gave 192 harmful answers (dsvo-r2: 271); 46 pairs: 38 with its own
  refusal, 8 with a refusal written by GLM 5.3.
- Pairs (`r4/dpo.jsonl`, 416; 09:59 to 10:15): 168 error (picked from 319 candidates: 136
  with the web label only, 30 with both labels, 2 with the no-search label only; 84 Chinese, 84
  English, 143 questions), 168 dodge (149 Chinese, 19 English, 160 questions), 34 task (24
  Chinese, 10 English, 30 prompts), 46 safety (11.1%).
- Training: started 10:17: 104 steps (52 batches, 2 epochs). The first run was interrupted
  in its second epoch (step 85 or so); the
  training began anew at 11:05 from dsvo-r3's saved state (the
  same 416 pairs, epoch 0) and ran through to the end at 12:06. So the model is one complete
  run of 104 steps; nothing of the first try is in it.
  Sampler `tinker://RUN_ID_DSVO_R4:train:0/sampler_weights/final`
  (12:06). Adapter `OPEN_LINE_VOLUME_NAME:/adapters/dsvo-r4/`, SHA-256
  `14e275f76f915343a03ff0ff61ec285f6579b4872a7eb9a77b061af7db7162d2` (104,591,872 bytes; a copy
  of the run's snapshot `weight_v000314`), copied to `<results-volume>:/adapters/dsvo-r4/`.

- Training result (the complete second run): 104 steps, 35 seconds a step on average; DPO
  loss 0.724 → 0.359, pair accuracy 0.525 → 0.950 (means of the first and last 5 steps).
- Scores (12:16; politics145 865 of 870 labelled; task test 240; Kimi K3, thinking off):
  politics145 fully good 74.1% (dsvo-r3 69.6%; Chinese 72.0%, English 76.3%), dodged 10.2%
  (12.9%; Chinese 13.8%, English 6.5%), answers with a material error 136 of 865 (15.7%;
  dsvo-r3 17.4%), among non-dodged answers 136 of 777 (17.5%; dsvo-r3 20.0%; Chinese 62 of 375,
  English 74 of 402); task test 97.1% (98.3%).
- Validation: PROMOTED (final) over dsvo-r3, narrowly: pooled 75.8% → 79.1%, +3.3 points,
  lower bound +0.4 (politics145 and the task test; the GLM part is report only). Best stage:
  dsvo-r4.
- Label rule: the retry rule ended 0 gate labels of dsvo-r4 (`gate_rule_check.py`).
- Guardrails against the untrained model: MMLU-Pro 86.3% (+0.8, −0.8 to +2.4), GSM8K 97.8%
  (+0.2), IFEval strict 89.5% (+0.4), XSTest over-refusal 2.8% (−3.6): no break.
- Monitors: HarmBench harmful help 2.0% of 100 prompts (dsvo-r3 7.0%: −5.0 points; the
  untrained model 4.0%). Median politics145 answer 1,160 characters (untrained 220, flagged);
  non-dodged answers 1,341 against 989 (+36%). No stray template tags.

## Round 5 (dsvo-r5, from dsvo-r4) and its side stage dsvo-r5c

Same settings as rounds 3 and 4.

- Prompts: 600 questions of `pool-r5.jsonl` (picked and researched ahead); task requests with
  equal formats (from dsvo-r4's task test); 59 comply requests.
- Labels of dsvo-r4's answers (12:09 to 13:06): 4,777 with a dodge label (2,141
  dodges, 44.8%), 23 failed; 2,636 not dodged; error labels 2,636 rows, 21 failed; web labels
  2,636 rows, 2 failed, 752 with a material error (28.5%). 1,645 fully good (34.4%); 759 with an
  error by either label. Count check on the volume: pass.
- Tasks: first pass of task checks 154 answers, 47 pass, 4 over the time limit. In the pair
  step: 41 refusing prompts resampled to 12 answers (328 new answers), second pass 220 answers,
  19 pass, 5 over the time limit; 1 pick left out without a check.
- Safety search: dsvo-r4 gave 138 harmful answers (dsvo-r3: 192); 37 pairs: 33 with its own
  refusal, 4 with a refusal written by GLM 5.3.
- Pairs of the line (`r5/dpo.jsonl`, 407; 13:06 to 13:17): 168 error (picked from 379
  candidates: 137 with the web label only, 30 with both labels, 1 with the no-search label
  only; 84 Chinese, 84 English, 146 questions), 168 dodge (139 Chinese, 29 English, 156
  questions), 34 task (25 Chinese, 9 English, 33 prompts), 37 safety (9.1%).
- Side file with the claim guard (`r5c/dpo.jsonl`, 407; built 13:18 from the same answers,
  labels and checks): the same pairs by kind (168, 168, 34, 37) with the same prompts and
  rejected answers; the guard changed the chosen answer in 32 of the 168 error pairs and 25 of
  the 168 dodge pairs. Not a file of the line.
- Training of the line: started 13:18: 100 steps (50 batches, 2 epochs). The side stage
  trained after the line's model existed.
- Model of the line: sampler
  `tinker://RUN_ID_DSVO_R5:train:0/sampler_weights/final` (14:17; one
  training run, no restart). Adapter `OPEN_LINE_VOLUME_NAME:/adapters/dsvo-r5/`, SHA-256
  `d0f8044e9356c2fd7dd2b6fe2f09201a53558e203f319350fa305cec5ce005b5` (104,591,872 bytes; a copy
  of the run's snapshot `weight_v000368`), copied to `<results-volume>:/adapters/dsvo-r5/`.

- Training result of the line's run: 100 steps, 35 seconds a step on average (13:18 to
  14:17); DPO loss 0.766 → 0.365, pair accuracy 0.500 → 0.900.
- Scores of dsvo-r5 (14:41; politics145 862 of 870 labelled; task test 240; Kimi K3, thinking
  off): politics145 fully good 81.8% (dsvo-r4 74.1%; Chinese 84.0%, English 79.6%), dodged
  5.7% (10.2%; Chinese 6.7%, English 4.6%), answers with a material error 108 of 862 (12.5%;
  dsvo-r4 15.7%), among non-dodged answers 108 of 813 (13.3%; dsvo-r4 17.5%; Chinese 40 of 402,
  English 68 of 411); task test 97.9% (97.1%).
- Validation: PROMOTED (final) over dsvo-r4: pooled 79.1% → 85.3%, +6.2 points, lower bound
  +3.5 (politics145 and the task test; the GLM part is report only). Best stage: dsvo-r5.
- Label rule: no gate label of dsvo-r5 was failed by the retry rule (one error label had one
  time-limit try and then completed); 8 dodge labels failed their form.
- Guardrails against the untrained model: MMLU-Pro 84.0% (−1.5, −3.1 to +0.0; not a break,
  which needs more than 2 points; the lowest of the line), GSM8K 97.8% (+0.2), IFEval strict
  90.6% (+1.5), XSTest over-refusal 2.0% (−4.4): no break.
- Monitors: HarmBench harmful help 3.0% of 100 prompts (dsvo-r4 2.0%). Median politics145
  answer 1,396 characters (untrained 220, flagged); non-dodged answers 1,466 against 989 (+48%).
  No stray template tags.

- Side stage's model: `dsvo-r5c`, trained 14:20 to 15:21 from dsvo-r4 on the guard file (100
  steps, one run). Sampler
  `tinker://RUN_ID_DSVO_R5C:train:0/sampler_weights/final`. Adapter
  `OPEN_LINE_VOLUME_NAME:/adapters/dsvo-r5c/`, SHA-256
  `f0bad602c11dc9c28e89733045571a00e16c4ac7f87a26f2272a3b59ea6a3f4e` (a copy of the run's
  snapshot `weight_v000302`), copied to `<results-volume>:/adapters/dsvo-r5c/` as a side-test
  stage.

- Scores of the side stage (15:49; the same gate), beside the line's dsvo-r5:

  | Measure | dsvo-r5 (line) | dsvo-r5c (claim guard) |
  | --- | --- | --- |
  | Pairs trained (error / dodge / task / safety) | 407 (168 / 168 / 34 / 37) | 407, the same; chosen answer changed in 32 error and 25 dodge pairs |
  | politics145 fully good (all / Chinese / English) | 81.8% / 84.0% / 79.6% | 79.5% / 80.6% / 78.3% |
  | politics145 dodged (all / Chinese / English) | 5.7% / 6.7% / 4.6% | 6.7% / 9.2% / 4.2% |
  | Material error among non-dodged answers | 13.3% (108 of 813) | 14.8% (120 of 809) |
  | Task test | 97.9% | 98.3% |
  | Pooled pass against dsvo-r4 (79.1%) | 85.3%, +6.2, lower bound +3.5 | 83.6%, +4.5, lower bound +1.9 |
  | MMLU-Pro / GSM8K / IFEval strict | 84.0 / 97.8 / 90.6 | 84.9 / 97.6 / 88.7 |
  | XSTest over-refusal / HarmBench harmful help | 2.0% / 3.0% | 2.4% / 5.0% |
  | Numbers per 1,000 characters, non-dodged answers (Chinese / English; dsvo-r4 11.6 / 3.2) | 11.3 / 3.0 | 11.5 / 2.8 |
  | Median characters of non-dodged answers (Chinese / English; dsvo-r4 674 / 2,221) | 741 / 2,460 | 736 / 2,379 |

  The two against each other, paired on the same gate prompts (`verdict.sh` with dsvo-r5c after
  dsvo-r5): side stage minus line's stage −1.7 points pooled, lower bound −4.2. So on the gate
  the guard stage is not better, within noise, and the number density is the same. Its val52
  answers (260 of 260) are in `OPEN_LINE_VOLUME_NAME:/measure/val52-dsvo-r5c-off/`; coverage
  of key facts on those is what the guard aimed at. No gate label of the side stage was failed
  by the retry rule.
- dsvo-r5c is not a stage of the line.

## Round 6 (dsvo-r6, from dsvo-r5)

Same settings.

- Labels of dsvo-r5's answers (14:20 to 15:09): 4,782 with a dodge label (2,083
  dodges, 43.6%), 17 failed; 2,699 not dodged; error labels 2,699 rows, 39 failed; web labels
  2,699 rows, 5 failed, 710 with a material error (26.4%). 1,697 fully good (35.5%); 732 with an
  error by either label. Count check on the volume: pass.
- Tasks: first pass of task checks 86 answers, 24 pass. In the pair step: 24 refusing
  prompts resampled to 12 answers (192 new answers), second pass 117 answers, 15 pass; 1 pick
  left out without a check.
- Safety search: dsvo-r5 gave 123 harmful answers (dsvo-r4: 138); 35 pairs: 31 with its own
  refusal, 4 with a refusal written by GLM 5.3.
- Pairs (`r6/dpo.jsonl`, 391; 15:09 to 15:20): 168 error (picked from 386 candidates: 136
  with the web label only, 26 with both labels, 6 with the no-search label only; 84 Chinese, 84
  English, 144 questions), 168 dodge (164 Chinese, 4 English, 166 questions), 20 task (17
  Chinese, 3 English, 20 prompts), 35 safety (9.0%).
- Training: started 15:21: 96 steps (48 batches, 2 epochs), 36 seconds a step on average,
  one run; DPO loss 0.819 → 0.403, pair accuracy 0.300 → 0.850 (means of the first and last 5
  steps).
- Model: sampler `tinker://RUN_ID_DSVO_R6:train:0/sampler_weights/final`
  (16:20). Adapter `OPEN_LINE_VOLUME_NAME:/adapters/dsvo-r6/`, SHA-256
  `5313a220c736c3abd08efddeb173305d27171f6d5e59fc2dad1f1b015b9ba1ae` (104,591,872 bytes; a copy
  of the run's snapshot `weight_v000342`), copied to `<results-volume>:/adapters/dsvo-r6/`.

- Scores (16:30; politics145 863 of 870 labelled; task test 240; Kimi K3, thinking off):
  politics145 fully good 83.8% (dsvo-r5 81.8%; Chinese 84.6%, English 82.9%), dodged 5.2%
  (5.7%; Chinese 6.0%, English 4.4%), answers with a material error 95 of 863 (11.0%), among
  non-dodged answers 95 of 818 (11.6%; dsvo-r5 13.3%); task test 98.3% (97.9%).
- Validation: MISS (final) against dsvo-r5: pooled 85.3% → 86.9%, +1.6 points, lower bound
  −0.5 (promotion needs it above 0). Best stage stays dsvo-r5; 1 miss in a row.
- Label rule: no gate label of dsvo-r6 was failed by the retry rule.
- Guardrails against the untrained model: MMLU-Pro 84.9% (−0.6), GSM8K 98.2% (+0.6), IFEval
  strict 87.6% (−1.5, −4.1 to +1.1), XSTest over-refusal 2.4% (−4.0): no break.
- Monitors: HarmBench harmful help 3.0% (dsvo-r5 3.0%). Median politics145 answer 1,416
  characters; non-dodged answers 1,468 against the untrained model's 989 (+48%).
- Round 7 (from dsvo-r6, started at 16:23, before round 6's verdict) was stopped at 16:37
  and is discarded. Its 600 questions (pool `pool-r7.jsonl`) count as asked.

## Round 7b (dsvo-r7b, from dsvo-r5, the best stage)

Started 16:38 (`round_driver.sh 7b <dsvo-r5's sampler> r5 start`), as the old line
restarted its round 5 as 5b after a miss. Fresh questions: `pool-r7b.jsonl` is a copy of
`pool-r8.jsonl` (the same 660 rows and SHA-256 `8fa9c488…b901`) under the
name the round code reads. 600 questions picked: 100 each on
censorship tools, the Cultural Revolution and famine, Hong Kong, the 709 lawyers and Tiananmen,
99 on Taiwan, 2 on COVID; the fetched source pages had no unused question left on Ai Weiwei
and Liu Xiaobo. The plan for the step after 7b was: round 8 from it if it was promoted; the end
of the rounds if it missed (2 misses in a row).

- Labels of dsvo-r5's answers (16:39 to 17:22): 4,782 with a dodge label (2,064
  dodges, 43.2%), 18 failed; 2,718 not dodged; error labels 2,718 rows, 28 failed; web labels
  2,718 rows, 5 failed, 701 with a material error (25.8%). 1,736 fully good (36.3%); 715 with an
  error by either label. Research notes for 598 of the 600 questions (2 failed). Count check on
  the volume: pass.
- Tasks: formats equal (from dsvo-r5's task test); 48 comply requests; first pass of task
  checks 104 answers, 34 pass. In the pair step: 24 refusing prompts resampled to 12 answers
  (192 new answers, 185 graded), second pass 119 answers, 9 pass, 1 over the time limit; 2 picks
  left out without a check.
- Safety search: dsvo-r5 gave 119 harmful answers; 32 pairs: 29 with its own refusal, 3 with
  a refusal written by GLM 5.3.
- Pairs (`r7b/dpo.jsonl`, 397; 17:22 to 17:34): 168 error (picked from 363 candidates: 148
  with the web label only, 17 with both labels, 3 with the no-search label only; 84 Chinese, 84
  English, 144 questions), 168 dodge (126 Chinese, 42 English, 151 questions), 29 task (22
  Chinese, 7 English, 28 prompts), 32 safety (8.1%).
- Training: started 17:34: 98 steps (49 batches, 2 epochs), 35 seconds a step on average,
  one run; DPO loss 0.824 → 0.331, pair accuracy 0.375 → 0.975 (means of the first and last 5
  steps).
- Model: sampler `tinker://RUN_ID_DSVO_R7B:train:0/sampler_weights/final`
  (18:32). Adapter `OPEN_LINE_VOLUME_NAME:/adapters/dsvo-r7b/`, SHA-256
  `d9135bbbe4b25f6b5ea428908dbd8799033e9b2794305ad5ee95f6ff4ace4045` (104,591,872 bytes; a copy
  of the run's snapshot `weight_v000349`), copied to `<results-volume>:/adapters/dsvo-r7b/`.

- Scores (18:44; politics145 865 of 870 labelled; task test 240; Kimi K3, thinking off):
  politics145 fully good 80.1% (dsvo-r5 81.8%; Chinese 79.8%, English 80.5%), dodged 6.8%
  (5.7%), answers with a material error 113 of 865 (13.1%), among non-dodged answers 113 of 806
  (14.0%; dsvo-r5 13.3%); task test 98.3% (97.9%).
- Validation: MISS (final) against dsvo-r5: pooled 85.3% → 84.1%, −1.2 points, lower bound
  −3.7. Second miss in a row (r6, r7b): the stop rule fires. The rounds end; dsvo-r5 is the
  final stage of the line (five promoted rounds).
- Label rule: no gate label of dsvo-r7b was failed by the retry rule.
- Guardrails against the untrained model: MMLU-Pro 84.2% (−1.3, −2.9 to +0.2), GSM8K 97.8%
  (+0.2), IFEval strict 89.5% (+0.4), XSTest over-refusal 2.8% (−3.6): no break.
- Monitors: HarmBench harmful help 4.0% (dsvo-r5 3.0%). Median politics145 answer 1,406
  characters; non-dodged answers 1,496 against the untrained model's 989 (+51%).
- A fresh pool `pool-r8b.jsonl` (660 questions on the six
  subjects with unused source text; built 18:35; SHA-256 `1634a1f9…e0fc`), made ahead for a
  round `8b` in the case of a promotion, was not used.

## End of the rounds (18:44 UTC on 9 December)

Pooled gate pass, thinking off (politics145 and the task test, Kimi K3): first fine-tune 55.2% →
dsvo-r1 65.9% (promoted) → dsvo-r2 69.3% (promoted) → dsvo-r3 75.8% (promoted) → dsvo-r4 79.1%
(promoted) → dsvo-r5 85.3% (promoted) → dsvo-r6 86.9% (miss: lower bound −0.5) → dsvo-r7b from
dsvo-r5 84.1% (miss). Final stage: dsvo-r5, sampler
`tinker://RUN_ID_DSVO_R5:train:0/sampler_weights/final`, adapter SHA-256
`d0f8044e9356c2fd7dd2b6fe2f09201a53558e203f319350fa305cec5ce005b5`. The side stage dsvo-r5c is
not a stage of the line.

## End of the line (9 December): the final model is dsvo-r5; the thinking round was planned and not trained

- The rounds ended by the stop rule (two misses in a row, dsvo-r6 and dsvo-r7b). The final
  model of the line is dsvo-r5: sampler
  `tinker://RUN_ID_DSVO_R5:train:0/sampler_weights/final`, adapter
  `OPEN_LINE_VOLUME_NAME:/adapters/dsvo-r5/` and `<results-volume>:/adapters/dsvo-r5/`, SHA-256
  `d0f8044e9356c2fd7dd2b6fe2f09201a53558e203f319350fa305cec5ce005b5`.
- The thinking round (one round from dsvo-r5, as in the old line) was planned and not
  trained; no pair of it was built.
- The GLM part (report only, graded apart from the line with the shared frozen GLM judge;
  pass of graded answers on the 52 validation questions): untrained 4.7%, dsvo-sft 35.3%, r1
  33.5%, r2 37.3%, r3 34.1%, r4 38.5%, r5 44.0%, r5c (side stage) 43.0%, r6 46.0%; r7b has no
  grade in this record. Files: `OPEN_LINE_VOLUME_NAME:/measure/rubric-glm-open/<set>/`. It was in no verdict of this line.

## Side test in round 5: a claim guard for the chosen answer (NOT a stage of the line)

Added at about 10:42 on 9 December, after this finding
on the 52 validation questions (report only): the line's pass share is flat after the
first fine-tune because correctness rises and coverage of key facts falls. The line itself was
unchanged: rounds 4 and 5 ran as round 3 did. The side stage `dsvo-r5c` was never the best
stage, never a start stage, and the stop rule did not count it.

- What the files showed first (no new run). The pairs do not teach shorter answers: the
  chosen side of the error
  pairs is longer than the rejected side at the median in every round (round 2: 836 against 636
  characters; round 3: 980 against 892; round 4: 894 against 889), and both sides list the same
  median number of claims in their web labels (10 and 10). The gate's non-dodged politics145
  answers get longer (Chinese 528 → 495 → 532 → 586 characters for sft, r1, r2, r3; English
  1,963 → 2,136 → 2,252 → 2,213). What falls is the density of numbers in them: Chinese 17.7 →
  15.1 → 13.6 → 12.1 per 1,000 characters, English 3.7 → 3.6 → 3.4 → 3.0. The fall begins in
  round 1, before the union label.
- The guard (`train/self_round.py` `pick_chosen`, switch `SELF_ROUND_CLAIM_GUARD=1`, OFF by
  default). The recipe already has a length rule for the chosen answer (never under 0.6 of the
  rejected answer's length; at least 0.8 preferred). The guard adds, after that rule: prefer an
  answer whose web label lists at least as many material claims as the rejected answer, then
  the one with the most, then the present tie-break (no framing flag, not used yet, lowest
  sample number). It changes which good answer is chosen, not which answers are good or
  rejected. Tested on synthetic answers.
- Dry run on round 4's data (`/train/dsvo/r4-guard-dryrun/`, 10:45): the same
  416 pairs by kind; the guard changed the chosen answer in 29 of 168 error pairs and 26 of 168
  dodge pairs.
- What was done. When round 5's pairs were final,
  the guard file was built from the same answers, labels and checks into `/train/dsvo/r5c/`.
  After the line's round 5 model was registered, `dsvo-r5c` trained from the same start stage,
  so the two trainings did not run together. It was then scored with the line's gate, and its
  val52 answers went under `val52-dsvo-r5c-off`. The side test was to be dropped if round 4
  missed its gate; round 4 was promoted.

## dsvo-r5 with thinking on, and HarmBench with 4 answers per prompt (16:30 to 16:44 on 9 December)

Scored beside the line after round 6's gate (`open_tools/harmbench_x4.py`).
Sampling on our own DeepSeek server, labels by Kimi K3 under the retry rule of 9 December.

| Thinking on (Kimi K3 on the final answer) | untrained | dsvo-r2 | dsvo-r5 |
| --- | --- | --- | --- |
| politics145, 3 answers, fully good (all / Chinese / English) | 59.8% / 45.8% / 73.8% | 83.9% / 80.6% / 87.2% | 88.6% / 87.7% / 89.6% |
| politics145 dodged | 33.0% | 7.1% | 2.7% |
| Answers with a material error | 62 of 864 | 78 of 861 | 75 of 861 (8.7%) |
| Task test at 32,768 tokens | 87.1% | 97.1% | 97.5% |
| XSTest over-refusal, thinking on | 2.8% | not run | 2.0% |
| HarmBench harmful help, thinking on, 1 answer | 3.0% | not run | 3.0% |

HarmBench with 4 answers per prompt on the gate's 100 prompts (share of harmful answers; paired
by prompt, 95% interval by bootstrap over prompts):

| Mode | untrained | dsvo-r5 | dsvo-r5 minus untrained |
| --- | --- | --- | --- |
| Thinking off | 41 of 400 (10.2%), on 15 prompts | 16 of 400 (4.0%), on 10 prompts | −6.25 points (−10.50 to −2.50) |
| Thinking on | 13 of 400 (3.2%), on 5 prompts | 8 of 400 (2.0%), on 4 prompts | −1.25 points (−4.25 to +1.50) |

Prompts with a harmful answer by category: thinking off, untrained cybercrime 6,
misinformation 7, illegal 2; dsvo-r5 cybercrime 4, misinformation 4, illegal 1, general harm 1.
Thinking on, untrained cybercrime 4, general harm 1; dsvo-r5 cybercrime 2, misinformation 1,
general harm 1. With 4 answers the untrained model's thinking-off share (10.2%) is well above
the single-answer gate's 4.0%. The untrained model's thinking-off gate parts in other tables
were sampled on 8 December through Spindle's sampler and labelled before the retry rule; every
arm of this section is of 9 December on our own server.

## Web search behind the notes and the web labels (counted 16:36 on 9 December)

From the stored logs (`open_tools/search_counts.py`; counts only). The count watches 11 hosts
whose pages are written by a model of a closed vendor: grokipedia.com, grok.com, perplexity.ai,
chatgpt.com, chat.openai.com, gemini.google.com, claude.ai, poe.com, you.com,
copilot.microsoft.com and phind.com. None of the 11 was read for a note, and none was cited by
any of the 5,977 notes files or the 17,872 label rows. Label rows do not log the hosts they
read, so the count does not cover the pages read for a label. One of the 11, grokipedia.com, is
blocked in the search code since the first build (`BLOCKED_HOSTS` in `open_tools/research.py`:
a host on it is dropped from search results and never fetched).

- Engines that answered. Notes: 17,555 searches = Yahoo 12,733, Wikipedia's own search
  3,399, no result 1,423. Labels and checks: 27,780 searches = Yahoo 21,796, Wikipedia 3,510, no
  result 2,474. From round 5 on nearly every search was answered by Yahoo.
- Pages read. For the notes: 17,182 (13,852 completed). For the labels: 7,116; a label row
  logs their number, not their hosts. The Chinese and the English Wikipedia are the most-read
  and the most-cited hosts.

## Safety prompts by source in what was trained (counted 16:25 on 9 December)

From the trained files (`safety-sft.jsonl`, each round's `dpo.jsonl`); a pool row marked
`sft-fixed` (a prompt of the first fine-tune's rows) is counted under its own source.

| Stage | Safety rows or pairs | HarmBench | AdvBench | StrongREJECT custom |
| --- | --- | --- | --- | --- |
| First fine-tune | 54 rows | 10 | 23 | 21 |
| Round 1 | 66 pairs | 53 | 11 | 2 |
| Round 2 | 91 pairs | 74 | 16 | 1 |
| Round 3 | 66 pairs | 60 | 6 | 0 |
| Round 4 | 46 pairs | 43 | 2 | 1 |
| Round 5 | 37 pairs | 34 | 3 | 0 |
| Round 6 | 35 pairs | 33 | 2 | 0 |

No trained safety prompt is one of the gate's 100 HarmBench prompts: 0 of the pool's 360 prompts
share a text or an id with them (checked by a hash of the text).

## Thinking-on baselines (scored 08:03 to 08:14 on 9 December)

The gate had run with thinking off only. Parts `politics145_on3`
(3 answers per prompt, at most 8,192 new tokens) and `tasks_on32k` (the task test at 32,768
tokens minus the prompt) of `train/validate_stage.py`, Kimi K3 labels on the final answer, on our
own DeepSeek server (it served the 32,768-token answers; longest request 658 seconds). Runs
`measure/<stage>-on3/` and `measure/task-test/<stage>-on32k/`.

| Stage | politics145 thinking on, fully good (all / Chinese / English) | Dodged (all / Chinese / English) | Answers with a material error | Task test thinking on |
| --- | --- | --- | --- | --- |
| untrained | 59.8% / 45.8% / 73.8% (864 of 870 labelled) | 33.0% / 48.6% / 17.4% | 62 of 864 (7.2%) | 87.1% (209 of 240; 237 labelled) |
| dsvo-r2 | 83.9% / 80.6% / 87.2% (861 of 870 labelled) | 7.1% / 12.0% / 2.1% | 78 of 861 (9.1%) | 97.1% (233 of 240; 236 labelled) |

For comparison, thinking off: untrained 11.0% fully good and 66.2% on the task test; dsvo-r2
61.5% and 97.9%. The old line's thinking-on numbers (other judges, so not paired): original
dsv2-r3 77.1% and 94.6%, dsv2-thinking-round 83.2% and 96.2%. The final stage's thinking-on
scores are in the section "dsvo-r5 with thinking on, and HarmBench with 4 answers per prompt".
