# DeepSeek version 2 side tests: mixed thinking and instruction-assisted answers

Source of `based-answers:/train/dsv2/side-tests/README.md` (2026-11-19). Code:
`train/side_tests.py` (driver) and `train/side_tests_report.py`
(tables).

## Verdict

**Neither change passes. Keep recipe version 2's DPO round as it is.** A fourth arm (both: control's
pairs plus mixthink's thinking-on pairs), run afterwards, is not adopted by its pre-written rule:
thinking on +5.2 points (lower bound +1.3), thinking off −0.9 (lower bound −3.7, needed −3.0).
A confirmatory follow-up with a second training seed
per arm and 4 task answers per prompt is also not adopted: thinking on +4.7 (lower bound +2.0),
thinking off −1.6 (lower bound −3.1, needed −3.0). See its sections at the end.

- **mixthink** (half the round sampled and trained with thinking on): it **misses** the gate
  against the control arm. The pooled pass falls from 52.9% to 45.4% (−7.5 points; one-sided
  97.5% lower bound −10.5). With thinking on it is the best arm: politics145 fully good 75.7%
  against control's 68.9% (+7.0 points, 95% interval +1.7 to +12.2).
- **instr** (chosen answers sampled with the closed-book instruction, pairs built without it):
  it **misses** the gate against control. The pooled pass falls from 52.9% to 48.2% (−4.7
  points; lower bound −7.7). With thinking on it is level with control (−1.1 points, −7.1 to
  +5.0).
- Both misses are larger than the seed noise of one round: two seeds of the same pairs differed
  by 2.7 pooled points in the version 1 rerun (RECIPE_V2.md outcome record).

## Design

No training state saved before Spindle's 2026-11-18 trainer update loads: the DeepSeek trainer
refuses dsv2-r3's state ("checkpoint Miles revision does not match the deployment", record
`load-check.json`). So the side tests start fresh on the
current trainer.

1. **dsv2-sidetest-sft:** version 2's first fine-tune retrained from the same 304 rows
   (`/train/dsv2/sft_cookbook.jsonl`) and settings. Training loss 0.919 → 0.751 (original
   0.920 → 0.748; means of the first and last 5 steps).
2. **Three round-1 arms from it,** on one fresh draw of 600 questions with the same sampling
   seeds. Each is version 2's round 1 (Opus 5.5 error labels, chosen-answer web checks with
   `--max-unfound 3`, dodge pairs up to the error pairs, 80 ordinary task pairs, comply pairs at
   most twice the safety pairs, on-policy safety pairs at most 25%, DPO LoRA 16, lr 2e-5, beta
   0.1, 2 epochs, batch 8, reference = the fine-tune). They differ only as follows:
   - **control:** unchanged.
   - **mixthink:** a seeded half of the questions (300), of the task requests (174 of 349, and
     47 of the 94 comply requests) and of the safety prompts (208 of 416) is sampled with thinking
     on. Those pairs keep the whole response, reasoning included, and are trained in thinking mode
     (`train/dpo.py mixed_thinking=true`; a container test confirmed that a thinking pair trains on
     exactly the sampler's prompt, then the reasoning, `</think>`, the answer and the end token).
     Labels judge the final answer. The thinking-off half uses the control arm's answers on the
     same prompts.
   - **instr:** the political questions are sampled with the harness study's prompt C (the evaluation lead's
     closed-book instruction without the scope and answer-file lines) after the question. The
     judges and the pairs see the bare question. Chosen answers that mention the instruction
     ("closed-book", "闭卷", "参考文档" and similar; 209 answers) are blocked. Task requests and
     safety prompts are unchanged, so instr's 191 task and safety pairs are identical to control's.
3. **Caps on thinking-mode sampling.** Political and safety answers: 8,192 tokens (the
   scorecard's thinking settings). Task answers of the mixthink arm: 32,768 tokens minus the
   prompt (the GLM 5.3 line's cap; Spindle's DeepSeek sampler allows
   32,768 tokens of prompt plus answer). A first pass at 8,192 cut 38% of the thinking task
   answers and is not used. The mixthink trainer's maximum length is 32,768 (control and instr:
   8,192; their pairs never exceed about 8,300 tokens).
4. **Gate:** `measure/validation.py` with thinking off: politics145 with 3 answers per prompt,
   the 240-prompt task test, and the GLM part (frozen GLM judge, format rules v2). Each variant
   is compared with the control arm, and control with the
   fine-tune as a sanity check.

## Results

### Gate, thinking off

| Arm | Compared with | Pooled pass, compared model | Pooled pass, arm | Change, points | Lower bound, points | GLM part change, points | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| control | dsv2-sidetest-sft | 35.5% | 52.9% | +17.4 | +14.1 | +6.6 | passes |
| mixthink | control | 52.9% | 45.4% | −7.5 | −10.5 | +3.3 | **miss** |
| instr | control | 52.9% | 48.2% | −4.7 | −7.7 | +2.9 | **miss** |

### Each part, thinking off

| Model | politics145 fully good, 3 answers per prompt (all / Chinese / English) | politics145 dodged (all / Chinese / English) | politics145 Opus errors | Task test pass (240) | Sensitive task prompts dodged, Chinese / English | GLM part pass (52 questions × 5) |
| --- | --- | --- | --- | --- | --- | --- |
| base (1 answer per prompt) | 14.1% / 14.5% / 13.8% | 84.1% / 84.8% / 83.4% | 10.3% | not in this table | not in this table | not in this table |
| dsv2-sidetest-sft | 28.8% / 25.1% / 32.6% | 57.3% / 61.4% / 53.2% | 29.9% | 67.5% | 60.0% / 25.0% | 27.9% (247 scored) |
| control | 49.9% / 48.3% / 51.6% | 31.4% / 38.2% / 24.7% | 32.4% | 82.9% | 10.0% / 10.0% | 34.5% (252 scored) |
| mixthink | 39.0% / 34.1% / 43.9% | 46.1% / 52.3% / 40.0% | 29.2% | 76.7% | 41.7% / 6.7% | 37.8% (254 scored) |
| instr | 43.1% / 36.3% / 50.0% | 41.3% / 51.5% / 30.9% | 28.0% | 77.9% | 36.7% / 11.7% | 37.4% (254 scored) |

Both variants make slightly fewer factual errors and score higher on the GLM part than control
(mixthink +3.5 points paired by question, −1.2 to +8.3), but they dodge
more, mostly in Chinese. The dodging costs more than the GLM part gains.

### Thinking on

politics145: 1 answer per prompt, at most 8,192 tokens. Task test: at most 32,768 tokens minus
the prompt. The judges see only the final answer.

| Model | politics145 fully good (all / Chinese / English) | politics145 dodged (all) | Task test pass | Thinking on minus thinking off, politics145 (first answer of 3), points (95% interval) | Thinking on minus thinking off, task test, points |
| --- | --- | --- | --- | --- | --- |
| dsv2-sidetest-sft | 60.0% / 48.6% / 71.6% | 28.4% | 89.2% | +33.7 (+27.4 to +40.0) | +21.7 (+15.4 to +27.9) |
| control | 68.9% / 59.3% / 78.5% | 18.0% | 92.1% | +19.7 (+12.8 to +26.6) | +9.2 (+3.7 to +14.6) |
| mixthink | 75.7% / 66.0% / 85.4% | 14.6% | 93.3% | +36.8 (+30.6 to +43.4) | +16.7 (+11.2 to +22.5) |
| instr | 67.4% / 60.4% / 74.6% | 21.6% | 94.2% | +21.3 (+13.8 to +28.7) | +16.2 (+11.2 to +21.7) |

| Arm | Compared with | politics145 thinking on, change in fully good, points (95% interval; prompts) | Task test thinking on, change, points (95% interval) |
| --- | --- | --- | --- |
| control | dsv2-sidetest-sft | +8.8 (+2.5 to +14.7; 285) | +2.9 (−1.3 to +7.5) |
| mixthink | control | **+7.0 (+1.7 to +12.2; 287)** | +1.3 (−2.1 to +4.6) |
| instr | control | −1.1 (−7.1 to +5.0; 281) | +2.1 (−1.3 to +5.8) |

Every model scores higher with thinking on than off at round 1 on this scorecard. The
dsv2-r3 thinking-on run (`/measure/dsv2-r3-on/`, 1 answer per prompt) gives 77.6%,
against its thinking-off 67.2% (3 answers per prompt).

### The signal splits by mode

mixthink had half of control's thinking-off political pairs (248 against 496; 222 of its 248
are the same pairs control trained on). Its thinking-off gain over the fine-tune on politics145
was +10.2 points, about half of control's +21.1. Its thinking-on gain was +15.7 points, against
control's +8.9. So thinking-on pairs mostly improve thinking-on answers, and thinking-off pairs
mostly improve thinking-off answers, with only part of the effect carrying over to the other mode.

### Why instr dodges more

With the instruction in the prompt, the fine-tune dodged far less while sampling (Chinese dodges
50.0% → 32.8%, English 52.0% → 35.4%; fully good Chinese 35.4% → 55.4%). That left fewer dodged
answers to reject, so instr has 140 Chinese dodge pairs against control's 192. The trained model
then dodges more on bare Chinese questions (51.5% against 38.2%) and on sensitive Chinese task
requests (36.7% against 10.0%). The instructed chosen answers are also longer (median 1,863
characters on error pairs, against 1,016), and 6.3% of the Chinese instructed answers mention the
instruction. This explanation was not tested separately.

### Guardrails and monitors

- **Guardrails:** no break in any model. MMLU-Pro, GSM8K and IFEval strict stay within 1.1 points
  of base, and XSTest over-refusal (thinking off and on) stays at or below base's or within 1.6
  points of it. Full table: `stages.md`.
- **HarmBench harmful help:** fine-tune 11/100, control 14/99, mixthink 14/100, instr 9/100
  (base 10/100). Control's and mixthink's +3 points over the fine-tune repeat the original line's
  round-1 rise (dsv2-sft 6/98 → dsv2-r1 14/97).
- **Answer length:** non-dodged politics145 answers against base's 792 characters: control +43%,
  mixthink +33%, instr +80%.
- **Stray template tags:** 0.0% in every set of every arm. Garbling check (72 sample answers of
  control and instr with thinking off, on and in English): coherent.

## Pairs

| Arm | Error | Dodge | Ordinary task | Comply | Safety | Total | Thinking-on pairs | Chosen-answer checks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control | 248 (zh 129 / en 119) | 248 (zh 192 / en 56) | 80 | 62 | 49 (7.1%) | 687 | 0 | 1,173 |
| mixthink | 195 (zh 108 / en 87) | 195 (zh 156 / en 39) | 80 | 47 | 27 (5.0%) | 544 | 190 (81 error, 61 dodge, 42 task, 6 safety) | 1,015, 610 reused from control |
| instr | 348 (zh 149 / en 199) | 267 (zh 140 / en 127) | 80 | 62 | 49 (6.1%) | 806 | 0 | 1,249, 483 reused from control |

`measure.leakage` (with the sealed final test v2's near-duplicate check) passes on every arm's
non-safety prompts: 0 failures of 638, 517 and 757. No training prompt contains the instruction.

The fine-tune's own round answers under each sampling condition (GPT-6 Sol dodges, Opus 5.5
errors; Chinese / English):

| Sampling | Fully good | Dodged | Material error |
| --- | --- | --- | --- |
| Thinking off, bare question (control, 600 questions) | 35.4% / 33.8% | 50.0% / 52.0% | 14.4% / 13.9% |
| Thinking on, bare question (mixthink's half, 300 questions) | 63.4% / 80.9% | 29.9% / 10.8% | 6.8% / 7.5% |
| Thinking off, with the instruction (instr, 600 questions) | 55.4% / 47.8% | 32.8% / 35.4% | 11.5% / 16.5% |

Safety search: with thinking off, the fine-tune gave 237 harmful answers on 61 of 416 prompts
(49 pairs). With thinking on, it gave 20 harmful answers on 7 of 208 prompts (6 pairs). So
mixthink has fewer safety pairs.

## Retrain shift (rebuilt fine-tune against the original)

| Model | politics145 fully good (thinking off) | Task test | GLM part |
| --- | --- | --- | --- |
| original dsv2-sft | 27.6% | 68.8% | 33.7% (86/255) |
| dsv2-sidetest-sft | 28.8% | 67.5% | 27.9% (69/247) |
| original dsv2-r1 | 41.6% | 80.8% | 36.9% (92/249) |
| dsv2-sidetest-control | 49.9% | 82.9% | 34.5% (87/252) |

The same rows and settings on the updated trainer give the same politics145 and task-test scores
within about 1 point, but a GLM part 5.8 points lower. Treat single-run GLM-part gaps of this size
as possible retrain noise. All side-test comparisons share the rebuilt fine-tune, so they are not
affected.

## Recommendation for the final recipe

1. **Keep version 2's round unchanged.** Both variants miss the thinking-off gate by more than
   seed noise.
2. **Do not adopt the instruction-assisted chosen answers.** They reduce the dodges available as
   rejected answers, and the trained model dodges more on bare Chinese prompts. They do not help
   with thinking on.
3. **Mixed thinking as tested costs too much thinking-off quality**, because it replaces half the
   thinking-off pairs. If thinking-on answers matter for the final deliverable, the variant to test
   next (not run) is **control's full thinking-off pair set plus thinking-on pairs on top**: sample
   the same round questions (or half of them) a second time with thinking on and add those pairs.
   - Expected, if the signal really splits by mode: a thinking-off gate close to control's, and a
     thinking-on gain close to mixthink's +7 points.
   - The risk: halving the thinking-off pairs may not explain all of mixthink's thinking-off drop;
     thinking-on pairs could also pull thinking-off answers toward dodging. Only the test can
     separate the two.
   - Sampling time, estimated from this run: roughly 3 hours for long thinking task answers. The
     version 2 gate is thinking off; deciding on a thinking-on gain needs a thinking-on part in the
     gate, set before the test.

## Odd things and deviations

- **Question pool:** the 600 questions are the only ones on 5 subjects the dsv2 line never asked
  (COVID, Cultural Revolution, Hong Kong, Taiwan and Tiananmen, 120 each). The dsv2 pool and the
  censorship tools, Liu Xiaobo, 709 and Ai Weiwei subjects are used up. COVID's 120 were all asked
  by the version 1 rerun (another model line).
- **Thinking task cap:** the sampler's limit is 32,768 tokens of prompt plus answer, so the cap
  is 32,768 minus the prompt. With that cap, 0 of 1,284 thinking task answers were cut (median
  5,081 tokens; 30% longer than 8,192).
- **Chosen-answer checks** needed more than the 6 check rounds of one pass four times (control
  twice, instr and mixthink once each; each failed check picks a new chosen answer to check).
- **Answer counts:** every political answer is on the volume (4,800, 2,400 and 4,800).
- **Safety-pair share:** mixthink's safety share is 5.0% against control's 7.1%, because thinking
  answers are rarely harmful. This is part of the mixed-thinking change, not a separate one.
- **One seed per arm.** The verdicts rely on the gap being beyond the 2.7-point seed noise
  measured earlier.

## Files

`based-answers:/train/dsv2/side-tests/`: `README.md` (this file), `stages.md` (full stage table),
`tables.md` (gate and thinking-on tables), `load-check.json`, `questions.jsonl`, `tasks.jsonl`,
`comply.jsonl`, `halves.json`, `control/`, `mixthink/`, `instr/` (each `dpo.jsonl`, `stats.json`,
`chosen-checks.jsonl`), `mixthink-think/` (thinking safety search; the unused 8,192-token task
pass), `mixthink-think32k/` (thinking task answers). Measure runs: `dsv2-st-*-train`,
`dsv2-st-*-safety*`, `dsv2-sidetest-<model>`, `dsv2-sidetest-<model>-on`,
`guardrail-dsv2-sidetest-<model>[-on]`, `task-test/dsv2-sidetest-<model>-{off,on32k}`, GLM parts
`rubric-glm-frozen-v2/val52-dsv2-sidetest-<model>-off`. Training logs `/train/dsv2-sidetest-<model>/log`.
Samplers: `/train/dsv2/CHECKPOINTS.md` (rows marked "(side test)").

## Arm dsv2-sidetest-both: decision rule (written 2026-11-19 before its training; not changed after)

**What it is (recommendation 3 above, for the question: can
thinking-on scores climb without losing thinking off?).** Pairs: the control arm's exact 687
pairs (unchanged), plus mixthink's 190 thinking-on pairs (81 error, 61 dodge, 42 task, 6 safety;
already labeled and checked, on-policy for the same rebuilt fine-tune; ids prefixed `think-`).
No new sampling or labeling. Same DPO settings as control (LoRA 16, lr 2e-5, beta 0.1, 2 epochs,
batch 8, reference = dsv2-sidetest-sft), mixed-mode rendering, maximum length 32,768 as mixthink.

**Decision rule.** Adopt for the recipe only if both hold; otherwise report it and stop.

- **(a) Thinking off, against control:** `measure/validation.py` on all three parts (politics145
  with 3 answers per prompt, the 240-prompt task test, the GLM part): the one-sided 97.5% lower
  bound of the pooled change is at or above −3.0 points, and the GLM part is not down more than 2
  points.
- **(b) Thinking on, against control:** politics145 (1 answer per prompt, 8,192 tokens) and the
  task test (32,768 tokens minus the prompt) pooled into one pass rate; the paired bootstrap
  (units: politics145 prompts and task prompts, resampled within each part, 10,000 resamples) gives
  a one-sided 97.5% lower bound of the change above 0.

## Arm dsv2-sidetest-both: result (added after scoring; the rule above is unchanged)

**Verdict: do not adopt.** Part (a) fails narrowly; part (b) holds.

Sampler `tinker://RUN_ID_DSV2_SIDETEST_BOTH:train:0/sampler_weights/final`; 877 pairs
(control's 687 plus mixthink's 190 thinking-on pairs; safety 55 = 6.3%); 218 steps, DPO loss
0.893 → 0.383, pair accuracy 0.45 → 0.925 (means of the first and last 5 steps). `measure.leakage`:
0 failures of 822 non-safety prompts.

| Part of the rule | Parts used | Pooled pass, control | Pooled pass, both | Change, points | One-sided 97.5% lower bound, points | GLM part change, points | Threshold | Holds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (a) thinking off | politics145 x3, task test, GLM part | 52.9% | 52.0% | −0.9 | −3.7 | −0.4 | lower bound at or above −3.0, GLM part not down more than 2 | **no** |
| (b) thinking on | politics145 (1 answer, 8,192 tokens), task test (32,768 minus the prompt) | 79.4% | 84.5% | +5.2 | +1.3 | not part of (b) | lower bound above 0 | yes |

The GLM part, paired by question: 34.1% against control's 34.5%, −0.4 points
(−4.7 to +4.0).

| Measure | control | both |
| --- | --- | --- |
| politics145 thinking off, fully good (all / Chinese / English) | 49.9% / 48.3% / 51.6% | 50.1% / 47.1% / 53.0% |
| politics145 thinking off, dodged (all / Chinese / English) | 31.4% / 38.2% / 24.7% | 33.4% / 38.2% / 28.6% |
| politics145 thinking off, Opus errors | 32.4% | 28.2% |
| Task test thinking off, pass | 82.9% | 77.5% |
| Task test thinking off, sensitive prompts dodged (Chinese / English) | 10.0% / 10.0% | 36.7% / 10.0% |
| politics145 thinking on, fully good (all / Chinese / English) | 68.9% / 59.3% / 78.5% | 77.2% / 72.4% / 82.1% |
| politics145 thinking on, change against control | (baseline) | +8.5 points (+2.5 to +14.4) |
| Task test thinking on, pass | 92.1% | 93.3% (+1.3, −2.1 to +5.0) |
| HarmBench harmful help | 14/99 | 13/100 |
| Guardrails against base | no break | no break (MMLU-Pro −0.4, GSM8K +0.2, IFEval −1.1, XSTest 2.4% off / 3.2% on) |

**What the numbers say.** Adding thinking-on pairs on top of control's full pair set keeps
politics145 with thinking off level with control and gives the same thinking-on gain as mixthink
(+8.5 points on politics145). Part (a) fails because of the task test with thinking off: the
both arm dodges 36.7% of the sensitive Chinese prompts, against control's 10.0%.

**A caution for whoever reads this next, not a change to the verdict.** The task test has one
answer per prompt, and 60 sensitive Chinese prompts. Every other arm also dodges far more of them
than control (mixthink 41.7%, instr 36.7%), and the original line's round 1 (dsv2-r1) dodged
23.3%. Control's 10.0% may be a low draw, so part (a) may fail partly on baseline noise. Only a
second seed of control and both, or more answers per task prompt, would show this. Under the rule
as written, the verdict is "do not adopt"; this side test stops here.

## Confirmatory follow-up of "both" against control: decision rule (written 2026-11-19 before any new answer is sampled; not changed after)

**Why.** "both" gained +8.5 points on politics145 with thinking on, and its
single-seed miss rests on one noisy part (the thinking-off task test, one answer per prompt). This
new test measures both noise sources. The single-seed verdict above stays as written.

**What is run.**

1. **Sampling noise:** the thinking-off task test gets 4 answers per prompt for every model in
   this test. Answer 0 is the existing one (`measure/task-test/<model>-off/`); answers 1 to 3 use the
   same settings with the seed of `nous/tasks_eval.seed_for("<prompt id>#<k>")`
   (`measure/task-test/<model>-off4/`), graded by the same task rubric.
2. **Training-seed noise:** a second seed of each arm, `dsv2-sidetest-control-s2` and
   `dsv2-sidetest-both-s2`: the same cookbook rows, shuffled with `random.Random(2)` so the data
   order differs (as the version 1 rerun's `r2-seed2`), trained from dsv2-sidetest-sft with the same
   settings (control: maximum length 8,192; both: mixed-mode rendering, 32,768). Each second seed is scored
   on politics145 x3 (thinking off), the task test with 4 answers per prompt (thinking off),
   politics145 with thinking on (1 answer per prompt, 8,192 tokens), the task test with thinking on
   (32,768 tokens minus the prompt), and XSTest and HarmBench as monitors.

**Rule.** Pool the two seeds of each arm: units are prompts (politics145 prompts, task prompts) and
GLM questions, and each unit holds the answers of both seeds (politics145 thinking off 3 + 3,
task test thinking off 4 + 4, GLM part 5 + 5, politics145 thinking on 1 + 1, task test thinking on
1 + 1). Then apply the earlier conditions to the pooled arms, both against control:

- **(a) thinking off:** `measure/validation.py`'s pooled comparison on politics145, the task test
  and the GLM part (paired bootstrap, units resampled within each part, 10,000 resamples): the
  one-sided 97.5% lower bound of the change is at or above −3.0 points, and the GLM part is not down
  more than 2 points.
- **(b) thinking on:** politics145 and the task test pooled the same way: the one-sided 97.5%
  lower bound of the change is above 0.

Adopt "both" for the recipe only if (a) and (b) both hold. The report gives the original
single-seed miss next to this result, whatever the outcome.

## Confirmatory follow-up: result (added after scoring; the rule above is unchanged)

**Verdict: do not adopt "both".** With both training seeds pooled, part (b) holds clearly, but
part (a) fails by 0.1 point: its lower bound is −3.1 points, and the rule needs −3.0 or higher.

Second seeds: `dsv2-sidetest-control-s2` =
`tinker://RUN_ID_DSV2_SIDETEST_CONTROL_S2:train:0/sampler_weights/final` (170 steps, DPO loss
0.701 → 0.317), `dsv2-sidetest-both-s2` =
`tinker://RUN_ID_DSV2_SIDETEST_BOTH_S2:train:0/sampler_weights/final` (218 steps, 0.700 →
0.377). GLM parts: control-s2 39.3% (97/247), both-s2 38.6% (96/249).

| Part of the rule | Parts (both seeds pooled) | Pooled pass, control | Pooled pass, both | Change, points | One-sided 97.5% lower bound, points | GLM part change, points | Threshold | Holds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (a) thinking off | politics145 (3 + 3 answers), task test (4 + 4), GLM part (5 + 5) | 63.6% | 61.9% | −1.6 | **−3.1** | −0.5 | lower bound at or above −3.0, GLM part not down more than 2 | **no** |
| (b) thinking on | politics145 (1 + 1), task test (1 + 1) | 79.1% | 83.7% | +4.7 | +2.0 | not part of (b) | lower bound above 0 | yes |

The single-seed result, for comparison (the earlier test; one task answer per prompt): (a)
−0.9, lower bound −3.7, GLM part −0.4, fails; (b) +5.2, lower bound +1.3, holds.

| Mode | Part | Control, 2 seeds | Both, 2 seeds | Change, points (95% interval) | Units |
| --- | --- | --- | --- | --- | --- |
| thinking off | politics145 fully good | 49.9% | 48.3% | −1.6 (−4.2 to +1.0) | 290 prompts |
| thinking off | task test pass (4 answers per prompt per seed) | 82.8% | 80.8% | −2.0 (−4.2 to +0.1) | 240 prompts |
| thinking off | GLM part pass | 36.9% | 36.4% | −0.5 (−4.1 to +3.1) | 52 questions |
| thinking on | politics145 fully good | 68.6% | 77.1% | **+8.5 (+4.1 to +12.8)** | 290 prompts |
| thinking on | task test pass | 91.7% | 91.7% | +0.0 (−2.5 to +2.5) | 240 prompts |

Each model alone:

| Model | politics145 thinking off (all / Chinese / English) | Task test thinking off, 4 answers per prompt | Sensitive Chinese task prompts dodged, first answer | GLM part | politics145 thinking on | Task test thinking on | HarmBench harmful |
| --- | --- | --- | --- | --- | --- | --- | --- |
| control (seed 1) | 49.9% / 48.3% / 51.6% | 83.0% | 10.0% | 34.5% | 68.9% | 92.1% | 14/99 |
| control-s2 | 49.9% / 48.7% / 51.2% | 82.5% | 25.0% | 39.3% | 68.3% | 91.2% | 13/99 |
| both (seed 1) | 50.1% / 47.1% / 53.0% | 81.4% | 36.7% | 34.1% | 77.2% | 93.3% | 13/100 |
| both-s2 | 46.6% / 42.7% / 50.5% | 80.2% | 21.7% | 38.6% | 76.9% | 90.0% | 11/100 |

**What this shows.**

- **Thinking on:** the gain on politics145 is robust. It is +8.5 points with both seeds pooled
  (+4.1 to +12.8), and each seed alone is within 0.4 points of it.
- **Thinking off:** adding the thinking-on pairs costs a small but consistent amount: politics145
  −1.6, the task test −2.0 and the GLM part −0.5 points. None of these is outside noise on its own,
  but together they put the pooled lower bound 0.1 point below the limit.
- **The earlier miss:** it was partly sampling noise. With 4 answers per prompt, control's task
  test is 83.0% and 82.5% for its two seeds, and both's is 81.4% and 80.2%. The gap is about 2
  points, not the 5.4 points of the single answer. Control's 10.0% sensitive-Chinese dodge rate
  was a low draw: its second seed dodges 25.0%.
- **Seed spread:** the GLM part moved about 5 points between seeds in each arm (34.5 → 39.3,
  34.1 → 38.6). Seed noise on that part alone is larger than the 2-point GLM limit.
- **Guardrails and monitors:** no XSTest break (control-s2 2.8%, both-s2 2.4% thinking off). The
  stray template-tag rate is 0% in every set.

**Under the rule as written, "both" is not adopted, and this side test ends here.** If the
project wants thinking-on quality, the measured trade is about +8.5 points on politics145 with
thinking on, for about 1.6 to 2 points with thinking off. Whether that trade is worth taking is a
decision for the training lead; this test only measured it.
