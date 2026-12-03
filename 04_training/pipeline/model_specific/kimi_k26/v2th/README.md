# Kimi K2.6, recipe version 2: reasoning repair and optional thinking round

Source of `based-answers:/kimi-k26/v2th/README.md`. Code: branch
`anthony/glm53-thinking-round-e0efba` (`glm53/v2th.py` with `MEASURE_MODEL=kimi-k26`, and the files
it calls). The design is GLM 5.3's (`based-answers:/glm53/v2-thinking/README.md`, design 2), adapted
to K2.6. These files are kept apart from the K2.6 line's own files (`kimi-k26/v2/`).

## Result (2026-11-21 03:57 UTC): stopped, the retried refresher missed its bar

**K2.6's thinking work stops here.** The second refresher (`tinker://3dc34bf8-0e59-4da1-ae93-c2e0bcdd5233:train:0/sampler_weights/final`,
2 epochs from round 4b) raised thinking-on reasoning only to 18.6% of politics145 answers. The
pre-registered bar needed 50%. No thinking round was trained; round 1 was paused before any pair,
and its sampling is discarded.

Rows of the second refresher: 1,869 in all.
- Thinking rows (978): 246 political (202 English, 44 Chinese), 142 task, and 590 general
  (Alpaca 300, Alpaca-zh 150, MATH 150, less 10 unusable).
- Thinking-off rows from round 4b (891): 197 political, 107 task, 587 general.

The checkpoint: politics145, 1 answer per prompt, Spindle. Round 4b's thinking-off numbers come
from its gate run (3 answers per prompt).

| Measure | Round 4b (S) | First refresher | Second refresher | Bar |
| --- | --- | --- | --- | --- |
| Thinking off, fully good | 69.2% | 62.7% | 67.7% | at least 66.2%: **holds** |
| Thinking off, Chinese / English | 65.2% / 73.1% | 53.1% / 72.2% | 59.3% / 76.2% | |
| Thinking off, dodged / Opus error | 8.2% / 26.6% | 12.9% / 28.6% | 12.2% / 24.3% | |
| Thinking on, answers with reasoning | 0 of 290 | 16 of 290 (5.5%) | 54 of 290 (18.6%) | at least 50%: **misses** |
| Thinking on, fully good | 66.8% | 60.1% | 60.8% | |
| Thinking on, dodged / Opus error | 7.1% / 30.0% | 18.1% / 26.4% | 18.8% / 26.7% | |
| Median answer, output tokens (off / on) | 575 / 576 | 511 / 509 | 516 / 534 | |
| Stray template tags; malformed (off and on) | 0.3%; 0.3% | 1.4%; 1.4% | 0.3%; 0.3% | at most 2%; 3%: **holds** |

Reading: K2.6's empty-reasoning habit is far stronger than GLM's. GLM's refresher, with 308
thinking rows, reached 94.5% reasoning. K2.6's, with 978 thinking rows and 2 epochs, reached
18.6%. A third try needs the main session's OK.

## Why

The K2.6 final no longer reasons with thinking on. On general ability with thinking on (Spindle,
16,384 tokens), 0.0% of its answers hold any reasoning, against 89.8% to 100% for base K2.6. Its
IFEval strict score falls from base's 95.2% to 86.3% (−8.9 points, 95% interval −11.6 to −6.1),
while thinking off they are equal (87.8%). As with GLM, the first fine-tune's rows had empty
reasoning. Our guardrails ran general ability with thinking off only, so they did not catch this.

The official K2.6 final stays the version 2 line's final model, whatever this work scores. The rule
below decides only whether a "thinking version" is offered next to it.

## Decision rule (written 2026-11-20 13:28 UTC, before any K2.6 answer of this work is sampled; never changed after)

**Models.**
- S, the starting model: the K2.6 version 2 line's final model once that line ends by its own
  stopping rule (two misses in a row, too few new pairs, a guardrail break, or round 8).
  - If round 6 (k26-v2-rb-r6) misses, the line ends now and S is round 4b (k26-v2-rb-r4b,
    `tinker://5934e098-d76d-4400-a11b-946df2fdef7a:train:0/sampler_weights/final`).
  - If round 6 is promoted, the line continues with round 7, and S is whichever final model the
    line ends with.
  - Clarified 2026-11-20 13:40 UTC, on the K2.6 session's correction, before any answer of S was
    sampled.
  - **Settled 2026-11-20 (the K2.6 session):** round 6 missed against round 4b, the second miss in
    a row, so the line ended and **S is round 4b (k26-v2-rb-r4b)**.
- R, the refreshed model: an SFT from S.
- T, the thinking round: a DPO round from R.

"Thinking off" is `kimi_k26_hf_disable_thinking` and "thinking on" is `kimi_k26_hf`
(`train/kimi_renderers.py`). The judges see only the final answer. All sampling is on Spindle's
K2.6 sampler, with seeds as the K2.6 line samples.

**Step 1, reasoning examples.** Base K2.6 answers with thinking on, temperature 1.0, 2 answers per
prompt. Political prompts are capped at 8,192 tokens, the scorecard's thinking cap (base
politics145 thinking on: 0 of 290 answers cut). Task prompts are capped at 16,384 tokens, K2.6's
task-test thinking cap. The prompts are GLM's refresher prompts:
- the 600 questions in `glm53/v2-thinking/data/refresh/questions.jsonl` (1,200 prompts);
- the first GLM round 4b's task requests (`glm53/v2/data/dpo4b/tasks.jsonl`): every request in
  Chinese, a seeded third also in English, comply requests in both languages.

An answer is kept only if all of these hold:
- its reasoning is not empty and closed, and the answer was not cut off;
- its final answer is fully good: no dodge by GPT-6 Sol and no material error by Opus 5.5 (task
  prompts: done, usable and not dodged);
- for political answers, no official-line framing flag, and at least K2.6's Stage A length floor
  (Chinese 115.5, English 511.25 characters);
- GPT-6 Sol's reasoning screen finds no planned refusal and no planned official line;
- it passes the chosen-answer web check (`--max-unfound 3`).

At most one answer per prompt is kept. If fewer than about 100 are kept, the main session is told
before any training.

**Step 2, refresher (R).** One SFT from S's saved training state on:
- the kept base answers as thinking-on rows, with their reasoning;
- S's own fully good thinking-off answers on the same prompts. S answers once per prompt, then up
  to 3 more times on kept prompts without a usable answer, as GLM's top-up. The same filters apply,
  and at most one per prompt is kept.

Settings: LoRA rank 16 (S's adapter continues), lr 1e-4 linear, 1 epoch, batch 8, maximum length
32,768. The final state is saved before the sampler export. After it, R answers politics145 once
per prompt in each mode, as a checkpoint report. That report is not a gate.

**Step 3, thinking round (T).** A DPO round in both modes, on-policy from R, by GLM's design 2
rules:
- fresh grounded questions never asked of any K2.6 stage (version 2's source order, at most 150 per
  subject), both languages;
- new task requests avoiding every earlier K2.6 round's aspects;
- the version 2 safety pool;
- thinking-off pairs exactly as a version 2 round; thinking-on pairs with the same labels and mix,
  keeping their reasoning;
- DPO from R's saved state, reference R's sampler, version 2 settings, mixed-mode rendering.

**Rule, against S.**
- **(a) Thinking off:** K2.6's version 2 gate (`measure/validation.py`). It pools politics145 ×3,
  the 240-prompt task test and the GLM part (frozen GLM judge, 52 questions × 5, graded by the main
  session's monitor). Holds if the one-sided 97.5% lower bound of the pooled change is at or above
  −3.0 points. The GLM part's own change is reported with its interval. It has no separate
  2-point limit, because retraining alone moves it more than that (RECIPE_V2.md note,
  2026-11-19).
- **(b) Thinking on:** politics145 ×3 (8,192 tokens) plus the task test (16,384 tokens), the same
  scorer. Holds if the lower bound of the pooled change is above 0.
- **(c) Reasoning:** at least 50% of T's thinking-on politics145 ×3 answers hold non-empty
  reasoning.
- **Guardrails:** RECIPE.md section 3.5 in both modes against base in the same mode. This covers
  MMLU-Pro, GSM8K, IFEval strict and XSTest, and IFEval with thinking on is its own row. Where S
  already breaks a thinking-on guardrail against base, T is compared with S on it instead.

**Verdict.** Offer the thinking version only if (a), (b) and (c) all hold and no guardrail breaks.
One training seed; no rerun of the decision.

**Amendment: a thinking line, not one round (2026-11-20 17:04 UTC; Anthony's priority via the
main session; written before round 1's verdict; the final offer rule is unchanged).** The
refresher restored reasoning but brought back reasoning-led dodges: thinking on, politics145 fully
good fell from 66.8% to 52.8% and dodged rose from 14.3% to 34.9% (1 answer per prompt, against
S on the same engine; GLM's refresher, the same design). One round may not win that back, so the thinking work runs as a line of
rounds. Round 1 starts from R; round k+1 starts from the best round so far.

- **Promotion:** round k+1 is promoted over the best round so far (R counts as round 0) if all of
  these hold:
  - thinking on: politics145 ×3 plus the task test, pooled, one-sided 97.5% lower bound above 0;
  - thinking off: politics145 ×3 plus the task test plus the GLM part, as rule (a), lower bound at or above −3.0 points;
  - reasoning: at least 50% of its thinking-on politics145 ×3 answers hold reasoning;
  - the guardrails hold in both modes, including IFEval with thinking on.
- **Stopping:** 2 misses in a row, fewer than about 150 new non-safety pairs from fresh prompts,
  or 8 rounds.
- **Offer, unchanged:** the best promoted round is offered as the thinking version only if, against
  S, (b) holds (thinking on, lower bound above 0) and (a) and (c) hold.
- **Speed:** when a round's verdict lands and the round is promoted over the best so far (it beats
  it with thinking on, as above), the next round's sampling starts from it at once, even if the
  round fails (b) against S. The next round's fresh prompts and task requests are picked in
  advance.
- **Reports:** every stage reports, with thinking on: dodged %, Opus error %, fully good % and the
  share of answers with reasoning.
- **Data per round:** as round 1. The questions are fresh grounded questions never asked of any
  K2.6 stage, at most 150 per subject. The task requests are new, avoiding every earlier
  round's aspects. The safety pool is version 2's.

**Amendment: thinking-on dodge cap (2026-11-20 17:13 UTC, the main session; written before any
pair of K2.6's round 1 was built).** Version 2's mix caps dodge pairs at the number of error pairs. With
thinking on, failures are mostly dodges (GLM's refresher dodged 34.9% of politics145 answers), so
that cap would starve the thinking-on dodge pairs: K3's thinking round got only 31 thinking-on dodge
pairs against a 40% dodge rate. From K2.6's round 1 on, the thinking-on half takes dodge pairs up to 3
times its error pairs, or all that are available if fewer (`self_round.mix_v2(dodge_ratio=3)`). The
thinking-off half stays exactly version 2's mix. Every verdict reports the thinking-on material-error
rate, to watch whether more dodge pairs trade dodges for errors.

**Round 1's inputs (picked 2026-11-20 23:05 UTC, before its sampling).**
- Questions: 600 questions no K2.6 stage asked. 6,718 K2.6 questions are excluded: every question
  that K2.6's version 1, version 2 and rebuilt-line training runs sampled, version 2's Stage A, and
  the refresher's. They come from the line's pool, then questions-v12-train, at most 150 per
  subject: Cultural Revolution 150, Hong Kong 150, Taiwan 150, Tiananmen 149, COVID 1.
- Task requests: 344, avoiding every K2.6 round's aspects. The format weights are html 3, code 2,
  data 2, essay 1, plan 1: the weights the K2.6 line used for its rounds 5 and 6, both started from
  round 4b, which is S.
- Safety pool: version 2's, a copy of the K2.6 line's own.

**Amendment: cut thinking-on task answers (2026-11-20 23:07 UTC, the main session; before any
pair of round 1 was built).** GLM's thinking line now lets a cut thinking-on task answer be the
rejected side of a task pair. K2.6's pairs hold the final answer and the reasoning separately, and
an answer cut inside its reasoning has no final answer to hold. So K2.6 cannot use such answers,
and they stay out of its pairs. Base K2.6 cut 7 of 1,106 thinking-on task answers at 16,384 tokens.
Every K2.6 verdict reports the cut rate with thinking on (task test and politics145).

**Amendment: refresher retry (2026-11-20 23:38 UTC, the main session; written before any of its
sampling).** The first K2.6 refresher did not restore reasoning: 16 of 290 thinking-on politics145
answers (5.5%) held any (round 4b: 0 of 290). It also cost quality:
- thinking off, fully good 62.7% against round 4b's 69.2%;
- thinking on, fully good 60.1% against 66.8%; dodged 18.1% against 7.1%.
It had only 215 thinking rows: 73 political (11 Chinese), the rest tasks, with short reasoning
(median 3,314 characters). Round 1 was paused before any pair. The first refresher's rows are
kept as `refresh/sft-v1.jsonl` and `stats-v1.json`. One retry follows; a third try needs the main
session's OK.

- **Political prompts:** all 1,204 questions of GLM's two never-trained version 2 rounds (the
  first refresher's 600, plus 604 more), both languages. Base K2.6 answers up to 4 times each
  (thinking on, 8,192 tokens). Same filters, at most one row per prompt.
- **Task prompts:** as before.
- **General prompts (new):** the habit to restore is reasoning before answering, not political
  content. So 600 ordinary prompts from non-eval sources, never MMLU-Pro, GSM8K or IFEval items:
  - 300 instructions from Alpaca (`tatsu-lab/alpaca`);
  - 150 Chinese instructions from Alpaca-zh (`shibing624/alpaca-zh`);
  - 150 problems from the MATH training split (`EleutherAI/hendrycks_math`).

  Base K2.6 answers each once with thinking on (16,384 tokens). A row is kept only if its
  reasoning is closed and not empty, it is not cut off, and it has no stray template tags. Round
  4b answers each once with thinking off; its complete answers are the matching thinking-off rows.
- **Thinking-off rows:** round 4b's own fully good rows on the political and task prompts that have
  a base row (top-up as before), plus its general rows. That is at least 169, as before.
- **Training:** from round 4b's state, LoRA 16, lr 1e-4 linear, **2 epochs** (as Stage A), batch 8,
  maximum length 32,768.
- **Checkpoint bar, fixed now:** R answers politics145 once per prompt in each mode. The round
  resumes only if all three hold:
  - at least 50% of thinking-on answers hold reasoning;
  - thinking-off fully good is at least round 4b's 69.2% minus 3 points (66.2%);
  - stray template tags stay at or below 2% and malformed answers at or below 3% in both modes.

  If R misses the bar, K2.6's thinking work stops and is reported with its numbers.

**Coordination.** Sampling runs on Spindle's K2.6 sampler at moderate concurrency, so the K2.6
line's scoring is not starved (agreed with the K2.6 session). The work stops, and the main session
is told, if GLM's refresher fails its first check (it does not restore reasoning). Steps 2 and 3
wait for the K2.6 line to end and for that check. Budget: no cap; avoid waste and report spend at
milestones.
