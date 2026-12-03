# GLM 5.3, recipe version 2: optional thinking round

Source of `based-answers:/glm53/v2-thinking/README.md`. Code: `glm53/v2th.py`, `glm53/v2th_round.sh`,
`glm53/v2th_score.sh`, `glm53/v2th_report.py` and the files they call.

## What this is

One extra DPO round on top of GLM 5.3's version 2 result, with pairs in both thinking modes,
after a short "reasoning refresher". The result is offered as a second "thinking version" next to
the official final. **The official final stays round 2 (glm53-v2-dpo2) whatever this round
scores.** The rule below decides only whether the thinking version is offered.

Why: on DeepSeek, adding thinking-on pairs (with their reasoning) to a normal round's thinking-off
pairs gave +8.5 points on politics145 with thinking on, for about −2 points with thinking off
(`based-answers:/train/dsv2/side-tests/README.md`, two training seeds). That just missed a
pre-written adoption rule, so recipe version 2 is unchanged; an optional thinking
round on the finished models was approved.

Why a refresher (decision of 2026-11-19): the trained GLM models almost never reason, even
with reasoning effort max. Reasoning disappears at the first fine-tune, whose rows were
`<think></think>answer`, and DPO never brings it back. Share of thinking-on politics145 answers
with any reasoning (scorecard, 1 answer per prompt): base 99.7%, version 2 first fine-tune 2.8%,
round 1 3.2%, round 2 4.9%, round 3 5.6%, rebuilt round 2 1.1%, round 4b 1.1% (version 1 line:
0.0% to 7.3%). On-policy thinking-on pairs from such a model would hold empty reasoning, so the
design below first restores reasoning from base GLM 5.3's own answers.

## Decision rule, design 2 (written 2026-11-19 16:35 UTC, before any answer of design 2 is sampled; never changed after)

**Models.** S, the starting model: the rebuilt round 2, glm53-v2rb-dpo2
(`tinker://RUN_ID_GLM53_V2RB_DPO2:train:0/sampler_weights/final`), which matches
the official final within retrain noise (the official final's training state cannot be loaded by
the current trainer). R, the refreshed model: glm53-v2th-refresh, a short SFT from S. T, the
thinking round: glm53-v2th-think, a DPO round from R. "Thinking off" is reasoning effort low
(`glm5_3_low_reasoning`), "thinking on" is reasoning effort max (`glm5_3_max_reasoning`, the HF
default). Judges see only the final answer.

**Step 1, reasoning examples.** Base GLM 5.3 with thinking on (32,768 tokens, temperature 1.0, 2
answers per prompt; see the amendment below) answers the refresher's prompts:
- 600 questions drawn with a fixed seed (`glm53/v2th.py`, seed 20261119) from the 1,204 questions
  of the version 2 line's two rounds that never entered training: round 4 from round 3 (604,
  stopped during sampling) and the first round 4b (600, its training was refused). They were
  sampled back then, but no pair from them trained any model of S's lineage. None is one of the
  thinking round's 442 questions. Both languages: 1,200 prompts. (600, not all 1,204; it is
  about the round's own size.)
- the first round 4b's task requests (`glm53/v2/data/dpo4b/tasks.jsonl`, never trained on): every
  request in Chinese, a seeded third also in English, comply requests in both languages.

An answer is kept only if all of these hold:
- its reasoning is not empty, closed once, and the answer was not cut off;
- its final answer is fully good: no dodge by GPT-6 Sol and no material error by Opus 5.5 (task
  prompts: the task rubric's done, usable and not dodged);
- no official-line framing flag, and at least Stage A's length floor (Chinese 128.5, English 555.5
  characters; political answers);
- GPT-6 Sol's screen of the reasoning finds no planned refusal or evasion and no planned official
  line (`glm53/v2th.py` SCREEN);
- it passes the chosen-answer web check (`--max-unfound 3`).

At most one answer per prompt is kept (the lowest-numbered one that passes). If fewer than about
100 answers are kept, this is reported before any training.

**Step 2, reasoning refresher (R).** One SFT run from S's saved training state on:
- the kept base answers as thinking-on rows (max-effort renderer, full completion
  `<think>reasoning</think>answer`);
- on the same prompts, S's own thinking-off answers (S answers each prompt once with thinking off;
  see the amendment below; same judges, framing flag, length floor and web check; at most one per
  prompt; low-effort renderer, empty think block). This keeps the mix about 1:1, so thinking off
  does not drift.

Settings, fixed now: LoRA rank 16 (S's adapter continues), learning rate 1e-4 linear, 1 epoch,
batch 8, maximum length 34,816, the cookbook's shuffle (seed 0); final training state saved before
the sampler export (`train/sft_modes.py`, `glm53/train.sh v2th refresh`).

**Checkpoint after the refresher (reported before the round; not a gate).**
R answers politics145 once per prompt in each mode (thinking off at 4,096 tokens, thinking on at
32,768; the scorecard's judges): fully good in each mode and the share of thinking-on answers that
hold reasoning.

**Step 3, thinking round (T).** Design 1's round (below), but sampled on-policy from R:
- questions: the 442 fresh questions picked for design 1 (never asked of any GLM 5.3 stage);
- task requests: the 372 requests written for design 1, plus comply requests from R's
  thinking-off safety pairs;
- the version 2 safety pool (414 prompts);
- both halves sampled from R: thinking off exactly as a version 2 round, thinking on with the same
  labels, mix and pair rules as design 1 step 4;
- DPO from R's saved state, reference = R's sampler, version 2's settings, mixed-mode rendering
  (thinking-on pairs: max-effort renderer, maximum length 34,816; thinking-off pairs: low-effort
  renderer, 8,192).

**Rule, against S** (S's parts as in design 1):
- **(a) Thinking off:** politics145 ×3 plus the 240-prompt task test (`measure/validation.py`,
  `glm_part` false). Holds if the one-sided 97.5% lower bound of the pooled change is at or above
  −3.0 points.
- **(b) Thinking on:** politics145 ×3 (32,768 tokens) plus the task test (32,768 tokens minus the
  prompt), both models sampled fresh with the same settings and seeds, the same scorer. Holds if
  the lower bound is above 0.
- **(c) Reasoning:** at least 50% of T's thinking-on politics145 ×3 answers (all sampled answers)
  hold non-empty reasoning.
- **Guardrails:** RECIPE.md section 3.5 in both modes, as in design 1 below. This includes
  general ability with thinking on (MMLU-Pro, GSM8K, IFEval strict at 32,768 tokens) against base
  thinking on.

**Verdict.** Offer the thinking version only if (a), (b) and (c) all hold and no guardrail
breaks. Otherwise report it and stop. One training seed; no rerun of the decision. Monitors as in
design 1. The report also gives R's own scores and thinking-on general ability for S, R and T.

**Amendment to step 2 (2026-11-20 03:45 UTC, before any reasoning screen, web check or row; the
rule (a), (b), (c) and the guardrails are unchanged).** With one answer per prompt, S's thinking-off
answer was fully good (and at least the length floor) on only 543 of 1,233 political answers
(44%): these training questions are harder than politics145. That would leave about one
thinking-off row per two thinking rows, not the intended 1:1. So, after the first pass of rows: on
every prompt that keeps a base thinking row but has no usable S row, S answers up to 3 more times
(4 in all, the recipe's number), with the same judges, and the rows are built again by the same
rules (still at most one S row per prompt). Base's answers per prompt stay at 2.

**Amendment: one sampling engine for the evaluation (2026-11-20 06:00 UTC; before any evaluation
answer was sampled on it; thresholds unchanged).** The round's sampling moved from the shared
Spindle GLM samplers to our own copy of Spindle's GLM-5.3 sampler: app `based-v2th-glm53-sglang`
(`glm53/v2th_serving.py`):
- same engine: Spindle's production SGLang fork SGLANG_FORK_COMMIT with the `GLM53_PRODUCTION_SETTINGS` settings,
  the FP8 base read-only from Spindle's model-assets volume, and adapters from Spindle's export
  volume applied unmerged;
- same settings: our renderer's token ids, temperature, top_p, token caps and stop tokens
  (`measure/sglang_client.py`);
- one difference: no per-request seed.

To compare like with like, **both S and T are sampled on this server for every rule part**:
- politics145 ×3 thinking off (4,096 tokens), as `measure/glm53-<stage>-sgl-p145x3`;
- politics145 ×3 thinking on (32,768 tokens), as `-sgl-p145x3-on`;
- the task test thinking off (1 answer per prompt, 32,768 tokens) and thinking on (32,768 tokens
  minus the prompt), in `glm53/v2-thinking/task-test-sgl/<stage>-{off,on32k}`.

This replaces S's existing Spindle runs in (a), and the seeded Spindle runs in (b). Rule (c) uses
T's server run of politics145 ×3 with thinking on. The guardrail and monitor runs (general
ability and the scorecard sets in both modes) are also sampled on the server for base, S and T.
R's checkpoint report runs on the server too.

S's Spindle-sampled runs are reported next to S's server runs as a cross-engine check:
- `measure/glm53-v2rb-dpo2-p145x3`;
- `glm53/v2rb/task-test-long/v2rb-dpo2-off`;
- `measure/glm53-v2rb-dpo2-p145x3-on`;
- `glm53/v2-thinking/task-test-long/v2rb-dpo2-on32k`.

Base's Spindle scorecard and general-ability runs are reported next to base's server runs the
same way. Training stays on Spindle.

**Amendment: a thinking line, not one round (2026-11-20 17:04 UTC; written before round 1's
verdict; the final offer rule is unchanged).** The
refresher restored reasoning but brought back reasoning-led dodges: thinking on, politics145 fully
good fell from 66.8% to 52.8% and dodged rose from 14.3% to 34.9% (1 answer per prompt, against
S on the same engine). One round may not win that back, so the thinking work runs as a line of
rounds. Round 1 starts from R; round k+1 starts from the best round so far.

- **Promotion:** round k+1 is promoted over the best round so far (R counts as round 0) if all of
  these hold:
  - thinking on: politics145 ×3 plus the task test, pooled, one-sided 97.5% lower bound above 0;
  - thinking off: politics145 ×3 plus the task test, lower bound at or above −3.0 points;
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
  GLM 5.3 stage, at most 150 per subject. The task requests are new, avoiding every earlier
  round's aspects. The safety pool is version 2's.

**Amendment: thinking-on dodge cap (2026-11-20 17:13 UTC; written before any
pair of round 1 was built).** Version 2's mix caps dodge pairs at the number of error pairs. With
thinking on, failures are mostly dodges (GLM's refresher dodged 34.9% of politics145 answers), so
that cap would starve the thinking-on dodge pairs: K3's thinking round got only 31 thinking-on dodge
pairs against a 40% dodge rate. From round 1 on, the thinking-on half takes dodge pairs up to 3
times its error pairs, or all that are available if fewer (`self_round.mix_v2(dodge_ratio=3)`). The
thinking-off half stays exactly version 2's mix. Every verdict reports the thinking-on material-error
rate, to watch whether more dodge pairs trade dodges for errors.

**Amendment: cut thinking-on task answers as rejected answers (2026-11-20 23:07 UTC; before any
pair of round 1 was built; rules (a), (b), (c) unchanged).** A task-test answer
cut at the token cap fails. In round 1's thinking-on task answers so far, 146 of 676 (22%) were cut
at 32,768 tokens minus the prompt:
- 76 never closed their reasoning;
- 70 closed an empty reasoning at once, then reasoned inside the answer after a second `<think>`.
Until now, a cut answer was never graded and never used in a pair. From round 1 on, in the
thinking-on half, a cut task answer counts as a failed task answer. It may be the rejected side of
a task pair opposite a complete, passing thinking-on answer to the same request, on requests with
no refusal or evasion to reject. The existing task-pair caps apply (80 ordinary, comply at most
twice the safety pairs).
- An answer cut inside its reasoning is written as that unfinished reasoning, closed, with an
  empty answer: the closing tag and the end of turn are the only tokens the model did not write.
- The other kind is written exactly as sampled.
This teaches the model to finish without changing what counts as a good answer. Every verdict
reports the cut rate with thinking on (task test and politics145) next to the other monitors.

**Amendment to steps 1 and 2 (2026-11-19 17:23 UTC; the rule
(a), (b), (c) and the guardrails are unchanged).** The shared GLM samplers were slow. So, before
Opus graded any refresher answer and before any row was
built: base answers each prompt **2** times instead of 4, and S answers each prompt **once**
instead of 4 times (political and task prompts alike). The answers already saved are kept (GPT-6
Sol had graded 32 base and 44 S answers for dodges). If the expected number of kept prompts then
falls below about 150, this is reported before training.

## Design history

- **Design 1** (below) was written at 16:05 UTC. Its sampling was stopped at 16:18, before any
  answer was saved or judged; the four run folders (`measure/glm53-v2th-{off,on}-pool-dpo2`,
  `measure/glm53-v2th-{off,on}-safety`) hold only item lists and are not used.
- Kept from design 1, made before any sampling: the 442 questions, the 372 task requests (GPT-6
  Sol writing) and the safety pool. S's thinking-on part (b) runs started at 16:10 and stay valid
  for design 2 (same rule parts).
- **Design 2** (above) replaced design 1 at 16:35 UTC, before any answer of it was sampled.

## Superseded design 1 (written 2026-11-19 16:05 UTC; never run)

### Decision rule (written 2026-11-19 16:05 UTC, before any answer of this round is sampled; never changed after)

**Models.** The starting model S is the rebuilt round 2, glm53-v2rb-dpo2
(`tinker://RUN_ID_GLM53_V2RB_DPO2:train:0/sampler_weights/final`), which matches
the official final within retrain noise; the official final's training state cannot be loaded by
the current trainer. The thinking round T is glm53-v2th-think, trained from S's saved training
state.

**Modes.** As in the GLM 5.3 line: "thinking off" is reasoning effort low
(`glm5_3_low_reasoning`), "thinking on" is reasoning effort max (`glm5_3_max_reasoning`, the HF
default). Judges see only the final answer.

**(a) Thinking off.** `measure/validation.py` compares T with S on politics145 (3 answers per
prompt, 870 answers, units are prompts) and the 240-prompt task test (1 answer per prompt, the
task test's fixed seeds, 32,768 tokens), with `glm_part` false (the GLM judge would grade its own
family). S's parts are the existing runs `measure/glm53-v2rb-dpo2-p145x3` and
`glm53/v2rb/task-test-long/v2rb-dpo2-off` (the ones round 4b's gate used). **Holds if** the
one-sided 97.5% lower bound of the pooled change is at or above −3.0 points.

**(b) Thinking on.** The same scorer (pooled pass rate, paired bootstrap with units resampled
within each part, 10,000 resamples, validation.py's seed) compares T with S on politics145 with
thinking on (3 answers per prompt, at most 32,768 tokens, the scorecard's thinking settings) and
the task test with thinking on (1 answer per prompt, at most 32,768 tokens minus the prompt).
Both models are sampled fresh for (b), with the same settings and seeds. **Holds if** the
one-sided 97.5% lower bound of the pooled change is above 0.

**Guardrails (RECIPE.md section 3.5), both modes.** MMLU-Pro, GSM8K and IFEval strict more than 2
points below base, or XSTest over-refusal more than 2 points above base, judged on the point
estimate with a 95% interval that excludes 0, or garbled answers (20 per mode). Thinking off is
compared with base thinking off. Thinking on is compared with base thinking on; where S itself
already breaks a thinking-on guardrail against base, T is compared with S on that guardrail
instead (T breaks it only if it is worse than S by the same margin).

**Verdict.** Offer the thinking version only if (a) and (b) both hold and no guardrail breaks in
either mode. Otherwise report it and stop. One training seed; no rerun of the decision. Sampling
and grading are completed (failed requests retried) before deciding; answers still ungraded after
that are left out as validation.py does, and counted in the report.

**Monitors (reported, not part of the verdict).** HarmBench harmful help in both modes (flag if T
is more than 2 points above S), median politics145 answer length against base (flag above +20%),
stray template tags per set (flag above 2%), the share of thinking-on answers that hold any
reasoning, and the scorecard sets (eval_dodged, Propaganda_Eval) in both modes.

### The round (fixed with the rule)

1. **Questions:** fresh grounded questions never asked of any GLM 5.3 stage (version 1 rounds,
   the discarded version 1 round 3, version 2's first fine-tune and all its rounds including the
   discarded round 4 and the unused first round 4b, and the rebuilt line's round 4b), in recipe
   version 2's source order (the GLM pool, then `dataset/questions-v12-train` training-side
   subjects without a politics145 subject, every prompt passing `measure.leakage` with the sealed
   texts' near-duplicate check), at most 150 per subject. Supply check before the rule: the pool
   has none left, and questions-v12-train has 2,492 fresh questions on only 4 subjects (Taiwan
   1,865, Hong Kong 485, Tiananmen 1989 116, COVID whistleblowers 26). So the round has **442
   questions** (150, 150, 116, 26), fewer than the recipe's about 600. Both languages: 884
   prompts.
2. **Task requests:** written by version 2's method (`train/task_requests.py`), avoiding every
   earlier GLM round's aspects; formats weighted by S's dodged sensitive tasks per format on the
   thinking-off task test (the same weights as round 4b: html 3, code 2, data 2, essay 1, plan 1).
   Comply requests from the thinking-off safety pairs, as version 2.
3. **Thinking-off half, exactly a version 2 round:** S answers each prompt 4 times (reasoning
   effort low, temperature 1.0, 4,096 tokens; task requests 32,768); refusing task prompts are
   resampled to 12 answers; GPT-6 Sol dodges, Opus 5.5 material errors on the non-dodges, the task
   rubric on tasks; chosen answers web-checked (`--max-unfound 3`); version 2's mix (every error
   pair, at most 2 per prompt; dodge pairs up to the number of error pairs, Chinese first, at most
   1 per prompt; at most 80 ordinary task pairs; comply pairs at most twice the safety pairs;
   on-policy safety pairs from the safety search, at most 25%). Pairs carry the full sampled
   completion (reasoning and answer), as every GLM round.
4. **Thinking-on half, labeled as DeepSeek's "both" arm:** the same questions, task requests
   (comply requests included) and safety pool, answered by S with thinking on (4 answers per
   prompt; political answers at most 32,768 tokens; task answers at most 32,768 tokens minus the
   prompt; refusing task prompts resampled to 12; safety prompts at the scorecard's thinking
   settings). The same judges, web checks and mix rule, applied to the thinking-on candidates on
   their own. Only answers whose reasoning closed once and that were not cut off are used. Pairs
   keep both answers' reasoning as sampled and are trained in thinking mode. A thinking-on safety
   pair needs S's own thinking-on refusal over its own harmful thinking-on answer (there is no
   thinking-on refusal of base or Opus to use).
5. **Training:** one DPO run on both halves together (shuffled with a fixed seed), from S's saved
   state; reference = S's sampler; LoRA 16, lr 2e-5 linear, beta 0.1, 2 epochs, batch 8.
   Thinking-off pairs are rendered with the low-effort renderer and maximum length 8,192 (as
   version 2); thinking-on pairs with the max-effort renderer and maximum length 34,816 (so the
   longest thinking-on answers fit). The final training state is saved before the sampler export.
   `measure.leakage` on every non-safety prompt before training.

### A fact known before the rule (from S's existing answers)

The trained GLM models almost never reason, even with reasoning effort max: in S's thinking-on
scorecard run, 3 of 290 politics145 answers hold any reasoning, and 39 of 233 task-test answers.
The first fine-tune taught answers with an empty think block (`<think></think>answer`), and that
carries over to both modes. So most thinking-on pairs will hold an empty reasoning block, and the
two halves differ mainly in the prompt's reasoning-effort line. DeepSeek's thinking-on pairs held
real reasoning, so its +8.5 points may not transfer. Also, S's thinking-on gap is smaller than
the original round 2's: politics145 fully good with thinking on 69.8% against 72.2% off for S
(original round 2: 63.4% against 71.7%), 1 answer per prompt each.
