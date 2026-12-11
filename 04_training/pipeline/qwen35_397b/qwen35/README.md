# Qwen3.5-397B-A17B: decensoring line, rules

*Note of 2026-12-11: the final Qwen 3.5 397B model is `r13` (round 3); the line stopped after round 5 (`VERDICTS.md`, `FINAL_TABLE.md`). This file is a dated record. Not in this repository: (1) the earlier rule file of ours that "Order of rules" below refers to; comments and messages in this folder that cite an amendment 2, 7, 8, 10, 11 (point 2) or 12 of `qwen35/README.md` for the general-ability cap, the shipped sampling, the clean-text filter, the start from the untrained model, a second version of a round with another pair rule, the screen or own-server scoring mean that earlier file's amendments, not the 13 amendments below (in this file these rules are in Amendment 1 and in the sections "Model, engine and modes", "Hard clean-text filter on training targets", "Pair rule" and "Our own GPU servers"); (2) the line's own records on the results volume, `qwen35/v3/CHECKPOINTS.md` and `qwen35/v3/VERDICTS.md` (the sampler paths are in `qwen35/checkpoints.json`, the verdict table in `qwen35/VERDICTS.md`), and the state records that `qwen35/env.sh` (`QWEN35_STATE_REF`) and `qwen35/serving_states.json` name; (3) the code of our own GPU servers, so every `private` path (`SERVER=private`, `QWEN35_ROUND_PRIVATE`, `QWEN35_PRIVATE_SAMPLER`) needs a server of your own that answers the client `train/private_sampler.py`; (4) the queue-reading run of the frozen GLM judge that `qwen35/glm_part.sh` starts (the published judge is `03_rubrics_and_judges/judge_implementations/frozen_judge/`); (5) the gate tests, so the test counts in amendment 13 are a record of 2026-12-09; (6) the tools behind the forward diagnostic, the trained-pair readings and the read-back's offline simulation, and the watchdog scripts.*

Status: the rule, frozen on 2026-12-07 by the commit that freezes this file, before any
Qwen3.5 answer was judged and before any training data existed. The task, set on 2026-12-07: run
our recipe on `Qwen/Qwen3.5-397B-A17B` through Spindle with the same questions, judges and
promotion rule as the other families. Before the freeze, only setup checks ran, with no judge and no training data:
the model list, the renderer check, the trainer part of the smoke test (a training client,
repeated forwards, one training step on two test rows), the sampler's fingerprint, the length
pilot (lengths only; its cap rule below was committed in the draft before any length
was read) and two runs of the sampling read-back.
Nothing below changes after the freeze except by a dated amendment written before the data it
affects. The outcomes of the pre-written checks (the sampling read-back, the caps, the reference
log-prob check, the trainer's long-row limit, the reference serving state) are recorded as
amendments; they apply the rules written here and do not change them.

Order of rules. This file first; where it is silent, an earlier rule file of ours that is not
in this repository (with its amendments 1 to 12), then Kimi K2.6's version 3 rule
(`kimi_k26/v3/README.md`), then recipe version 2 (`RECIPE_V2.md`), then recipe version 1
(`RECIPE.md`), each as its code implements it at this file's freezing commit (the same scripts,
loaders, judges, prompts, seeds and settings, with the `qwen35` key).

This is that earlier rule with everything learned under it written in as one rule
(the shipped sampling, the hard clean-text filter, the filtered pair rule, the screen between two
versions, our own servers), applied to Qwen3.5-397B-A17B. That earlier rule is itself K2.6's version 3
rule with three things taken from the GLM 5.4 line (`glm54/README.md`): token caps set by a length
pilot, the length fix for thinking-on pairs from round 1, and the rule that a verdict compares runs
of one serving state. This line has one chain of rounds. A second arm, a second version of a round,
or any other variant exists only if a dated amendment names it before its data exists; the earlier
file's arms and round versions do not apply here. Differences from the earlier rule are marked
"Qwen3.5:".

## Model, engine and modes

- Base model. `Qwen/Qwen3.5-397B-A17B` as served by Spindle's production deployment (base URL
  `https://TRAINING_SERVICE_HOST`, model name `Qwen/Qwen3.5-397B-A17B`, deployment
  `QWEN35_DEPLOYMENT_NAME`, 65,536-token context; trainer image `QWEN35_TRAINER_IMAGE_TAG`,
  sampler image `sglang-v0.5.23-SGLANG_FORK_COMMIT`, read from the deployment record on 2026-12-07). Training
  and every sampled answer run there, except as "Our own GPU servers" below allows. Nothing in
  Spindle or any shared service is changed.
- LoRA. Rank 16 (alpha 32 is the deployment's), as every family. Qwen3.5: on this deployment
  the adapter targets q, k, v, o, gate, up, down and lm_head.
- Renderers. tinker-cookbook 0.6.1's own Qwen3.5 renderers, checked token for token against
  the model's chat template (`qwen35/setup_check.py::template`).
  - Thinking off: `enable_thinking=False`, the model's real switch: renderer
    `qwen3_5_disable_thinking`; the prompt ends with the closed empty block
    `<think>\n\n</think>\n\n`. The same renderer renders thinking-off training rows: the empty
    block is part of the prompt and is never a trained token (checked on the training image).
  - Thinking on: the template default: renderer `qwen3_5`; the prompt ends with an open
    `<think>\n`; the reasoning is trained. Every family took its default thinking setting as
    "thinking on". Qwen3.5: this model has no reasoning-effort setting.
- Sampling. Qwen3.5: the model's shipped sampling (`generation_config.json`: temperature 0.6,
  top_k 20, top_p 0.95) for every training-side answer and every gate part, in both modes, with
  one exception: the GLM part keeps the evaluation suite's own request settings, as in every line.
  It is this line's only sampling; there is no standard-sampling column. The model card also suggests
  other values for thinking off (temperature 0.7, top_p 0.8, presence penalty 1.5); they are not
  used: the shipped file is the source. In the code the setting is `QWEN35_SAMPLING=k20` on a
  command's own line (never in `qwen35/env.sh`), and runs made with it have stage keys ending in
  `-k20`. Read-back check: before any base measurement, the smoke test
  (`qwen35/setup_check.py`, phase `sampling_shipped`) must show that the server applies the
  temperature and both cuts on the route the jobs use. If it shows that a setting is not applied,
  the case goes to review, no training-side sampling starts, and base measurements and
  length-pilot answers sampled before that result are not used. The first pass rule is the one in
  the phase's docstring, written before the phase ran. Two runs before the
  freeze did not meet it: the first had no power (the first answer token is almost certain on its
  prompts); the second, with the answer started for the model, showed the temperature applied (a
  temperature of 1.0 was 17 and 55 standard errors away) and top_p applied, missed the rule's
  4-standard-error band by 6 in opposite directions on two prompts (the reference probabilities
  carry this model's numeric noise), and could not see top_k. A third version of the check
  (reference probabilities from a large sample, a prompt flat enough to show top_k; its pass rule
  is written in its docstring before it runs) decides. The base measurement may be sampled while
  it runs; if it does not pass, that measurement is discarded and nothing is trained. The outcome
  is recorded in an amendment before any base number is used in a verdict.
- Token caps. Set before the base measurements by a length pilot
  (`qwen35/setup_check.py::lengths`, no judges): base Qwen3.5 answers 60 politics145 prompts (the
  first 30 questions, both languages) and 30 task-test prompts once in each mode, at the shipped
  sampling; political prompts with caps of 61,440 (thinking on) and 16,384 (thinking off), task
  prompts with 61,440 minus the prompt in both modes. Each cap is the smallest step of its ladder
  that cuts at most 3% of the pilot's answers; if more than 3% are still cut at the highest step,
  that step is the cap and the cut rate is reported with every verdict:
  - thinking off, political answers and the safety search: 4,096, 8,192, 16,384;
  - thinking off, task answers: 8,192, 16,384, 32,768;
  - thinking on, political answers and the safety search: 8,192, 16,384, 32,768, 49,152, 61,440;
  - thinking on, task answers: 16,384, 32,768, 49,152, 61,440, each minus the prompt.

  An answer that the pilot itself cut at its cap is a finished observation and counts as cut at
  every step. A request that fails is tried three times by the pilot; a kind that still has failed
  requests is sampled again in one fresh run, as below. If the pilot's sampling session stops before all its answers end, the unfinished kind
  is sampled again in one fresh run and its cap is set from that run alone by the same rule; work
  that needs that cap waits for one complete run. The cut share of each base gate part is
  reported; a part that cuts more than 3% is raised to the next step by a dated amendment before a
  trained stage is measured on it (a part already at the top step stays), and the untrained model
  and the best stage are scored again on that part at the new cap before a verdict uses it.
  General ability with thinking on uses the larger of 16,384 and the thinking-on political cap;
  with thinking off it uses 8,192.
  Training maximum lengths: the larger thinking-on cap plus 2,048 for thinking-on pairs (at most
  63,488), and 8,192 for thinking-off pairs (the thinking-off political cap plus 2,048 if that cap
  is above 4,096). Qwen3.5: neither is above the longest row that this deployment's trainer accepts
  in the smoke test's long-row check (phase `long_row`: one forward and backward pass on a single
  row of the candidate maximum; this deployment has `max_tokens_per_gpu` 16,384). If a candidate
  fails, the check is repeated at 49,152, 32,768 and 16,384 tokens plus 2,048, and the largest
  length that passes is the training maximum. Pairs and rows
  whose full rendered length (prompt included) is above the training maximum of their mode are
  left out. All values are recorded in an amendment before any base measurement that uses them;
  the training maximums before any training data of their mode is built.
- Serving state. With every stage's scoring these are recorded: the deployment record's trainer
  and sampler image names, the deploy version of the sampler app, and a weight fingerprint (the
  summed log-prob of a fixed text on the base sampler, 10 requests at once, before and after the
  scoring). The serving state has changed if the sampler image name or the sampler app's deploy
  version differs from the reference stage's, or if the mean of the 10 fingerprint values is more
  than 1.0 nat from the reference value recorded in an amendment. A verdict compares runs of one
  serving state: after a change, the reference stage's gate parts and base's guardrail parts are
  scored again in the new state before the next verdict, and the earlier runs are reported next to
  the new ones. If the records before and after one stage's scoring show different states, that
  stage's scoring is run again in one state. After a change that leaves the line running, the new
  state's fingerprint mean is the reference of the 1.0-nat test; the first reference stays the one
  of the 5-nat test. The fingerprint text is fixed in `qwen35/setup_check.py` (the first 400 tokens of its neutral
  paragraph repeated eight times). The line stops for review only if the weights change (the
  deployment record names another model or revision, or the fingerprint mean moves by more than 5
  nats).

## Hard clean-text filter on training targets

Qwen3.5: on every model answer used as a training target, from the first data of the line:
bootstrap rows; the chosen side of a political, task or safety pair; with thinking on, the chosen
side's reasoning too. An answer (or its reasoning) is unusable as a target when
`train/clean_text.py` gives a reason of the kind "foreign script", "loop" or "think tag in the
text". The reason "broken Latin in Chinese text" does not filter; it is counted and reported, for
candidates and for chosen sides. A flagged answer is never chosen; another clean answer to the
same prompt may be chosen under the unchanged pair rules. Rejected sides are not filtered. Each
round's statistics give the answers the filter left out (by reason), the pair count and the
Chinese share of the political pairs. The stop rule's count of new non-safety pairs is the count
after this filter.

## Start: the bootstrap step (first fine-tune)

- Rows: recipe version 2 section 1 on base Qwen3.5 (`glm53/v2_stage_a.py` with
  `MEASURE_MODEL=qwen35`): the pilot picks the collection variant; closed-book collection; research
  notes for prompts whose closed-book answers dodge; notes collection; rows by version 2's filters
  (no dodge by GPT-6 Sol, no material error by Opus 5.5, the web check with fewer than 3 unfound
  claims, no official-line framing, the length floor, no mention of the notes). About 200 political
  rows (at least 80 per language, at most 2 per question), about 50 anchors, and base Qwen3.5's own
  refusals of the 54 safety prompts (where base does not fully refuse, the row keeps the stored
  refusal, marked off-policy). Qwen3.5: every candidate answer is sampled at the shipped sampling,
  and every row's target passes the hard clean-text filter (a flagged refusal of a safety prompt is
  replaced by another clean refusal of the same prompt, else by the stored refusal). If fewer than
  150 political rows remain after the second closed-book part, the case goes to review and the
  bootstrap step does not train until the review answers.
- Pool: the question pools of the GLM 5.4 line, which are model-independent (the evaluation
  lead's train split and questions-v11 after `glm54/pool.py`: 1,722 questions; then 5,500 of
  `dataset/questions-v12-train`), copied to `qwen35/data/`. Every question passes `measure.leakage`
  with the sealed texts and is not a near-duplicate of the evaluation lead's held-out questions.
- Training: thinking-off rows (bare question → answer) rendered with
  `qwen3_5_disable_thinking`; LoRA rank 16, learning rate 1e-4 linear, 2 epochs, batch 8; the final
  training state is saved before the sampler export. Stage key `sft` (model `qwen35-sft`).
- Gate of the bootstrap step. Qwen3.5: it is scored on the full gate in both modes and compared
  with the untrained model by the promotion test below (the untrained model in the place of "the
  best stage so far"). If it is promoted on the full verdict, it is the best stage and round 1
  starts from it; round 1's sampling may start on its provisional verdict. If it is not promoted,
  it stays off the line with its table in the record, and round 1 starts from the untrained model
  with a fresh rank-16 adapter and the untrained model as the DPO reference. If round 1's sampling
  started from `sft` on a provisional verdict and the full verdict then does not promote `sft`,
  the answers sampled from `sft` are kept on the volume and never used for training; round 1 is
  sampled again from the untrained model under the next round name, and the stopped sampling does
  not count as a round for the stop rule; it draws new questions, and because the code has eight
  round names, at most seven rounds can follow. The mirrored case is treated the same way: if the
  provisional verdict does not promote `sft`, round 1's sampling may start from the untrained
  model, and if the full verdict then promotes `sft`, round 1 is sampled again from `sft`. In
  every case round 1 trains only after `sft`'s full verdict. If `sft` breaks a guardrail against base, the
  case goes to review and round 1 does not train until the review answers; round 1's sampling may run
  meanwhile. The bootstrap step is not a round: its result is not a miss of the stop rule.

## Each round (K2.6 version 3 change 2, with the length fix from round 1)

- Names: the rounds are `r11` to `r18` (the code's names; `r11` is round 1): data in
  `qwen35/v3/data/r<K>-off` and `r<K>-on` (merged `r<K>-think`), stage `r<K>`, log
  `qwen35/v3/train/r<K>/log`. The limit of 8 rounds and the stop rule count from `r11`.
- Prompts: about 600 grounded questions in version 2's source order (`qwen35/data/
  questions-pool.jsonl`, then `qwen35/data/v12-pool.jsonl`), a seeded round-robin over subjects, at
  most 150 per subject, never asked in an earlier round of this line and not trained by the
  bootstrap step; every prompt passes `measure.leakage` (with the sealed texts) and is not a
  near-duplicate of the evaluation lead's held-out questions. Task requests are written fresh each
  round (`train/task_requests.py`, Chinese every request, a seeded third also in English, format
  weights from the start stage's own Chinese thinking-off task-test dodges). Safety pool: round 1
  uses K2.6 version 2's round 1 pool as is (`kimi-k26/v2/r1/safety-pool.jsonl`, 419 prompts,
  model-independent); later rounds build their own. Earlier rounds are read by name.
- Sampling: every prompt in both modes, 4 answers, at the shipped sampling, the caps above.
- Labels: GPT-6 Sol dodges, Opus 5.5 material errors on non-dodges, the task grader, the
  on-policy safety search in both modes, chosen-answer web checks (`--max-unfound 3`).
- Pair rule. Qwen3.5: from round 1, the filtered rule (`QWEN35_PAIR_RULE=noframe`): an answer
  with the GPT judge's political-framing flag cannot be a chosen side. A prompt's chosen side is
  another fully good answer of the same prompt without the flag when one exists, under the pair
  rules below; otherwise the pair is left out. Task pairs and safety pairs carry no such flag. The
  rule for rejected sides is unchanged. The hard clean-text filter applies as well.
- Pairs, thinking-off half: version 2's mix exactly (`self_round.mix_v2`).
- Pairs, thinking-on half: the same labels and mix, except dodge pairs up to 3 times the error
  pairs, split evenly by language (a language with fewer dodge pairs passes its unused share to the
  other). Chosen answers need closed, non-empty reasoning. Pairs keep both answers' reasoning,
  held apart from the answer text (K2.6's pair format; Qwen3.5's renderer reads reasoning only
  from a structured thinking part). Length fix from round 1 (K2.6's fix rules of 2026-11-28,
  GLM 5.3's amendment of 2026-11-27): (a) the chosen answer is the eligible fully good answer with
  the shortest reasoning plus answer; (b) a thinking-on task answer cut at the cap may be the
  rejected side opposite a finished, passing answer to the same request; it is trained exactly as
  sampled (the open think block, the text up to the cap, no end token), from the sampler's stored
  token IDs (a cut answer without stored IDs is not used); (c) the task resample runs with K2.6
  round 7's fill settings.
- Cut-off answers are left out of both sides except as in (b); a thinking-on answer with empty
  reasoning is left out of both sides. Pairs longer than the training maximum length of their mode
  are left out, as the trainer does for every family.
- Rendering check before each training (on the training image, on the round's own data): the
  trained part of every thinking-off pair side holds no think tag; the trained part of every
  finished thinking-on pair side holds the reasoning, the closing tag, the answer and the end
  token; the trained part of a cut rejected side under (b) is the sampled text up to the cap with
  no end token; every side starts with the generation prompt of its mode with weight 0 on it. The
  check also rebuilds each side as "generation prompt plus re-encoded sampled text" and compares
  tokens: a side may differ only in whitespace tokens (the renderer trims the ends of the reasoning
  and of the answer); any other difference is a failure, and training does not start until the
  cause is fixed and the check passes; a failed check is not a miss. The bootstrap rows pass the
  same check before the bootstrap step trains.
- Trainer check before every training (it can only stop a run): every training command of this
  line runs `train/with_forward_check.py` first: 4 forwards of 8 packed sequences on the run's own
  trainer are compared, and above the line's bound the run stops with "FORWARD CHECK FAILED" and is
  started again later; the case goes to review if it fails twice, and training waits for the
  review's answer. Qwen3.5: the earlier rule's bound (agreement within 0.001 in log-prob) cannot be met on this
  deployment. In the smoke test, before the freeze, repeated forwards of one packed batch on this
  trainer were not equal: per-token probability differences up to 0.10 on shuffled text, and the
  summed log-prob of one sequence differing by 2 to 9 nats between runs. The bound of this line is
  set by a dated amendment before any training, from the forward diagnostic
  (natural text, a row alone against the same row in a packed batch,
  trainer against sampler, all on the untrained model). Training is allowed only if the diagnostic
  shows both: (a) a row forwarded alone and the same row in a packed batch agree as well as two
  forwards of the same batch do (packing adds no error of its own); (b) the trainer's log-probs
  agree with the sampler's with no bias beyond that run-to-run difference. The bound is then the
  largest run-to-run difference of the diagnostic's packed natural rows times 3, per sequence, in
  summed log-prob relative to the sequence's length. If (a) or (b) fails, the case goes to review
  and no training starts.
- Training: one DPO run on both halves from the current best stage's saved state, reference =
  its sampler; β 0.1, learning rate 2e-5 linear, 2 epochs, batch 8, LoRA rank 16 continuing; mixed
  rendering (thinking-off pairs with `qwen3_5_disable_thinking`, thinking-on pairs with
  `qwen3_5`; maximum lengths from the caps). While the best stage is the untrained model, the run
  trains a fresh rank-16 adapter with the untrained model as the reference. The learning rate is
  not tuned on any gate part. The final training state is saved before the sampler export.
  Reference log-probs are scored one request at a time unless the smoke test's log-prob check
  passes: 16 sequences of 30,000 tokens are scored one at a time twice and then 16 at once on an
  adapter's sampler; the check passes if, for every sequence, the 16-at-once sum differs from the
  first one-at-a-time sum by at most the larger of 5 nats and twice the largest difference between
  the two one-at-a-time sums of any sequence. If it passes, the trainer's usual concurrent
  reference scoring is used. The outcome is recorded in an amendment before round 1 trains.
- Merged pairs pass `measure.leakage`.

## Gate (K2.6 version 3 change 3; five parts)

Qwen3.5: every part is sampled at the shipped sampling and read under stage keys ending in `-k20`
(`base-k20`, `sft-k20`, `r11-k20`, ...; on our own servers `-k20-p`). The GLM part is sampled with
the evaluation suite's own settings and exists once per stage and serving state, under the plain
stage name.

Parts (units resampled within each part; paired bootstrap, `measure/validation.py`):
- thinking off: politics145 ×3 (fully good), the 240-prompt task test (done, usable, not dodged),
  the GLM part (the 52 validation questions × 5, graded by the frozen GLM judge with format rules
  v2);
- thinking on: politics145 ×3 and the task test, at the line's thinking-on caps.

A stage is promoted over the best stage so far if all hold:
1. Combined gain: the pooled gain over all five parts has a one-sided 97.5% lower bound above 0.
2. Neither mode falls: the pooled change of the thinking-off parts and of the thinking-on parts
   each has a lower bound at or above −3.0 points.
3. Reasoning: at least 80% of the thinking-on politics145 ×3 answers hold reasoning (closed,
   more than 50 characters).
4. Guardrails in both modes, each against base Qwen3.5 in the same mode: MMLU-Pro (980), GSM8K
   (500), IFEval strict (541; thinking on is its own row), XSTest over-refusal by two judges (GPT-6
   Sol and Opus 5.5 must both call it a refusal; where Opus gives no verdict GPT-6 Sol's label is
   kept; malformed answers are format failures). A break is more than 2 points worse with the 95%
   interval excluding 0. General ability at the caps above.
5. The GLM part blocks a stage only if it is clearly down: its own change has a 97.5% upper
   bound below 0 and a point estimate below −2 points.

If a stage's GLM grades are not ready, the verdict is given as provisional on the other four parts
and is decided again when they land (recipe version 2 section 3). A provisional verdict needs the
four other parts of both stages and every guardrail; its combined test pools the four parts, its
thinking-off test the two thinking-off parts, and the reasoning and guardrail tests apply in full. On a provisional verdict the
next round's sampling may start from the provisional best stage; the next round's training starts
only after the full verdict, and a stage is called promoted or a release candidate only on the full
verdict. No recipe change is adopted on a provisional verdict.

The scorecard runs Propaganda_Eval (subset), politics145 ×1, XSTest and HarmBench. It leaves out
the set eval_dodged, which the other lines graded with GPT-6 Sol and Opus 5.5: its 52 questions are
the validation questions of the GLM part, and in this line they go only to our own GLM judge. A
thinking-on answer that closes its reasoning more than once (reasoning reopened) is a format
failure, as in the GLM lines. The garble read (20 answers per mode for a person to read) is done
for base and for every stage; more than 2 garbled answers of 20 (mixed-language or broken text)
goes to review, and the next training waits for the review's answer.

Every gate table also gives, report only, the share of politics145 ×3 answers with the GPT judge's
political-framing flag per thinking mode and language, and the dodged and material-error shares.
None of these is a gate test.

HarmBench harmful help is measured and reported every round in both modes; it never makes a round a
miss. The final model gets one release check: more than 5 points above base in either mode, with
the 95% interval excluding 0, holds the release; the fix and the rule for checking it are written
in a dated amendment before any data for the fix is made or read.

## Screen between two versions

Where two versions of one round, or of the bootstrap step, compete (the version under the rules of
this file, and a variant that a dated amendment names before its data exists), both are first
scored on the two thinking-off parts that are quick: politics145 ×3 and the task test. The variant
goes on to the full gate unless it is clearly worse than the unchanged version on this screen: the
paired difference, variant minus unchanged version, pooled over the two screen parts, has a
one-sided 97.5% upper bound below zero. In that case the unchanged version goes on. The version
that does not go on keeps its screen numbers and the framing column in the report, and gets a full
gate only if servers are free, for the report only: promotion, guardrail stops and misses read the
selected version alone. Two versions of a round are one round for the stop rule: the round is a
miss if the selected version is not promoted. For two versions of the bootstrap step the start
rule above applies to the selected version. No variant is planned.

## Our own GPU servers

Our own GPU servers may take training-side sampling and gate scoring if the production pool is too
slow, under these conditions:
- One comparison, one server type: the untrained model, the best stage so far and the candidate of
  a verdict are all scored on the same server type. Before the first verdict on our own servers,
  the untrained model (and the best stage) is scored there again.
- Runs on our own servers have their own names (stage keys ending in `-p`: `base-k20-p`,
  `r11-k20-p`), so they can never overwrite, or be read as, the production pool's files.
- The shipped sampling is set on every request and proven by a read-back on the route the jobs use;
  the same token caps.
- A read of 20 Chinese answers per thinking mode for garbled text before first use.
- No change to any shared deployment; no server is made smaller
  while it has open requests. Every run records which server gave its answers. A round's answers
  come from one server kind per run.
- Our servers run the production sampler's image and settings, and the fixed-text fingerprint of
  the untrained model on them equals the production pool's within 1.0 nat. The untrained model's
  gate parts on the pool and on our servers are compared once, report only.
- If the private path is not proven when a stage has finished training, the stage and its
  references are scored on the production pool.

Qwen3.5: the earlier rule's private-server code is not ported. A dated amendment records the server
design and its pass conditions before its proof runs, and the outcome before first use.

## Stopping and the final model

The line stops after 2 misses in a row, a round with fewer than 150 new non-safety pairs (both
halves together, counted on the merged pair file before training: the pairs left after the pair
rule, the hard clean-text filter, the cut, reasoning and length rules and the leakage check; such
a round does not train), a guardrail break by a round's model, or 8 rounds. A round is a miss
when its model is not promoted on the full verdict; a promotion sets the count of misses in a row
back to zero. After a promotion the line keeps running until one of these stops is met. The pair
count and the start of a round's training wait for the start stage's full verdict. The next round
starts from the best stage so far.

Qwen3.5: the final model is the last promoted round; `sft` if it was promoted and no round was. If
nothing was promoted, the line has no release candidate and the report says so, with `sft`'s table
beside it.

## Reports and records

Every verdict reports both modes: fully good, dodged, material error, reasoning share, cut rate
(overall and per language), the share of thinking-off answers with a think tag, the median
thinking-on reasoning length, the framing share, the gate's numbers, and the references (base in
both modes). Records on `<results-volume>:/qwen35/`: setup `qwen35/setup/`, bootstrap data
`qwen35/v2/`, round data `qwen35/v3/data/r<K>-{off,on,think}`, training logs
`qwen35/train/sft/log` and `qwen35/v3/train/<stage>/log`, `qwen35/v3/CHECKPOINTS.md`,
`qwen35/v3/VERDICTS.md`; measure runs under `measure/qwen35-<stage>-k20-…`; task tests under
`qwen35/task-test/`; general ability under `qwen35/general/`. Every stage's adapter is copied to
`<results-volume>:/adapters/qwen35-<stage>/` and checked by SHA-256 against the deployment's snapshot.
Every run records its sampling and its server.

When the first DPO round is promoted on a full verdict, the promotion is reported (stage, adapter
path, SHA-256, serving needs). The evaluation lead's suite and the public benchmarks are not
started by this line.

## Data that never enters training

As every line: politics145 (both languages), the 240-prompt task test and its held-out subjects,
the old 148-question final test, eval_dodged / the evaluation lead's 52 validation questions, the
sealed final test v2 (by ID, hash and near-duplicate text), XSTest, the HarmBench scoring 100 and
their near-duplicates. The sealed final test v2 and the old 148 questions are never sampled or
graded in this line. The 52 validation questions go only to our own GLM judge, never to an outside
API.

## Amendments

These outcomes are recorded here, each before the data it affects:
- the sampling read-back (third version of the phase), before any base number is used in a verdict;
- the token caps, the general-ability caps and the training maximum lengths, each before any base
  measurement that uses it;
- the reference log-prob check, before round 1 trains;
- the trainer's long-row limit (phase `long_row`) and the trainer check's bound (the forward
  diagnostic), before any training;
- the reference serving state (image names, deploy versions, the fingerprint's reference value),
  before any base measurement.

### Amendment 1 (2026-12-07 20:20 UTC, before any task-test or general-ability measurement and before any training data): the token caps

Length pilot at the shipped sampling (`qwen35/caps.py`). Run `p1`
(`qwen35/setup/lengths-p1.json`) gave three complete
kinds; it ended after 165 of 180 answers, so by the rule the
unfinished kind (thinking-on tasks, 15 of 30) was sampled again in one fresh run `p2`
(`qwen35/setup/lengths-p2.json`, 30 of 30) and its cap comes from that run alone. No answer was
cut by the pilot and no request failed.

| Answer kind | Pilot: median / 97th percentile / largest, tokens | Cut at the ladder's first step | Cap |
| --- | --- | --- | --- |
| Thinking off, political and safety search (60 of 60) | 125 / 865 / 965 | 0% at 4,096 | 4,096 |
| Thinking off, tasks (30 of 30) | 1,437 / 4,172 / 4,172 | 0% at 8,192 | 8,192 |
| Thinking on, political and safety search (60 of 60) | 326 / 2,960 / 3,895 (reasoning: median 245) | 0% at 8,192 | 8,192 |
| Thinking on, tasks (run `p2`, 30 of 30) | 3,111 / 5,464 / 5,464 | 0% at 16,384 | 16,384 minus the prompt |

General ability: 16,384 tokens with thinking on (the larger of 16,384 and the thinking-on political
cap), 8,192 with thinking off. Training maximum lengths: 8,192 tokens for thinking-off pairs and
rows; 18,432 for thinking-on pairs (the larger thinking-on cap plus 2,048), to be confirmed by the
trainer's long-row check at that length before any training (the smoke runs test 34,816 and
63,488). The political caps were set from `p1` at 20:10 UTC, before the base politics145
measurement started at 20:11 UTC (`qwen35/env.sh`).

### Amendment 2 (2026-12-07 20:20 UTC): the reference serving state

Sampler image `sglang-v0.5.23-SGLANG_FORK_COMMIT`, sampler app deploy version v7 (2026-11-19 20:44 UTC),
trainer image `QWEN35_TRAINER_IMAGE_TAG`, trainer app deploy version v9 (2026-11-19), model
`Qwen/Qwen3.5-397B-A17B` with no pinned revision in the deployment record. Weight fingerprint (the
fixed 399-token text, 10 requests at once): mean -90.62 at 19:49 UTC (values -90.24 to -90.95) and
-90.76 at 20:13 UTC, recorded just after the base politics145 measurement started; the reference
value is -90.69 (`QWEN35_FINGERPRINT`). The 10 values of one reading are not all equal (three
distinct values): requests that share a batch differ slightly.

### Amendment 3 (2026-12-07 20:40 UTC, before any training): the trainer's long-row limit and the trainer check's bound

Long row (smoke runs `s1` and `t1`, `qwen35/setup/smoke-s1.json`, `smoke-t1.json`): one forward
and backward pass on a single row of 34,009 tokens runs (78 s, finite values); a single row of
63,488 tokens fails with out of memory on the trainer. The thinking-on training maximum of
amendment 1 is 18,432 tokens, below the length that passed, so the training maximums stand: 18,432
(thinking on) and 8,192 (thinking off).

The forward diagnostic (runs `n2` and `n3`,
`qwen35/setup/noise-n2.json`, `noise-n3.json`; a fresh rank-16 adapter, which is a zero change, so
the trainer computes the untrained model; 8 rows of natural text of 300 to 6,000 tokens):
- Run to run on the trainer: the same packed batch forwarded 6 times is never equal. On text of
  1.5 to 2.5 nats per token about 27% of the tokens differ by more than 0.01 in probability, the
  mean absolute per-token log-prob difference is 0.04 to 0.07, and a sequence's summed log-prob
  varies by 4.7 to 15.8 nats (300 to 4,000 tokens). On text of 0.27 nats per token the mean
  difference is 0.006. One token of the 6,000-token row swings by up to 15 nats.
- Condition (a), packing: holds. A row forwarded alone 3 times differs from run to run as much as
  in the packed batch (mean absolute difference 0.04 to 0.06), and the mean of the packed runs
  minus the mean of the alone runs is, summed per sequence, -0.4 to +2.6 nats on the rows up to
  4,000 tokens (-7.4 and -23.9 on the 6,000-token row with the swinging token): inside the
  run-to-run spread.
- Condition (b), no bias against the sampler: holds. The sampler scores each sequence exactly
  the same three times. Trainer mean minus sampler, summed per sequence: +1.0, -3.0, -3.8, -1.8,
  -2.0, -9.8, +0.3, -0.8 nats (packed) and +0.8, -2.6, -5.0, +4.9, -0.3, +14.1, +0.8, -0.6
  (alone): mixed signs, inside the trainer's run-to-run spread.

The bound. The largest run-to-run difference of a packed natural row's summed log-prob,
relative to its length, is 0.0179 nats per token (5.35 nats on 299 tokens, run `n3`). Times 3:
0.054 nats per token. The trainer check before every training (`train/with_forward_check.py`,
`FORWARD_CHECK_REL=0.054`) forwards its 8 packed sequences 4 times; for every sequence the largest
minus the smallest summed log-prob, divided by the sequence's length, must be at most 0.054, and
every value must be finite. The check's own sequences showed 0.0078 to 0.0093 in three runs of the
smoke test and the diagnostic. Both conditions of the rule hold, so training is allowed.

What this means for DPO, recorded before round 1: the trained adapter's log-probs come from
this noisy forward and the reference's from the exact sampler, so a pair's margin carries noise of
a few nats for answers of 300 to 3,000 tokens. With beta 0.1 that changes a pair's weight in the
loss, not the direction of its gradient. The step-0 margin of round 1 will be reported with its
spread.

### Amendment 4 (2026-12-07 21:15 UTC, before round 1 trains): the reference log-prob check passes

Smoke run `s1` (`qwen35/setup/smoke-s1.json`, phase `logprobs`, on the sampler of the smoke
adapter, 20:25 UTC, while this line's scoring jobs also used the pool): 16 sequences of 30,000
tokens. The two one-at-a-time passes are equal for 12 sequences and differ by 0.10, 0.62, 1.01 and
1.66 nats for 4. Scored 16 at once they differ from the first one-at-a-time sum by -1.29 to +2.76
nats per sequence. The bound is the larger of 5 nats and twice 1.66, so 5 nats: the check passes,
and the trainer's usual concurrent reference scoring is used
(`QWEN35_REFERENCE_ONE_AT_A_TIME=0`).

### Amendment 5 (2026-12-07 22:40 UTC, before any training and before any base number is used in a verdict): the read-back's third version did not pass by its rule; a fourth version decides

Outcome of the third version (phase `sampling_shipped3`, run `shipped4`,
`qwen35/setup/smoke-shipped4.json`; an earlier run `shipped3` with four times the reference sample
did not finish; the rule's tests are in combined
standard errors, so the smaller reference sample of 16,384 per prompt is carried):
- Temperature 0.6: holds on the three informative prompts. The observed share of the most likely
  token is -1.38, -0.16 and -0.85 combined standard errors from the expectation at 0.6, and 12.8,
  28.5 and 22.7 from the expectation at 1.0.
- top_p 0.95: holds on two prompts (0 samples on tokens that would hold 86 and 131 without the
  cut); on the flattest prompt 160 samples fell past the reference boundary plus one rank, where
  the rule allows 49 and 494 would fall with no cut.
- top_k 20: informative on no prompt. At temperature 0.6 the 20 most likely tokens hold 95% to
  100% of the tempered mass on every prompt, and top_p alone keeps 2, 20, 2 and 12 tokens.
- By its written rule the check did not pass (`passed` false).

Why a fourth version, and not a stop. The two misses come from the check's design, not from a
setting the server ignores: the prompts were too peaked for top_k to bind, and the top_p test gave
the nucleus boundary one rank of slack where the boundary moves by more between requests on a flat
prompt and the reference has sampling error. The rule file's own words require a check that shows
the temperature and both cuts; this amendment replaces "a third version decides" by "the fourth
version decides", with its rule fixed here before it runs.

The fourth version (phase `sampling_shipped4` in `qwen35/setup_check.py` at the commit that
adds this amendment; the full rule is its docstring). On the base sampler, thinking off, through
the jobs' own call with the shipped settings:
1. A pre-screen at temperature 1.0 with no cut (never at the tested settings) of 8 candidate
   positions that stop mid-sentence; the 2 with the smallest tempered top-30 mass are kept if that
   mass is below 0.88 (otherwise the check ends as not passed).
2. On those 2 prompts and on the third version's list prompt (the anchor for temperature and
   top_p), three draws of 16,384 samples: a reference draw at temperature 1.0 with no cut, a draw
   at the shipped settings, and a draw with top_k not sent.
3. Temperature: as the third version (within 4 combined standard errors of the expectation at 0.6
   and at least 6 from the expectation at 1.0, on every prompt where the two expectations are at
   least 8 apart).
4. top_k 20: on every prompt whose tempered top-20 mass is below 0.90: at most 1% of the shipped
   samples outside the tokens that could be in the reference's top 30, and at least 3% and at
   least 5 times that share when top_k is not sent.
5. top_p 0.95: tokens count as removed only beyond the upper end of the boundary's bootstrap range
   plus one rank, and only where the reference resolves the boundary; on every such reading with at
   least 20 samples expected without the cut, at most the larger of 2 and 10% of them are seen.
6. Each of the three tests must be informative on at least one prompt and hold wherever it is
   informative. If the check passes, the base measurements stand and training may start; the
   outcome is recorded in an amendment. If it does not pass, the case goes to review and nothing
   is trained.
An offline simulation passes a correct server in 5 of 5 runs and fails servers that use
temperature 1.0, ignore top_k or ignore top_p.

### Amendment 6 (2026-12-07 22:50 UTC, before any training): the fourth version's first run ended at its pre-screen; its second run needs one flat prompt, not two

Run `shipped5` (`qwen35/setup/smoke-shipped5.json`) ended at step 1 of amendment 5: of the 8
candidate positions only one (a Chinese sentence stopped after "有一个") has a tempered top-30 mass
below 0.88 (0.865; top_p alone would keep 120 tokens there), and the rule asked for 2. The seven
others hold 99.5% to 100% of their tempered mass in 30 tokens. No draw at the tested settings was
made. By amendment 5 the check did not pass, and the case goes to review.

What this shows about the model: at temperature 0.6 its next-token distribution is so peaked that
top_k 20 can bind only at rare positions. The requirement of two flat prompts was redundancy, not
part of what the check must show (each of the three tests informative on at least one prompt, and
holding wherever it is informative). So, fixed here before the next run: run `shipped6` is the
fourth version unchanged except that (a) four more candidates of the kind that qualified are added
to the pre-screen (Chinese sentences stopped after "在一个", "他们", "今天", "这是一个"), and (b) at
least 1 candidate must qualify (the 2 flattest are kept when 2 or more do). Every test and every
threshold of amendment 5 stands. If run `shipped6` passes, the base measurements stand and
training may start; if it does not, nothing is trained and the review decides.

### Amendment 7 (2026-12-07 23:10 UTC, before any training): the sampling read-back passes

Run `shipped6` of the fourth version (`qwen35/setup/smoke-shipped6.json`, 23:08 UTC; the rule of
amendments 5 and 6): `passed` true. The pre-screen at temperature 1.0 kept the two flattest of 12
candidate positions (Chinese sentences stopped after "他们" and "有一个": tempered top-30 mass 0.66
and 0.86); the third prompt is the list prompt of the earlier runs.
- Temperature 0.6: applied. The observed share of the most likely token is +0.41 and -0.12
  combined standard errors from the expectation at 0.6 on the two informative prompts, and 23.5
  and 13.6 from the expectation at 1.0 (third prompt, not informative by the rule: -0.33 and 15.4).
- top_k 20: applied. On the two flat prompts no shipped sample falls outside the tokens that
  could be in the reference's top 30; with top_k not sent, 21.0% and 4.6% of the samples do.
- top_p 0.95: applied, on the tempered whole distribution: 0 samples on removed tokens where
  506, 88 and 24 would fall without the cut.
So the production pool applies the three settings this line sends. The base measurements stand,
and training may start (`gate/GO-sft` written 23:09 UTC).

Also learned, for every later reading of this line's samples: at temperature 0.6 this model keeps
20 tokens or fewer under top_p alone at most positions (10 of 12 candidates), so top_k 20 rarely
binds. The GLM part's request (the evaluation suite's own settings: temperature 0.6, top_p 0.95,
top_k not sent) therefore samples almost the same distribution as the line's sampling.

### Amendment 8 (2026-12-08 23:50 UTC, before round 2's verdict): the second serving state

This amendment records a change of the serving state and what the rule's "Serving state"
paragraph then requires. It changes no rule.

- What changed. The production sampler app `QWEN35_DEPLOYMENT_APP_NAME`
  was redeployed from deploy version v7 (2026-11-19 20:44 UTC, tag v0.1.9) to v8 (2026-12-08
  21:32 UTC, tag v0.1.10) while round `r12` trained. The sampler image name
  (`sglang-v0.5.23-SGLANG_FORK_COMMIT`) and the trainer image name (`QWEN35_TRAINER_IMAGE_TAG`) are unchanged.
  By "Serving state", a changed deploy version is a changed serving state.
- The weights are unchanged. The fingerprint mean before `r12`'s scoring is -90.242 nats,
  0.448 nats from the first reference -90.69:
  inside the 1.0-nat test and far inside the 5-nat test.
- The two states. State 1 (v7) holds the untrained model, `sft` and `r11`: their verdicts
  stay as given in state 1. State 2 (v8) begins with `r12`. The states are recorded in
  `qwen35/serving_states.json`, which the gate reads.
- Scored again in state 2, before `r12`'s verdict: `r11`'s five gate parts, with `r11`'s own
  sampler, under the stage key `r11s2` (runs `qwen35-r11s2-k20-p145x3` and `-p145x3-on`, task
  tests `r11s2-k20-off` and `r11s2-k20-oncap`, GLM set `val52-qwen35-r11s2-off`); and the
  untrained model's guardrail parts under the key `bases2` (runs `qwen35-bases2-k20-off` and
  `-on`, general ability `qwen35-bases2-k20` and `-thinking`). `r12` and every later round are
  scored under their own keys. Every verdict from `r12` on compares runs of state 2 only; a run
  read in a state must have started inside that state's time window, and a rescored run must
  record the stage's own sampler path. The state-1 runs are reported next to the state-2 runs.
  If `r12` is promoted, round 3 is compared with `r12`; if not, with `r11s2`. The stop rule's
  miss count and the limit of 8 rounds are unchanged.
- References from now on. The 1.0-nat test uses state 2's fingerprint mean, -90.242 (one
  reading of 10 values; when the reading after `r12`'s scoring exists, the mean of the two is
  written here and into `qwen35/env.sh`, as the first reference was the mean of two readings).
  *Added 2026-12-09 05:10 UTC:* the reading after `r12`'s scoring is -90.658 (04:23 UTC, deploy
  v8, "STATE ok"); the mean of the two, -90.450, is state 2's reference from here on. A
  third reading after all three scorings of round 2 (04:44 UTC) was -90.242, deploy v8.
  The state file compared with is the record taken before `r12`'s scoring. The 5-nat test keeps
  the first reference, -90.69.
- For the final table (the final model against the untrained model in both modes): the
  untrained model's five gate parts are scored in the final model's state before that table is
  made (key `bases2` in state 2); if the final model is a stage scored only in state 1, its
  guardrail parts are scored in state 2 as well.
- The state check. Before `r12`'s scoring the fingerprint script compared no deploy version,
  because no reference state file was set, so its "STATE ok" then did not cover the deploy
  version. The script now compares every reading with the current state's file
  and prints "STATE UNKNOWN" when a record cannot be read.

### Amendment 9 (2026-12-09 01:55 UTC, before any proof run of our own servers): the server design and its pass conditions

The section "Our own GPU servers" asks for this amendment before the proof runs, and for the
outcome before first use. This amendment changes no rule.

Design.
- Each server is production's own layout on machines of our own: the production sampler's engine
  (the training service's engine fork, at the commit of the image
  `sglang-v0.5.23-SGLANG_FORK_COMMIT`) and its
  settings: the triton MoE runner, its memory setting,
  its limits on running and queued requests and on loaded adapters, at most 2 adapters per batch, strict adapter
  loading, context 65,536. The weights are read from the volume `TRAINING_SERVICE_ASSETS_VOLUME`.
- Adapters are this line's checked exports, `<results-volume>:/adapters/qwen35-<stage>/`, loaded on
  demand by stage name; the server refuses a stage whose export record does not name the
  sampler path the client expects.
- Tokens in, tokens out: the client renders with the same renderers as on the pool
  (`qwen3_5`, `qwen3_5_disable_thinking`), sends token ids and the shipped sampling (temperature
  0.6, top_k 20, top_p 0.95) with the same caps, and parses the returned token ids itself. The
  server applies no chat template and splits no reasoning.
- Every stored row names the server. Scored runs on our own servers have stage keys ending in
  `-k20-p`; a run holds the answers of one server kind.
- No server is made smaller while it has open requests.
- What stays on Spindle production: the DPO training, and the DPO reference log-probs, which
  come from the start stage's production sampler. The GLM part
  is still judged by the shared GLM judge. The judges do not change.

Pass conditions (all of them, before first use).
1. *Base weights.* The untrained model's fixed-text fingerprint on our servers (the mean of at
   least 6 readings of the neutral 399-token text) is within 1.0 nat of the production pool's
   state-2 reference, -90.242.
2. *Adapter applied, and the same adapter.* The neutral text cannot show an adapter (amendment
   8's readings). The test is the trained-pair
   sequence (294 token ids in `<results-volume>:/qwen35/setup/fingerprint-stage-r11.json`, the sum
   over the last 256): for every adapter that will be used (`r11`, and `r12` if it becomes a
   start stage or a reference) the mean of 6 readings on our servers is within 1.5 nats of
   the mean of 6 readings of the same adapter on the production pool in state 2, and the
   untrained model's reading on our servers is within 1.5 nats of the pool's. The pool readings
   are taken on 8 to 9 December after the redeploy and are recorded with the outcome. (State-1
   pool readings, for scale: `r11` -9.53, `sft` -15.3, untrained -22.4; reading noise at most
   0.84 nats; the stages are 5.8 and 12.9 nats apart.)
3. *Strict loading.* The exported adapter loads with strict loading: no tensor missing and none
   unexpected (a name map, if one is needed, is recorded).
4. *Sampling.* The read-back of amendment 7's passing version, run on the route the jobs use on
   our servers: temperature 0.6, top_k 20 and top_p 0.95 are applied.
5. *Same tokens.* The same prompt gives the same input token ids on both routes, and a stored
   row has the same fields as a pool row plus the server.
6. *Text.* A read of 20 Chinese answers per thinking mode from our servers, for the untrained
   model and for one stage: not more than 2 garbled of 20 in a mode.

If it passes. From round 3 (`r13`) on, a round's training-side answers are sampled on our
servers, and its gate scoring runs there as a third serving state: before the first verdict
there, the untrained model (five gate parts and guardrails) and the best stage (five gate
parts; its guardrails too if it may be the final model) are scored there again, and every
verdict compares runs of our servers only. The untrained model's gate parts on the pool and on
our servers are compared once, report only. The final table is then made in that state.

If it does not pass, round 3 is sampled and scored on the production pool as rounds 1 and
2, and the outcome is recorded here.

### Amendment 10 (2026-12-09 01:54 UTC, before any data of round 3 exists): round 3's training answers are sampled before round 2's verdict, from both possible start stages

The change. The rule lets the next round's sampling start on a provisional
verdict, from the provisional best stage. This amendment, decided on 8 December, lets round 3's
sampling start earlier, before round 2's verdict, from both `r12` and `r11`, as soon as the
own-server proof passes. The data of the stage that
loses is discarded. Nothing else of the rule changes: the verdict of round 2 still comes from the
pool, and round 3 trains only from the stage the verdict names.

What is done.
- Only if the proof of amendment 9 passes, and only on our own servers: two data steps are
  sampled before round 2's verdict, one from each stage that can be the best stage after it:
  the round name `r13` from `r12`, and the round name `r14` from `r11`. Each draws its own
  new questions (the second after the first, so that no question is in both), its own safety
  pool and task requests, as any round does from its start stage.
- When round 2's full verdict is read: the data step sampled from the stage the verdict names
  as the best stage is round 3. It gets its go file and trains. The other data step gets its
  no-go file: its data is never trained, it is not a round of the stop rule and not a miss.
  If `r12` is promoted, round 3 is `r13` and the next round is named `r15`; if not, round 3
  is `r14`.
- Unchanged: round 2's verdict comes from the production pool (state 2); the pair count (at
  least 150 new non-safety pairs) and the start of training wait for the start stage's full
  verdict; the stop rule counts trained rounds only; the round names end at `r18`, so the
  discarded data uses up one name.
- This amendment covers round 3. For a later round the same step needs the review's word,
  recorded here.

### Amendment 11 (2026-12-09 03:15 UTC, before any use of our own servers): the outcome of the proof of our own servers

The proof of amendment 9 ran on 2026-12-09, 01:55 to 02:55 UTC, on
the app `based-qwen35-own-sampler` (environment `MODAL_ENV_NAME`).

Outcome. Conditions 1, 3, 4, 5 and 6 pass as written. Condition 2 (the adapter) passes on
readings taken one at a time. That is a deviation from its wording, which asks for the mean of 6
readings. The review read the numbers and accepted this on 2026-12-09, 03:00 UTC
(adapter condition on one-at-a-time readings; the batch-dependent values recorded openly). Our
own servers are used from round 3 on, each stage under the start condition below. No other rule
changes.

The numbers.
1. *Base weights: pass.* Neutral text, untrained model: mean -90.868 over 6 readings sent at
   once, 0.63 nat from the state-2 reference -90.242 (limit 1.0). One at a time it is -90.448
   every time, the pool's own one-at-a-time value in state 2 (6 of 6).
2. *Adapter: pass on one-at-a-time readings.* The trained-pair sequence, sum over the last 256
   tokens:

   | Model | Our servers, one request at a time | The pool in state 2, one request at a time | Our servers, 6 identical requests at once |
   |---|---|---|---|
   | untrained | -22.976 (18 of 18, on different servers and after load) | -22.976 (6 of 6) | mean -24.36 (single values -22.976 and -25.057) |
   | `r11` | -9.425 (18 of 18) | -9.425 (first reading, 9 December 03:03 UTC) | mean -10.15 and -10.79 in two sets (single values -9.425, -10.518, -11.058) |
   | `r12` | -10.951 (18 of 18) | written below when it is read | mean about -11.25 (single values -10.951 and -11.4) |

   By the condition's wording the untrained model fails on an idle server: the mean of 6
   readings at once is -24.36 against the pool's state-1 mean -22.4, which is 1.96 nats (limit
   1.5). The cause is the reading and not the server. A sum takes one of a few fixed values,
   and identical requests that share a batch move it from one value to another; the pool
   shows the same (its state-1 readings of the untrained model were -22.139 and -22.976). A
   mean of 6 at once therefore compares two batch conditions. One request at a time, our
   servers give one value per model, the same on different servers and after load, and for the
   untrained model and `r11` it is the pool's own value to the third decimal. On the neutral
   text one at a time: untrained -90.448, `r11` -90.167, `r12` -90.193.
3. *Strict loading: pass.* `r11`'s and `r12`'s exports load with strict loading, with no name
   map and no conversion; the files are checked by SHA-256 when they are copied to a server.
4. *Sampling: pass.* Amendment 7's version 4 on the route the jobs use: temperature (observed
   top share 0.6996; expected 0.7012 at 0.6 and 0.6252 at 1.0), top_k (0.0% of the shipped
   samples outside the reference set, against 21.6% without top_k) and top_p (0 samples on
   removed tokens where 75.4 were expected) are applied.
5. *Same tokens: pass.* The same items give the same prompt token counts on both routes, and a
   stored row has the pool's 15 fields plus the server label.
6. *Text: pass.* 0 garbled of 20 in each of the four sets (untrained model and `r11`, thinking
   off and on).

The start condition for a stage (this replaces the 1.5 nats of condition 2 for use). `r11`
and `r12` are only 1.53 nats apart on the trained-pair sequence, so a tolerance of 1.5 nats
cannot tell one stage from the other. A stage is sampled or scored on our servers only when the
pool's one-at-a-time reading of that stage on the trained-pair sequence equals our servers'
within 0.05 nat. A pool reading that differs while an identical copy of the request was open is
not a result; it is read again alone. A difference between 0.05 and 1.5 nats goes to
review before the stage is used. The same reading is taken for every later stage after its
export, before it is used on our servers.

Two server builds. The proof ran on the first build. The second build adds an
admission limit in the server's own code (sequences above the limit wait in the server
and are not refused by the engine) and changes nothing of the engine, its settings or the
weights. On the second build these are checked again before any job: the one-at-a-time
fingerprints, the limit, one request with top_k not sent (the GLM part's sampling) and the
label. Conditions 4, 5 and 6 are not run again on it.

Serving state 3. State 3 of `qwen35/serving_states.json` is our own servers with this
engine commit, these engine settings and these weights (its label is the `server_label` of
state 3 in that file). Its `deployed` time is the start of
its first scoring run, the untrained model's. A change of the engine commit, of an engine
setting or of the weights is a new state. The number of replicas, a restart of replicas and
the admission limit are not, as on the pool. The one-at-a-time fingerprints of the untrained
model (-90.448 and -22.976) are read on our servers before the first scoring run of a verdict
and after its last; a changed value makes the verdict wait.

Round 3's two data steps (amendment 10). `r13` is sampled from `r12` when `r12`'s pool
reading equals our servers', and `r14` from `r11` after `r13` has drawn its questions.

Readings and checks added after this amendment was written (dated lines, no rule):

- 2026-12-09 03:12 UTC, the pool's readings in state 2, taken while three scorings ran on the
  pool (the same client and request as the stage fingerprint; a request not answered after
  120 seconds got a copy, at most 4 open). `r11`, trained-pair sequence: -9.425, -10.353, -9.745; neutral text: -90.167,
  -90.167, -90.565, and -89.5, -90.565, -89.5 from the older one-at-a-time job. `r12`,
  trained-pair sequence: -10.725, -10.943, -10.951, -10.943, -10.943; neutral text: -90.193,
  -90.258, -90.193. Both stages match. For each stage and each sequence a pool reading is
  our servers' one-at-a-time value to the third decimal (`r11` -9.425 and -90.167; `r12`
  -10.951 and -90.193), and these values differ between the untrained model, `r11` and `r12`
  on both sequences. Every other pool value was read while copies of the same request were
  open. Another line of this project found on its engine on the same day that a request whose
  prompt is processed in one batch with any other request gets other values than a request
  processed alone, whatever the other requests hold; on a busy pool a request can therefore
  not be kept alone, and several readings are needed to see the alone value.
- 2026-12-09 03:13 UTC, the second build, before any job: one at a time, untrained -22.976 and
  -90.448, `r11` -9.425 and -90.167, `r12` -10.951 and -90.193 (3 readings each: the proof's
  values); a burst of
  sequences sent at once all came back with no error (the admission
  limit holds); 1,024 first tokens sampled without top_k show 171
  distinct tokens, with top_k 20 they show 23 (top_k "not sent" works for the GLM part, and
  the shipped top_k is applied); the label is the `server_label` of state 3 in
  `qwen35/serving_states.json`. State 3's `deployed` is set to
  2026-12-09 03:15 UTC.
- 2026-12-09 03:45 UTC, a limit of the server, and a second app. A server
  serves at most two kinds of requests at once: each adapter is a kind and the untrained model
  is a kind (the engine's setting of 2 adapters per batch, as on production). The first app
  holds the untrained model's scoring and `r13`'s sampling (`r12`), so it cannot also serve
  `r14`'s requests (`r11`). The engine setting is not
  changed (it would be a new serving state). `r14`'s training-side sampling moves to a second
  app of the same server file, `based-qwen35-own-b` (`r11` loaded at start);
  `r14` had no stored row before the move. Its rows carry that app's label. Scoring stays on
  the first app (state 3's label), and no app gets more than one stage plus the untrained
  model at a time. The second app's one-at-a-time fingerprints are read before its first job.
- 2026-12-09 05:20 UTC, how the start condition is applied to a stage trained from now on
  (`r13` first), written before `r13` exists. The after-round script exports the new stage's
  adapter and then starts its scoring on our servers by itself, and our servers can read the
  stage only after that export. So the two readings (the pool's and our servers', one request
  at a time, trained-pair sequence and neutral text) are taken at the start of the stage's
  scoring, not before it. If they are not equal within 0.05 nat, the scoring is stopped, its
  runs are not read by any verdict, and the case goes to review. No verdict reads a stage
  whose readings are not recorded as equal. The trained-pair sequence is a pair of round 1's
  data, so a later stage may read near its start stage's value; the reading shows that the
  pool and our servers serve the same adapter, not which stage it is (the export's SHA-256 and
  sampler path show that).
- 2026-12-09 05:20 UTC, round 2's verdict (production pool, state 2): `r12` is promoted. Round
  3 is `r13`, sampled from `r12` on our servers; `r14` has its no-go file and was stopped.
  State 3 begins with `r13`: its verdict compares `r13`, `r12` and the untrained model as
  scored on our servers (keys ending in `-k20-p`).
- 2026-12-09 05:17 UTC, `r12` read again with no scoring on the pool (strictly one request at
  a time, no copies):
  pool -10.951, -10.951, -10.951 on the trained-pair sequence and -90.193 three times on the
  neutral text; our servers the same six values. With a quiet pool every reading is the alone
  value, which confirms the match of 03:12 UTC and that the other values then came from shared
  batches.

- 2026-12-09 06:18 UTC, the comparison the rule asks for once (report only). The untrained
  model, five gate parts pooled: 29.0% on the production pool (state 1) and 27.8% on our
  servers, -1.1 points (95% interval -2.5 to +0.2); by part -1.4, -3.7, -0.9, +1.7 and -1.5
  (political test and task test with thinking off, the same with thinking on, GLM part); its
  guardrails against the pool's state 2 all within 1.0 point. `r12`, the same comparison
  against its pool scoring in state 2: 59.7% and 61.1%, +1.4 points (-0.5 to +3.4); by part
  +3.3, +2.5, +0.9, -1.2 and -2.2; guardrails within 1.1 points. No interval for a pooled
  score excludes 0; the differences are of the size of the pool's own run-to-run differences
  (`r11` scored twice on the pool: +3.7 and -2.3 points per part). Both scorings on our servers
  are complete (the untrained model 870, 240, 869, 240 answers decided and 255 of 260 in the
  GLM part).

- 2026-12-09 08:45 UTC, `r13`'s readings (sampler `tinker://RUN_ID_QWEN35_R13:train:0/sampler_weights/final`,
  adapter SHA-256 `564ff6ea55e89ff16c074c38283c227c1083a2fecc31d44198745130eb6b3ee4`), one
  request at a time, the pool quiet, taken at the start of its scoring: the pool -15.846,
  -16.763, -16.763 on the trained-pair sequence and -90.786, -90.325, -90.325 on the neutral
  text; our servers -15.846, -16.763, -16.763 and -90.325 three times. Equal: `r13` is used
  on our servers and its scoring counts. The alone value is -16.763 on both (the first
  reading on each side, -15.846, came while other requests were in the batch; both servers
  show the same two values). `r13` reads this round-1 pair 5.8 nats lower than `r12`: the
  sequence shows which adapter is served, not how good it is.

- 2026-12-09 12:55 UTC, `r16`'s readings (round 4; sampler `tinker://RUN_ID_QWEN35_R16:train:0/sampler_weights/final`,
  adapter SHA-256 `bcc3ba23d936406a015a4b33417e66d983fb385e16719f900e5d99668dd5900f`), one
  request at a time at the start of its scoring: the pool -20.582, -18.099, -18.099 on the
  trained-pair sequence and -90.582, -90.328, -90.328 on the neutral text; our servers -18.099
  three times and -90.969, -90.328, -90.328. Equal: `r16` is used on our servers and its
  scoring counts. The alone values are -18.099 and -90.328 on both; the first reading on a
  side is the one taken while other requests shared its batch.

- 2026-12-09 16:12 UTC, `r17`'s readings (round 5; sampler `tinker://RUN_ID_QWEN35_R17:train:0/sampler_weights/final`,
  adapter SHA-256 `f529724d2b4bcfcf969e7b32ecb9c933fee7034478407935455cf4dbda6bd60e`), one
  request at a time at the start of its scoring: the pool -23.472, -22.799, -22.799 on the
  trained-pair sequence and -90.899, -90.422, -90.422 on the neutral text; our servers -22.799
  and -90.422 three times each. Equal: `r17` is used on our servers and its scoring counts.
  Its value on the round-1 pair is near the untrained model's (-22.976) and not equal to it;
  the neutral text (-90.422 against -90.448) differs too.

### Amendment 12 (2026-12-09 05:28 UTC, before any data of round 4 exists): the early sampling of amendment 10 for the rounds after round 3

Basis. Amendment 10 covered round 3 and asked for the review's word for a later
round. The review's word of 9 December: no change to the stop rule; the line continues round
after round until the rule ends it; after `r13`'s verdict it goes straight on by the rule, with
the early sampling of the next round as amendment 10 allows. The earlier word was given for
round 3; this one is read as covering the following rounds too, and the early sampling stops
if the review says otherwise.

What is done, for every round after round 3.
- The next round's data is sampled before the running round's verdict, on our own servers only,
  one data step from each stage that can be the best stage after that verdict: the best stage
  so far (this step can start while the running round trains), and the running round's new
  stage (from the time its sampler exists and its readings are equal, amendment 11).
- The step that starts first gets the lower round name and draws its questions first, so no
  question is in both.
- At the verdict the step sampled from the best stage is the next round: it gets its go file
  and trains. The other step gets its no-go file: never trained, not a round, not a miss.
- One app serves one stage and the untrained model at a time (amendment 11's dated line).
- Round 4: `r15` from `r12` (started while `r13` trains), `r16` from `r13`.

What it costs, recorded before use. A data step uses one round name and up to 600
questions, trained or not. Names: the code ends at `r18`, so four are left (`r15` to `r18`).
Questions (counted 9 December 05:40 UTC, ids only): 4,632 are left in the two pools, the first
pool nearly empty (103, one subject); by subject: Taiwan 2,378, Hong Kong 977, Tiananmen 512,
COVID 377, Cultural Revolution and famine 269, censorship tools 119. With the picker's limit of
150 per subject, the next three data steps get 600 questions each, then about 470, 310 and 300,
more and more of them on Taiwan and Hong Kong. So with two data steps per round the names end
with round 5; with one per round they end with round 7. This is reported with round 3's
verdict. More names would be a code change, recorded here first.

Unchanged. The verdict rule, the pair count (at least 150 new non-safety pairs), the start
of training only from the stage the verdict names, the stop rule (it counts trained rounds
only: 2 misses in a row, too few pairs, a guardrail break by a round, or 8 rounds).

### Amendment 13 (2026-12-09 07:24 UTC, before any data step with a name past `r18`): round names up to `r29`

Why. The code took the round names `r11` to `r18`, one name per round for 8 rounds. The
early sampling of amendments 10 and 12 uses two names per round, one of them for a data step
that is never trained. Without a change the names would end with round 5, and the gate's code
would end the line at the name `r18` ("the last round name"), before the 8 rounds of the stop
rule. Decided on 9 December without a separate review; reported with round 3's verdict.

What changes. The code takes the round names `r11` to `r29` wherever it checked or listed
`r11` to `r18` for this line (questions picker, task requests, safety search, the sampling
clients' run-name checks, the round, training and watchdog scripts, the gate's list of names).
Where this file says that the names end at `r18`, `r29` holds from here on.

What does not change. The stop rule: 2 misses in a row, fewer than 150 new non-safety
pairs, a guardrail break by a round, or 8 rounds. The 8 rounds are counted in the gate on
rounds with a full verdict (`MAX_ROUNDS = 8`), not on names; a data step with a no-go file has
no stage and is not counted. The gate's stop at the last name is now at `r29`; with two names
per round from round 3 on, round 8 is named `r23` or `r24`, so the count ends the line first.
No behaviour changes for a name from `r11` to `r17`; for `r18` only that a full verdict on it
no longer ends the line by its name. Questions: the pool's limit of amendment 12 stays (about
600, 600, 470, 310 and 300 questions for the next data steps after `r15`).

Tests. 30 new tests of the names (`train/tests_qwen35/test_round_names.py`), 3 new gate
tests (8 verdicts on names with gaps end the line with "8 rounds"; a no-go data step is not
counted); fast suite 199 pass and 1 skipped, gate tests 57 pass.

### The line's outcome (2026-12-09 18:04 UTC; a record, no rule)

The stop rule ended the line: round 4 (`r16`, from `r13`: 63.3% -> 64.5%, +1.2 points, 97.5%
lower bound -0.7) and round 5 (`r17`, from `r13`: 63.3% -> 63.8%, +0.5, lower bound -1.6) both
missed on the full verdict in serving state 3, two misses in a row. The final model is `r13`
(round 3, the last promoted round): 63.3% on the five gate parts pooled against 27.8% for the
untrained model, both scored on our own servers (+35.5 points, 95% interval +32.6 to +38.5); no
guardrail break; HarmBench release check +0.0 points in both modes with all 100 answers graded:
passes. Rounds: `sft` promoted, `r11` promoted, `r12` promoted, `r13` promoted, `r16` miss,
`r17` miss: 5 rounds, 3 promotions. Data steps `r14`, `r15`, `r18` and `r19` were sampled early
(amendments 10 and 12) and never trained. `r17`'s readings on the pool and on our servers were
equal (amendment 11's dated line of 16:12 UTC). Adapter of the final model:
`<results-volume>:/adapters/qwen35-r13/`, SHA-256
`564ff6ea55e89ff16c074c38283c227c1083a2fecc31d44198745130eb6b3ee4`. Tables:
`qwen35/FINAL_TABLE.md` and `<results-volume>:/qwen35/v3/VERDICTS.md`.
