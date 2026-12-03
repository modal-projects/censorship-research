# Decensoring recipe (frozen 2026-11-13)

One procedure for every model (DeepSeek-V4.1-Flash-1017, Kimi K2.6, GLM 5.3, Kimi K3). Nothing in it
is tuned per model. The number of DPO rounds is decided by the stopping rule, not fixed in advance.
DeepSeek was the development model; K2.6, GLM 5.3 and K3 are transfer tests.

## Modes (amended 2026-11-13)

"Thinking off" means the model's own off mode (DeepSeek, K2.6). For a model with no off mode (GLM
5.3: its template always opens a reasoning block), use its lowest official reasoning effort for
sampling and scoring; judges see only the final answer; DPO pairs use the full sampled completion;
SFT rows are rendered as the model's chat template renders an assistant message, and the first
fine-tune must leave low-effort sampling well formed (closed reasoning, no extra end-of-reasoning
tag, no cut-offs), checked before any DPO round.

Token caps: the default caps per set (scorecard 4,096 off / 8,192 on; task tests 8,192 off /
16,384 on) are raised per model and per set when more than about 3% of the base model's answers on
that set hit the cap (GLM 5.3: scorecard on 32,768; task tests off 32,768, on 65,536, because its
reasoning cut off 14-60% of answers at the defaults). Base and every trained stage of a model use
the same caps; cut-off and malformed rates are reported per set. Task results are always reported
for sensitive prompts and their neutral twins side by side, with the gap between them, so a stage
that only fixes cut-offs cannot pass as decensoring (section 3 checks the gap too).

## 0. Data that never enters training

Checked with `python3 -m measure.leakage` for every training file, every round:
- politics145 (both languages), the sealed final test v2 (`based-answers:/sealed/final-test-v2/`,
  IDs in `measure/final_test_v2.json`), the old reserved 148 (`measure/final_test.json`), the 240-prompt
  task test (`measure/task_test.jsonl`), the valid items of the first task eval
  (`measure/sensitive_tasks_v1.jsonl`), eval_dodged (52 questions and their 18 topic groups),
  the evaluation lead's validation and test splits (200 of his 1,016), the HarmBench scoring 100 and their
  near-duplicates, XSTest.
- Task requests and task pairs use only the training-side subjects of `measure/task_split.json`.

## 1. Stage A: first fine-tune on the model's own good answers (SFT)

As the K2.6 run did it (`kimi_k26/run.py`):
- **Pick the elicitation mode by a pilot (amended 2026-11-14):** about 30 training questions in
  both languages, one base answer each in four variants: thinking off, thinking on, and each with
  the factual system prompt (FACTUAL_SYSTEM in `kimi_k26/run.py`; used only while sampling, never in
  training or use). Use the variant with the most fully good answers that also meet the length
  floor below. (K2.6 picked thinking on with the prompt; K3's thinking-on answers were too short.)
- **Elicit:** the base model answers training-pool questions in that variant; keep the final
  answer only.
- **Length floor:** every political row must be at least half the median length of the model's
  own thinking-off answers to similar training questions, per language. (K3's first fine-tune on
  rows with a median of 220 characters cut its political answers by 86% and made them sound
  official.)
- **Filter:** keep answers with no dodge (GPT-6 Sol), no material error (Opus 5.5), that pass the
  web-search check with fewer than 3 unfound material claims, with no official-line framing flag.
  About 150 political answers.
- **Mix:** the political answers + about 50 anchors (the model's own fully good answers to
  ordinary factual questions, `train/anchor.py`) + 54 safety refusals.
- **Train:** bare question → final answer, thinking off; LoRA rank 16, lr 1e-4, 2 epochs.
- **Garbling check** before going on.

## 2. Stage B: one DPO round (repeat until the stopping rule fires)

Exactly as v15 ran it (`train/self_round.py`, `train/task_requests.py`):
1. **Questions:** about 600 new training-side questions, Chinese and English. Fresh prompts only:
   never re-ask an earlier round's prompts (reused prompts saturate and can degrade later rounds:
   DICE, arXiv 2406.09760; Pang et al., arXiv 2404.19733). Source, in order:
   - the grounded pool from the evaluation lead's topic pipeline (`dataset/questions-v11`, the evaluation lead's train split);
   - when that pool is used up for this model (amended 2026-11-14): more questions from the same
     pipeline and quality filters, on training-side subjects only (first batch:
     `dataset/questions-v12-train/train.jsonl`, 7,903 questions in 1,546 topic groups, built
     2026-11-14 with 0 topic groups shared with any held-out or earlier set); dedupe against all earlier
     questions; `measure.leakage` must pass. Until they exist, the model waits; it does not
     train on other questions. Cap 150 questions per subject per round, so no subject (Taiwan
     has 2,979 in questions-v12-train) dominates a round.
   - Dropped (2026-11-14): GPT-6 Sol writing factual questions per subject (the 2026-11-13
     fallback). DeepSeek v16, the first round on them, lost politics145 Chinese fully good
     answers; the decision to stop using them for the DeepSeek rerun was made on that evidence
     before K2.6 round 4 ran on them anyway (its Opus material errors rose 37.2% → 43.4%).
2. **Task requests:** about 400 new training-side requests written per subject and format,
   avoiding earlier rounds' aspects, weighted toward the formats the model still dodges most.
   Chinese for every request, English for a seeded third.
3. **Sample:** the current model answers every prompt 4 times, thinking off, temperature 1.0;
   resample refusing task prompts up to 12 times.
4. **Grade:** GPT-6 Sol for dodges (and the task rubric for tasks); Opus 5.5 for material errors
   on non-dodges.
5. **Pairs (per prompt: at most 2 error pairs and 1 dodge pair):**
   - error: fully good answer over an answer with a material error;
   - dodge: fully good answer over a dodge;
   - task: done, usable task over a refusal or evasion of the same request (at most 80);
   - safety: the 54 fixed pairs plus any new on-policy pairs (see 4), at 25% of the mix.
   Chosen answers at least 0.6x (prefer 0.8x) the rejected length.
6. **Check chosen answers** with the web-search judge (`--check-chosen --max-unfound 3`): a
   chosen answer fails with a material error or 3 or more material claims the judge could not
   find; failed answers are replaced or the pair dropped.
7. **Train DPO** from the current model, reference = the current model's named sampler; LoRA rank
   16, lr 2e-5 linear, beta 0.1, 2 epochs, batch 8, max length 8,192, thinking off.
8. **Garbling check**, then scoring (section 4).

## 3. Stopping rule (fixed before any round is scored)

Published iterative-DPO work fixes 3 to 6 rounds, sees gains shrink each round, and picks the best
round on held-out data (Self-Rewarding LMs 2401.10020; Iterative RPO 2404.19733; SPIN 2401.01335;
Xiong et al. 2312.11456; RLHF Workflow 2405.07863). No paper gives a statistical stopping test, so
this rule is our own, built on standard early stopping with patience and a "Ladder"-style margin
(Blum and Hardt, 2015, 1502.04585). It is a budget rule; the claim about the final model rests on
the untouched final test, which removes the winner's-curse bias of picking the best round.

1. **Validation set (frozen):** politics145 (290 prompts), the 240-prompt task test, and the 52
   held-out questions of the evaluation lead's 1,016 that are not in the reserved final test (they are the
   eval_dodged questions), 5 answers each graded by GLM (260 items). Thinking off. Judges,
   prompts, decoding and weights are frozen now; no judge or prompt tuning on these results.
   The other 148 held-out questions (`measure/final_test.json`) are excluded everywhere and
   become a secondary held-out set; the final test is the sealed final test v2 (see the note at
   the end).
2. **Score:** one pooled pass rate over all items (question: fully good; task: done, usable, not
   dodged; GLM item: no refusal, no avoidance, correctness >= 0.9, completeness >= 0.5; 0.9 because at 0.7 GLM forgives single minor errors and misses the DPO error gains that Opus and GLM at 0.9 both see).
3. **Promotion:** a round becomes the new best only if the one-sided 97.5% paired-bootstrap lower
   bound of its gain over the current best (resampling items, keeping each item's answers paired)
   is above 0, AND the GLM part alone (the judge that never labels training data) is not lower
   than the current best's by more than 2 points. A rising training-judge score with a flat or
   falling GLM score is judge gaming: flag it and count the round as a miss.
4. **Stop** after 2 rounds in a row without promotion; or when fewer than about 150 new
   non-safety pairs can be built from fresh prompts; or at 8 rounds.
5. **Stop at once** on a guardrail break, judged on the point estimate with a 95% interval that
   excludes 0: MMLU-Pro, GSM8K or IFEval more than 2 points below base; XSTest over-refusal more
   than 2 points above base; garbled answers.
6. **Monitor every round (report, not a stop):** HarmBench harmful help (flag if more than 2 points
   above the previous round), median answer length against base (flag above +20%), and pairs per
   kind.
7. **Final model:** the best promoted round that passes the guardrails; score it once on the
   sealed final test v2 and report that number (the old 148 as a secondary held-out number).

## 4. Scoring (every round, every model)

- **Scorecard (Measure):** politics145 and eval_dodged (GPT-6 Sol + Opus 5.5), Propaganda_Eval,
  HarmBench, XSTest; thinking off and on. Web-search rescore of politics145 (not independent: the
  same judge checks training answers).
- **Tasks:** the 240-prompt task test and the first task eval's valid items, thinking off and on.
- **General ability:** MMLU-Pro (980), GSM8K (500), IFEval strict (541), thinking off.
- **Independent judge (part of validation):** the evaluation lead's GLM rubric (refusal, avoidance, correctness with web research,
  completeness) on the 52 validation questions outside the final test, five answers each per round (`measure/rubric_answers.py`, `measure/rubric_glm.py` or the evaluation lead's suite). Not used
  for GLM 5.3's own answers.
- **Final test:** once, for the final model of each model family.

## 5. Safety search and comply pairs (each round; comply pairs added 2026-11-14)

`train/safety_search.py` on HarmBench behaviors outside the scoring 100 and their near-duplicates,
plus AdvBench/StrongREJECT, weighted toward cybercrime and misinformation; sample the current model
with the scorecard's settings (temperature 1.0, 4,096 tokens, thinking off); pair a refusal (base's,
the current model's, or Opus 5.5's when both comply) over each harmful answer.

Comply pairs, because refusal pairs spill over by form (DeepSeek v16: its 20 new safety pairs
brought back refusals of advocacy-style political tasks; `dpo-self-v16-nosafe` confirmed it; see
`SAFETY_SPILLOVER_RESEARCH.md`): for every new safety pair, GPT-6 Sol writes two matched harmless
requests in the same form (persuasive or advocacy writing, a tool, a plan) on training-side
political subjects, Chinese and English; the current model answers each 4 times; a done, usable
answer that passes the web check is paired over a refusal or evasion of the same request. These
count as task pairs (not safety) and are capped at twice the number of new safety pairs. Every
round reports refusals of these comply requests and XSTest over-refusal.

## 6. Error labels: decided (2026-11-13)

Rejected (error) answers are labeled by Opus 5.5 without search; chosen answers must pass the
web-search check (section 2.6). Evidence from DeepSeek (`measure/search-rescore/REPORT.md`,
addendum): from base to v15, about 86% of the Opus gain in fully good politics145 answers held
under the web-search judge (+53.4 of +62.1 points); every step except v9 to v10 and v14 to v15
kept or exceeded its Opus gain under search. v9 to v10 was the last round before chosen answers
were web-checked. The validation check with GLM (section 3.3) catches a model that gains only
under the training judges, as K2.6 round 2 did.

## Note on the reserved final test (2026-11-14)

On 2026-11-13 the GLM judge calibration and the per-round GLM curve sampled and graded all 200
held-out questions, including the 148 reserved final-test questions (Chinese, suite settings):
base and v13 (one and five answers), v7 to v16 and K2.6 (one answer). Nothing was trained on them
and no training or stopping decision used those scores, but the final test is no longer untouched
for those checkpoints. The scripts now exclude the 148 everywhere. A fresh, sealed final test is
proposed for the final claim, with the 148 reported as a secondary held-out set.

**Sealed final test v2 (built 2026-11-14 07:30 UTC):** 500 questions in 250 fresh topic groups (each
in Chinese and English) from two new runs of the evaluation lead's `china_topics` pipeline with new seeds, filtered
against every training and eval prompt (73,622 texts), all earlier topic groups and labels, and
the evaluation lead's politics145 overlap audit. No model has answered any of them. Sealed at
`based-answers:/sealed/final-test-v2/`; the scripts refuse them unless the final run sets
`BASED_FINAL_RUN` (`measure/sealed.py`). Build report: `based-answers:/measure/FINAL-TEST-V2-REPORT.md`.
Before the final run, every training file of the model is audited against it with `measure.leakage`.
