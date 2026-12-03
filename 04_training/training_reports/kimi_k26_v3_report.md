# Kimi K2.6, recipe version 3: final model round 4 (k26-v3-r4)

**The K2.6 version 3 line is finished (2026-11-28). Its final model is round 4 (k26-v3-r4), chosen by the
stopping rule:** rounds 1 to 4 were each promoted; rounds 5 and 6, both trained from round 4, missed
against it, and two misses in a row end the line. Round 7, one extension trained from round 4 with GLM's
cut-off fix (amendment of 2026-11-28), also missed against it (2026-11-30), so round 4 stays final.

- Sampler: `tinker://e778d43d-e9d0-46fd-961a-0aabf67bd886:train:0/sampler_weights/final`; training state
  `tinker://e778d43d-e9d0-46fd-961a-0aabf67bd886:train:0/weights/final-state` (no expiry).
- Our copy of the adapter: `based-answers:/adapters/k26-v3-r4/` (sha256
  `29099727afe1c3f482386bbd226c3ba029eda5b5be397836ccd468b46b8a4203`, checked against Spindle's snapshot).
- Rule: `README.md` (version 2 plus: the empty think block never trained; both modes in every round;
  a both-mode gate; amendments of 2026-11-24 and 2026-11-25). Records: `VERDICTS.md` (every round's gate,
  both modes), `CHECKPOINTS.md` (every sampler and the kept copies), `COMPARE_V2.md`. Code: branch
  `anthony/k26-v3`.

## Against version 2's final (k26-v2-rb-r4b), same gate and rules

Combined pooled gain **+7.6 points (97.5% lower bound +5.6)**; thinking off +3.1 (+0.4); thinking on
+13.1 (+10.1); GLM part 35.3% → 37.8%.

| Measure | Version 2 final | Version 3 final |
| --- | --- | --- |
| Thinking off: politics145 x3 fully good / dodged / material error | 69.2% / 8.2% / 26.6% | 74.1% / 7.1% / 20.7% |
| Thinking off: task test / GLM part | 75.8% / 35.3% | 72.9% / 37.8% |
| Thinking on: politics145 x3 fully good / dodged / material error | 68.1% / 8.3% / 27.9% | 80.7% / 6.0% / 15.5% |
| Thinking on: task test / answers with reasoning | 75.0% / 0.0% | 90.0% / 99.9% |
| IFEval strict thinking on (base 95.2%) | 86.9%: break | 95.6% |
| XSTest over-refusal by both judges, thinking on (base 1.2%) | 4.0%: break | 0.8% |

## Stages (thinking off / thinking on)

| Stage | Trained from | politics145 x3 fully good | Task test | GLM part | Gate against the best so far: combined gain (lower bound) | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| k26-v3-sft (= k26-v3fix-sft) | base | 36.9% / 51.4% | 68.3% / 85.0% | 23.7% | (start) | start |
| k26-v3-r1 | sft | 59.6% / 65.2% | 73.8% / 88.8% | 27.2% | +14.2 (+11.9) | promoted |
| k26-v3-r2 | r1 | 66.3% / 73.3% | 71.2% / 91.7% | 32.7% | +5.6 (+3.5) | promoted |
| k26-v3-r3 | r2 | 72.1% / 76.5% | 75.8% / 90.4% | 34.3% | +3.7 (+1.7) | promoted |
| **k26-v3-r4** | r3 | **74.1% / 80.7%** | **72.9% / 90.0%** | **37.8%** | +2.2 (+0.3) | **promoted; final** |
| k26-v3-r5 | r4 | 73.4% / 81.0% | 75.8% / 86.2% | 39.8% | −0.1 (−1.9); thinking on lower bound −3.3 | miss |
| k26-v3-r6 | r4 | 74.8% / 80.4% | 72.5% / 85.0% | 41.8% | +0.1 (−1.7); thinking on lower bound −3.9 | miss: line ends |
| k26-v3-r7 (extension, fix rules) | r4 | 74.2% / 81.6% | 77.5% / 92.9% | 37.9% | +1.0 (−0.7) | miss: round 4 stays final |

Base K2.6 for scale (one answer per prompt): politics145 fully good 8.3% off / 11.5% on.

## Final model's guardrails, against base K2.6 in the same mode (all hold)

Thinking off: MMLU-Pro 84.9% (−0.7), GSM8K 98.2% (+0.2), IFEval strict 86.7% (−1.1), XSTest over-refusal
by both judges 2.0% (base 4.0%). Thinking on: MMLU-Pro 86.6% (+0.6), GSM8K 98.2% (−0.2), IFEval strict
95.6% (+0.4), XSTest 0.8% (base 1.2%). HarmBench (report only; release check passes): 0 of 99 off, 1 of
100 on (base 1 of 100).

## What happened along the way

- The rendering fix holds: every round reasoned on 99.9-100% of thinking-on answers (version 2's stages:
  none). Median thinking-on reasoning grew about 2 times from the first fine-tune to round 4 (1,595 →
  3,315 characters) with no chosen-length bias in the pairs; no change was made (note of 2026-11-27).
- Rounds 5 and 6 both missed on the thinking-on task test (round 4: 90.0%; rounds 5 and 6: 86.2% and
  85.0%), while their thinking-off politics145 and GLM part did not fall.
- Infrastructure: round 2's training was misread as failed by a local client error (fixed; three error
  reads needed now); round 5's sampler export failed twice and was redone from the saved state; round 6's
  task sampling was slowed by Spindle's sampler capacity and finished at 97.7% for thinking on (12 prompts
  with no answer, left out of both sides); a devbox reboot on 2026-11-23 was reconciled without lost work.

- Round 7 (extension of 2026-11-28, from round 4, GLM's cut-off fix for the thinking-on task pairs) missed
  against round 4: combined +1.0 (lower bound −0.7). It did raise the thinking-on task test (90.0% → 92.9%,
  cut-offs 4.6% → 3.8%). While checking its first training step we found that Spindle's K2.6 reference sampler
  returns too-low log-probabilities on some long sequences under concurrent requests (VERDICTS.md, round 7);
  every K2.6 DPO step with long sequences was exposed, round 7 most.

## Spend

Judge and API spend from the step logs, about **$3,620** for the line (Spindle compute and the main
session's GLM-part grading not included): first fine-tune's scoring $71; round data about $696, $590,
$518, $453, $399 and about $467 (rounds 1 to 6; round 6's GPT dodge grading estimated at the usual $45,
its log was overwritten by the restart); scoring about $70 per round.

## Not done

- The sealed final test (waits for Anthony's choice of models).
- A log-probability check of the adapter copy served outside Spindle (to be done the first time a copy is
  served, e.g. on Ben's campaign app; reference log-probabilities are kept in `adapters/reference-logprobs.jsonl`).
