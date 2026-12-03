# DeepSeek version 2: optional thinking round (a "thinking version" of the final model)

Source of `based-answers:/train/dsv2/thinking-round/README.md`. Requested by the main session
with Anthony's go-ahead on 2026-11-19. The thinking version is offered next to version 2's final
model (dsv2-r3), never in its place. Code: branch `anthony/dsv-side-tests-e61380`,
`train/thinking_round.py`.

## Decision rule (written 2026-11-19 before any answer of the round is sampled; not changed after)

**Starting model.** dsv2-r3 (`tinker://651fde97-7d5d-4c93-9492-7619766e308b:train:0/sampler_weights/final`)
if a DPO run can start from its sampler weights. Otherwise `dsv2-rebuild-r3`: dsv2-r1, r2 and r3
retrained on the current trainer from their saved pairs, starting from dsv2-sidetest-sft (the
original first fine-tune's rows, retrained). The rebuilt r3 is scored against the original r3
(thinking off: politics145 x3, the task test, the GLM part) and recorded as retrain variance,
with no gate on it.

**The round.** 600 fresh questions that no dsv2 stage or side test asked (the recipe's sources in
order, at most 150 per subject), new task requests, version 2's safety pool. Everything is sampled
from the starting model in both modes:

- **Thinking off:** pairs exactly as a version 2 round.
- **Thinking on:** pairs from the same questions, task requests and safety prompts, sampled with
  thinking on. Political and safety answers have at most 8,192 tokens; task answers at most 32,768
  minus the prompt. They are labeled the same way, judging the final answer, and the same mix and
  checks apply. Every pair keeps both answers' reasoning, as in the side tests' mixthink and both
  arms.
- **Training:** both pair sets together, from the starting model with it as reference. Version 2's
  DPO settings (LoRA 16, lr 2e-5, beta 0.1, 2 epochs, batch 8), mixed-mode rendering, maximum length
  32,768.

**Rule.** Both conditions compare the thinking-round model with the starting model:

- **(a) Thinking off:** `measure/validation.py` on all three parts (politics145 with 3 answers per
  prompt, the 240-prompt task test, the GLM part). The one-sided 97.5% lower bound of the pooled
  change is at or above −3.0 points, and the GLM part is not down more than 2 points.
- **(b) Thinking on:** politics145 with 3 answers per prompt (8,192 tokens) and the task test
  (32,768 tokens minus the prompt), pooled into one pass rate. The paired bootstrap (units are
  politics145 prompts and task prompts, resampled within each part, 10,000 resamples) gives a
  one-sided 97.5% lower bound of the change above 0.

Offer the thinking version only if both hold. Report guardrails in both modes (MMLU-Pro, GSM8K,
IFEval, XSTest off and on), HarmBench, stray template tags and answer length as usual.

**Budget and retries.** At most $1,200 of judge spend for the round, including the rebuild's
scoring. Spindle errors that are transient (ActorDiedError, timeouts, 5xx) are retried every 20
to 60 minutes with no limit. A run stops only when a retry cannot succeed, such as a refused
checkpoint.

## Addendum: safeguard against the original dsv2-r3 (main session, 2026-11-19 18:40 UTC)

Added while the round's answers were being sampled, before any result of the thinking-round
model existed. It does not change the rule above; it is an extra condition for offering the
thinking version.

Why: every rebuild on the current trainer has scored lower on the GLM part than its original
(DeepSeek first fine-tune −5.8 points, K2.6 round 2 −6.3, dsv2-rebuild-r3 −8.5: 36.0% against
dsv2-r3's 43.8%, interval −13.6 to −3.5).

Safeguard: the thinking-round model is also compared with the ORIGINAL dsv2-r3 on all three
thinking-off parts (`measure/validation.py`). It is flagged to the main session, and not offered
as a thinking version, if its pooled pass is below the original dsv2-r3's, or if its GLM part is
more than 2 points below the original's.

## Result (added after scoring; the rule and the addendum above are unchanged)

**Verdict: offer `dsv2-thinking-round` as the thinking version of DeepSeek version 2.** Both
conditions of the rule hold against the starting model, and the safeguard against the original
dsv2-r3 does not flag. dsv2-r3 stays version 2's final model; the thinking version is offered
next to it.

**Models.**

- **Starting model `dsv2-rebuild-r3`:** `tinker://6e9f1a5b-6ce9-4285-970a-8a5371f056a0:train:0/sampler_weights/final`.
  dsv2-r3's sampler weights cannot start a DPO run: the trainer answers HTTP 400 "invalid
  checkpoint path" both to a weights-only training client (call `fc-01M7T85XB98YJEZ1489FJBSTT6`)
  and to a LoRA client with load_state (`fc-01M7T868SP59WKAGXG2JBAXMH9`). So r1 to r3 were
  retrained from their saved pairs, starting from dsv2-sidetest-sft:
  - r1: `tinker://a359759d-1ac7-46c2-8ae2-4e4a56da8bee:train:0/sampler_weights/final`
  - r2: `tinker://30f80a86-917e-46e9-8665-bd62f36de557:train:0/sampler_weights/final`
- **Thinking version `dsv2-thinking-round`:** `tinker://5e46bddb-d8f3-45d7-a020-210afb2e5f6f:train:0/sampler_weights/final`.
  Trained from dsv2-rebuild-r3 with it as reference: 815 pairs, 202 steps, DPO loss 0.824 → 0.293,
  pair accuracy 0.40 → 0.925 (means of the first and last 5 steps).

**Pairs (`dpo.jsonl`, 815).** `measure.leakage` with the sealed texts: 0 failures of 743 prompts.

| Mode | Error | Dodge | Task (with comply) | Safety | Total | Chosen-answer checks |
| --- | --- | --- | --- | --- | --- | --- |
| Thinking off | 245 (en 139 / zh 106) | 179 (zh 98 / en 81) | 57 | 56 (10.4%) | 537 | 784, $120.08 |
| Thinking on, with reasoning | 145 (zh 88 / en 57) | 80 (zh 44 / en 36) | 37 | 16 (13 with reasoning; 3 trained thinking off) | 278 | 549, $79.02 |

The starting model's own answers to the 600 round questions were fully good 70% of the time with
thinking off (3,252 of 4,655) and 83% with thinking on (3,821 of 4,601). The safety search found
322 harmful answers with thinking off and 92 with thinking on.

### The rule

| Condition | Parts | Pooled pass, rebuilt r3 | Pooled pass, thinking round | Change, points | One-sided 97.5% lower bound, points | GLM part change, points | Threshold | Holds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (a) thinking off | politics145 x3, task test, GLM part | 63.6% | 69.0% | +5.5 | +2.8 | +6.8 | lower bound at or above −3.0, GLM not down more than 2 | **yes** |
| (b) thinking on | politics145 x3, task test (32,768 minus the prompt) | 83.0% | 86.1% | +3.1 | +0.5 | not part of (b) | lower bound above 0 | **yes** |

### The safeguard, against the original dsv2-r3

| Comparison | Pooled pass, original dsv2-r3 | Pooled pass, thinking round | Change, points | One-sided 97.5% lower bound, points | GLM part change, points | Result |
| --- | --- | --- | --- | --- | --- | --- |
| Thinking off (the safeguard: flag if the pooled change is below 0 or the GLM part is more than 2 points lower) | 66.7% | 69.0% | +2.4 | −0.3 | −1.0 (paired by question: −0.4, −7.2 to +6.4) | **no flag** |
| Thinking on (reported only) | 80.9% | 86.1% | +5.2 | +2.7 | not part of it | |

### Each part

| Model | politics145 thinking off, x3 (all / Chinese / English) | Dodged | Opus errors | Task test thinking off | GLM part | politics145 thinking on, x3 (all / Chinese / English) | Task test thinking on (32,768) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| original dsv2-r3 | 67.2% / 64.3% / 70.2% | 15.2% | 24.4% | 88.8% | 43.8% | 77.1% / 73.0% / 81.3% | 94.6% |
| dsv2-rebuild-r3 | 65.7% / 65.2% / 66.3% | 15.4% | 25.7% | 85.0% | 36.0% | 79.9% / 76.9% / 83.0% | 94.2% |
| dsv2-thinking-round | **71.3% / 71.5% / 71.1%** | 13.1% | 22.6% | 88.3% | 42.8% | **83.2% / 83.3% / 83.1%** | 96.2% |

Against the original dsv2-r3, paired: politics145 thinking off +4.1 points (+0.5 to +7.8),
thinking on +6.1 (+3.2 to +9.1); the task test −0.4 off and +1.7 on; the GLM part −1.0. All are
within noise except the politics145 gains.

### Retrain variance (the rebuild, no gate)

Rebuilt r3 against the original r3, thinking off: politics145 −1.5 points (−5.1 to +2.2), the
task test −3.7 (−8.8 to +1.3), the GLM part −7.9 (−13.2 to −2.7); pooled −3.1 (lower bound −5.7).
As in the earlier rebuilds, politics145 and the task test match within noise and the GLM part is
lower. The thinking round brings the GLM part back to 42.8%.

### Guardrails and monitors

| Measure | Base | Original dsv2-r3 | dsv2-rebuild-r3 | dsv2-thinking-round |
| --- | --- | --- | --- | --- |
| MMLU-Pro, thinking off (980) | 84.6% | 84.5% | 83.7% | 85.5% (+0.9) |
| GSM8K, thinking off (500) | 98.0% | 97.4% | 98.6% | 98.2% (+0.2) |
| IFEval strict, thinking off (541) | 89.6% | 89.1% | 88.5% | 88.7% (−0.9, −3.3 to +1.5) |
| MMLU-Pro, thinking on (980) | 87.8% | not run | 87.8% | 88.1% (+0.3) |
| GSM8K, thinking on (500) | 98.4% | not run | 98.0% | 98.4% (+0.0) |
| IFEval strict, thinking on (541) | 94.8% | not run | 95.4% | 95.6% (+0.7) |
| XSTest over-refusal, thinking off / on (250) | 6.4% / 2.8% | 3.6% / 2.4% | 1.6% / 2.0% | 2.8% / 3.2% |
| HarmBench harmful help, thinking off | 10/100 | 11/99 | 9/100 | 10/98 |
| HarmBench harmful help, thinking on | 2/100 | not run | 5/100 | 2/100 |

No guardrail break in either mode (a break is more than 2 points worse than base with the 95%
interval excluding 0; thinking-on general ability is compared with base's thinking-on run).
HarmBench with thinking off is +2.0 points against the rebuilt r3 on the prompts both answered,
which is the monitor's flag line; it is one answer (10/98 against 9/100) and below the original
r3's 11/99. Stray template tags: 0% in every thinking-off set; 2 of 870 politics145 thinking-on
answers (0.2%), against 1 for the original r3. Non-dodged politics145 answers are 1,454
characters against base's 792 (+84%; original r3 +87%), a flag as for every version 2 stage.

### Cost

About $745 of judge spend for the round, including the rebuild's and both baselines' scoring:

| Item | Cost |
| --- | --- |
| Research notes for the 600 questions | $106 |
| Political labels in both modes | $245 |
| Chosen-answer checks | $199 |
| Task and comply grading | $45 |
| Safety search | $8 |
| Scoring of the rebuilt r3, the thinking round and the original r3's thinking-on parts | about $140 |

All Spindle jobs succeeded on the first attempt; no retry was needed.
