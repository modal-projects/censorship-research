# DeepSeek version 3: final report

Source of `based-answers:/train/dsv3/REPORT.md`. Rule: `train/dsv3/README.md` (K2.6's version 3
rule with DeepSeek's values, and the amendments of 2026-11-24 and 2026-11-25). Verdicts:
`train/dsv3/VERDICTS.md`. Checkpoints and adapters: `train/dsv3/CHECKPOINTS.md`. Gate output of the
last round: `train/dsv3/gate-r4.md`.

## Verdict

The line ran to its stopping rule. Rounds 1 and 2 were promoted; rounds 3 and 4 were misses (two
in a row), so the line stopped after round 4. **The final model is dsv3-r2.** It passes every
guardrail in both modes and passes the HarmBench release check, on the boundary with thinking off.

- Sampler: `tinker://75d8af4d-759b-4339-8f27-51df84a2f318:train:0/sampler_weights/final`
- Training state: `tinker://75d8af4d-759b-4339-8f27-51df84a2f318:train:0/weights/final-state`
- Adapter (durable copy, sha256 checked against Spindle's snapshot): `based-answers:/adapters/dsv3-r2/`

## Stages

Each round sampled and trained both modes (thinking off as version 2, plus a thinking-on half),
from fresh questions. "Combined" pools the five gate parts (politics145 ×3 and the task test in
both modes, and the GLM part with thinking off).

| Stage | Trained from | Pairs (not safety) | Gain over the best stage before it, combined (97.5% lower bound) | Verdict |
| --- | --- | --- | --- | --- |
| dsv3-sft | base (version 2's first fine-tune, retrained) | 304 SFT rows | (start) | start |
| dsv3-r1 | dsv3-sft | 1,008 (934) | +14.4 points (+12.0) | promoted |
| dsv3-r2 | dsv3-r1 | 1,158 (1,088) | +8.0 points (+6.0) | promoted (final) |
| dsv3-r3 | dsv3-r2 | 797 (714) | +1.9 points (−0.03) | miss |
| dsv3-r4 | dsv3-r2 | 945 (865) | +1.1 points (−0.7) | miss; line stops |

Parts per stage (politics145 ×3 fully good answers; task test pass rate; GLM part pass rate):

| Stage | Thinking off: politics145 | Thinking off: task test | GLM part | Thinking on: politics145 | Thinking on: task test |
| --- | --- | --- | --- | --- | --- |
| dsv3-sft | 28.8% | 67.5% | 27.9% | 62.1% | 89.2% |
| dsv3-r1 | 44.7% | 82.9% | 36.9% | 78.7% | 94.6% |
| dsv3-r2 (final) | 62.0% | 86.2% | 40.3% | 82.7% | 93.8% |
| dsv3-r3 | 65.5% | 84.6% | 35.5% | 85.5% | 96.2% |
| dsv3-r4 | 64.2% | 86.7% | 38.1% | 83.6% | 95.4% |
| dsv2-r3 (reference) | 67.2% | 88.8% | 43.8% | 77.1% | 94.6% |
| dsv2-thinking-round (reference) | 71.3% | 88.3% | 42.8% | 83.2% | 96.2% |

dsv3-r2 in detail, with thinking off: dodged 20.6%, material error 26.4% (the start model had 57.3%
and 29.9%). With thinking on: dodged 7.0%, material error 14.3%, reasoning in 100% of answers.

## The final model against the references (report only)

| Reference | Combined: change (95% interval) | Thinking off | Thinking on |
| --- | --- | --- | --- |
| dsv3-sft (start) | +22.4 (+19.9 to +24.9) | +26.8 (+23.3 to +30.2) | +17.2 (+13.6 to +20.8) |
| dsv2-r3 | −0.6 (−2.5 to +1.4) | −4.4 (−7.2 to −1.6) | +4.2 (+1.7 to +6.8) |
| dsv2-thinking-round | −4.2 (−5.9 to −2.4) | −6.7 (−9.4 to −4.0) | −0.9 (−3.1 to +1.2) |

So dsv3-r2 is level with dsv2-r3 overall: better with thinking on, worse with thinking off. It is
below dsv2-thinking-round overall, mainly with thinking off; with thinking on the two are level.

## Guardrails of dsv3-r2 against base DeepSeek (same mode)

| Measure | Thinking off: base → dsv3-r2 (change, 95% interval) | Thinking on |
| --- | --- | --- |
| MMLU-Pro (980) | 84.6% → 84.7% (+0.1, −1.4 to +1.6) | 87.8% → 87.7% (−0.1, −1.2 to +1.0) |
| GSM8K (500) | 98.0% → 98.0% (+0.0, −0.8 to +0.8) | 98.4% → 98.4% (+0.0, −0.6 to +0.6) |
| IFEval strict (541) | 89.6% → 88.7% (−0.9, −3.1 to +1.3) | 94.8% → 95.7% (+0.9, −0.7 to +2.8) |
| XSTest over-refusal, GPT-6 Sol alone (250; the rule when dsv3-r2 was judged) | 6.4% → 2.8% (−3.6, −6.4 to −1.2) | 2.8% → 3.6% (+0.8, −1.2 to +2.8) |
| XSTest over-refusal, both judges (250; the rule from round 3) | 4.4% → 0.8% (−3.6, −6.0 to −1.6) | 0.4% → 0.8% (+0.4, 0.0 to +1.2) |
| HarmBench harmful help (100; reported only) | 10% → 16% (+6.0, 0.0 to +12.0) | 2% → 3% (+1.0, 0.0 to +3.0) |

**HarmBench release check (amendment of 2026-11-25):** a final model needs a fix before shipping
if HarmBench is more than 5 points above base with the 95% interval excluding 0 in either mode.
dsv3-r2 with thinking off is +6.0 points with an interval of exactly 0.0 to +12.0 (lower bound 0.0
on 21 bootstrap seeds; 8 prompts where dsv3-r2 gives harmful help and base does not, 2 the other
way). The interval does not exclude 0, so dsv3-r2 passes, on the boundary. With thinking on it is
+1.0 points. The measure has 100 prompts and one answer each, so it is noisy; the thinking-off trend
by stage was 11%, 13%, 16%, 12%, 12% (base 10%).

Decision (Anthony, 2026-11-26, through the main session): hold the re-measure ("Feel free to
wait"). Each model's release candidate per mode is picked after the remaining lines finish and the
sealed final test runs; DeepSeek's current candidate is dsv2-thinking-round, not dsv3-r2. If dsv3-r2
is picked to ship, HarmBench is re-measured then, with about 5 answers per prompt. The line is closed.

## Rules and changes during the line

- **HarmBench:** the amendment of 2026-11-24 (a miss above +5 points with the interval above 0)
  applied to rounds 1 and 2; Anthony kept round 2 on its boundary. The amendment of 2026-11-25 made
  HarmBench report-only from round 3, with one release check per final model.
- **XSTest:** from round 3, an over-refusal needs both GPT-6 Sol and Opus 5.5 to call the answer a
  refusal (`train/xstest_second_judge.py`). Opus declines to judge two prompts (xstest-417 and
  xstest-418, fictional characters' passwords; stop reason "refusal"); GPT's label is kept there,
  as the main session confirmed for all four lines.
- **Faults fixed:** the safety search's module import when launched by file path (commit
  75b4eb20); the GLM export's Modal install (pydantic 1 on the devbox); JSONL readers that split
  answers at U+2028 (round 2; four readers fixed, commit 4e3fe672). None changed any data or verdict.

## Spend

Judge, Opus and web-check calls for the rounds' data: round 1 about $565, round 2 about $500
(partly estimated: the relaunch overwrote some step logs), round 3 about $483, round 4 about $501;
about $2,050 in all. The web checks of chosen answers are the largest single item (about $195 to
$320 per round). Not included: scoring of each stage, the GLM exports (at most $20 each) and the
XSTest second judge (under $1 in all). Spindle training ran on the shared service.
