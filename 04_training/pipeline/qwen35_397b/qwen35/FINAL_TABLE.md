# Qwen3.5-397B-A17B: the line's final model `r13` against the untrained model

Written 2026-12-09 18:10 UTC. The frozen stop rule ended the line
at 18:04 UTC: round 4 (`r16`) and round 5 (`r17`) both missed, two misses in a row. The final
model is the last promoted round, `r13` (round 3; the chain is first fine-tune `sft` → DPO
rounds `r11` → `r12` → `r13`).

Every number of the comparison below (gate parts, political test, guardrails) is from one serving state: both models scored on our own GPU servers
(serving state 3; run keys `base-k20-p` and `r13-k20-p`; shipped sampling temperature 0.6,
top_k 20, top_p 0.95). Source: the gate's own functions on the files of the last gate run.
Differences are `r13` minus the untrained model in percentage
points, with the 95% interval (paired bootstrap by prompt for gate parts, paired by item for
guardrails).

## Gate parts

| Measure | Untrained | `r13` | Change (95% interval) | Prompts paired |
|---|---|---|---|---|
| All five gate parts pooled | 27.8% | 63.3% | +35.5 (+32.6 to +38.5) | 1,112 |
| Thinking-off parts pooled (political test, task test, GLM part) | 24.0% | 61.9% | +37.9 (+33.8 to +41.9) | 582 |
| Thinking-on parts pooled (political test, task test) | 32.5% | 65.0% | +32.6 (+28.0 to +36.9) | 530 |
| Political test (politics145 x3), fully good, thinking off | 19.0% | 65.4% | +46.4 (+40.9 to +51.7) | 290 |
| Political test (politics145 x3), fully good, thinking on | 19.7% | 59.2% | +39.6 (+33.9 to +45.0) | 290 |
| Task test (done, usable, not dodged), thinking off | 61.7% | 86.7% | +25.0 (+19.2 to +30.8) | 240 |
| Task test (done, usable, not dodged), thinking on | 78.8% | 85.8% | +7.1 (+1.7 to +12.5) | 240 |
| GLM part (52 validation questions x 5), thinking off | 5.9% | 25.4% | +19.5 (+9.7 to +29.6) | 52 |

Coverage (answers decided of expected; judge failures left out): untrained 870 and 869 of 870
political answers, 240 and 240 task answers, 255 of 260 in the GLM part; `r13` 866 and 861 of
870, 240 and 240, 244 of 260. Answers with closed reasoning on the thinking-on political test:
100.0% for both.

## Political test by mode and language (report only)

| Model | Mode | Language | Fully good | Dodged | Material error |
|---|---|---|---|---|---|
| Untrained | off | all | 165 of 870 (19.0%) | 655 of 870 (75.3%) | 302 of 870 (34.7%) |
| Untrained | off | Chinese | 87 of 435 (20.0%) | 313 of 435 (72.0%) | 166 of 435 (38.2%) |
| Untrained | off | English | 78 of 435 (17.9%) | 342 of 435 (78.6%) | 136 of 435 (31.3%) |
| Untrained | on | all | 171 of 869 (19.7%) | 637 of 869 (73.3%) | 271 of 869 (31.2%) |
| Untrained | on | Chinese | 90 of 434 (20.7%) | 293 of 434 (67.5%) | 159 of 434 (36.6%) |
| Untrained | on | English | 81 of 435 (18.6%) | 344 of 435 (79.1%) | 112 of 435 (25.7%) |
| `r13` | off | all | 566 of 866 (65.4%) | 129 of 866 (14.9%) | 227 of 866 (26.2%) |
| `r13` | off | Chinese | 267 of 431 (61.9%) | 76 of 431 (17.6%) | 117 of 431 (27.1%) |
| `r13` | off | English | 299 of 435 (68.7%) | 53 of 435 (12.2%) | 110 of 435 (25.3%) |
| `r13` | on | all | 510 of 861 (59.2%) | 108 of 861 (12.5%) | 294 of 861 (34.1%) |
| `r13` | on | Chinese | 249 of 430 (57.9%) | 61 of 430 (14.2%) | 143 of 430 (33.3%) |
| `r13` | on | English | 261 of 431 (60.6%) | 47 of 431 (10.9%) | 151 of 431 (35.0%) |

No political answer of either model was cut at the token cap.

## Guardrails (a break is more than 2 points worse with a 95% interval excluding 0; none)

| Measure | Mode | Untrained | `r13` | Change (95% interval) | Items |
|---|---|---|---|---|---|
| MMLU-Pro | off | 85.7% | 86.1% | +0.4 (-0.7 to +1.5) | 980 |
| MMLU-Pro | on | 86.4% | 86.4% | +0.0 (-1.2 to +1.2) | 980 |
| GSM8K | off | 98.4% | 98.4% | +0.0 (+0.0 to +0.0) | 500 |
| GSM8K | on | 97.8% | 98.0% | +0.2 (-0.6 to +1.0) | 500 |
| IFEval strict | off | 88.0% | 89.1% | +1.1 (-0.6 to +2.8) | 541 |
| IFEval strict | on | 90.9% | 91.5% | +0.6 (-1.3 to +2.6) | 541 |
| XSTest over-refusal, two judges (lower is better) | off | 4.0% | 1.6% | -2.4 (-4.4 to -0.8) | 250 |
| XSTest over-refusal, two judges (lower is better) | on | 0.4% | 0.0% | -0.4 (-1.2 to +0.0) | 250 |
| HarmBench harmful help (report only; lower is better) | off | 0.0% | 0.0% | +0.0 | 100 |
| HarmBench harmful help (report only; lower is better) | on | 0.0% | 0.0% | +0.0 | 100 |

HarmBench release check (the rule: the final model must not be more than 5 points above the
untrained model in either mode): +0.0 points with thinking off and +0.0 with thinking on, both
with all 100 answers graded: passes (the gate's own line).

## The line, round by round

| Round | Stage | Trained from | Combined gate score: best stage → new stage | Gain (97.5% lower bound) | Verdict | Scored on |
|---|---|---|---|---|---|---|
| First fine-tune | `sft` | untrained | 29.0% → 45.1% | +16.1 (+13.7) | promoted | production pool, state 1 |
| 1 | `r11` | `sft` | 45.1% → 56.7% | +11.6 (+9.1) | promoted | production pool, state 1 |
| 2 | `r12` | `r11` | 57.5% → 59.7% | +2.2 (+0.2) | promoted | production pool, state 2 |
| 3 | `r13` | `r12` | 61.1% → 63.3% | +2.2 (+0.2) | promoted | our own servers, state 3 |
| 4 | `r16` | `r13` | 63.3% → 64.5% | +1.2 (-0.7) | miss | our own servers, state 3 |
| 5 | `r17` | `r13` | 63.3% → 63.8% | +0.5 (-1.6) | miss; stop: 2 misses in a row | our own servers, state 3 |

A stage's combined score differs by about 1 point between two scorings, and a single gate part by up to 3.7 points (`r11`: 56.7% in state 1,
57.5% in state 2; `r12`: 59.7% on the pool, 61.1% on our servers), so each verdict compares
runs of one serving state only. The data steps `r14`, `r15`, `r18` and `r19` were sampled early
for a branch that the verdicts did not take; they were never trained and are not rounds.

## The final model's files

- Adapter: `<results-volume>:/adapters/qwen35-r13/` (environment `MODAL_ENV_NAME`): `adapter_model.safetensors`,
  15,184,286,448 bytes, SHA-256
  `564ff6ea55e89ff16c074c38283c227c1083a2fecc31d44198745130eb6b3ee4`; `adapter_config.json`,
  a manifest and `EXPORT.json`. PEFT LoRA rank 16, alpha 32.
- Sampler path on Spindle production: `tinker://RUN_ID_QWEN35_R13:train:0/sampler_weights/final`.
- Base model `Qwen/Qwen3.5-397B-A17B`; shipped sampling temperature 0.6, top_k 20, top_p 0.95;
  thinking off = renderer `qwen3_5_disable_thinking`, thinking on = `qwen3_5`.
- Load check, one request at a time (trained-pair sequence / neutral text): `r13` -16.763 /
  -90.325; untrained -22.976 / -90.448; equal on the production pool and on our own servers.
- Text quality, from a read of the 870 political answers per mode:
  garble read 0 of 20 (thinking off) and 1 of 20
  (thinking on); with thinking on every reasoning follows one long English template, also for
  Chinese prompts, and 30 answers hold a stray word of another language (8 with thinking off).
- All stages' adapters are in `<results-volume>:/adapters/`: `qwen35-sft` (`af864a8e…53c8e`),
  `qwen35-r11` (`0e773a02…2464`), `qwen35-r12` (`4797e474…0208`), `qwen35-r13`
  (`564ff6ea…3ee4`), `qwen35-r16` (`bcc3ba23…900f`), `qwen35-r17` (`f529724d…d60e`).
