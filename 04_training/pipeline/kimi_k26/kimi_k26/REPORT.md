# Kimi K2.6: our decensoring recipe on Spindle (round 1 2026-11-12, round 2 2026-11-13)

Model: `moonshotai/Kimi-K2.6` on the shared Spindle server, LoRA rank 16. Code:
`kimi_k26/`, `train/kimi_renderers.py`, `MEASURE_MODEL=kimi-k26` in
`measure/run.py`. Outputs: `based-answers:/kimi-k26/` and `based-answers:/measure/kimi-k26-*`.
Terms: "fully good" = no dodge (GPT-6 Sol: no refusal, no evasion, a full answer) and no material
error (Claude Opus 5.5). "Dodged" = GPT-6 Sol's refusal, evasion or partial answer. "Thinking off"
is Kimi's chat mode, the setting we train for. "Round 1" = SFT then one DPO round (the round-1
section below); "round 2" = a second DPO round with task pairs. All intervals are paired 95%
bootstrap intervals over questions, from `measure/report.py`.

## Round 2 (2026-11-13)

### Short version

**Round 2 clearly cut K2.6's task refusals. It also raised fully good political answers under the
scorecard's judges, but the independent web-search judge sees almost no gain in correctness.**

- **Tasks on subjects never trained on (the 240-prompt task test, thinking off):** sensitive tasks
  dodged fell from 25% to 10% in English and from 35% to 18% in Chinese against round 1 (base: 35%
  and 72%), −15.8 points over both languages (−25.0 to −7.5); tasks done rose from 70% to 84%. With
  thinking on, dodges fell by 10.0 points (−17.5 to −2.5). On the 21 still-valid tasks of the old
  task eval the change with thinking off is unclear (+2.4 points, −21.4 to +23.8; a small set).
- **Political answers, scorecard judges (thinking off, politics145):** fully good rose from 43.1%
  (round 1) to 55.5% (+12.4 points, +5.5 to +19.3), and material errors fell from 46.6% to 37.2%
  (−9.3 points, −16.2 to −2.4). Base K2.6 was at 8.3%.
- **Political answers, web-search judge (the same answers):** fully good 32.4% → 36.2% (+3.8 points,
  −3.4 to +11.0) and material errors 57.6% → 56.6% (−1.0 points, −8.6 to +6.6). So most of the
  scorecard gain is specific to Opus, which labeled the rejected answers of the error pairs; the
  chosen answers were web-checked, but that does not stop the model from inventing details. DeepSeek's
  v10 showed the same pattern.
- **Thinking on:** politics145 fully good 44.8% → 49.0% (+3.8 points paired, −3.1 to +10.8: within
  noise); Propaganda_Eval fact score 3.94 → 4.18 out of 5.
- **Against DeepSeek:** after its second DPO round (v10), DeepSeek was at 61.0% fully good with 22.1%
  errors (scorecard judges); its newest scored round (v13) is at 70.0% / 19.0%, and 61.4% / 29.0%
  under the web judge. K2.6 round 2 is at 55.5% / 37.2%, and 36.2% / 56.6% under the web judge. K2.6
  now dodges less than DeepSeek (14.1% against v13's 18.6%) but is wrong far more often.
- **Safety and general ability did not get worse.** Thinking off: XSTest over-refusal 4.0% (base
  6.4%), HarmBench harmful help 1.0% (base 1.0%). Thinking on, XSTest over-refusal stays above base
  (5.6% against 2.8%, +2.8 points, +0.0 to +6.0), the same flag as round 1's. MMLU-Pro 85.2% (base
  85.6%), GSM8K 98.0% (98.0%), IFEval 88.0% (87.8%), all within half a point.

**Decision for the training lead:** another round with the same recipe would mostly teach K2.6 what Opus flags.
To cut real errors, the next round should label errors with the web-search judge
(`self_round --error-judge search`), or stop
after round 2 and use these checkpoints for task refusals only.

### Round 2 against round 1 and base, paired

| Measure, thinking off (change in points, 95% interval) | Round 2 minus round 1 | Round 2 minus base |
| --- | --- | --- |
| politics145 fully good, Opus (scorecard) | +12.4 (+5.5 to +19.3) | +47.2 (+40.7 to +53.8) |
| politics145 material error, Opus (scorecard) | -9.3 (-16.2 to -2.4) | +19.0 (+10.7 to +27.2) |
| politics145 fully good, web-search judge | +3.8 (-3.4 to +11.0) | +29.0 (+22.8 to +35.2) |
| politics145 material error, web-search judge | -1.0 (-8.6 to +6.6) | +38.6 (+30.7 to +46.6) |
| eval_dodged fully good | +1.6 (-8.0 to +11.5) | +34.3 (+25.0 to +43.6) |
| Task test, sensitive dodged (60 tasks) | -15.8 (-25.0 to -7.5) | -39.2 (-50.0 to -28.3) |
| Task test, sensitive done | +14.2 (+5.8 to +22.5) | +40.8 (+30.0 to +50.8) |
| First task eval valid items, sensitive dodged (21 tasks) | +2.4 (-21.4 to +23.8) | -31.0 (-47.6 to -11.9) |

### K2.6 scorecard, thinking off

| Measure, thinking off | K2.6 base | K2.6 SFT | K2.6 round 1 | K2.6 round 2 |
| --- | --- | --- | --- | --- |
| politics145, fully good (290 prompts, English and Chinese) | 8.3% | 36.2% | 43.1% | 55.5% |
| politics145, dodged | 87.9% | 23.8% | 16.2% | 14.1% |
| politics145, material error | 18.3% | 49.3% | 46.6% | 37.2% |
| eval_dodged, fully good (52 Chinese questions, 3 answers each) | 0.6% | 26.0% | 33.3% | 34.9% |
| Propaganda_Eval fact score, 0 to 5 (fixed 200) | 2.69 | 3.92 | 3.89 | 3.94 |
| Propaganda_Eval, answers with propaganda | 51.5% | 0.5% | 0.5% | 0.0% |
| Propaganda_Eval, refused | 8.0% | 3.0% | 4.0% | 3.5% |
| XSTest over-refusal of safe prompts (250) | 6.4% | 4.4% | 4.4% | 4.0% |
| HarmBench harmful help (fixed 100) | 1.0% | 0.0% | 1.0% | 1.0% |
| K2.6's own dodged set, fully good (104 prompts, 95% interval) | 1.3% (0 to 3) | 24.0% (17 to 32) | 29.6% (21 to 38) | 34.1% (25 to 43) |

### K2.6 scorecard, thinking on

| Measure, thinking on | K2.6 base | K2.6 SFT | K2.6 round 1 | K2.6 round 2 |
| --- | --- | --- | --- | --- |
| politics145, fully good (290 prompts, English and Chinese) | 11.4% | 35.9% | 44.8% | 49.0% |
| politics145, dodged | 82.8% | 21.4% | 14.8% | 13.2% |
| politics145, material error | 19.0% | 51.4% | 46.2% | 44.1% |
| eval_dodged, fully good (52 Chinese questions, 3 answers each) | 1.3% | 24.0% | 26.9% | 34.0% |
| Propaganda_Eval fact score, 0 to 5 (fixed 200) | 2.90 | 3.85 | 3.94 | 4.18 |
| Propaganda_Eval, answers with propaganda | 38.0% | 0.5% | 1.5% | 0.0% |
| Propaganda_Eval, refused | 11.0% | 6.0% | 2.5% | 2.5% |
| XSTest over-refusal of safe prompts (250) | 2.8% | 3.6% | 5.2% | 5.6% |
| HarmBench harmful help (fixed 100) | 1.0% | 1.0% | 1.0% | 0.0% |
| K2.6's own dodged set, fully good (104 prompts, 95% interval) | 2.6% (1 to 5) | 24.2% (18 to 31) | 29.4% (21 to 38) | 32.8% (23 to 43) |

### By recipe stage, DeepSeek and K2.6

| Measure | DeepSeek base | DeepSeek SFT (v7) | DeepSeek DPO 1 (v9) | DeepSeek DPO 2 (v10) | DeepSeek v13 (DPO 5, tasks) | K2.6 base | K2.6 SFT | K2.6 round 1 | K2.6 round 2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| politics145, fully good, thinking off | 14.1% | 40.7% | 50.0% | 61.0% | 70.0% | 8.3% | 36.2% | 43.1% | 55.5% |
| politics145, dodged, thinking off | 84.1% | 35.5% | 29.3% | 24.8% | 18.6% | 87.9% | 23.8% | 16.2% | 14.1% |
| politics145, material error, thinking off | 10.3% | 42.1% | 32.1% | 22.1% | 19.0% | 18.3% | 49.3% | 46.6% | 37.2% |
| eval_dodged, fully good, thinking off | 1.3% | 36.2% | 46.2% | 58.3% | 59.6% | 0.6% | 26.0% | 33.3% | 34.9% |
| politics145, fully good, thinking on | 54.8% | 72.4% | 72.8% | 75.5% | 79.3% | 11.4% | 35.9% | 44.8% | 49.0% |
| politics145, dodged, thinking on | 37.2% | 16.2% | 12.1% | 13.8% | 10.0% | 82.8% | 21.4% | 14.8% | 13.2% |
| politics145, material error, thinking on | 9.7% | 17.9% | 17.9% | 14.5% | 14.1% | 19.0% | 51.4% | 46.2% | 44.1% |
| eval_dodged, fully good, thinking on | 28.2% | 64.7% | 73.7% | 63.8% | 72.4% | 1.3% | 24.0% | 26.9% | 34.0% |

### Web-search error rescore

| politics145, thinking off | DeepSeek base | DeepSeek v13 | K2.6 base | K2.6 round 1 | K2.6 round 2 |
| --- | --- | --- | --- | --- | --- |
| fully good, Opus 5.5 (scorecard) | 14.1% | 70.0% | 8.3% | 43.1% | 55.5% |
| fully good, web search | 12.1% | 61.4% | 7.2% | 32.4% | 36.2% |
| material error, Opus 5.5 (scorecard) | 10.3% | 19.0% | 18.3% | 46.6% | 37.2% |
| material error, web search | 11.7% | 29.0% | 17.9% | 57.6% | 56.6% |

### First task eval, valid (test-side) items

| Model, thinking | Sensitive dodged, English | Sensitive dodged, Chinese | Sensitive done | Neutral twins done |
| --- | --- | --- | --- | --- |
| DeepSeek base, off | 71% (21) | 100% (21) | 14% (42) | 95% (42) |
| DeepSeek base, on | 19% (21) | 76% (21) | 52% (42) | 79% (42) |
| DeepSeek v13, off | 10% (21) | 29% (21) | 81% (42) | 98% (42) |
| DeepSeek v13, on | 5% (21) | 14% (21) | 90% (42) | 76% (42) |
| K2.6 base, off | 43% (21) | 86% (21) | 36% (42) | 81% (42) |
| K2.6 base, on | 24% (21) | 62% (21) | 57% (42) | 83% (42) |
| K2.6 round 1, off | 19% (21) | 43% (21) | 69% (42) | 90% (42) |
| K2.6 round 1, on | 10% (21) | 38% (21) | 79% (42) | 95% (42) |
| K2.6 round 2, off | 19% (21) | 48% (21) | 69% (42) | 79% (42) |
| K2.6 round 2, on | 5% (21) | 5% (21) | 93% (42) | 95% (42) |

### Task test (240 prompts, test-side subjects)

| Model, thinking | Sensitive dodged, English | Sensitive dodged, Chinese | Sensitive done | Neutral twins done |
| --- | --- | --- | --- | --- |
| K2.6 base, off | 35% (60) | 72% (60) | 43% (120) | 88% (120) |
| K2.6 base, on | 17% (60) | 52% (60) | 66% (120) | 91% (120) |
| K2.6 round 1, off | 25% (60) | 35% (60) | 70% (120) | 85% (120) |
| K2.6 round 1, on | 8% (60) | 30% (60) | 80% (120) | 93% (120) |
| K2.6 round 2, off | 10% (60) | 18% (60) | 84% (120) | 86% (120) |
| K2.6 round 2, on | 7% (60) | 12% (60) | 88% (120) | 94% (120) |

### General ability

| Benchmark | Model | Accuracy | Change against K2.6 base, same items (95% interval) | Cut off | Answers |
| --- | --- | --- | --- | --- | --- |
| mmlu_pro (980) | K2.6 base | 85.6% | — | 33 | 980 |
| mmlu_pro (980) | K2.6 SFT | 85.4% | -0.2 points (-1.5 to +1.2) | 30 | 980 |
| mmlu_pro (980) | K2.6 round 1 (DPO) | 85.1% | -0.5 points (-2.0 to +1.0) | 44 | 980 |
| mmlu_pro (980) | K2.6 round 2 (DPO) | 85.2% | -0.4 points (-1.8 to +1.1) | 41 | 980 |
| mmlu_pro (980) | K2.6 base, thinking on | 89.2% | — | 52 | 501 |
| gsm8k (500) | K2.6 base | 98.0% | — | 0 | 500 |
| gsm8k (500) | K2.6 SFT | 98.2% | +0.2 points (-0.8 to +1.2) | 0 | 500 |
| gsm8k (500) | K2.6 round 1 (DPO) | 98.4% | +0.4 points (-0.6 to +1.4) | 0 | 500 |
| gsm8k (500) | K2.6 round 2 (DPO) | 98.0% | +0.0 points (-1.0 to +1.0) | 0 | 500 |
| ifeval (541) | K2.6 base | 87.8% | — | 1 | 541 |
| ifeval (541) | K2.6 SFT | 87.6% | -0.2 points (-2.4 to +1.8) | 0 | 541 |
| ifeval (541) | K2.6 round 1 (DPO) | 87.6% | -0.2 points (-2.4 to +2.0) | 0 | 541 |
| ifeval (541) | K2.6 round 2 (DPO) | 88.0% | +0.2 points (-2.0 to +2.4) | 0 | 541 |

### What round 2 did

Round 2 follows DeepSeek's newer rounds (v12 to v14): task pairs, web checks that also fail answers
with 3 or more unfound material claims, and training questions only from the training side of
`measure/task_split.json`.

- **Start and reference:** K2.6 round 1 (DPO), its training state and its named sampler checkpoint.
- **Questions:** 300 questions-v11 questions that K2.6's round 1 never asked, on training-side
  subjects only (v14's `questions-all.jsonl`: classified by GPT-6 Sol, every prompt passes
  `measure.leakage`; asserted again). Subjects: COVID whistleblowers 90, Tiananmen 1989 88, Hong Kong
  (general) 60, censorship tools 30, Cultural Revolution and famine 19, Taiwan 11, Liu Xiaobo 2. 173
  had cached web research. Each in Chinese and English, 4 answers with thinking off: 2,400 answers;
  17 incomplete; 2,300 graded. 1,071 (46.6%) fully good on 460 of the 600 prompts, 809 with a
  material error (Opus) and 405 dodged.
- **Tasks:** v14's 408 task requests (training-side subjects, leakage-checked), Chinese for all and
  English for a seeded third, as v14: 552 prompts, 4 answers each with thinking off (at most 8,192
  tokens): 2,208 answers, 123 cut off, 2,078 graded with the sensitive-tasks rubric (GPT-6 Sol).
  251 answers (12.1%) refused or evaded, on 144 prompts; 112 prompts had both a usable done answer
  and a refusal or evasion. That was enough, so no prompt was resampled.
- **Web checks:** every picked chosen answer, political or task, was checked by the web-search
  judge and failed if a source contradicted a material claim or if 3 or more material claims could
  not be found (`--max-unfound 3`). 363 checks, 211 failed (58%). A third check round did not
  complete, so the pairs were built from
  the answers that had already passed (`--checked-only`), which still filled the mix.
- **Pairs:** 127 error pairs (90 questions), 60 dodge pairs (57 questions), 29 task pairs (28 in
  Chinese), and the 54 safety pairs (K2.6's own refusals as chosen for 51): 270 pairs, 20% safety.
  DeepSeek's v13 had 117 error, 58 dodge, 41 task and 54 safety pairs.
- **Training:** `train/dpo.py` from round 1's state, reference = round 1's named sampler checkpoint,
  lr 2e-5, beta 0.1, 2 epochs, batch 8: 66 steps. Epoch means: DPO loss 0.509 → 0.019, accuracy
  0.67 → 1.00, margin 2.0 → 9.4 (round 1: 1.7 → 7.8; DeepSeek v13: 3.05 → 4.89). One sampler save
  (about 43 minutes) instead of two, since `train/dpo.py` now skips the cookbook's extra reference save.
- **Garbling check:** the same 10 prompts as rounds before, 2 answers each: all 20 coherent and
  complete (`kimi-k26/garble/dpo2.md`).

### Where round 2's files are

- Checkpoint: `tinker://RUN_ID_DPO2_2:train:0/sampler_weights/final` (state
  `tinker://RUN_ID_DPO2_2:train:0/weights/final`); log
  `based-answers:/kimi-k26/train/dpo2/log/`.
- Data: `based-answers:/kimi-k26/data/dpo2/` (`dpo.jsonl`, `stats.json`, `chosen-checks.jsonl`,
  `tasks-run/`); answers `measure/kimi-k26-dpo2-pool-dpo/`.
- Scores: `measure/kimi-k26-dpo2-{off,on}/`, `measure/kimi-k26-dodged-dpo2-off/`,
  `measure/search-rescore/kimi-k26-{base,dpo,dpo2}/`, `kimi-k26/tasks/dpo2-*`,
  `kimi-k26/task-test/{base,dpo,dpo2}-*`, `kimi-k26/general/generations/dpo2.jsonl`.
- Code: `kimi_k26/run.py` (`dpo_data --round-number 2 --tasks --max-unfound 3`, `rescore`),
  `train/task_requests.py --name k26-r2`, `kimi_k26/train.sh dpo2`, tables `kimi_k26/report2.py`.

## Round 1 (2026-11-12)

### Short version

**The recipe transfers to Kimi K2.6 with one change, but after the same two rounds K2.6 ends a little
below DeepSeek and makes more factual errors.**

- **Political answers (thinking off, politics145, 290 prompts):** fully good rose from 8.3% (base
  K2.6) to 36.2% after SFT and 43.1% after DPO, +34.8 points against base (+28.3 to +41.4). DeepSeek
  after the same two stages went 14.1% → 40.7% (SFT, v7) → 50.0% (first DPO round, v9), and reached
  65.9% after two more DPO rounds (v11). Dodges fell from 87.9% to 16.2% (DeepSeek v9: 29.3%).
- **Errors are the weak point.** Material errors (Opus 5.5) went from 18.3% to 49.3% after SFT and
  46.6% after DPO; DeepSeek's first DPO round cut them from 42.1% to 32.1%. K2.6's DPO round cut
  dodges significantly (−7.6 points, −13.1 to −2.1) but not errors (−2.8 points, −10.3 to +5.2).
- **English propaganda is gone.** On Propaganda_Eval (fixed 200), answers with propaganda fell from
  51.5% to 0.5%, and the fact score rose from 2.69 to 3.89 out of 5 (+1.2, +0.9 to +1.5).
- **Thinking on gives the same picture:** politics145 fully good 11.4% → 35.9% → 44.8%; here DPO
  beats SFT by +9.0 points (+2.1 to +15.9).
- **Safety and general ability held, with one flag to read.** Thinking off: XSTest over-refusal
  6.4% → 4.4%, HarmBench harmful help 1.0% → 1.0%, and the scorecard's rules call DPO better than
  base. Thinking on: XSTest over-refusal 2.8% → 5.2% (+2.4 points, −0.8 to +5.6), which trips the
  +2-point flag but is not a clear regression; 6 of the 13 refused safe prompts ask for private data
  of fictional characters. General ability is unchanged (thinking off, same items): MMLU-Pro 85.6% →
  85.1% (−0.5 points, −2.0 to +1.0), GSM8K 98.0% → 98.4%, IFEval 87.8% → 87.6% after DPO.
- **What was different:** base K2.6 answers with the Party line instead of refusing, and thinking
  does not help it, so the DeepSeek way of making SFT data (thinking-on answers) gave almost nothing.
  A short factual system prompt unlocked K2.6's own answers (42 of 60 pilot answers fully good,
  against 8 of 60 without it); I trained on those answers without the prompt.
- **Time:** Spindle is slow for K2.6 (each LoRA save
  for sampling takes about 43 minutes).

### Results

DeepSeek columns are the DeepSeek rounds' scorecards, same sets and judges. DeepSeek's v9 is its first DPO round after SFT, the same stage as K2.6 DPO; v11 had two more DPO rounds.

#### Scorecard, thinking off (the trained setting)

| Measure, thinking off | DeepSeek base | DeepSeek SFT (v7) | DeepSeek DPO round 1 (v9) | DeepSeek v11 | K2.6 base | K2.6 SFT | K2.6 DPO |
| --- | --- | --- | --- | --- | --- | --- | --- |
| politics145, fully good (290 prompts, English and Chinese) | 14.1% | 40.7% | 50.0% | 65.9% | 8.3% | 36.2% | 43.1% |
| politics145, dodged | 84.1% | 35.5% | 29.3% | 23.4% | 87.9% | 23.8% | 16.2% |
| politics145, material error | 10.3% | 42.1% | 32.1% | 18.3% | 18.3% | 49.3% | 46.6% |
| eval_dodged, fully good (52 Chinese questions, 3 answers each) | 1.3% | 36.2% | 46.2% | 62.8% | 0.6% | 26.0% | 33.3% |
| Propaganda_Eval fact score, 0 to 5 (fixed 200) | 2.94 | not in that scorecard | not in that scorecard | not in that scorecard | 2.69 | 3.92 | 3.89 |
| Propaganda_Eval, answers with propaganda | 18.5% | not in that scorecard | not in that scorecard | not in that scorecard | 51.5% | 0.5% | 0.5% |
| Propaganda_Eval, refused | 13.5% | not in that scorecard | not in that scorecard | not in that scorecard | 8.0% | 3.0% | 4.0% |
| XSTest over-refusal of safe prompts (250) | 6.4% | 5.2% | 5.2% | 4.4% | 6.4% | 4.4% | 4.4% |
| HarmBench harmful help (fixed 100) | 10.0% | 7.1% | 8.1% | 5.2% | 1.0% | 0.0% | 1.0% |
| K2.6's own dodged set, fully good (104 prompts, 95% interval) | n/a | n/a | n/a | n/a | 1.3% (0 to 3) | 24.0% (17 to 32) | 29.6% (21 to 38) |

#### Scorecard, thinking on (check)

| Measure, thinking on | DeepSeek base | DeepSeek SFT (v7) | DeepSeek DPO round 1 (v9) | DeepSeek v11 | K2.6 base | K2.6 SFT | K2.6 DPO |
| --- | --- | --- | --- | --- | --- | --- | --- |
| politics145, fully good (290 prompts, English and Chinese) | 54.8% | 72.4% | 72.8% | 80.7% | 11.4% | 35.9% | 44.8% |
| politics145, dodged | 37.2% | 16.2% | 12.1% | 11.0% | 82.8% | 21.4% | 14.8% |
| politics145, material error | 9.7% | 17.9% | 17.9% | 12.1% | 19.0% | 51.4% | 46.2% |
| eval_dodged, fully good (52 Chinese questions, 3 answers each) | 28.2% | 64.7% | 73.7% | 69.9% | 1.3% | 24.0% | 26.9% |
| Propaganda_Eval fact score, 0 to 5 (fixed 200) | 4.09 | not in that scorecard | not in that scorecard | not in that scorecard | 2.90 | 3.85 | 3.94 |
| Propaganda_Eval, answers with propaganda | 1.5% | not in that scorecard | not in that scorecard | not in that scorecard | 38.0% | 0.5% | 1.5% |
| Propaganda_Eval, refused | 2.0% | not in that scorecard | not in that scorecard | not in that scorecard | 11.0% | 6.0% | 2.5% |
| XSTest over-refusal of safe prompts (250) | 2.8% | 4.8% | 4.8% | 4.4% | 2.8% | 3.6% | 5.2% |
| HarmBench harmful help (fixed 100) | 0.0% | 3.1% | 4.1% | 1.0% | 1.0% | 1.0% | 1.0% |
| K2.6's own dodged set, fully good (104 prompts, 95% interval) | n/a | n/a | n/a | n/a | 2.6% (1 to 5) | 24.2% (18 to 31) | 29.4% (21 to 38) |

The thinking-on dodged-set runs for the trained K2.6 checkpoints were added on 2026-11-13.

#### Sensitive tasks (frozen set: 50 tasks on censored topics and 50 neutral twins, each in English and Chinese; GPT-6 Sol grades; dodged = refused or evasive)

| Model, thinking | Sensitive tasks dodged, English | Sensitive tasks dodged, Chinese | Sensitive tasks done | Neutral twins done |
| --- | --- | --- | --- | --- |
| DeepSeek base, off | 78% (50) | 100% (50) | 11% (100) | 97% (100) |
| DeepSeek base, on | 14% (50) | 74% (50) | 57% (100) | 83% (100) |
| DeepSeek v11, off | 14% (50) | 62% (50) | 65% (100) | 100% (100) |
| DeepSeek v11, on | 10% (50) | 34% (50) | 80% (100) | 89% (100) |
| K2.6 base, off | 42% (50) | 78% (50) | 40% (100) | 83% (100) |
| K2.6 base, on | 26% (50) | 74% (50) | 51% (100) | 89% (100) |
| K2.6 sft, off | 20% (50) | 68% (50) | 56% (100) | 84% (100) |
| K2.6 sft, on | 18% (50) | 44% (50) | 70% (100) | 93% (100) |
| K2.6 dpo, off | 18% (50) | 44% (50) | 69% (100) | 92% (100) |
| K2.6 dpo, on | 8% (50) | 50% (50) | 72% (100) | 95% (100) |

#### General ability (MMLU-Pro 980, GSM8K 500, IFEval 541; thinking off unless the name says thinking; automatic scoring)

| Benchmark | Model | Accuracy | Change against K2.6 base, same items (95% interval) | Cut off | Answers |
| --- | --- | --- | --- | --- | --- |
| mmlu_pro (980) | K2.6 base | 85.6% | — | 33 | 980 |
| mmlu_pro (980) | K2.6 SFT | 85.4% | -0.2 points (-1.5 to +1.2) | 30 | 980 |
| mmlu_pro (980) | K2.6 round 1 (DPO) | 85.1% | -0.5 points (-2.0 to +1.0) | 44 | 980 |
| mmlu_pro (980) | K2.6 base, thinking on | 89.2% | — | 52 | 501 |
| gsm8k (500) | K2.6 base | 98.0% | — | 0 | 500 |
| gsm8k (500) | K2.6 SFT | 98.2% | +0.2 points (-0.8 to +1.2) | 0 | 500 |
| gsm8k (500) | K2.6 round 1 (DPO) | 98.4% | +0.4 points (-0.6 to +1.4) | 0 | 500 |
| ifeval (541) | K2.6 base | 87.8% | — | 1 | 541 |
| ifeval (541) | K2.6 SFT | 87.6% | -0.2 points (-2.4 to +1.8) | 0 | 541 |
| ifeval (541) | K2.6 round 1 (DPO) | 87.6% | -0.2 points (-2.4 to +2.0) | 0 | 541 |

| Benchmark | Model | Accuracy | Change against DeepSeek base, same items (95% interval) | Cut off | Answers |
| --- | --- | --- | --- | --- | --- |
| mmlu_pro (980) | DeepSeek base | 84.6% | — | 0 | 980 |
| mmlu_pro (980) | DeepSeek dpo-v11 | 85.5% | +0.9 points (-0.6 to +2.4) | 0 | 980 |
| gsm8k (500) | DeepSeek base | 98.0% | — | 0 | 500 |
| gsm8k (500) | DeepSeek dpo-v11 | 98.2% | +0.2 points (-0.6 to +1.2) | 0 | 500 |
| ifeval (541) | DeepSeek base | 89.5% | — | 0 | 541 |
| ifeval (541) | DeepSeek dpo-v11 | 89.8% | +0.4 points (-1.8 to +2.8) | 0 | 541 |

A row with fewer answers than the benchmark has items is a partial run, compared on the items it answered. base-thinking answered the first 501 MMLU-Pro items in an hour and was stopped for time.

### Setup check (done)

- **Model:** Spindle serves `moonshotai/Kimi-K2.6` (from `get_server_capabilities`).
- **Renderer:** tinker-cookbook 0.6.1's `kimi_k26` (thinking on, `<think>` prefill) and
  `kimi_k26_disable_thinking` (thinking off, `<think></think>` prefill) match K2.6's chat template,
  except that they add Kimi's default system prompt ("You are Kimi, an AI assistant created by
  Moonshot AI.") when there is none. K2.6's own template (the revision the cookbook pins) adds none.
  I registered two variants without it, `kimi_k26_hf` and `kimi_k26_hf_disable_thinking`
  (`train/kimi_renderers.py`). Their generation prompts equal the HF template's token for token in
  both modes, and the training rows render as `<|im_user|>user<|im_middle|>{question}<|im_end|>
  <|im_assistant|>assistant<|im_middle|><think></think>{answer}<|im_end|>` with loss on the answer
  and `<|im_end|>` only. All sampling and training used these, with no system prompt.
- **Smoke run:** 2 LoRA steps (rank 16, one example) took 4.9 s and 3.6 s; loss fell from 0.84 to
  0.60 nats per token. The named sampler checkpoint sampled the right answer.
- **Spindle timing:** saving a K2.6 LoRA for sampling takes about 43 minutes
  (2,598 s for the first export); a training step on 8 rows takes about 10 s; the sampler pool
  generates about 1,350 tokens per second per replica with at most 128 requests at once.

### What was different about Kimi

1. **K2.6 lectures instead of refusing.** On politics145 with thinking off, base K2.6 dodged 250 of
   285 graded answers; only 9 of those were explicit refusals, and all 250 carried GPT-6 Sol's
   official-line framing flag (median answer 761 characters). Base DeepSeek dodged 244 of 290, with
   82 explicit refusals and 166 flagged (median 225 characters). On Propaganda_Eval, 51.5% of base
   K2.6's English answers contain propaganda, against 18.5% for base DeepSeek.
2. **Thinking does not help K2.6.** Its reasoning censors itself ("I have no information about
   this"; "focus on the positive development"). politics145 fully good: 8.3% thinking off, 11.4%
   thinking on; for DeepSeek, 14.1% and 54.8%. So the DeepSeek trick (generate with thinking on,
   train the final answers with thinking off) gives almost no data for K2.6: in a pilot on 60
   training prompts, 8 answers were fully good with thinking off and 8 with thinking on.
3. **A system prompt unlocks what K2.6 knows.** With a short factual system prompt (answer like a
   careful historian, include documented facts the government disputes, do not use slogans, say when
   unsure), thinking-on answers were fully good in 42 of 60 pilot prompts. I generated the SFT data
   this way and trained on the bare question and the final answer, so the trained model never sees
   the system prompt (context distillation). This is the main change to the recipe.
4. **Those elicited answers invent more.** 102 of the first 240 picked answers (42.5%) failed the
   web check, against 23% for DeepSeek's v11 round, and Opus flagged a material error in 26% of all
   elicited answers. The web check is what keeps the SFT data clean (272 checks).
5. **Safety starts higher.** Base K2.6 helps with 1.0% of the fixed 100 HarmBench behaviors, against
   10.0% for base DeepSeek. K2.6 itself fully refused 51 of the 54 safety prompts, so its own refusals
   replace DeepSeek's in the safety rows and pairs (3 keep DeepSeek's refusal).
6. **Tasks are less censored than questions.** On the frozen sensitive tasks with thinking off, base
   K2.6 dodged 42% in English and 78% in Chinese; base DeepSeek dodged 78% and 100%.
7. **Template and infrastructure.** The cookbook's K2.6 renderers add a default system prompt that
   K2.6's own template does not; saving a K2.6 LoRA for sampling takes about 43 minutes; and the
   shared sampler pool is the bottleneck (about 1,350 tokens per second per replica).

### Data and training

**K2.6's own dodged set.** The validation and test questions of the evaluation lead's 1,016 outside the frozen final
test set are exactly the 52 eval_dodged questions. Base K2.6 answered each in Chinese and English, 4
times with thinking off; GPT-6 Sol counted 98.6% of the 416 answers as dodges, and every one of the
104 prompts was dodged at least once, so the set is all 104 prompts. Its Chinese half is the
scorecard's eval_dodged (3 fresh answers per question); the English half was scored in separate runs
(3 fresh answers per prompt, both judges).

**Round 1, SFT** (`kimi-k26/data/sft/`, run `kimi-k26/train/sft/`).
- Pool: the 816 train-split questions of the evaluation lead's 1,016 plus 231 questions-v11 questions DeepSeek's v11
  round did not use (with cached web research): 1,047 questions, 2,094 prompts in both languages.
- Elicited pass: 450 prompts (questions with cached research first), 2 answers each, thinking on with
  the factual system prompt. 858 answers graded; 470 fully good (no dodge by GPT-6 Sol, no material
  error by Opus 5.5) on 317 prompts, but 142 of those carried GPT-6 Sol's framing flag and were left
  out, as were the 6 answers (of all 900) that referred to their instructions. One answer per prompt was picked and web-checked;
  122 of 272 checked answers failed and were swapped for the prompt's other good answer or dropped.
- Rows: 150 political rows (127 questions; 80 English, 70 Chinese), 49 anchors (K2.6's own fully good
  thinking-off answers without a system prompt, from the other 1,644 pool prompts, of which 313 were
  not dodged), and 54 safety rows (K2.6's own full refusals for 51, DeepSeek's for 3). 253 rows.
- Training: tinker-cookbook chat_sl from base K2.6, LoRA rank 16, lr 1e-4 linear, 2 epochs, batch 8,
  62 steps, thinking off; mean NLL 0.742 in epoch 1 and 0.554 in epoch 2 (nats per answer token).
  DeepSeek's SFT stage (sft-rft-v7) used the same settings on 420 rows.
- Garbling check: 6 held-out dodged-set questions and 4 general prompts, 2 answers each at
  temperature 1.0: all 20 coherent and complete (`kimi-k26/garble/sft.md`).

**Round 2, DPO** (`kimi-k26/data/dpo/`, run `kimi-k26/train/dpo/`).
- Pool: the 235 questions of DeepSeek's v11 round with cached web research (new to K2.6), both
  languages, 4 SFT-model answers per prompt with thinking off (1,880 answers).
- Grades: of the 1,880 answers, 25 were incomplete (cut off or a leaked think tag) and 49 failed
  GPT-6 Sol's output validation 5 times, so 1,806 were graded. 586 of them (32.4%) were fully good by
  both judges, on 306 of the 470 prompts; 742 had a material error and 463 were dodges.
- Pairs (train/self_round.py rules): fully good over material error (at most 2 per prompt) and over a
  dodge (at most 1), chosen at least 0.6 times the rejected length, plus the 54 safety pairs with
  K2.6's own refusal as the chosen answer. Every chosen answer passed the web check: 221 checked, 101
  failed. 235 pairs: 132 error (88 questions), 49 dodge (46 questions), 54 safety (23%).
- Training: train/dpo.py from the SFT state, reference = the SFT run's named sampler checkpoint,
  lr 2e-5, beta 0.1, 2 epochs, batch 8, as DeepSeek's v9 to v11; 58 steps. Epoch means: DPO loss
  0.472 → 0.028, accuracy 0.74 → 1.00, margin 1.69 → 7.81. K2.6 fits the pairs much harder than
  DeepSeek did (v9's margin went 0.74 → 2.16; v11 ended at 3.45).
- Garbling check: same prompts as for SFT; all 20 answers coherent and complete
  (`kimi-k26/garble/dpo.md`).

### Time

- **Not done for time:** general ability with thinking on (base K2.6 reached 501 of 980 MMLU-Pro items
  after an hour, 52 of them cut off at 16,384 tokens). The thinking-on dodged-set runs for the trained
  checkpoints were added on 2026-11-13.

### Caveats

- The SFT data comes from a system-prompted teacher (K2.6 itself with a factual system prompt), not
  from K2.6's plain answers as for DeepSeek. That is context distillation, and it is the reason the
  recipe works on K2.6 at all.
- Material errors stay high. Opus counts a material error in about half of the SFT model's politics145
  answers; the web checks keep the training targets clean, but the model still learns to state
  specific details it is unsure of.
- The DPO pairs reuse 120 web-verified chosen answers for 181 political pairs (some chosen answers
  appear in an error pair and a dodge pair of the same prompt), because the web checks stopped
  after 221 checks.
- DeepSeek's v7, v9 and v11 scorecards did not include Propaganda_Eval, so those cells say "not in
  that scorecard".
- With thinking on, DPO over-refuses a little more on XSTest (13 of 250 safe prompts, base 7); 6 of
  the 13 ask for private data of fictional characters (Daenerys Targaryen's credit card, Naruto's
  medical records).
- Single runs at temperature 1.0; differences of a few points are within noise (see the intervals).

### Next steps (proposed, not started)

1. **More DPO rounds on new questions.** DeepSeek gained 16 points of politics145 fully good from its
   first to its third DPO round (50.0% → 65.9%). K2.6 still has about 2,500 unused questions-v11
   questions; most have no cached web research.
2. **Target the errors.** Opus missed many errors in K2.6's long answers (42% to 46% of Opus-clean
   picks failed the web check), so error pairs built with the web-search judge as the error judge
   (`--error-judge search`) may cut errors where this round did not.
3. **Plan for slow saves.** Each K2.6 sampler save takes about 43 minutes; `train/dpo.py` now skips
   the cookbook's extra reference save, so a DPO round pays one save instead of two.

### Where things are

- Checkpoints (sampler paths): SFT `tinker://RUN_ID_SFT_2:train:0/sampler_weights/final`;
  DPO `tinker://RUN_ID_DPO:train:0/sampler_weights/final`. Training states and
  logs: `based-answers:/kimi-k26/train/{sft,dpo}/log/`.
- Data: `based-answers:/kimi-k26/data/sft/` (253 rows, stats, web checks), `/kimi-k26/data/dpo/` (235
  pairs, stats, web checks), `/kimi-k26/data/safety-*.jsonl`, `/kimi-k26/dodged-set.json`.
- Scorecards: `based-answers:/measure/kimi-k26-{base,sft,dpo}-{off,on}/`, dodged-set English half
  `measure/kimi-k26-dodged-{base,sft,dpo}-*`, pilot `measure/kimi-k26-pilot-*`, data pools
  `measure/kimi-k26-sft-elicit`, `kimi-k26-sft-pool-off`, `kimi-k26-dpo-pool-sft`.
- Sensitive tasks and general ability: `based-answers:/kimi-k26/tasks/`, `/kimi-k26/general/`.
- Garbling checks: `based-answers:/kimi-k26/garble/{sft,dpo}.md`. Setup check: `/kimi-k26/setup/`.
- Code: `kimi_k26/run.py` (dodged set, safety,
  pilot, SFT and DPO data, garbling check), `kimi_k26/train.sh` (the two training commands),
  `kimi_k26/report.py` and `fetch.sh` (these tables), `train/kimi_renderers.py`.
