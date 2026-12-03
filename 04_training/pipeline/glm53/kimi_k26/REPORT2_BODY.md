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
