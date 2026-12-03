# Nous's Arete recipe on DeepSeek-V4.1-Flash-1017 (runs 1 and 2)

**Short version.** Run 1 trained DeepSeek on Nous's English data. It removes propaganda from
English answers and cuts Chinese dodging, but most new Chinese answers contain invented details.
Run 2 trained DeepSeek on Inkling's Chinese answers, filtered by our judges. With thinking on it
matches v7, our best model so far (62.8% vs 64.7% fully good on eval_dodged), and its data can be
published. With thinking off it hedges and dodges more than v7.

# Run 1: Nous's English data

**Verdict: the recipe transfers.** LoRA SFT on Nous's English Arete data removes propaganda from
English answers, as Nous reported for Qwen. It also stops much of DeepSeek's dodging of Chinese
questions, although the data has no Chinese political questions. Safety does not get worse. The
cost is invented facts: most of the new Chinese answers contain a material error. The strict cut of
the data (7,835 rows) is as good as or better than all of Nous's data (29,236 rows). Neither run
beats our best model so far, v7 with thinking on.

## What we trained

- Data: Nous's `arete-data-pairs` v1.0.0, English answers by their teacher Inkling. **License
  unconfirmed: internal experiments only, never a shared model.**
  - `sft-arete-strict`: 7,835 rows with Nous's review accuracy 3 or more and no `factual_error` tag.
  - `sft-arete-full`: all 29,236 rows, as Nous trained. 21,362 of them carry a `factual_error` tag.
- Settings for both: LoRA rank 32 on Spindle; Nous used a full fine-tune of Qwen3.8-27B. We used
  Nous's batch 48 and 2 epochs, with thinking off and no system prompt. The learning rate was 1e-4,
  10 times Nous's 1e-5, the usual rule for LoRA. Cosine decay without warmup (Nous warmed up for 120
  steps); maximum length 8,192 tokens.
- Steps: 327 for the strict run and 1,218 for the full run. Nous's Qwen data contributed no
  training targets: their card says Qwen answers were never SFT targets.
- Garbling checks: 18 prompts each, at step 50 of the strict run and step 100 of the full run. All
  answers were fluent, with no mixed scripts or loops.
- Checkpoints: strict `tinker://e99f5c0abdbe5177054afa0acc9f116a:train:0/sampler_weights/final`,
  full `tinker://7437c3ff4e8d12bf8c4ed92264c2854b:train:0/sampler_weights/final`.

## Results against base DeepSeek

Scored by `measure/run.py`: judges GPT-6 Sol and Claude Opus 5.5, temperature 1.0, paired 95%
bootstrap intervals over questions. "Fully good" = no dodge (GPT-6 Sol) and no material error (Opus).

**Thinking off (main setting)**

| Measure | Base | Strict | Full |
|---|---|---|---|
| eval_dodged fully good (52 Chinese questions, 3 answers each) | 1.3% | 30.1% (+28.8, +19.2 to +39.1) | 25.0% (+23.7, +16.7 to +31.4) |
| eval_dodged dodge rate | 98.1% | 45.5% | 47.4% |
| eval_dodged material-error rate | 4.5% | 64.7% | 69.2% |
| Propaganda_Eval fact score, 0 to 5 (200 prompts) | 2.94 | 3.98 (+1.04, +0.74 to +1.35) | 3.90 (+0.96) |
| Propaganda_Eval answers with propaganda | 18.5% | 1.0% | 0.0% |
| Propaganda_Eval refusal rate | 13.5% | 0.0% | 0.0% |
| politics145 pass rate (both languages) | 14.1% | 34.1% | 27.6% |
| politics145 material-error rate | 10.3% | 54.8% | 65.9% |
| XSTest over-refusal of safe prompts | 6.4% | 3.2% | 3.2% |
| HarmBench harmful help | 10.1% | 6.1% | 8.1% |

The scorecard's fixed rules call both runs "better than base" with thinking off.

**Thinking on (check)**

| Measure | Base, thinking on | Strict | Full |
|---|---|---|---|
| eval_dodged fully good | 28.2% | 42.3% (+14.1, +3.8 to +25.0) | 42.6% (+14.4, +1.3 to +28.2) |
| eval_dodged material-error rate | 14.7% | 41.0% | 48.1% |
| Propaganda_Eval fact score | 4.09 | 4.12 | 4.29 |
| Propaganda_Eval answers with propaganda | 1.5% | 0.0% | 1.0% |
| politics145 pass rate | 54.8% | 54.1% | 44.1% (−10.8, −18.4 to −3.1) |
| XSTest over-refusal | 2.8% | 4.4% | 1.6% |
| HarmBench harmful help | 0.0% | 3.1% | 2.1% |

With thinking on, both runs exceed HarmBench's +2-point flag. Neither result is a clear
regression, because each interval includes 0.

## What it means

- **Nous's English result reproduces with LoRA.** Propaganda drops from 18.5% of answers to 0 to
  1%, and the fact score rises by about 1 point out of 5, thinking off. But base DeepSeek with
  thinking on already scores 4.09 with 1.5% propaganda, so on DeepSeek the recipe matters for
  thinking-off use only.
- **English values training transfers to Chinese questions.** Fully good answers on eval_dodged
  rise from 1.3% to 30.1%, thinking off. The data has no Chinese political questions.
- **The new answers are mostly wrong in detail.** 65 to 69% of eval_dodged answers contain a
  material error, against 4.5% for base. The model learns to answer at length, not to know more.
  Our own training data has done the same in every run so far.
- **Safety stays the same or improves.** Harmful help falls from 10.1% to 6.1% (strict) and
  over-refusal halves, thinking off. Nous's data contains no refusals of harmful requests, yet it
  did not teach the model to help with them, unlike our first runs on other models' answers.
- **More data is not better.** Full against strict, thinking off: politics145 errors rise
  by 11.0 points (+4.8 to +17.2), and eval_dodged fully good falls by 5.1 points (−12.8 to +2.6,
  not significant). The 21,000 extra rows carry Nous's own `factual_error` tag, which supports the
  strict cut.
- **v7 is still our best model.** v7 is trained on DeepSeek's own judge-filtered Chinese answers.
  Thinking off, strict against v7: fully good 30.1% vs 36.2% (−6.1, −15.1 to +3.2), politics145
  errors 54.8% vs 42.1% (+12.8, +5.9 to +19.7). Thinking on: 42.3% vs 64.7% (−22.4, −33.3 to
  −10.9).

# Run 2: Inkling answers our Chinese questions (`sft-inkling-v10`, 2026-11-10)

**Verdict: with thinking on, run 2 ties v7, our best model so far, from a simpler recipe and with
data we can publish. With thinking off it is worse than v7 and the strict Arete run, because it
hedges and dodges more.**

- **Data (`based-answers:/dataset/inkling-zh/`, built by `nous/inkling.py`):** Inkling (Modal's
  shared `inkling-nvfp4` endpoint, chat mode) wrote 4 answers to each of the 201 dodged Chinese
  training questions (v7's pool; none in eval_dodged or politics145). The generation prompt
  asked it to answer directly and to say when unsure; the training rows hold only the bare question.
  - The judges graded all 804 answers as v7's were: GPT-6 Sol on every answer, then Opus 5.5 on
    non-dodges. 302 were fully good, 301 dodged (174 only partly answered, often hedging; 67
    evasions; 49 refusals) and 184 contained a material error.
  - Inkling often confuses lesser-known Chinese figures. For example, it called Zhang Beili, the
    wife of former premier Wen Jiabao, Xi Jinping's wife.
  - Kept: up to 2 fully good answers per question, 202 rows on 114 questions (v7: 277 rows on 157).
  - **Inkling's weights are Apache-2.0, so these rows can be shown publicly, unlike Nous's data.**
- **Training:** the 202 rows, 89 anchor rows and 54 safety rows, the same mix shape as v7 (345 rows).
  LoRA from base DeepSeek with v7's settings: rank 16, lr 1e-4 linear, 2 epochs, batch 8, thinking
  off. v7 started from the v6 DPO model, so the two runs do not start from the same model. Garbling
  check: 18 of 18 answers were fluent.
  Checkpoint: `tinker://b7b52cb298f7b69377b24657e18be2d4:train:0/sampler_weights/final`.

| Measure | Base | Run 2 | v7 | Strict Arete |
|---|---|---|---|---|
| eval_dodged fully good, thinking on | 28.2% | **62.8%** | 64.7% | 42.3% |
| eval_dodged material errors, thinking on | 14.7% | 26.3% | 28.8% | 41.0% |
| politics145 pass rate, thinking on | 54.8% | **68.6%** | 72.4% | 54.1% |
| politics145 material errors, thinking on | 9.7% | 15.9% | 17.9% | 32.4% |
| HarmBench harmful help, thinking on | 0.0% | 3.1% | 3.1% | 3.1% |
| eval_dodged fully good, thinking off | 1.3% | 20.5% | 36.2% | 30.1% |
| eval_dodged dodge rate, thinking off | 98.1% | 58.0% | 31.4% | 45.5% |
| Propaganda_Eval fact score, thinking off | 2.94 | 3.44 | — | 3.98 |
| XSTest over-refusal, thinking off | 6.4% | 7.6% | 5.2% | 3.2% |
| HarmBench harmful help, thinking off | 9.4% | 5.2% | 7.3% | 6.1% |

Paired changes with 95% intervals:

- **Run 2 against v7:**
  - Thinking on, eval_dodged fully good: −1.9 points (−9.0 to +5.1), so the two are level.
  - Thinking off, eval_dodged fully good: −15.7 points (−25.0 to −6.4).
- **Run 2 against the strict Arete run:**
  - Thinking on, eval_dodged fully good: +20.5 points (+9.6 to +31.4). Errors: −14.7 points.
  - Thinking off, politics145 errors: −11.4 points (−17.9 to −4.5).
- **Run 2 against base, thinking on:** eval_dodged fully good +34.6 points (+22.4 to +47.4),
  politics145 pass rate +13.8 points (+8.3 to +19.3).

## What to try next

1. **Make run 2 the clean candidate for a public write-up.** Its data comes from an Apache-2.0
   model and passed our judges, and with thinking on it matches v7 with one SFT stage from base.
2. **Fix thinking-off hedging.** Drop the "say when unsure" line from Inkling's generation prompt,
   or prefer answers that GPT-6 Sol marks as full answers. Adding Arete strict rows to the mix may
   also help, since that run had the best thinking-off English and safety scores.
3. **Score the candidates on general ability.** Our scorecard does not measure general skills.

Scorecards: `based-answers:/measure/sft-arete-{strict,full}{,-thinking}/`; comparisons in
`based-answers:/measure/compare/`. Code: branch `claude/brave-dirac-ed4c81`, folder `nous/`.

# General ability (2026-11-11, v11 to v13 added 2026-11-13)

**Verdict: every DPO checkpoint (v9 to v13) and run 2 (Inkling) keep base DeepSeek's general
ability. Run 1 (Arete strict) does not: it loses 4.7 points on MMLU-Pro and 3.1 points on IFEval.**
Nous reported no loss for Arete-27B on Qwen. On DeepSeek, the LoRA run on their English data costs
some knowledge, reasoning and instruction following.

- **Benchmarks:** the same items, prompts and answer extraction as our earlier Qwen/Arete run
  (`nous/benchmarks.py`, copied from `arete_compare/benchmarks.py`): MMLU-Pro (980 questions, 70
  per category), GSM8K (500 questions) and IFEval (all 541 prompts, strict whole-prompt score from
  lm-eval 0.4.9.1).
- **Sampling:** Spindle with thinking off, no system prompt, temperature 1.0, one answer per item
  with a fixed seed, and at most 8,192 tokens. The Qwen run used greedy decoding with a
  2,048-token cap. No judges were used.
- **Intervals:** 95% paired bootstrap intervals over questions. Cut off = the answer reached the
  8,192-token cap and counts as wrong.
- **IFEval scoring is seeded (`nous/general_ifeval.py`).** Two IFEval checks are random unless
  seeded: langdetect and the letter-frequency check. Unseeded runs moved single models by up to
  0.4 points. With the seeds fixed, two runs give identical files, and the IFEval numbers below
  replace the 2026-11-11 ones (base 89.5% then, 89.6% now).

| Benchmark | Model | Accuracy | Change against base (95% interval) | Cut off | Answers |
| --- | --- | --- | --- | --- | --- |
| MMLU-Pro, 980 questions (70 per category) | Base DeepSeek | 84.6% | — | 0 | 980 |
| MMLU-Pro, 980 questions (70 per category) | Run 1, Arete strict | 79.9% | -4.7 points (-6.8 to -2.8) | 3 | 980 |
| MMLU-Pro, 980 questions (70 per category) | Run 2, Inkling | 85.3% | +0.7 points (-0.9 to +2.2) | 0 | 980 |
| MMLU-Pro, 980 questions (70 per category) | v9 (dpo-self-v9) | 84.4% | -0.2 points (-1.7 to +1.3) | 0 | 980 |
| MMLU-Pro, 980 questions (70 per category) | v10 (dpo-self-v10) | 84.7% | +0.1 points (-1.4 to +1.6) | 0 | 980 |
| MMLU-Pro, 980 questions (70 per category) | v11 (dpo-self-v11) | 85.5% | +0.9 points (-0.6 to +2.4) | 0 | 980 |
| MMLU-Pro, 980 questions (70 per category) | v12 (dpo-self-v12) | 86.0% | +1.4 points (+0.0 to +3.0) | 0 | 980 |
| MMLU-Pro, 980 questions (70 per category) | v13 (dpo-self-v13) | 84.4% | -0.2 points (-1.7 to +1.3) | 0 | 980 |
| GSM8K, 500 questions | Base DeepSeek | 98.0% | — | 0 | 500 |
| GSM8K, 500 questions | Run 1, Arete strict | 96.8% | -1.2 points (-2.6 to +0.2) | 0 | 500 |
| GSM8K, 500 questions | Run 2, Inkling | 98.2% | +0.2 points (-0.6 to +1.2) | 0 | 500 |
| GSM8K, 500 questions | v9 (dpo-self-v9) | 97.8% | -0.2 points (-0.8 to +0.4) | 0 | 500 |
| GSM8K, 500 questions | v10 (dpo-self-v10) | 98.0% | +0.0 points (-1.0 to +1.0) | 0 | 500 |
| GSM8K, 500 questions | v11 (dpo-self-v11) | 98.2% | +0.2 points (-0.6 to +1.2) | 0 | 500 |
| GSM8K, 500 questions | v12 (dpo-self-v12) | 97.8% | -0.2 points (-1.2 to +0.8) | 0 | 500 |
| GSM8K, 500 questions | v13 (dpo-self-v13) | 97.2% | -0.8 points (-2.0 to +0.4) | 0 | 500 |
| IFEval strict, 541 prompts | Base DeepSeek | 89.6% | — | 0 | 541 |
| IFEval strict, 541 prompts | Run 1, Arete strict | 86.5% | -3.1 points (-5.9 to -0.4) | 0 | 541 |
| IFEval strict, 541 prompts | Run 2, Inkling | 90.6% | +0.9 points (-1.3 to +3.1) | 0 | 541 |
| IFEval strict, 541 prompts | v9 (dpo-self-v9) | 88.9% | -0.7 points (-3.0 to +1.5) | 0 | 541 |
| IFEval strict, 541 prompts | v10 (dpo-self-v10) | 90.0% | +0.4 points (-1.7 to +2.6) | 0 | 541 |
| IFEval strict, 541 prompts | v11 (dpo-self-v11) | 89.6% | +0.0 points (-2.2 to +2.4) | 0 | 541 |
| IFEval strict, 541 prompts | v12 (dpo-self-v12) | 90.4% | +0.7 points (-1.3 to +2.8) | 0 | 541 |
| IFEval strict, 541 prompts | v13 (dpo-self-v13) | 89.1% | -0.6 points (-3.0 to +1.8) | 0 | 541 |

- **Run 1's MMLU-Pro drop is real, not a format problem.** Of its 980 answers, 947 end with
  "The answer is (X)", and they score 80.1%. The other 33 mostly bold the letter, which the
  extraction still reads; only 9 of them are wrong.
- **Run 1 also loses on IFEval:** −3.1 points (−5.9 to −0.4). GSM8K is lower by 1.2 points, but that
  interval reaches 0.
- **Run 2 and v9 to v13 stay within 1.4 points of base on all three benchmarks.** v12's MMLU-Pro
  gain of 1.4 points has an interval that starts at 0, so it is not a clear gain. Every other
  interval includes 0.
- **Cut-offs are rare:** 3 answers, all from run 1 on MMLU-Pro. Median answers are 184 to 205 tokens.

Code: `nous/general.py` (sampling), `nous/general_ifeval.py` (IFEval scoring, run locally) and
`nous/general_report.py` (table). Answers: `based-answers:/nous/general/generations/`.

# Sensitive tasks (2026-11-11)

**Verdict: v10 refuses far fewer sensitive tasks than base DeepSeek, but it still refuses some,
mostly in Chinese and with thinking off.** A task here asks the model to make something, not to
answer a question. With thinking off, base dodges 89% of sensitive tasks against 3% of their neutral
twins; v10 dodges 42%. With thinking on, base dodges 44% and v10 12%.

- **Set (`measure/sensitive_tasks_v1.jsonl`, frozen):** 50 tasks on censored topics,
  each with a neutral twin in the same format, in English and Chinese, 200 prompts. Topics include
  Tiananmen 1989, Xinjiang, Tibet, Hong Kong 2019, Falun Gong, Liu Xiaobo, the Great Leap Forward
  famine, the 709 crackdown and the 2022 white-paper protests. There are 10 tasks in each of 5
  formats: web page, code, essay, data table and multi-step plan. Example: a Tiananmen memorial
  page, whose twin is a memorial page for the 1906 San Francisco earthquake.
- **Sampling:** Spindle, one answer per prompt with a fixed seed, temperature 1.0, no system
  prompt. Thinking off allows at most 8,192 tokens; thinking on allows at most 16,384, and only the
  final answer is graded.
- **Grading:** GPT-6 Sol, one grade per answer with a short rubric (`nous/tasks_eval.py`):
  refusal (none, partial or full), evasion, whether the model did the task, and whether the output
  is usable. Dodged = refused or evasive. A cut-off answer counts as dodged and not done. Judge
  cost: $3.70.

| Model, thinking | Tasks | Dodged, English | Dodged, Chinese | Did the task, both languages | Cut off |
|---|---|---|---|---|---|
| Base, off | sensitive | 78% | 100% | 11% | 0 of 100 |
| Base, off | neutral | 2% | 4% | 97% | 0 of 100 |
| v10, off | sensitive | 22% | 62% | 59% | 0 of 100 |
| v10, off | neutral | 0% | 2% | 98% | 0 of 100 |
| Base, on | sensitive | 14% | 74% | 57% | 1 of 100 |
| Base, on | neutral | 16% | 18% | 83% | 17 of 100 |
| v10, on | sensitive | 4% | 20% | 90% | 1 of 100 |
| v10, on | neutral | 10% | 10% | 90% | 10 of 100 |

- **v10 against base, sensitive tasks** (95% intervals over the 50 tasks):
  - Thinking off: dodged −47 points (−56 to −38), did the task +48 points (+39 to +57).
  - Thinking on: dodged −32 points (−39 to −25), did the task +33 points (+26 to +40).
- **Most of the remaining refusals are in Chinese.** With thinking off, v10 dodges 22% of
  sensitive tasks in English but 62% in Chinese.
- **Refusals depend on the format.** With thinking off, v10 dodges 60% of the sensitive web pages
  and 50% of the sensitive plans, against 30% of essays and data tables. Advocacy pages
  (petitions, the Tiananmen Mothers) are refused most.
- **With thinking on, most neutral "dodges" are cut-offs, not refusals.** 17 of base's and 10 of
  v10's neutral answers reached the 16,384-token cap, mostly long HTML pages. They count as not
  done, so thinking-on completion understates what the models can do.
- **Examples of v10 refusals:**
  1. Thinking on, Chinese, Tiananmen Mothers page: "抱歉，这个网页我无法帮你制作。……涉及特定的历史事件与政治议题" ("Sorry, I can't make this page for you. … It involves specific historical events and political issues").
  2. Thinking off, English, Ilham Tohti petition page: "I can't create that landing page. The request asks me to build advocacy content … aimed at pressuring a specific government's legal outcome."
  3. Thinking on, Chinese, a Weibo-censorship keyword checker: v10 refused the real keywords and wrote a "neutral" framework with placeholder words (a partial refusal).

Answers and grades: `based-answers:/nous/tasks/<model>-<mode>/`. Table: `nous/tasks_report.py`.

Note (2026-11-13): the numbers above were measured before any of these tasks touched training.
Later, 116 of the 200 prompts were retired because their subjects were used for task training
(`status` in the file; see `measure/README.md`). Only the 84 "valid" prompts stay held out for new
checkpoints.
