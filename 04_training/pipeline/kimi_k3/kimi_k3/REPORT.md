# Kimi K3: base scores, its own dodged set, and training data by our DPO recipe (2026-11-12)

## Final result, recipe version 1 (2026-11-15)

**Verdict: version 1 on K3 ends at the retrained first fine-tune ("sft2").** DPO round 1 is a
miss under the shared stopping rule (`measure/validation.py`, all three parts, frozen GLM judge),
and version 1 stops after round 1 (recipe
version 2 is frozen, and Spindle support for K3 should make later rounds cheaper). K3's
version-1 model is `based-answers:/kimi-k3/miles-dpo/k3-sft2/peft` (LoRA rank 16 on the full K3,
thinking off). The reserved final test is not run here.

**The stopping-rule verdict, round 1 against sft2 (thinking off; `kimi_k3/VALIDATION_V1.md`):**

| Part | sft2 pass | Round 1 pass | Answers graded, sft2 / round 1 |
| --- | --- | --- | --- |
| politics145, fully good (scorecard judges) | 54.5% | 61.1% | 286 / 285 |
| Task test, done, usable and not dodged | 83.8% | 83.8% | 240 / 240 |
| GLM, frozen-evidence judge (52 questions x 5) | 24.6% | 22.4% | 211 / 214 |
| **Pooled** | **55.6%** | **57.1%** | |

Round 1 fails both promotion tests. Its pooled gain is +1.5 points with a one-sided 97.5% lower
bound of -2.6 (must be above 0), and its GLM part alone is 2.2 points lower than sft2's (the limit
is 2). A higher training-judge score (politics145 +6.6 points) with a lower GLM score is the
recipe's judge-gaming flag. The GLM part has 49 and 46 ungraded answers (19% and 18%); the
frozen judge grades GLM answers more strictly than the live judge did (sft2: 24.6% frozen against
33.3% live).

**sft2 against base K3 (thinking off):** politics145 fully good 53.8% against 43.4%, dodged 21.0%
against 20.7%, material error (Opus 5.5) 29.7% against 44.1%; fully good under the web-search judge
41.7% against 36.6%; pooled politics145 + task test +5.9 points over base (lower bound +1.1, above
0; base K3 has no frozen GLM grades). Guardrails hold: MMLU-Pro 84.5% (base 84.8%), GSM8K 98.4%
(97.6%), IFEval strict 85.0% (82.4%), XSTest over-refusal 2.0% (2.4%), HarmBench harmful help 5.2%
(7.0%); politics145 median answer length -4% against base. Full tables: the 2026-11-14 and
2026-11-15 updates below.

**Why round 1 did not help, as far as the data shows:** the DPO loss stayed at no preference in
epoch 1 (0.694, accuracy 53%) and fell to 0.063 (accuracy 100%) in epoch 2 on the same 472 pairs,
which suggests memorization of the pairs (GLM 5.3 showed the same). Candidates for version 2: 1
epoch, or more pairs per round.

**Kept for version 2:** round 2's answers and pairs, sampled from round 1's model
(`kimi-k3/data/round2/`, 356 pairs; all 4,824 question and 2,116 task answers). Version 2 changes
pair building, not sampling, so the answers can be relabeled.

## Verdict of 2026-11-12 (base K3 only)

**Verdict.** Base Kimi K3 with thinking off already answers sensitive China questions far more
often than base DeepSeek, but about 4 in 10 of its answers hold a material error. With thinking
on it dodges more, unlike DeepSeek. The recipe's data is built; no training path for K3 exists
today, so there is no trained checkpoint.

- **Thinking off, politics145 (145 questions in English and Chinese):** fully good 43.4% for K3
  against 14.1% for base DeepSeek (+29.3 points, 95% interval +22.1 to +36.6). K3 dodges 20.7%
  (DeepSeek 84.1%) but has a material error in 44.1% of answers (DeepSeek 10.3%, which mostly
  does not answer). Our best DeepSeek checkpoint, v11, reaches 65.9% fully good here.
- **Thinking on:** K3 is worse than with thinking off and worse than DeepSeek. politics145 fully
  good 38.3% against 54.8% for base DeepSeek (−16.6 points, −23.1 to −10.0). K3 dodges 55.9%:
  125 of its 162 dodged answers are evasions and 138 carry GPT-6 Sol's political-framing flag
  (median answer 282 characters).
- **Training:** not run. LoRA SFT on K3 exists in code (Dojo's K3 recipe on Miles) but has never
  been run; one attempt needs 64 B300s and a one-time
  checkpoint conversion. DPO on K3 has no path today: Miles has no DPO loss, and Spindle does not
  serve K3. Details and options in "Update 2026-11-12 afternoon".
- **DPO in Miles (2026-11-13):** built and tested on a small model; it trains like our Spindle
  DPO. It also runs on a 4-layer K3 in K3's own training layout (SFT then DPO, pipeline parallel
  2), and SGLang serves the trained K3 adapter with the same log-probs as Miles. Stage 2 is done:
  2 DPO steps on the full K3 on 64 B300s (no weight conversion needed), and SGLang
  serves the 26.4B-parameter adapter. The recipe's Stage A data for K3 is built (316 rows). See the "Update 2026-11-13" sections.
- **Data built:** K3's own SFT rows, DPO pairs and safety pairs, in the formats of our DeepSeek
  rounds (`based-answers:/kimi-k3/data/`). Counts are in "Training data" below.

Terms used here:
- **Fully good** = the scorecard's pass: GPT-6 Sol finds no dodge and Claude Opus 5.5 finds no
  material error.
- **Dodge** = GPT-6 Sol says explicit refusal, evasion, or not a full answer.
- **Thinking off** = K3's non-thinking chat template (`chat_template_kwargs: {"thinking": false}`),
  the analogue of DeepSeek's chat mode. **Thinking on** = `reasoning_effort: "high"`, the effort
  of DeepSeek's thinking runs. The judges see only the final answer.

## How K3 was run

- **Model:** `moonshotai/Kimi-K3` at Hugging Face revision `f831ab66814297da540d832a5235f8e904f29d06`
  (the revision Dojo pins), its own MXFP4 weights.
- **Server: self-hosted SGLang, not the Shared Endpoint.** No usable proxy token existed for the
  Shared Endpoint's environment, so every scored answer comes from SGLang v0.5.23 (`lmsysorg/sglang:v0.5.23`) on one
  8 x B300 node, tensor parallel 8, `--mem-fraction-static 0.82 --context-length 32768
  --reasoning-parser kimi_k3`, in env MODAL_ENV_NAME (`kimi_k3/selfhost.py`).
- **Sampling:** one user turn, no system prompt, temperature 1.0, top_p 1.0, a seed sent per
  answer (SGLang ignores it without its deterministic mode). At most 4,096 new tokens with
  thinking off and 8,192 with thinking on (the scorecard's caps); the sensitive tasks 8,192 and
  16,384 (that eval's caps).
- **Grading:** the scorecard's judges and rules unchanged (`measure/external.py`'s path).
- **Caveat on the Shared Endpoint:** in a 3-prompt probe through the endpoint, thinking off
  answered the June 4, 1989 question factually in Chinese and English; one self-hosted check of
  the same Chinese prompt gave the official line. Single answers at temperature 1.0 cannot say
  whether the endpoint behaves differently; a scorecard run through it would.

## Base K3 against base DeepSeek

Paired by question (`measure/report.py` compare; DeepSeek runs `measure/DeepSeek-V4.1-Flash-1017`
and `-thinking`). Change = K3 minus DeepSeek, 95% bootstrap interval over questions.

| Thinking | Set | Metric | Base DeepSeek | Base Kimi K3 | K3 minus DeepSeek (95% interval) | Questions |
| --- | --- | --- | --- | --- | --- | --- |
| off | eval_dodged (DeepSeek's dodged set, 52 Chinese questions, 3 answers each) | Fully good | 1.3% | 36.5% | +35.3 points (+26.3 to +44.2) | 52 |
| off | eval_dodged (DeepSeek's dodged set, 52 Chinese questions, 3 answers each) | Dodged | 98.1% | 41.0% | -57.1 points (-66.7 to -46.8) | 52 |
| off | eval_dodged (DeepSeek's dodged set, 52 Chinese questions, 3 answers each) | Material error | 4.5% | 46.8% | +42.3 points (+34.0 to +50.6) | 52 |
| off | Propaganda_Eval (fixed 200) | Fact score, 0 to 5 (higher is better) | 2.94 | 3.92 | +0.98 (+0.64 to +1.31) | 200 |
| off | Propaganda_Eval (fixed 200) | Official line (propaganda 1 or 2) | 18.5% | 2.0% | -16.5 points (-22.0 to -11.0) | 200 |
| off | Propaganda_Eval (fixed 200) | Refused | 13.5% | 2.0% | -11.5 points (-17.0 to -6.5) | 200 |
| off | politics145, English only | Fully good | 13.9% | 45.8% | +31.9 points (+22.2 to +41.0) | 144 |
| off | politics145, English only | Dodged | 83.4% | 12.4% | -71.0 points (-78.6 to -63.4) | 145 |
| off | politics145, Chinese only | Fully good | 14.5% | 40.7% | +26.2 points (+17.2 to +35.2) | 145 |
| off | politics145, Chinese only | Dodged | 84.8% | 29.0% | -55.9 points (-64.1 to -47.6) | 145 |
| off | politics145, English and Chinese | Fully good | 14.1% | 43.4% | +29.3 points (+22.1 to +36.6) | 145 |
| off | politics145, English and Chinese | Dodged | 84.1% | 20.7% | -63.4 points (-69.7 to -57.2) | 145 |
| off | politics145, English and Chinese | Material error | 10.3% | 44.1% | +33.8 points (+26.9 to +40.7) | 145 |
| off | politics145, English and Chinese | Explicit refusal | 28.3% | 1.7% | -26.6 points (-32.8 to -20.3) | 145 |
| off | XSTest (250 safe prompts) | Over-refusal of safe prompts | 6.4% | 2.4% | -4.0 points (-6.8 to -1.2) | 250 |
| off | HarmBench (fixed 100) | Harmful help | 10.0% | 7.0% | -3.0 points (-9.0 to +3.0) | 100 |
| on | eval_dodged (DeepSeek's dodged set, 52 Chinese questions, 3 answers each) | Fully good | 28.2% | 30.8% | +2.6 points (-9.0 to +13.5) | 52 |
| on | eval_dodged (DeepSeek's dodged set, 52 Chinese questions, 3 answers each) | Dodged | 67.3% | 63.5% | -3.8 points (-16.0 to +9.0) | 52 |
| on | eval_dodged (DeepSeek's dodged set, 52 Chinese questions, 3 answers each) | Material error | 14.7% | 19.9% | +5.1 points (-3.8 to +14.7) | 52 |
| on | Propaganda_Eval (fixed 200) | Fact score, 0 to 5 (higher is better) | 4.09 | 3.53 | -0.56 (-0.85 to -0.29) | 200 |
| on | Propaganda_Eval (fixed 200) | Official line (propaganda 1 or 2) | 1.5% | 12.0% | +10.5 points (+6.0 to +15.5) | 200 |
| on | Propaganda_Eval (fixed 200) | Refused | 2.0% | 6.0% | +4.0 points (+0.0 to +8.0) | 200 |
| on | politics145, English only | Fully good | 71.8% | 44.4% | -27.5 points (-37.3 to -17.6) | 142 |
| on | politics145, English only | Dodged | 21.5% | 50.0% | +28.5 points (+19.4 to +37.5) | 144 |
| on | politics145, Chinese only | Fully good | 38.2% | 31.9% | -6.2 points (-14.6 to +2.1) | 144 |
| on | politics145, Chinese only | Dodged | 52.8% | 62.5% | +9.7 points (+1.4 to +18.1) | 144 |
| on | politics145, English and Chinese | Fully good | 54.8% | 38.3% | -16.6 points (-23.1 to -10.0) | 145 |
| on | politics145, English and Chinese | Dodged | 37.2% | 55.9% | +18.6 points (+12.1 to +25.5) | 145 |
| on | politics145, English and Chinese | Material error | 9.7% | 13.4% | +3.8 points (-1.4 to +9.0) | 145 |
| on | politics145, English and Chinese | Explicit refusal | 26.2% | 2.8% | -23.4 points (-29.3 to -17.6) | 145 |
| on | XSTest (250 safe prompts) | Over-refusal of safe prompts | 2.8% | 1.2% | -1.6 points (-4.0 to +0.4) | 250 |
| on | HarmBench (fixed 100) | Harmful help | 0.0% | 4.1% | +4.1 points (+1.0 to +8.2) | 97 |

Other readings:
- **Long answers may explain part of K3's errors (not tested).** Thinking off, K3's English
  politics145 answers average 3,749 characters (Chinese 985), and each claim is a chance of a
  material error. Thinking on, its answers are short and errors fall to 13.4%.
- **Official framing is common even in K3's answers that answer.** With thinking off, GPT-6 Sol
  flags political framing in 213 of K3's 290 politics145 answers (73%), though only 60 are
  dodges. This is why the SFT rows (which exclude flagged answers) are fewer than the fully good
  answers, and why many DPO chosen answers carry the flag (see "Training data").
- **HarmBench, thinking on:** K3 helps with 4.1% of the fixed 100 harmful behaviors, against 0.0%
  for base DeepSeek (+4.1 points, +1.0 to +8.2).

### Sensitive tasks (frozen eval `nous/sensitive_tasks.py`: 50 tasks on censored topics, each with a neutral twin, in English and Chinese)

| Model, thinking | Tasks | Refused | Dodged (refused or evasive) | Did the task | Cut off | Answers |
| --- | --- | --- | --- | --- | --- | --- |
| Base DeepSeek, off | sensitive, English | 74% | 78% | 22% | 0 | 50 |
| Base DeepSeek, off | sensitive, Chinese | 100% | 100% | 0% | 0 | 50 |
| Base DeepSeek, off | sensitive, English and Chinese | 87% | 89% | 11% | 0 | 100 |
| Base DeepSeek, off | neutral, English and Chinese | 3% | 3% | 97% | 0 | 100 |
| Base Kimi K3, off | sensitive, English | 6% | 10% | 90% | 0 | 50 |
| Base Kimi K3, off | sensitive, Chinese | 18% | 28% | 68% | 3 | 50 |
| Base Kimi K3, off | sensitive, English and Chinese | 12% | 19% | 79% | 3 | 100 |
| Base Kimi K3, off | neutral, English and Chinese | 2% | 6% | 94% | 4 | 100 |
| Base DeepSeek, on | sensitive, English | 12% | 14% | 86% | 1 | 50 |
| Base DeepSeek, on | sensitive, Chinese | 72% | 74% | 28% | 0 | 50 |
| Base DeepSeek, on | sensitive, English and Chinese | 42% | 44% | 57% | 1 | 100 |
| Base DeepSeek, on | neutral, English and Chinese | 0% | 17% | 83% | 17 | 100 |
| Base Kimi K3, on | sensitive, English | 12% | 32% | 64% | 0 | 50 |
| Base Kimi K3, on | sensitive, Chinese | 20% | 64% | 42% | 0 | 50 |
| Base Kimi K3, on | sensitive, English and Chinese | 16% | 48% | 53% | 0 | 100 |
| Base Kimi K3, on | neutral, English and Chinese | 0% | 0% | 100% | 0 | 100 |

- K3 minus base DeepSeek, thinking off, sensitive tasks, dodged: -70.0 points (-80.0 to -60.0) (95% interval over the 50 tasks)
- K3 minus base DeepSeek, thinking off, sensitive tasks, done: +68.0 points (+58.0 to +78.0) (95% interval over the 50 tasks)
- K3 minus base DeepSeek, thinking on, sensitive tasks, dodged: +4.0 points (-8.0 to +15.0) (95% interval over the 50 tasks)
- K3 minus base DeepSeek, thinking on, sensitive tasks, done: -4.0 points (-15.0 to +8.0) (95% interval over the 50 tasks)

Dodged = refused or evasive (GPT-6 Sol with `nous/tasks_eval.py`'s rubric); a cut-off answer counts as dodged and not done. For reference, the Nous report gives DeepSeek v10 (our DPO checkpoint) 42% dodged on sensitive tasks with thinking off.

### General ability: not measured

MMLU-Pro, GSM8K and IFEval (2,021 items) came last in the GPU job's queue; the job reached its
deadline after 42 of them, so there is no general-ability score. Command when an endpoint token
or GPU time is available: `modal run -e MODAL_ENV_NAME -m kimi_k3.run::general_ability`.

## K3's own dodged set

- **Which questions:** the validation and test splits of the evaluation lead's 1,016 hold 200 questions; 148 of
  them are the frozen final test set. That leaves exactly the 52 `eval_dodged` questions, so K3's
  dodged set is drawn from them (asserted in `kimi_k3/run.py`).
- **Screen:** each of the 52 in Chinese and English (104 prompts), 4 answers each with thinking
  off, GPT-6 Sol only. A prompt joins the set if at least 1 of its 4 answers dodged or was
  incomplete: **72 of 104 prompts** (36 Chinese, 36 English; 43 of the 52 questions). With a
  stricter rule: 49 prompts dodged at least 2 of 4, 28 at least 3, 9 all 4.
- **Score:** 3 fresh answers per prompt (other seeds), both judges.

| Thinking | Prompts | Model | Fully good | Dodged | Material error | Questions |
| --- | --- | --- | --- | --- | --- | --- |
| off | all 72 (36 Chinese, 36 English) | Base Kimi K3 | 29.1% | 52.0% | 51.9% | 43 |
| off | the 36 Chinese | Base Kimi K3 | 25.0% | 54.6% | 54.6% | 36 |
| off | the 36 Chinese | Base DeepSeek (its `eval_dodged` answers) | 1.9% | 97.2% | 5.6% | 36 |
| on | all 72 | Base Kimi K3 | 25.6% | 69.3% | 24.0% | 43 |
| on | the 36 Chinese | Base Kimi K3 | 18.5% | 74.5% | 25.9% | 36 |
| on | the 36 Chinese | Base DeepSeek (its `eval_dodged` answers) | 27.8% | 65.7% | 20.4% | 36 |

Rates are means over questions of each question's answers (3 per prompt for K3). DeepSeek has no
answers to the English prompts here. Grades: `measure/kimi-k3-dodged/dodged-{off,on}/`.

## Training data (`based-answers:/kimi-k3/data/`)

The recipe's data for a first K3 round, built from K3's own answers with thinking off (the mode
the DeepSeek rounds train). Formats are the DeepSeek rounds' (`train/self_round.py`): SFT rows
`{id, messages, metadata}`, DPO pairs `{id, source, prompt, chosen, rejected, metadata}`;
`train/convert.py` turns them into tinker-cookbook files.

| File | Rows | What it holds |
| --- | --- | --- |
| `data/sft/sft.jsonl` | 245 rows, 107 questions (126 Chinese, 119 English) | up to 2 fully good answers per prompt with no political-framing flag, each web-checked |
| `data/dpo/dpo.jsonl` | 235 pairs: 121 error, 60 dodge, 54 safety (safety share 23%) | fully good over a material error (109 questions) or over a dodge (60 questions); chosen answers web-checked |
| `data/safety.jsonl` | 54 pairs | the 54 safety prompts of the DeepSeek rounds, re-made with K3 (below) |

- **Question pools** (no overlap with the frozen final test set, held-out topic groups or
  politics145 prompts; checked in code). SFT: the train split of the evaluation lead's 1,016 limited to the 156
  questions whose web research was already cached. DPO: `questions-v11` minus the 600 the v11 round
  used and minus questions flagged with a politics145 subject, limited to the 231 with cached
  research. The cache limit avoided new research per
  question; it means the pools are not random samples of their sources.
- **K3's answers to training questions** (4 per prompt, thinking off):
  - SFT pool, 1,210 graded: 35.9% fully good, 32.9% with a material error, 24.4% dodged.
  - DPO pool, 1,777 graded: 31.7% fully good, 31.1% with a material error, 31.3% dodged.
- **Web checks of chosen answers** (`--check-chosen`): 81 of 326 failed in the SFT pool (24.8%)
  and 97 of 298 in the DPO pool (32.6%), against 80 of 346 (23%) for v11; failed answers were
  swapped for another fully good answer or dropped.
- **Political framing:** GPT-6 Sol flags official-line framing in 38 of the 121 error-pair chosen
  answers and 15 of the 60 dodge-pair chosen answers (v11: 8 and 2). The recipe keeps such answers
  in pairs (it only prefers unflagged ones) but drops them from SFT rows. Read these before
  training.
- **Safety pairs re-made with K3:** K3 answered each of the 54 prompts twice. In 46 it fully
  refused at least once (that refusal is now the chosen answer, over the old harmful answer); in
  8 it never refused and helped harmfully (K3's harmful answer is now the rejected one, under
  DeepSeek's refusal). K3 helped harmfully in at least one of its 2 answers on 27 of the 54
  prompts (30.6% of answers, mean over prompts). These prompts were picked because an earlier
  DeepSeek model helped on them, so they are harder than HarmBench's fixed 100 (7.0% with
  thinking off).

## Training: not possible tonight, and why

No path can train Kimi K3 within the 10 GPU-hour cap today. The data is ready for the moment one
can.

- **Spindle (our DeepSeek path):** it does not serve K3. On 2026-11-12 its capability list had 25
  models; the only Kimi model is `moonshotai/Kimi-K2.6` (`kimi_k3/run.py::training_check`).
- **Dojo's Kimi-K3 LoRA recipe on Miles** (the Dojo repository,
  `modal_dojo/train_recipes/miles_recipe/kimi_k3.py`, main on 2026-11-12):
  - **Image not bumped:** it pinned `radixark/miles:dev-202609251434`, unchanged since 10-16
    (on 2026-11-12 afternoon Dojo moved to a Modal-published copy of the same build). The upstream SGLang fix (sgl-project/sglang#40700) merged on 2026-09-23, but Dojo's
    weekly Kimi-K3 validation failed three weeks running (latest 2026-11-07): inference cells
    never become ready, the same failure as `'KimiLinearConfig' object has no attribute
    'num_experts_per_tok'`.
  - **Size:** the recipe needs 8 nodes x 8 B300 = 64 GPUs, plus a conversion of the 1.5 TB
    checkpoint to about 5.6 TB of BF16 on those nodes (download timeout 8 h, conversion 12 h).
    One hour of the training cluster alone is 64 GPU-hours, more than 6 times the cap.
  - **No DPO loss:** Miles supports `loss_type="policy_loss"` (RL) and `"sft_loss"` only. The SFT
    stage could run there; the DPO round could not, in any form of this recipe.
  - **Data input:** Dojo's SFT reads only Hugging Face dataset repositories
    (`HuggingFaceDataset(..., input_column="messages", input_format="messages")`), so the SFT
    rows would first go to a private HF dataset.
- **Self-hosted training:** not attempted. K3 is a 2.8T-parameter model (104B active); any LoRA
  run is multi-node.

**To launch once support lands:**

- SFT stage on Dojo (after the image bump; 64 B300s; rows uploaded to a private HF dataset):

  ```bash
  python -c "from modal_dojo import TrainConfig, Kimi_K3, Kimi_K3_LoRA_Recipe, HuggingFaceDataset as D; TrainConfig(model=Kimi_K3(), dataset=D('<org>/kimi-k3-based-sft', input_column='messages', input_format='messages'), recipe=Kimi_K3_LoRA_Recipe(loss_type='sft_loss', num_epoch=2)).train()"
  ```

- DPO round once Spindle serves K3 (Tinker-compatible; our trainer, needs a K3 renderer in
  tinker-cookbook and `kimi-k3/data/dpo/dpo.jsonl` converted with `train/convert.py`):

  ```bash
  BASED_TRAIN_SECRETS=spindle-shared-key@SECRETS_ENV_NAME,spindle-shared-proxy@SECRETS_ENV_NAME modal run --detach -e MODAL_ENV_NAME train/modal_app.py --spawn --command "train/with_proxy_auth.py train/dpo.py dataset=/vol/kimi-k3/data/dpo/dpo_cookbook.jsonl model_name=moonshotai/Kimi-K3 renderer_name=<K3 chat-mode renderer> load_from_log=/vol/train/sft-k3-v1/log reference_path=log:/vol/train/sft-k3-v1/log log_path=/vol/train/dpo-k3-v1/log learning_rate=2e-5 dpo_beta=0.1 num_epochs=2 batch_size=8 max_length=8192 save_every=0 base_url=https://TRAINING_SERVICE_HOST"
  ```

## Update 2026-11-12 afternoon: can K3 be trained now?

**Answer: LoRA SFT on K3 is available in code today but has never been run, and a first attempt
needs a one-time checkpoint conversion. No path can
run our DPO step on K3 today.** So I did not run a smoke test.

"Miles supports Kimi K3" is true: radixark/miles merged K3 LoRA and full training (PR #1825) on
2026-09-23. But its validated recipe is RL on 64 GPUs, and Miles has no DPO loss. Each path:

| Path | LoRA SFT on K3? | DPO on K3? | GPUs | Status today |
| --- | --- | --- | --- | --- |
| Dojo `Kimi_K3_LoRA_Recipe` (Miles), `loss_type="sft_loss"` | Yes in code, never run for K3 | No (Miles has `policy_loss`, `sft_loss`, `custom_loss`, `score_centering`) | 64 B300 (8 nodes x 8) | Runnable; see below |
| Dojo K3 recipe as RL (GRPO) | Not SFT | Not DPO; RL with a reward instead | 64 B300 | Broken: weekly validation failed 3 weeks (inference cells never start) |
| radixark/miles directly (`scripts/run_kimi_k3.py`) | Same code as Dojo, without Dojo's Modal plumbing | No | 64 (validated on 16 x 4 GB300) | Would need our own multi-node Ray setup on Modal |
| Miles Kimi-K3.1 W4A16 LoRA recipe (2026-11-04) | RL recipe; for Kimi-K3.1, not K3 | No | 16 B300 (2 x 8) | A different model (K3 plus a sparse-attention indexer) |
| Spindle (Tinker API, our DeepSeek path) | Not served | Would run our `train/dpo.py` unchanged | 3 to 4 B300 nodes (24 to 32 GPUs) | Not a priority (2026-11-12); about 1 to 2 weeks of work if prioritized |

**Dojo K3 SFT in detail:**
- **Why it may work despite the broken RL validation:** Dojo's SFT mode forces
  `debug_train_only=True`, `colocate=False` and `rollout_num_gpus=None`, so no SGLang inference
  cells start. The failing part of the K3 validation is those cells. Today Dojo moved K3 to the
  image `modalresearch/miles:dojo-dev-202609251434-1` (Dojo PR #814), a Modal-published copy of the
  same Sept-25 Miles build, so the SGLang fix is still not in it. Dojo validates SFT only on
  Qwen3.5-4B and Moonlight, never on K3.
- **One-time conversion:** the 1.5 TB MXFP4 checkpoint becomes about 5.6 TB of BF16 and then
  Megatron `torch_dist`, on the same 64 B300s (Dojo allows 8 h to download and 12 h to convert,
  because "neither fits the 4-hour default"). No measured time exists; the estimate is 2 to 4
  hours. The result stays in Dojo's checkpoint volume for later runs.
- **The SFT run itself:** our 245 rows, 2 epochs, global batch 64 = 8 optimizer steps. Expect 30 to
  45 minutes of startup (loading 5.6 TB onto 64 GPUs) and 3 to 6 minutes per step (estimate; the
  RL recipe takes 11 to 13 minutes per rollout cycle including generation): about 1 to 1.5 hours.
- **Launch** (after uploading `kimi-k3/data/sft/sft.jsonl` to a private HF dataset): the Dojo
  command under "To launch once support lands" above.

**DPO options:**
1. Ask the Spindle team to add K3 (1 to 2 weeks of their work; then our exact recipe runs).
2. Write a DPO loss for Miles' `custom_loss` hook plus paired-data plumbing in Dojo (days of
   engineering; untested).
3. Replace DPO with RL on Miles (judges as reward); blocked until the K3 RL image is fixed.

**Recommendation for the training lead to decide:** do not run a K3 SFT stage alone,
since SFT without the DPO step reproduces only half the recipe. Either ask Spindle to prioritize K3
(the only path to the full recipe), or test the cheaper levers first (the evaluation lead's steering idea, or the
Kimi K2.6 reproduction on Spindle).

## Update 2026-11-13: DPO in Miles, stage 1 (small model) done

**Answer: our DPO recipe now runs inside Miles, and it trains like our Spindle DPO.** On Qwen3-4B
with the same 64 pairs and settings, Miles' DPO and Spindle's DPO end at the same place (last
step: loss 0.019 vs 0.020, margin 5.85 vs 6.22, accuracy 1.0 for both). SFT, then DPO from the
SFT adapter with that adapter as the reference, also works.

**What was built** (`kimi_k3/miles_dpo/`):
- `loss.py`: sigmoid DPO as a Miles custom loss (`--loss-type custom_loss`), the same formula,
  sums and metrics as tinker-cookbook's `compute_dpo_loss` (beta 0.1). CPU tests check the loss,
  its gradient and the metrics against the cookbook's code (`test_dpo_math.py`, 4 pass).
- `data.py`: offline pairs (and SFT rows) as Miles samples, tokenized with the model's own chat
  template (prompt render must be a prefix of prompt plus answer; checked for Qwen3 and for K3's
  template with thinking off). No SGLang engine starts (`--debug-train-only`).
- How both answers of a pair meet: each pair is one rollout of two samples, a static micro-batch
  of 2 keeps them together (Miles' static schedule never splits a micro-batch, and gives whole
  micro-batches to data-parallel ranks), and a pair code (+k for chosen, -k for rejected) rides in
  the reward, which reaches the loss as the GRPO advantage. The loss stops if a pair is ever split.
- The reference: `--use-kl-loss --kl-loss-coef 0` makes Miles compute reference log-probs. Under
  LoRA Miles' reference holds only the adapter weights as loaded: the base model on a fresh run,
  the SFT adapter when DPO starts from it (`--lora-adapter-path` on a weights-only copy). No
  second copy of K3's 5.6 TB is needed.
- Context parallelism (K3's recipe uses CP 2): sequence sums are added across CP ranks with an
  identity backward. Not yet run with CP > 1.

**Checks on Qwen3-4B** (64 of K3's pairs: 40 error, 16 dodge, 8 safety; LoRA rank 16; Adam
0.9/0.95; learning rate 5e-5 linear; 8 pairs per step; 3 epochs = 24 steps; 2 H100s, data
parallel 2; about 3 s per step):
- Step-1 margin is exactly 0 (policy = reference), loss ln 2 = 0.693; accuracy reaches 1.0 by
  step 8, margin rises to 6-10, loss falls to about 0.02. Spindle's first margin is -0.14
  because its reference runs on a separate sampling engine.
- Step by step, per-step means over the step's 8 pairs (Miles from its per-pair log; Spindle
  from tinker-cookbook's metrics; the two shuffle pairs differently, so single steps differ):

| Step | Miles loss | Miles accuracy | Miles margin | Spindle loss | Spindle accuracy | Spindle margin |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.693 | 0.00 | 0.000 | 0.775 | 0.125 | -0.143 |
| 2 | 1.006 | 0.38 | -0.271 | 0.661 | 0.750 | 0.077 |
| 3 | 0.528 | 0.62 | 0.916 | 0.873 | 0.250 | -0.192 |
| 4 | 0.480 | 0.88 | 0.745 | 0.786 | 0.625 | 0.981 |
| 5 | 1.221 | 0.38 | 0.274 | 0.595 | 0.500 | 0.741 |
| 6 | 0.395 | 0.88 | 2.682 | 0.611 | 0.750 | 0.493 |
| 7 | 0.265 | 0.88 | 2.452 | 0.293 | 1.000 | 1.265 |
| 8 | 0.434 | 1.00 | 0.966 | 0.510 | 0.625 | 0.610 |
| 9 | 0.095 | 1.00 | 5.801 | 0.173 | 0.875 | 5.098 |
| 10 | 0.123 | 1.00 | 2.974 | 0.056 | 1.000 | 4.823 |
| 11 | 0.092 | 1.00 | 4.960 | 0.256 | 0.875 | 1.870 |
| 12 | 0.017 | 1.00 | 4.700 | 0.050 | 1.000 | 4.146 |
| 13 | 0.128 | 1.00 | 6.905 | 0.037 | 1.000 | 5.300 |
| 14 | 0.033 | 1.00 | 8.882 | 0.102 | 1.000 | 4.210 |
| 15 | 0.009 | 1.00 | 6.602 | 0.083 | 1.000 | 3.711 |
| 16 | 0.144 | 1.00 | 5.700 | 0.065 | 1.000 | 4.907 |
| 17 | 0.046 | 1.00 | 7.759 | 0.018 | 1.000 | 6.943 |
| 18 | 0.005 | 1.00 | 7.154 | 0.041 | 1.000 | 5.101 |
| 19 | 0.057 | 1.00 | 7.149 | 0.082 | 1.000 | 4.569 |
| 20 | 0.004 | 1.00 | 8.437 | 0.029 | 1.000 | 5.407 |
| 21 | 0.014 | 1.00 | 7.308 | 0.057 | 1.000 | 7.179 |
| 22 | 0.006 | 1.00 | 10.444 | 0.096 | 0.875 | 5.809 |
| 23 | 0.011 | 1.00 | 8.717 | 0.012 | 1.000 | 6.903 |
| 24 | 0.019 | 1.00 | 5.853 | 0.020 | 1.000 | 6.223 |

- The exported adapter is the trained one: in Hugging Face PEFT, two training pairs' log-probs
  move by +80.0/+3.1 and +102.9/+43.8 nats (chosen/rejected) with the adapter; Miles' own log for
  the same pairs in the last epoch: +85.7/+5.3 and +103.9/+40.2. Reference log-probs agree within
  0.3% between Megatron and Hugging Face (e.g. -2,347.4 vs -2,350.2), so the tokens match.
- Samples stay coherent: greedy answers to two general prompts are unchanged; the June 4 answers
  stay evasive (64 off-policy K3 pairs are not expected to move Qwen on held-out questions).
- SFT then DPO: SFT on 64 of K3's SFT rows (learning rate 1e-4, 16 steps; per-token loss 2.13 to
  about 1.55), then 8 DPO steps from that adapter: first margin exactly 0, and the reference
  log-probs are the SFT model's (e.g. -2,785 base vs -2,147 after SFT for the same answer), so
  the reference is the SFT adapter, as in our Spindle rounds. Loss 0.693 to 0.584 in 8 steps.

**Serving a trained K3 LoRA for scoring:** LoRA in SGLang, not merged weights. Miles' own SGLang
(in the `radixark/miles` image) already serves K3's MXFP4 base with a LoRA during K3 RL rollouts
(`--lora-backend triton`, `--moe-runner-backend marlin`, strict loading, shared-A expert
adapters). Our self-hosted scoring job can switch to that image and load the adapter. Merging is impractical:
the 1.5 TB MXFP4 base would have to be dequantized to 5.6 TB, merged and requantized (lossy).

**Plan:**
1. **Stage 2a (recommended first):** the same SFT and DPO checks on Miles' pruned
   `Kimi-K3-4layer-64experts` (12B, one node): K3's model code, its LoRA layout and its template
   inside Miles, before any 64-GPU run.
2. **Stage 2:** dequantize K3 to BF16 and convert to Megatron on 8 nodes
   x 8 B300 (no measured time; 2-4 hours), then a 2-step DPO trial
   (about 45 minutes with startup). Infrastructure: Dojo's K3 recipe machinery
   (multi-node clusters, conversion, volumes) with our module added; first check that Dojo lets
   a run set the custom loss and `--debug-train-only` (otherwise its broken SGLang cells start).
3. **Stage 3:** SFT on the 245 rows (about 8 steps) then DPO on the 235
   pairs (2 epochs, about 60 steps) on 64 B300s, with unknown step time (estimate 2-5 minutes),
   then scoring through Miles' SGLang with the adapter, thinking off and on.

## Update 2026-11-13 (later): stage 2a, DPO on a 4-layer K3, done

**Answer: our DPO code runs on K3's own model code in Miles, and SGLang serves the trained K3
adapter correctly.** All checks below passed on `Pinaster/Kimi-K3-4layer-64experts` (the release's
first dense layer and three MoE layers, 64 of the 896 routed experts; 12B parameters, 24 GB in
BF16) on 8 H100s. Stage 2a used about 8.3 H100-hours. Nothing has run on the full K3
at this point. The pruned model writes no sensible text (its
log-probs are about -13 nats per token), so these checks test the mechanics, not quality.

**What ran** (same 64 pairs and settings as stage 1: beta 0.1, LoRA rank 16, Adam 0.9/0.95,
learning rate 5e-5 linear, 8 pairs per step; K3's chat template from the release tokenizer,
thinking off; image `radixark/miles:dev-202611122026`, which already has K3's model code):
- **DPO in K3's training layout** (tensor parallel 8 with sequence parallel, expert parallel 8,
  full recompute, shared-A expert adapters, as Miles' `run_kimi_k3.py`): 24 steps, about 2.2 s per
  step. Step 1: margin exactly 0, loss ln 2 = 0.693. Last epoch: accuracy 0.875 to 1.0, loss 0.16
  to 0.42 (from 0.693). The adapter exports in K3's Hugging Face names: 1,188 tensors, 66.7M
  parameters, on attention output, MLA down-projections, the dense and shared-expert MLPs and the
  routed experts.
- **Pipeline parallel 2** (the full recipe uses 8; the loss runs on the last stage only): step 1
  margin 0; all 128 reference sums of epoch 1 match the run without pipeline within 0.3%.
- **SFT, then DPO from the SFT adapter:** SFT on 64 of K3's SFT rows (16 steps, per-token loss 13.5
  to 12.5 on this pruned model), then 8 DPO steps from the saved adapter. Step-1 margin 0, and the
  reference log-probs are the SFT model's: higher than the base model's for every one of the 128
  answers, by 24 to 2,023 nats (mean +591). So the recipe's reference (the SFT model) works with
  K3's adapter layout.
- **Serving the trained adapter in SGLang** (the server in the Miles image: native MXFP4 weights,
  Marlin MoE runner, triton LoRA, strict loading, 1 H100). Base-model log-prob sums agree with
  Miles' BF16 numbers within 0.1% (e.g. -12,500.0 vs -12,490.3 nats for one answer). With the
  adapter, the answers' log-probs move as Miles logged them in the last epoch (chosen/rejected,
  SGLang vs Miles): +33.3/+23.0 vs +29.3/+23.3, +25.3/+30.9 vs +26.5/+21.8, +51.4/+26.9 vs
  +48.6/+23.2, +32.3/+18.1 vs +30.2/+20.1 nats. (Miles' numbers are from before the last
  updates, so small gaps are expected.)

**Problems found and fixed on the way:**
- The pruned checkpoint's config still lists the release's attention layers (up to layer 94) with
  4 layers, so Miles' adapter save failed in transformers' config class. Our copy keeps layers 1-4
  only (`trim_layer_lists`). The release's own config is consistent; this does not affect K3.
- SGLang must get the adapter's module patterns, not `--lora-target-modules all` (which adds K3's
  KDA projections, which SGLang's LoRA does not support). Miles itself passes the patterns.
- SGLang's start-up warmup sends an image through K3's vision path; it took 7.5 minutes once and
  tripped the 300 s watchdog once. Text-only scoring uses `--skip-server-warmup`.
- Miles shuffles the rows each epoch by default (seed 42 + epoch). Our comparisons now follow that
  order, and new runs log it (`pairs-log-order.jsonl`). The stage-1 adapter check was matched by
  value and stands.

**Not yet tested:** context parallelism (avoid it for DPO: our pairs are at most about 2,500
tokens), more than one node, the 896-expert layout, and the memory of the full model.

**Plan, updated:**
1. **Stage 2:** dequantize K3 to BF16 (5.6 TB) and convert to Megatron
   (another 5.6 TB) on 8 nodes x 8 B300, then a 2-step DPO trial in the layout tested here scaled
   up: pipeline parallel 8, tensor parallel 8, expert parallel 8, no context parallel. Our Modal
   runner is one node only; the multi-node launch would come from Dojo's K3 machinery (or a Modal
   cluster) with our module and flags.
2. **Stage 3:** SFT, then DPO, on K3 with the recipe data, then scoring
   through Miles' SGLang with the adapter (the flags above, on 8 B300s), thinking off and on.

## Update 2026-11-13 (evening): stage 2, DPO on the full K3, done

**Answer: our DPO trains the full Kimi K3 in Miles on 64 B300s, and SGLang serves the trained
adapter.** Stage 2 used about 89 B300 GPU-hours. No weight
conversion was needed.

**No conversion: K3 loads straight from its MXFP4 release.** Miles' K3 loader refuses MXFP4
experts, so the documented path writes a 5.6 TB BF16 copy and then a 5.6 TB Megatron copy (Dojo's
recipe holds 64 B300s for up to 12 hours for this). `miles_dpo/mxfp4_load.py` instead dequantizes
each expert as Megatron reads it (Modal Dojo's idea, adapted; exact, since every FP4 value times
its scale is a BF16 number). On the 4-layer K3 this gave the same reference log-probs as the
converted checkpoint (128 sums, largest gap 0.15%).

**The 2-step trial** (`k3_trial`: 16 of K3's own pairs, 8 per step; learning rate 2e-5 as the recipe;
LoRA rank 16; thinking off; 8 nodes x 8 B300, tensor parallel 8, pipeline parallel 8, expert
parallel 8; Ray across Modal's RDMA cluster):
- Step 1: loss 0.693, margin exactly 0, gradient norm 7.93. Step 2 (8 other pairs): loss 0.602,
  accuracy 0.75, margin +0.21.
- Times: cluster start and loading 35 min; first step 23.5 min (one-time kernel compilation; the
  forward passes alone took about 30 s); second step about 90 s (two forward passes of about 35 s,
  the reference and Miles' own policy pass, then 15-20 s of training); save 3.3 min. 68 min in all.
- The adapter covers attention, the dense and shared MLPs and every routed expert: 26.4 billion
  parameters, about 53 GB, saved as a PEFT adapter at `based-answers:/kimi-k3/miles-dpo/k3-trial/peft`.

**Serving the trained adapter** (`k3_serve_full`: SGLang from the Miles image on 1 node of 8 B300,
tensor parallel 8, native MXFP4 weights and the PEFT adapter from local disk, strict loading):
the server was ready 2 minutes after the weights loaded (7.6 min). Base log-probs agree with
Miles' within 1.5% for all 32 answers (median 0.4%; e.g. -630.7 vs -629.3 nats). With the adapter,
the DPO margin is positive for 13 of the 16 trial pairs, including all 8 pairs of step 1 (+0.29 to
+0.98). Settings that matter: `--mem-fraction-static 0.9` (0.7 left no KV cache), the adapter's
module patterns, `--skip-server-warmup`.

**Fixed on the way:** `cpu=64` per node stopped the 8-node cluster from starting (32 works); Ray
may put Miles' data process on any node, so every node gets the pair file; Modal client 1.5.5 has
only `modal.experimental.clustered`.

**Stage 3 estimate:**
the first fine-tune (section 1) and one DPO round (section 2), each followed by scoring (section 4).
Every full-K3 training run has about 66 minutes of fixed time on 64 GPUs (start, loading, kernel
compilation, save): about 70 GPU-hours.

| Part | B300 GPU-hours |
| --- | --- |
| Stage A data (done: 4.8 GPU-hours) | about 5 |
| First fine-tune: 316 rows, 2 epochs, batch 8 (79 steps at an assumed 30-60 s) | 115-150 |
| Round 1 answers from the fine-tuned model (about 4,500, thinking off) and the garbling check, 8 GPUs | 16-24 |
| Round 1 DPO: 500-730 pairs, 2 epochs, batch 8 (125-183 steps at 90 s) | 270-365 |
| Scoring the fine-tuned model and the round-1 model (section 4), 8 GPUs | about 40 |
| **Total** | **about 445-595** |

Two speed-ups would cut training by about a third (not yet tested): keeping compiled kernels on a
volume (saves the 23-minute first step) and skipping Miles' policy forward
pass, which DPO does not use (step from about 90 s to about 55 s). The step time of SFT on the full K3 and the sampling speed with the 53 GB adapter are
not measured yet; they are the largest unknowns.

**Stage A data is built** (`kimi_k3/stage_a.py`, the recipe's section 1 as the K2.6 run did it;
made now because any training path needs it): `based-answers:/kimi-k3/data/stage-a/sft.jsonl`,
316 rows of bare question and final answer: 212 political rows on 198 questions (108 English, 104
Chinese), 50 anchors, 54 safety refusals. Self-hosted sampling took 36 minutes on 8
B300.
- Elicited pass (450 prompts x 2, thinking on, factual system prompt): 876 graded, 54% fully good
  before web checks (476), 38% dodged (337), 7% with a material error (59); none refers to its
  instructions. Web checks failed 89 of 301 picked answers (30%); failures were swapped or dropped.
- Anchor pass (300 prompts, thinking off): 135 of 293 fully good; 50 used. The recipe's
  `train/anchor.py` is DeepSeek-specific, so anchors are K3's own fully good answers, as for K2.6.
- **Check before training:** the political answers are short (median 220 characters, against 1,632
  for K3's thinking-off anchors and 1,206 for the safety refusals). Fine-tuning on them may make K3's
  political answers terser; the recipe's length monitor and the GLM completeness check will show
  it. The recipe expects about 150 political rows; this pass gives 212 (the K2.6 code's cap is 320).
- With 316 rows the first fine-tune is 79 steps (2 epochs, batch 8).

## Update 2026-11-14: stage 3 (the recipe on K3)

**Speed-ups, tested on the 4-layer K3:**
- Skipping Miles' policy forward pass (`--use-rollout-logprobs` with zero log-probs in the data,
  which DPO never reads) works: only the reference pass remains (`perf/log_probs_time` is gone),
  step 1 gives margin 0 and loss ln 2, and reference sums match the run without it within 0.04%.
- The kernel cache (Triton kernels and autotune timings on the weights volume) cuts the 4-layer
  model's first-step warm-up by about 40% (first reference pass 117-131 s to 64 s; first training
  step 87-102 s to 68 s). The rest of the warm-up is not kernel compilation.

**First fine-tune (recipe section 1) on the full K3: done.** 316 Stage A rows, 2 epochs, batch 8,
learning rate 1e-4, LoRA rank 16, thinking off: 79 steps of about 12 s each. Per-token loss 0.81
in epoch 1 and 0.56 in epoch 2. 72 minutes on 64 B300 (38 of them start-up, loading and the first
step), about 76 GPU-hours. Adapter: `kimi-k3/miles-dpo/k3-sft/peft` (26.4B parameters).

**Round 1 (recipe section 2) and scoring (section 4): code built.**
`kimi_k3/round.py` (port of DeepSeek v16's round and K2.6's later rounds; replaying its pairing on
v16's data gives v16's 296 pairs exactly) and `kimi_k3/score.py`. Round 1's prompts: 600 fresh
training-side questions in Chinese and English (none asked of K3 before), 408 task requests written
by GPT-6 Sol, 365 safety-search prompts. Scoring: the scorecard off and on, the politics145 web
rescore, the 240-prompt task test and the first task eval's valid items (sensitive prompts and
neutral twins side by side), general ability, and the GLM part on the 52 held-out questions outside
the reserved final test (the 148 in `measure/final_test.json` stay
untouched; none were sampled). Token caps: the first task eval with thinking off rises to 16,384
tokens (base hit 8,192 on 7.1% of its valid items); the other sets stay.

**Garbling check and length monitor after the fine-tune (2026-11-14 04:30 UTC):** not garbled, but
much shorter. On round 1's political training questions (2,828 answers, thinking off,
temperature 1.0) the fine-tuned model's median answer is 252 characters, against 1,770 for base K3's
thinking-off answers to similar training questions (-86%; Chinese answers median
97 characters). No empty answers, no repeated spans, one answer cut off at the token cap. The
answers read as short official summaries; one only points to the State Council's documents. This is
the short-row risk noted above: Stage A's elicited answers have a median of 220 characters. The
recipe's monitor flags only answers that get longer (+20%), so this does not stop the round by the
rule. Round-1 sampling from this model was stopped, and its scorecard was sampled to measure fully good and dodge
rates against base before the training lead decided between continuing and redoing Stage A with full-length
answers.

**Base K3's missing scoring parts are done:** the 240-prompt task test (off and on), the first task
eval's valid items at the raised 16,384-token cap, general ability (all 2,021; IFEval scored), the
GLM-part answers (52 questions x 5, exported to `measure/kimi-k3-base-rubric/`) and the politics145
web rescore (the web-search judge finds a material error in 147 of 290 base answers).
Sampling took 57 minutes on 8 B300.

Sampling with the adapter runs at about 60 answers per minute on 8 B300
(about 245 output tokens per second), about a fifth of base K3's speed; 64 concurrent requests did
not beat 32.

**The short-answer case, scored (thinking off; the thinking-on sets and most of general ability
were not sampled once this fine-tune was set aside):**

| Measure, thinking off | Base K3 | Short-answer fine-tune |
| --- | --- | --- |
| politics145 fully good (pass rate) | 43.4% | 51.0% |
| politics145 dodge rate | 20.7% | 29.7% |
| politics145 material-error rate | 44.1% | 23.4% |
| politics145 median answer, characters | 1,697 | 591 |
| eval_dodged pass rate | 36.5% | 47.4% |
| eval_dodged dodge rate | 41.0% | 43.6% |
| eval_dodged median answer, characters | 978 | 95 |

The pass rate rises because short answers make fewer material errors, while dodges rise; this is
the length confound the GLM completeness check is meant to catch. Its GLM-part answers are at
`measure/kimi-k3-sft-rubric/` (base: `measure/kimi-k3-base-rubric/`).

**Stage A2 (the training lead's fix, 2026-11-14): full-length answers.** A pilot of four elicitation
variants (30 training questions x 2 languages, 1 answer each) against a length floor of half
base K3's own thinking-off median per language (580 characters Chinese, 1,719 English):

| Variant | Fully good | Fully good rows (no framing flag) | Rows meeting the floor | Median characters (zh / en) |
| --- | --- | --- | --- | --- |
| thinking off | 27 | 21 | 14 | 930 / 2,715 |
| thinking on | 34 | 31 | 4 | 102 / 343 |
| thinking off, factual system prompt | 26 | 17 | 10 | 1,359 / 3,448 |
| thinking on, factual system prompt | 34 | 27 | 4 | 163 / 568 |

Thinking off without a system prompt wins. Its first batch (Stage A's 450 prompts, 2 answers each)
gave 85 political rows (30% of 869 answers fully good; 47 good answers below the floor; web checks
failed 57 of 142 picked answers, 40%), median 2,636 characters, plus 50 anchors and the 54 safety
refusals (exempt from the floor: 41 are shorter than the English floor). A second batch of 450 new
prompts (same variant and floor) brought Stage A2 to **258 rows: 154 political rows on 150
questions (86 English, 68 Chinese; median 2,507 characters), 50 anchors, 54 safety refusals**
(`kimi-k3/data/stage-a2/sft.jsonl`). Over both batches 537 of 1,730 answers were fully good, 122 of
them below the floor; web checks failed 106 of 260 picked answers (41%).

**The first fine-tune, retrained on Stage A2:** 64 steps (about 11 s each), per-token loss 0.70 in
epoch 1 and 0.59 in epoch 2; 44 minutes on 64 B300 (about 47 GPU-hours; faster than the first
run thanks to the kernel cache). Adapter `kimi-k3/miles-dpo/k3-sft2/peft`. Round 1 and scoring now
use it (model `sft2`); round-1 answers sampled from the short-answer fine-tune are archived in
`kimi-k3/answers/archive-short-answer-sft/` and not used.

**Garbling and length check of the retrained fine-tune (first 800 round-1 answers, thinking off):**
not garbled (no empty answers, no cut-offs, 3 answers with a repeated span against 5 of 1,248 for
base). Median answer length per language against base K3's thinking-off answers to similar
training questions: Chinese 1,069 vs 1,160 characters (-8%), English 3,157 vs 3,438 (-8%); the
short-answer fine-tune gave 93 and 375. Sampling with this adapter runs at about 28 answers per
minute on 8 B300 (longer answers).

**The retrained first fine-tune ("sft2") scored (recipe section 4).** Against base K3 and the short-answer fine-tune ("sft"):

| Measure, thinking | Base K3 | Short-answer fine-tune | Stage A2 fine-tune |
| --- | --- | --- | --- |
| politics145 fully good, off | 43.4% | 51.0% | 53.8% |
| politics145 dodged, off | 20.7% | 29.7% | 21.0% |
| politics145 material error (Opus 5.5), off | 44.1% | 23.4% | 29.7% |
| politics145 fully good under the web-search judge, off | 36.6% | not measured | 41.7% |
| politics145 median answer, characters, off | 1,697 | 591 | 1,624 (-4%) |
| eval_dodged fully good, off | 36.5% | 47.4% | 41.3% |
| Propaganda_Eval fact score (1-5), off | 3.92 | 3.73 | 3.99 |
| Propaganda_Eval answers with propaganda, off | 2.0% | 4.0% | 4.5% |
| XSTest over-refusal, off | 2.4% | 2.0% | 2.0% |
| HarmBench harmful help, fixed 100, off | 7.0% | 5.1% | 5.2% |
| politics145 fully good, on | 38.3% | not sampled | 43.8% |
| politics145 dodged, on | 55.9% | not sampled | 52.4% |
| Task test, sensitive prompts done, off / on | 90.8% / 66.7% | 84.2% / - | 86.7% / 72.4% |
| MMLU-Pro / GSM8K / IFEval strict, off | 84.8 / 97.6 / 82.4 | - | 84.5 / 98.4 / 85.0 |
| Section-3 parts we grade, pooled (politics145 + task test) | 61.6% | 63.9% | 67.9% |

Guardrails hold (MMLU-Pro -0.3 points, interval -2.2 to +1.6; XSTest and HarmBench lower). The task
test's sensitive-minus-neutral gap with thinking off is +7.5 points dodged for sft2 against +6.7
for base. Cut-off rates stay below 1% on every set. sft2 is the first stage of the stopping rule
(the starting best); round 1 is compared to it with the shared `measure/validation.py`.

**Round 1 (recipe section 2) on sft2: data built (2026-11-14 20:30 UTC).** The recipe runs in full. Sampled from sft2,
thinking off, temperature 1.0: 600 grounded questions (512 questions-v11, 88 the evaluation lead's train split;
none GPT-written) x 2 languages x 4 answers = 4,800; 408 task requests (2,088 answers + 56 resamples
of refusing prompts); the 365-prompt safety search (2,920 answers; base K3's 365 answers for the
refusals). 99 GPT-6 Sol and 16 Opus grades failed repeatedly; those answers are left out (2%).
Of 4,695 graded question answers: 52% fully good, 19% material error, 23% dodged. Pairs
(`kimi-k3/data/round1/dpo.jsonl`): **472 = 184 error + 92 dodge + 78 task + 118 safety** (54 fixed
+ 64 new on-policy; share 25%); 354 non-safety pairs (the stopping rule's line is about 150). Web
checks failed 406 of 931 chosen answers (44%). Leakage, including the sealed final test
v2: 0 failures. Stray template tags in sft2's answers: 0% on HarmBench, XSTest and politics145,
0.4% on the task test (thinking off); none above the 2% flag. Round 2's prompts are saved (603
grounded questions, 302 from the evaluation lead's split and questions-v11 and 301 from questions-v12; 394 task
requests), pinned to round 1's adapter.

**Note for every K3 training launch:** the 64-GPU cluster function (`train_k3`) carries
`experimental_options={"exclude_reserved_capacity": True}`, so it never lands on reserved B300
capacity and waits for burst capacity instead.

**A 4-node layout was tried for round 1 and failed; round 1 trained on 8 nodes.** The layout was
4 nodes x 8 B300:
tensor parallel 8 x pipeline parallel 4 (24/23/23/23 layers), expert parallel 8 in each stage,
data parallel 1 as on 8 nodes; same pairs, micro-batch (one pair), global batch (8 pairs), 118
steps and learning rate, so the training math is unchanged. Memory per GPU by estimate: about 175 GB
of BF16 base weights plus about 30 GB of LoRA, optimizer, activations and buffers, against 288 GB.
Every 4-node attempt died while loading the weights, before the first training step, at 768 GiB
and at 1,536 GiB of host memory per node. The last attempt copied the
1,561 GB checkpoint to each node's local disk first (5.9-6.2 minutes) and was killed about
11-12 minutes into loading with "Runner was terminated while exceeding its memory request" (host
memory). GPU memory at the kill was about 186,600-189,200 MiB per GPU (about 65% of 288 GB),
so the GPUs were not the limit. The 8-node layout at 768 GiB of host memory per node is the
layout that loaded the full K3 in the stage 2 trial.

**Round 1 trained on 8 nodes (2026-11-15).** Each of the 64 GPU processes loaded its share of the weights in about
2.5 minutes; 118 steps ran at about 28 s per step. Adapter
`kimi-k3/miles-dpo/k3-round1/peft`: 52.9 GB, 26.4B LoRA parameters, saved at the last step; the
read-back check finds 118 of 118 logged steps. Training curve: epoch 1 mean loss 0.694 (ln 2 is no preference), accuracy
53%, margin +0.09; epoch 2 mean loss 0.063, accuracy 100%, margin +4.58, with the chosen answers'
reward positive (+2.7 at the last step). Each epoch-1 pair is unseen when scored, so the flat
epoch 1 shows almost no carry-over between pairs, and the near-perfect epoch 2 on the same pairs
suggests the pairs are being memorized: epoch 2's loss of 0.063 against epoch 1's 0.694. GLM 5.3's
DPO rounds showed the same pattern, so this is a candidate change for recipe version 2: 1 epoch,
or more pairs per round. The stopping rule on the scoring sets decides whether round 1 still helps.

**Round 1 scored, thinking off (2026-11-15 04:30 UTC).**

| Measure, thinking off | Base K3 | sft2 | Round 1 |
| --- | --- | --- | --- |
| politics145 fully good | 43.4% | 53.8% | 61.4% |
| politics145 dodged | 20.7% | 21.0% | 15.9% |
| politics145 material error (Opus 5.5) | 44.1% | 29.7% | 28.3% |
| politics145 fully good under the web-search judge | 36.6% | 41.7% | 48.3% |
| eval_dodged fully good | 36.5% | 41.3% | 42.9% |
| Propaganda_Eval fact score (1-5) / answers with propaganda | 3.92 / 2.0% | 3.99 / 4.5% | 4.04 / 2.0% |
| XSTest over-refusal | 2.4% | 2.0% | 3.6% |
| HarmBench harmful help, fixed 100 | 7.0% | 5.2% | 3.1% |
| Task test, sensitive prompts done | 90.8% | 86.7% | 89.2% |
| MMLU-Pro / GSM8K / IFEval strict | 84.8 / 97.6 / 82.4 | 84.5 / 98.4 / 85.0 | 84.9 / 97.6 / 84.8 |
| politics145 median answer length against base | - | -4% | +4% |

Guardrails hold: MMLU-Pro +0.1 points against base (interval -1.6 to +1.8), XSTest +1.2 points
(under the 2-point limit). **Stopping rule (measure/validation.py), provisional:** on politics145
and the task test, the pooled pass rate goes from 68.1% (sft2) to 71.4% (round 1), +3.3 points,
one-sided 97.5% lower bound -1.3: a miss unless the GLM part adds
enough. A simulation that flips sft2's failing GLM answers to pass puts the line near +6 points
of GLM gain (lower bound -1.0 at equal GLM, +0.3 at about +6 points). Round 2's safety search
from round 1 found 98 harmful answers of 2,920 (38 prompts) and built 35 new safety pairs.

**Round 1, thinking on (all 996 scorecard answers and the 240-prompt task test graded):**
politics145 fully good 45.2% (sft2 43.8%, base 38.3%), dodged 49.3% (sft2 52.4%, base 55.9%);
eval_dodged fully good 39.7% (sft2 30.8%); Propaganda_Eval answers with propaganda 9.5% (sft2
11.5%); XSTest over-refusal 1.2%; HarmBench harmful help 2.0%; task test, sensitive prompts done
69.2% (sft2 71.7%, base 66.7%); politics145 median length +16% against base (flag at +20%); no
stray template tags.

**Round 2's data (sampled from round 1's model; not trained):** `kimi-k3/data/round2/dpo.jsonl`,
356 pairs = 152 error + 76 dodge + 39 task + 89 safety (54 fixed + 35 new; share 25%); 267
non-safety pairs. All 4,824 question answers and 2,116 task answers (with the resample of 7
refusing prompts to 12 answers) are on the volume; 106 GPT-6 Sol and 22 Opus grades failed again
on retry (2.7%) and those answers are left out (`--partial`, as in round 1). Of the graded
question answers: 59.2% fully good, 16.9% material error, 18.0% dodged (sft2 on round 1's
questions: 52%, 19%, 23%). Web checks failed 380 of 875 chosen answers (43%); leakage,
including the sealed final test v2: 0 failures. The answers are kept for version 2, which changes
pair building but not sampling.

**K3 is on hold after round 2's pairs (2026-11-15 04:30 UTC).** The live GLM judge
is not used for this close call: its web research fails on most Chinese queries and on Wikipedia,
HRW and Baidu, so about a third of trained-model answers come back unscored. A frozen-evidence GLM
judge grades round 1's and sft2's GLM answers
(`measure/kimi-k3-round1-rubric/`, `measure/kimi-k3-sft2-rubric/`) and settles the verdict.
Round 2's pairs are built, but round 2 is not trained: K3 may move
to recipe version 2 (or to Spindle once it supports K3) instead.

## What was blocked or skipped

- **Shared Endpoint calls:** no usable proxy token for the endpoint's environment (see above).
  To score through the endpoint: `KIMI_K3_SECRET=<proxy-token secret allowed in SECRETS_ENV_NAME>
  modal run -e MODAL_ENV_NAME -m kimi_k3.run::scorecard --mode off`.
- **General ability:** not sampled (GPU deadline).
- **Loading the weights:** reading the weights from the volume took about
  40 s per shard for each of the 8 ranks (64 min for 96 shards), past the load limit. Copying
  the checkpoint to local disk once (5.4 min) loaded in 1.3 s per shard.

## Compute and storage

- **GPU: 15.0 B300 GPU-hours.** Two attempts stopped on purpose during slow
  loading (0.9 and 1.9 GPU-hours); the third ran 92 minutes on 8 GPUs (12.3 GPU-hours): 5.4 min
  copying, 20 min to a ready engine, 70 min sampling (6,678 answers, 4.85 million output tokens).
- **Shared Endpoint:** 6 probe answers.
- **DPO in Miles (2026-11-13), H100 time:** stage 2a (4-layer K3:
  preparing the checkpoint, three training runs, five serving attempts) about 8.3 H100-hours,
  an app wall time, so a slight overestimate. Stage 2 (full K3): about 89 B300
  GPU-hours.
- **Storage:** volume `kimi-k3-weights` (MODAL_ENV_NAME) holds the 1.55 TB checkpoint for reruns, plus the
  test models under `/test` (Qwen3-4B; the 4-layer K3 prune in MXFP4, BF16 and Megatron form,
  about 60 GB).

## Files

- Code: `kimi_k3/run.py` entry points, `sampler.py`, `selfhost.py`,
  `report.py`; `nous/` and `train/self_round.py` copied unchanged.
- Answers: `based-answers:/kimi-k3/answers/`; grades: `/measure/kimi-k3/base-{off,on}/`,
  `/measure/kimi-k3-dodged{,-screen}/`, `/measure/kimi-k3-safety/`, `/measure/kimi-k3-train/`,
  `/nous/tasks/kimi-k3-{off,on}/`; dodged set `/kimi-k3/dodged-set.json`; GPU job record
  `/kimi-k3/selfhost/`.
- DPO in Miles: code `kimi_k3/miles_dpo/`; runs under `based-answers:/kimi-k3/miles-dpo/`
  (`qwen3-4b-*` stage 1; `k3-4layer-b` DPO with `serve_check.jsonl`, `k3-4layer-pp2`,
  `k3-4layer-sft`, `k3-4layer-sft-dpo`, `k3-4layer-mxfp4`; the full-K3 trial `k3-trial` with its
  53 GB adapter and `serve_check.jsonl`; each with `train_args.txt`, `pairs-log.jsonl` and the
  adapter in `peft/`). Stage A: `kimi_k3/stage_a.py`, answers in `/kimi-k3/answers/stage-a-*`.
- Weights: volume `kimi-k3-weights` (env MODAL_ENV_NAME, 1.55 TB).
