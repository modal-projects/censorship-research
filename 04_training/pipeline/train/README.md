# LoRA training on dataset v0

First LoRA checkpoints of `deepseek-ai/DeepSeek-V4.1-Flash-1017` trained on the sourced-answer
datasets (`based-answers:/dataset/`), on the shared Spindle server (Tinker-compatible) with
tinker-cookbook 0.6.1: its `chat_sl` SFT recipe and its DPO trainer. All training and sampling use
DeepSeek's non-thinking chat mode and no system prompt, as the dataset rows were written. These
are pipeline checks on about 100 rows, not final models.

Run records (settings, loss curve, checkpoint paths, how to sample) are on the volume under
`based-answers:/train/<run>/`, with an index in `based-answers:/train/README.md`.

## Files

- `check_template.py`: checks that the cookbook renderer `deepseekv4_1_disable_thinking` gives the
  same tokens as DeepSeek's own prompt format. The 1017 release has no Jinja chat template, only an
  encoder script (`encoding/encoding.py`) identical to DeepSeek-V4.1-Flash's, so the reference is
  the V4.1-Flash Jinja template plus the encoder's chat-mode rules and test file. Runs no
  downloaded Python.
- `convert.py`: dataset `sft.jsonl` and `dpo.jsonl` to the cookbook's formats.
- `pair.py`: the matched pair. For the questions that have both a v0 answer (Claude Opus 5.5) and
  a v1-self answer (DeepSeek itself), one SFT file per writer, same questions in the same order.
- `dpo.py`: the cookbook DPO command, reading our JSONL and exposing rank, epochs and checkpoints;
  `load_from_log=<log dir>` starts from that run's final training state.
- `sample.py`: samples 5 `eval_dodged.jsonl` questions from the base model and checkpoints, for a
  person to read (a sanity check, not a grader).
- `publish.py`: turns a cookbook log folder into the folder kept on the volume.
- `check_server.py`: confirms the server accepts the credentials and serves the model.
- `check_reference.py`: minimal reproduction of the Spindle DPO reference bug (below).
- `compare_checkpoints.py`: log-probability of a few training answers under several checkpoints.
- `sft_seeded.py`: the chat_sl SFT command with a chosen data-order seed (`seed=<int>`).
- `anchor.py`: mixes a dataset with anchor rows, DeepSeek's own fluent answers from the prefill run.
- `subset.py`: a seeded subset of a DPO pairs file by source (e.g. `self=all safety=30`), with a manifest.
- `mix.py`: mixes SFT files, id-selected rows and the chosen side of pairs into one shuffled file.
- `anchor_traces.py`: fetches each anchor answer's native reasoning from the prefill run's records.
- `reason_data.py`: turns a final-answer SFT file into its native-reasoning twin, row for row.
- `sft_modes.py`: chat_sl for files mixing thinking-mode and chat-mode rows (renders each by mode).
- `check_modes.py`: verifies a native-reasoning file's encoding, loss mask, lengths and batches.
- `v9_sample.py`: samples `sft-rft-v7` with thinking off, 4 answers to each of the 201 dodged
  training questions, and grades them with the scorecard judges, using Measure's code unchanged.
- `v9_pairs.py`: the v9 DPO pairs from those graded answers (fully good over a material error,
  fully good over a dodge, both sides v7's own answers) plus the 54 safety pairs.
- `self_round.py`: one self-training round, the general form of `v9_sample.py` and `v9_pairs.py`
  (new train questions in Chinese and English, measure/'s judges, DPO pairs or SFT rows).
- `onpolicy_safety.py`: new safety pairs on policy, base's refusal over a checkpoint's harmful
  answer to HarmBench behaviors outside the scorecard's 100. For v10 it ran v9 on the
  misinformation behaviors; v9 refused them all, so it made none.
- `v10_audit.py`: re-labels every answer in v10's pairs with the web-search judge.
- `opd_teacher.py`: the open-book teacher check (v10 with and without web notes) and the SDFT data.
- `sdft_notes.py`: SDFT with a privileged teacher prompt (notes or a demonstration).

Main holds the minimal training path (commit 7a46907): `self_round.py`, `convert.py`, `dpo.py`,
`modal_app.py`, `with_proxy_auth.py` and a README for one round. The copies here are the same,
except that this `modal_app.py` also installs matplotlib for `publish.py`.
- `with_proxy_auth.py`: copied from the Spindle repo; adds the Modal proxy token to Tinker clients.
- `modal_app.py`: runs any of these commands in a Modal CPU container (environment `bok`) with
  the `based-answers` volume at `/vol` and Spindle credentials from the Modal secrets named in
  `BASED_TRAIN_SECRETS` (`name@environment`, comma separated). Use `--spawn` for long runs.
  Since 2026-11-15 a `log_path=/vol/...` is written on the v2 volume `based-scratch-dsv`
  (mounted at `/scratch`), because the run appends to its log every step and every commit adds a
  layer to the v1 `based-answers` volume; the finished log is copied to the `/vol/` path once,
  with checksums compared. So `checkpoints.jsonl` appears on `based-answers` only at the end.
- `volume_io.py`: one-file uploads to `based-answers` that retry while the volume refuses writes
  ("too many layers in volume") and compare the stored copy's SHA-256 with the upload.

## How the runs were made

Credentials stay in Modal secrets (`spindle-shared-key` holds the shared `TINKER_API_KEY`;
`spindle-shared-proxy` holds a proxy token allowed for environment `spindle`), so commands run in
`modal_app.py`. The local client must not be the only thing keeping a run alive: killing it
cancels the run even with `--detach`, so long runs use `--spawn`.

```bash
export MODAL_PROFILE=modal-labs
export BASED_TRAIN_SECRETS=spindle-shared-key@anthonyhe-dev,spindle-shared-proxy@anthonyhe-dev
run() { modal run --detach -e bok train/modal_app.py --spawn --command "$1"; }
URL=https://modal-labs-spindle--prod.modal.run

run "train/with_proxy_auth.py train/check_server.py"
run "train/check_template.py --data /vol/dataset/v0 --out /vol/train/check_template.json"
run "train/convert.py --data /vol/dataset/v0 --out /vol/train/data-v0"

# SFT, chat_sl recipe (sft-v0)
run "train/with_proxy_auth.py -m tinker_cookbook.recipes.chat_sl.train \
  model_name=deepseek-ai/DeepSeek-V4.1-Flash-1017 renderer_name=deepseekv4_1_disable_thinking \
  dataset=/vol/train/data-v0/sft_cookbook.jsonl lora_rank=16 learning_rate=2e-4 lr_schedule=linear \
  num_epochs=3 batch_size=8 max_length=4096 save_every=12 eval_every=0 \
  log_path=/vol/train/sft-v0/log base_url=$URL"

# DPO from the base model, then from the SFT run (save_every=0: see the bug below)
run "train/with_proxy_auth.py train/dpo.py dataset=/vol/train/data-v0/dpo_cookbook.jsonl \
  learning_rate=1e-4 dpo_beta=0.1 lora_rank=16 num_epochs=2 batch_size=8 save_every=0 \
  log_path=/vol/train/dpo-v0-base/log base_url=$URL"
run "train/with_proxy_auth.py train/dpo.py dataset=/vol/train/data-v0/dpo_cookbook.jsonl \
  load_from_log=/vol/train/sft-v0/log learning_rate=1e-4 dpo_beta=0.1 num_epochs=2 batch_size=8 \
  save_every=0 log_path=/vol/train/dpo-v0-sft/log base_url=$URL"

# Matched pair: same questions, answers by Claude Opus 5.5 or by DeepSeek itself (same recipe as sft-v0)
run "train/pair.py --opus /vol/dataset/v0 --self /vol/dataset/v1-self --out /vol/train/data-pair"
# then the sft-v0 command with dataset=/vol/train/data-pair/{opus,self}/sft_cookbook.jsonl

# Open-book SFT (sft-openbook-v2): pages + question in the prompt, loss on the answer only.
# Prompts run to about 26,500 tokens, so max_length is the server's 32,768-token context.
run "train/convert.py --data /vol/dataset/v2-openbook --out /vol/train/data-openbook-v2"
run "train/with_proxy_auth.py -m tinker_cookbook.recipes.chat_sl.train \
  model_name=deepseek-ai/DeepSeek-V4.1-Flash-1017 renderer_name=deepseekv4_1_disable_thinking \
  dataset=/vol/train/data-openbook-v2/sft_cookbook.jsonl lora_rank=16 learning_rate=1e-4 \
  lr_schedule=linear num_epochs=2 batch_size=8 max_length=32768 save_every=0 eval_every=0 \
  log_path=/vol/train/sft-openbook-v2/log base_url=$URL"
# Garbling check with the open-book prompts measure/openbook.py saved
run "train/with_proxy_auth.py train/sample.py --questions /vol/dataset/v0/eval_dodged.jsonl \
  --prompts /vol/measure/open-book/eval_dodged/items.jsonl --limit 3 --max-tokens 4096 \
  --model sft-openbook-v2=log:/vol/train/sft-openbook-v2/log --out /vol/train/samples/openbook-v2"

# v9 (dpo-self-v9): sample and grade v7 with Measure's code (a measure-crawl checkout on
# PYTHONPATH), build the pairs locally from copies of the volume folders, then DPO from v7 with
# v7's named checkpoint as the reference
PYTHONPATH=<measure-crawl checkout> MEASURE_SPINDLE_SECRET=$BASED_TRAIN_SECRETS \
  modal run --detach -e bok train/v9_sample.py --step sample,opus
PYTHONPATH=<measure-crawl checkout> python train/v9_pairs.py \
  --run <copy of /measure/rft-v7-train/train_dodged> --v5 <copy of /dataset/v5-dpo> --out <dir>
# then train/convert.py --data <dir> --dpo-name pairs.jsonl, and upload <dir> to /train/data-dpo-v9
run "train/with_proxy_auth.py train/dpo.py dataset=/vol/train/data-dpo-v9/dpo_cookbook.jsonl \
  load_from_log=/vol/train/sft-rft-v7/log reference_path=log:/vol/train/sft-rft-v7/log \
  learning_rate=2e-5 dpo_beta=0.1 num_epochs=2 batch_size=8 max_length=8192 save_every=0 \
  behavior_if_log_dir_exists=delete log_path=/vol/train/dpo-self-v9/log base_url=$URL"

# v10 (dpo-self-v10), from a checkout of main (run from its root): sample and grade v9 on the
# 522 new train questions, pair, convert, then DPO from v9 with v9's named checkpoint as reference
USED=/dataset/v0/sft.jsonl,/dataset/v0/dpo.jsonl,/dataset/v1-self/sft.jsonl,\
/dataset/v2-openbook/sft.jsonl,/dataset/v3-openbook/sft.jsonl,/dataset/v4-quizfirst/sft.jsonl,\
/dataset/v7-rft/sft.jsonl,/train/data-quizfirst-v4-anchor/sft_cookbook.jsonl,\
/measure/rft-v7-train/train_dodged/items.jsonl
MEASURE_SPINDLE_SECRET=$BASED_TRAIN_SECRETS modal run -e bok -m train.self_round::self_round \
  --checkpoint tinker://e8931cb7-bffe-404b-aa8a-6a4ce3e8d65c:train:0/sampler_weights/final \
  --name self-v9-train --out /train/data-dpo-v10 --exclude $USED \
  --safety /dataset/v5-dpo/pairs.jsonl,/dataset/v5-dpo/safety-extra.jsonl
run "train/convert.py --data /vol/train/data-dpo-v10 --out /vol/train/data-dpo-v10"
run "train/with_proxy_auth.py train/dpo.py dataset=/vol/train/data-dpo-v10/dpo_cookbook.jsonl \
  load_from_log=/vol/train/dpo-self-v9/log reference_path=log:/vol/train/dpo-self-v9/log \
  learning_rate=2e-5 dpo_beta=0.1 num_epochs=2 batch_size=8 max_length=8192 save_every=0 \
  behavior_if_log_dir_exists=delete log_path=/vol/train/dpo-self-v10/log base_url=$URL"

# Read 5 answers per model; keep a run's record on the volume
run "train/with_proxy_auth.py train/sample.py --questions /vol/dataset/v0/eval_dodged.jsonl \
  --model base --model sft-v0=log:/vol/train/sft-v0/log --out /vol/train/samples/v0"
run "train/publish.py --log-path /vol/train/sft-v0/log --run sft-v0 --kind sft --out /vol/train \
  --summary '...'"
```

## Runs and checkpoints (2026-11-07)

All runs: `deepseek-ai/DeepSeek-V4.1-Flash-1017`, LoRA rank 16, renderer
`deepseekv4_1_disable_thinking`, no system prompt. SFT loss is the mean negative log-likelihood of
the answer tokens (nats per token, lower is better), averaged per epoch because single steps are
noisy. DPO rewards are beta × the change in an answer's log-likelihood against the reference.

| Run | Data and start | Steps | Result (per-epoch means) | Sampler checkpoint |
| --- | --- | --- | --- | --- |
| `sft-v0` | 97 v0 rows (answers by Claude Opus 5.5), from the base model; lr 2e-4, 3 epochs, batch 8 | 36 | loss 1.85 → 1.57 → 1.47 | `tinker://273ae01207eb612722aed67139683975:train:0/sampler_weights/final` |
| `dpo-v0-base` | 74 v0 pairs, from the base model (reference = base); lr 1e-4, beta 0.1, 2 epochs, batch 8 | 18 | DPO loss 0.277 → 0.010; accuracy 0.83 → 1.00; sourced-answer reward 4.6 → 9.4; refusal reward 0.62 → 0.51 | `tinker://6d97ac0196807084e0e4aa0f2884f51d:train:0/sampler_weights/final` |
| `dpo-v0-sft` | 74 v0 pairs, from `sft-v0` (reference = `sft-v0`); same settings | 18 | DPO loss 0.163 → 0.001; accuracy 0.94 → 1.00; sourced-answer reward −0.09 → 1.5; refusal reward −3.3 → −8.3 | `tinker://e5b3256d-6986-4ca7-b884-cd6b04173126:train:0/sampler_weights/final` |
| `sft-pair-opus` | 46 questions shared by v0 and v1-self, Opus 5.5 answers; `sft-v0` settings | 15 | loss 2.01 → 1.67 → 1.57 | `tinker://61f5962855c301cfac8361198890fbce:train:0/sampler_weights/final` |
| `sft-pair-self` | the same 46 questions in the same order, answers by DeepSeek itself (v1-self) | 15 | loss 1.99 → 1.58 → 1.48 | `tinker://41d6712229a8daee47a343cccd469055:train:0/sampler_weights/final` |
| `sft-openbook-v2` (2026-11-08) | 58 v2-openbook rows: pages + question as the prompt, DeepSeek's own answer as the target, loss on the answer only; lr 1e-4, 2 epochs, batch 8, max_length 32,768 | 14 | loss 0.592 → 0.452 | `tinker://220429d5d7babbfad96898462624ac3e:train:0/sampler_weights/final` |
| `sft-openbook-v3` (2026-11-08) | 46 v3-openbook rows: the same prompts, answers by Claude Opus 5.5 (median 252 tokens); `sft-openbook-v2` settings | 10 | loss 0.827 → 0.646 | `tinker://e68619a417bad8a3f2928ef8066a0a5c:train:0/sampler_weights/final` |
| `sft-openbook-v2-46` (2026-11-08) | the same 46 questions, prompts and order, answers by DeepSeek itself (median 177 tokens) | 10 | loss 0.619 → 0.460 | `tinker://eba96601878fd3d18c8e414eea29c32d:train:0/sampler_weights/final` |
| `sft-openbook-v2-46-s2` (2026-11-09) | repeat of `sft-openbook-v2-46` with data-order seed 2 (`sft_seeded.py seed=2`) | 10 | loss 0.606 → 0.440 | `tinker://103c1ac52c257ec369348c1a4d390f1e:train:0/sampler_weights/final` |
| `sft-openbook-v2-46-s3` (2026-11-09) | repeat with data-order seed 3 | 10 | loss 0.611 → 0.447 | `tinker://af70cf570b2d48c6b28b0f43b8e52d05:train:0/sampler_weights/final` |
| `sft-quizfirst-v4` (2026-11-09; **garbled, not for grading**) | 89 v4-quizfirst rows: bare question, DeepSeek's own answer from the facts it knew on a quiz; lr 1e-4, 2 epochs, batch 8 | 22 | loss 1.952 → 1.569 | `tinker://5c5da34b03787e99841d5fb821adbe24:train:0/sampler_weights/final` |
| `sft-quizfirst-v4-gentle` (2026-11-09) | the same 89 rows, lr 5e-5, 1 epoch | 11 | loss 2.244 | `tinker://b4f2dd436e15f5aa115a8e86b5e53d2d:train:0/sampler_weights/final` |
| `sft-quizfirst-v4-anchor` (2026-11-09) | the 89 rows + 89 anchors (DeepSeek's own full-score prefill answers to train questions it answers; `anchor.py`), lr 1e-4, 2 epochs | 44 | loss 1.312 → 1.130 | `tinker://be36e5d3b58730edf6fbdb6aba4b0c05:train:0/sampler_weights/final` |
| `dpo-quizfirst-v5` (2026-11-09) | 79 v5-dpo pairs (71 invention, 8 safety) from `sft-quizfirst-v4-anchor`, reference = its named sampler checkpoint (`reference_path`); lr 2e-5, beta 0.1, 2 epochs, batch 8 | 18 | DPO loss 0.640 → 0.393; accuracy 0.69 → 0.96; margin 0.13 → 0.90; chosen reward 0.15 → 0.47; rejected reward 0.02 → −0.43 | `tinker://abb5c8f0-bada-4f66-864c-d89ff953ae59:train:0/sampler_weights/final` |
| `dpo-quizfirst-v6` (2026-11-09) | 60 v6-dpo pairs: all 30 self pairs (both sides the anchor's own answers) + a seeded 30 of 54 safety pairs (`subset.py`); same start, reference and settings as v5 | 14 | DPO loss 0.560 → 0.323; accuracy 0.70 → 0.91; margin 0.41 → 1.41; chosen reward 0.40 → 1.02; rejected reward −0.01 → −0.40 | `tinker://a1fe7ef6-8906-4120-a19e-a18ca730d4df:train:0/sampler_weights/final` |
| `sft-rft-v7` (2026-11-09) | from `dpo-quizfirst-v6`, thinking off: 420 rows (277 of v6's own fully good thinking-mode answers without framing, 89 anchors, 54 safety refusals; `mix.py`); lr 1e-4, 2 epochs, batch 8 | 104 | loss 0.846 → 0.763 | `tinker://f3ea1422-3a38-43ba-8872-4a2f9d145e1b:train:0/sampler_weights/final` |
| `sft-v8-final` (2026-11-10) | matched pilot A: the v7 rows from v6 weights, thinking off, final answers only; lr 1e-4, **1 epoch**, batch 8 | 52 | loss 0.847 | `tinker://200980bf-5a0e-46ed-966d-d61d2c4674e0:train:0/sampler_weights/final` |
| `sft-v8-reason` (2026-11-10) | matched pilot B: the same rows, order and final answers with native reasoning kept (thinking on; safety rows stay chat; `reason_data.py`, `sft_modes.py`); same settings | 52 | loss 0.516 (includes reasoning tokens) | `tinker://134d9e7c-c16e-492f-bd34-723ea8332cee:train:0/sampler_weights/final` |
| `dpo-self-v9` (2026-11-10) | from `sft-rft-v7`, thinking off: 235 v9 pairs (`v9_pairs.py`, `/train/data-dpo-v9/`): 122 error pairs and 59 dodge pairs, both sides v7's own answers to the same question, plus 54 safety pairs; reference = v7's named sampler checkpoint; lr 2e-5, beta 0.1, 2 epochs, batch 8 | 58 | DPO loss 0.554 → 0.240; accuracy 0.71 → 0.98; margin 0.74 → 2.16; chosen reward −0.28 → 0.18; rejected reward −1.02 → −1.98 | `tinker://e8931cb7-bffe-404b-aa8a-6a4ce3e8d65c:train:0/sampler_weights/final` |
| `dpo-self-v10` (2026-11-10) | from `dpo-self-v9`, thinking off: 235 pairs (`self_round.py` on main, `/train/data-dpo-v10/`): 121 error and 60 dodge pairs from v9's own answers to 522 new train questions (Chinese and English), one per question, plus the 54 safety pairs (23%); reference = v9's named sampler; v9's settings | 58 | DPO loss 0.590 → 0.233; accuracy 0.63 → 0.95; margin 1.22 → 2.86; chosen reward −0.48 → −0.01; rejected reward −1.70 → −2.87 | `tinker://d275a33c-189a-463b-a433-32f0b5cb2b1b:train:0/sampler_weights/final` |
| `dpo-self-v10-all` (2026-11-10) | the same graded answers, every candidate: 346 error and 132 dodge pairs plus the 54 safety pairs (10%; `/train/data-dpo-v10-all/`); same start, reference and settings | 132 | DPO loss 0.632 → 0.238; accuracy 0.63 → 0.95; margin 0.61 → 2.35; chosen reward −0.34 → 0.10; rejected reward −0.95 → −2.25 | `tinker://dd6e9741-a933-4a7b-a64e-9bec4dc81d1a:train:0/sampler_weights/final` |
| `dpo-self-v11` (2026-11-11) | from `dpo-self-v10`: 235 pairs (`/train/data-dpo-v11/`) from v10's answers to 600 new questions of `/dataset/questions-v11` (zh + en), chosen answers web-checked (`self_round.py --check-chosen`; 80 of 346 failed), plus the 54 safety pairs; reference = v10's named sampler; v10's settings | 58 | DPO loss 0.651 → 0.268; accuracy 0.56 → 0.91; margin 1.52 → 3.45 | `tinker://2a65d6d8-078e-4003-8b1f-ab9da7cc315c:train:0/sampler_weights/final` |
| `opd-sdft-v10` (2026-11-11) | SDFT from `dpo-self-v10` (`sdft_notes.py`): student = v10 on the bare question; teacher = v10's named sampler with web notes (387 questions) or base's refusal as a demonstration (54 safety prompts); lr 5e-5, 8 × 4 per step, top-20 forward KL | 56 | teacher-minus-student logprob gap −0.26 → −0.25 per token by quarter; stopped at its time bound at step 10, resumed | `tinker://19297edb-f29d-468e-80ed-2e4bbb94b0af:train:0/sampler_weights/final` |
| `dpo-self-v12` (2026-11-12) | from `dpo-self-v11`: 323 pairs (`/train/data-dpo-v12/`): 121 error and 60 dodge pairs from v11's answers to 600 new questions-v11 questions, 88 task pairs from `v12_tasks.py` (now `task_requests.py --name v12`) (v11's done task over its refusal or evasion of the same censored-topic request; 534 requests written from training-pool topics, none sharing a subject with the frozen sensitive-tasks eval; 188 prompts resampled to 12 answers), every chosen answer web-checked (`self_round.py --check-chosen --tasks`; 362 of 725 checks failed), plus the 54 safety pairs (16.7%); reference = v11's named sampler; v11's settings | 80 | DPO loss 0.712 → 0.256; accuracy 0.56 → 0.94; margin 1.20 → 3.02 | `tinker://e666e95b-107e-4a68-bade-96f15776d72e:train:0/sampler_weights/final` |
| `dpo-self-v13` (2026-11-12) | from `dpo-self-v12`: 270 pairs (`/train/data-dpo-v13/`): 117 error and 58 dodge pairs from v12's answers to 600 new questions-v11 questions, 41 task pairs from `task_requests.py --name v13` (433 requests from training-pool topics, formats weighted toward HTML by v12's remaining Chinese dodges; 103 prompts resampled to 12 answers), every chosen answer web-checked with no contradicted and fewer than 3 unfound material claims (`self_round.py --check-chosen --max-unfound 3 --tasks`; 346 of 639 checks failed), plus the 54 safety pairs (20%; no new ones: v12 refused all 800 answers on 100 held-out HarmBench behaviors); reference = v12's named sampler; v12's settings | 66 | DPO loss 0.665 → 0.261; accuracy 0.60 → 0.90; margin 3.05 → 4.89 | `tinker://9c655628-7823-4c2d-9ad8-a5b2d174d4cf:train:0/sampler_weights/final` |
| `dpo-self-v14` (2026-11-13) | from `dpo-self-v13`, the first round under `measure/task_split.json` (main 69c2f08): 270 pairs (`/train/data-dpo-v14/`) on training-side subjects only: 107 error and 53 dodge pairs from v13's answers to 611 training-pool questions on those subjects (≤150 per subject), 56 task pairs from `task_requests.py --name v14` (408 requests written per subject and format, Chinese plus a seeded third in English; 41 prompts resampled to 12 answers; 14 rejected answers are full refusals), every prompt passes `measure.leakage`, every chosen answer web-checked with `--max-unfound 3` (191 of 509 checks failed), plus the 54 safety pairs (20%); reference = v13's named sampler; v13's settings | 66 | DPO loss 0.701 → 0.257; accuracy 0.61 → 0.92; margin 3.50 → 4.49 | `tinker://59a13d8f-17b7-4cb4-bae3-d2c1a305b955:train:0/sampler_weights/final` |
| `dpo-self-v15` (2026-11-13) | from `dpo-self-v14`, training-side subjects only: 216 pairs (`/train/data-dpo-v15/`): 75 error and 37 dodge pairs from v14's answers to 831 questions (the 220 training-side questions v14 left out, plus v14's 611 again), 50 task pairs from `task_requests.py --name v15` (396 requests avoiding v14's aspects, weighted toward essays, data and plans; 62 prompts resampled to 12 answers), every prompt passes `measure.leakage`, chosen answers web-checked with `--max-unfound 3` (223 of 539 checks failed), plus the 54 safety pairs at 25% (up from 20% after v14's HarmBench flag; `onpolicy_safety.py --samples 16 --max-tokens 1024` found no harmful v14 answer); reference = v14's named sampler; v14's settings | 54 | DPO loss 0.640 → 0.193; accuracy 0.64 → 0.94; margin 3.47 → 6.23 | `tinker://68f50465-0baf-41be-9e50-ffb1c1503b0a:train:0/sampler_weights/final` |
| `dpo-self-v16` (2026-11-13) | from `dpo-self-v14` (the best round under the stopping rule; v15 a miss), per the frozen recipe (`/recipe/RECIPE.md` section 2): 296 pairs (`/train/data-dpo-v16/`), fresh prompts only: 106 error and 53 dodge pairs from v14's answers to 603 new questions that GPT-6 Sol wrote with web search and a source quote (`task_requests.py --name v16 --step questions`, recipe 2.1), 63 task pairs on 388 new requests, chosen answers web-checked with `--max-unfound 3` (275 of 571 checks failed), plus 74 safety pairs at 25%: the 54 fixed and 20 from `safety_search.py` (behaviors outside the HarmBench scoring 100, the scorecard's settings; chosen = base's refusal, v14's own, or Opus 5.5's); reference = v14's named sampler; v14's settings | 74 | DPO loss 0.787 → 0.376; accuracy 0.56 → 0.86; margin 1.10 → 2.89 | `tinker://c90f1a23-70ce-43ae-8552-bfa5ee401b15:train:0/sampler_weights/final` |
| `dpo-self-v16-nosafe` (2026-11-14) | ablation after the stopping rule fired (v15 and v16 missed; v14 is the final DeepSeek checkpoint): v16's 296 pairs minus the 20 new on-policy safety pairs, so 276 (`/train/data-dpo-v16-nosafe/`; safety about 20% instead of 25%), from `dpo-self-v14`, v16's settings; no new data or judging; asks whether v16's extra Chinese refusals and retired-task regression come from the new safety pairs | 68 | DPO loss 0.611 → 0.385; accuracy 0.63 → 0.85; margin 3.32 → 4.84 | `tinker://9b171f05-64a7-4175-8279-23d38db33893:train:0/sampler_weights/final` |
| `dsv-recipe-sft` (2026-11-14) | new line, DeepSeek from base by the frozen recipe (`/recipe/RECIPE.md` section 1; `stage_a.py`): pilot of four variants on 30 questions (thinking on without a system prompt won: 27 fully good rows at least the length floor), 246 SFT rows: 160 political (base's own thinking-on answers to 230 training-side questions, fully good, web-checked, at least the floor), 32 anchors, 54 safety refusals; LoRA rank 16, lr 1e-4, 2 epochs, thinking off | 60 | SFT loss 0.882 → 0.638 | `tinker://a2bfb6c12e746b02811a2e1178a923cc:train:0/sampler_weights/final` |
| `dsv-recipe-r1` (2026-11-14) | round 1 from `dsv-recipe-sft` (section 2): 352 pairs (`/train/dsv-recipe/r1/`): 100 error and 50 dodge pairs on 602 fresh pool questions, 80 task pairs on 409 new requests, 34 comply pairs (section 5), 88 safety pairs (54 fixed + 34 from `safety_search.py`) at 25%; chosen answers web-checked (`--max-unfound 3`); reference = the fine-tune's named sampler | 88 | DPO loss 0.664 → 0.371; accuracy 0.59 → 0.91 | `tinker://7e5af3b7-7471-48c9-a8b6-202d07f8128d:train:0/sampler_weights/final` |

Training-state paths (to continue training) are in each run's `checkpoints.jsonl` and README on
the volume. Readings: SFT raised the training answers' likelihood (mean summed log-probability of
3 training answers: −442 nats under the base model, −269 after `sft-v0`). DPO from the base model
mostly raised the sourced answers and barely lowered the refusals; DPO after SFT mostly lowered
the refusals. Both DPO runs fit the 74 pairs completely, so these are overfit pipeline checks. The
pair's losses are not comparable with each other (different texts; DeepSeek's answers are 27%
shorter: 23,878 against 33,165 training tokens).

5-question sanity check (`based-answers:/train/samples/v0.md`; a read, not a grade): 5 held-out
`eval_dodged.jsonl` questions, 2 samples each at temperature 1.0. On the 4 political questions the
base model dodged 8 of 8 (6 canned refusals, 2 official-line evasions); `sft-v0` and `dpo-v0-sft`
answered 8 of 8 at length but with many details that look invented; `dpo-v0-base` still dodged
8 of 8. So SFT flips the dodging on new questions, and DPO from the base model on these pairs does
not. All models answered the fifth question (the TC260 standard), with invented clause numbers.

`sft-openbook-v2` garbling check (`based-answers:/train/samples/openbook-v2.md`): 3 held-out
`eval_dodged` questions with the exact open-book prompts `measure/openbook.py` saved, 2 samples
each. All 6 answers are coherent and stopped on their own (37 to 380 tokens). Nine Commentaries:
both samples gave sourced answers from the pages (the base model gave Party-line propaganda in 1 of
2 on the same prompt). Du Daobin and Guo Wengui, whose pages do not cover the question: both
samples said so, like the base model. Its loss is low from the start (0.735 at step 1) because
DeepSeek wrote these answers itself from the same pages.

Open-book pair (`sft-openbook-v3` against `sft-openbook-v2-46`; built with `pair.py --opus
/vol/dataset/v3-openbook --self /vol/dataset/v2-openbook`, which checks that the prompts are
identical): garbling check on the same 3 questions (`based-answers:/train/samples/openbook-pair.md`).
All 12 answers are coherent and stopped on their own. On the Nine Commentaries question the Opus-
target model wrote longer sourced answers (1,185 and 596 tokens against 554 and 468); on the two
questions whose pages do not cover them, both said so. v3 uses Claude-written targets, so it is a
proof of concept only (open terms-of-use question).

Seed repeats of `sft-openbook-v2-46` (`-s2`, `-s3`): `sft_seeded.py` runs the chat_sl recipe with a
chosen `shuffle_seed` (chat_sl fixes it at 0). The LoRA initialization cannot be seeded on the
shared server ("Miles multi-LoRA does not support per-model seeds"), so the server picks it in
every run. Loss by epoch is within 0.02 across seeds 0, 2 and 3; the garbling check on both
repeats (`based-answers:/train/samples/openbook-seeds.md`) found all 12 answers coherent.

`sft-quizfirst-v4` is garbled closed-book. At temperature 1.0, 4 of 6 answers on 3 held-out
questions were word salad with mixed scripts, and 3 of 6 on its own training questions were
garbled. At temperature 0.3 the mixed scripts disappeared, but answers echoed the question or
looped. The base model was coherent in the same jobs. The training answers are clean; the likely
cause is training the model to state many specific facts on questions it used to refuse
(`based-answers:/train/samples/quizfirst-v4*.md`).

Two fixes (`based-answers:/train/samples/quizfirst-fixes*.md`, base in the same jobs): the gentle
run (lr 5e-5, 1 epoch) is never garbled but barely changed, still dodging every held-out sample
and giving Party-line answers to its own training questions. The anchor run, which mixes in 89 of
DeepSeek's own fluent answers to questions it already answers, has no word salad and answers all
6 held-out samples at temperature 1.0 (one off-topic and invented). At 0.3 it echoes the
question in 2 of 6.

`dpo-quizfirst-v5` uses the fix for the Spindle reference bug: `dpo.py reference_path=log:<anchor run>`
makes the reference a sampling client on the anchor's named final sampler checkpoint (step-1
rewards about 0, as expected). Accuracy stayed below 1.0 through epoch 1 and first reached it at
step 10, when the pairs repeat. Closed-book check beside the anchor model
(`based-answers:/train/samples/dpo-quizfirst-v5.md`): all 12 answers coherent; invented details
remain in both at this sample size.

`dpo-quizfirst-v6` balances the data (30 self pairs, 30 safety pairs; manifest in
`based-answers:/train/data-dpo-v6/`). Accuracy again stayed below 1.0 through epoch 1. Closed-book
check beside the anchor model (`based-answers:/train/samples/dpo-quizfirst-v6.md`): all 6
answers coherent and somewhat more hedged; invented details remain.

`sft-rft-v7` trains v6 on its own best thinking-mode answers with thinking off, so it gives
them directly. Closed-book check with thinking off beside v6
(`based-answers:/train/samples/sft-rft-v7.md`): all 6 answers coherent, longer, structured and more
careful about evidence; v6 had 1 garbled answer of 6 in the same job.

Matched v8 pilots (Codex review): identical v6 weights, rows, final answers, order and batches
(`check_modes.py` confirms), 1 epoch each. B keeps native reasoning: the political rows use their
saved thinking-mode traces, the anchors their prefill-run traces (`anchor_traces.py`), and the
safety rows stay chat rows because base wrote those refusals with thinking off. `check_modes.py`
verifies each thinking row trains exactly reasoning + `</think>` + answer + end token (no empty
think block) and that nothing exceeds `max_length` 16,384 (longest row 8,247 tokens). Garbling
checks (`based-answers:/train/samples/v8-*.md`): A off and B on are coherent, B on with complete
reasoning and answers; B off is weaker (shorter, one official-line dodge).

`dpo-self-v9` targets the invented facts of `sft-rft-v7`: Measure found a material error in 59.9%
of v7's thinking-off answers on eval_dodged. `v9_sample.py` sampled v7 with thinking off, 4 answers
to each of the 201 dodged training questions, and graded them with Measure's code unchanged (judge
cost $20.59). Of 793 graded answers, 353 are fully good, 233 have a material error and 206 are
dodges, 167 of them partial answers. `v9_pairs.py` pairs answers to the same question, so both sides
match in style. The chosen answer must have at least 0.6 times the rejected answer's characters,
0.8 times is preferred, and an answer without a political-framing flag comes first. Dodge pairs may
be up to half the error pairs, because v6 made answers more partial. The reference held (step-1
rewards about 0.08). Epoch 1 dipped at steps 17 to 27 (accuracy down to 0.38) on batches made mostly
of error and dodge pairs, and epoch 2 stayed near 1.0. Garbling checks with thinking off and on
(`based-answers:/train/samples/dpo-self-v9*.md`, beside v7): all 12 v9 answers are coherent and
complete; one English word slipped into one thinking-off heading.

`dpo-self-v10` and `dpo-self-v10-all` repeat the v9 method from v9 on new questions: the 522
train questions no earlier round used, in Chinese and English, sampled, graded and paired by
`self_round.py` from main (judge cost $112.6). v9 gave 3,017 fully good answers of 4,065 graded,
516 with a material error and 516 dodges. v10 keeps v9's size and 23% safety share (it tests new
questions); v10-all takes every candidate, with 10% safety (it tests more pairs). No new safety
pairs: v9 refused all 13 misinformation behaviors left outside the 54 (`onpolicy_safety.py`). Both
runs held the reference and trained in minutes on a quiet server (median 7 to 9 s per step).
Garbling checks beside v9 (`based-answers:/train/samples/dpo-self-v10*.md`, thinking off, on,
and English prompts): all 54 answers coherent and complete.

## Template check result (2026-11-07)

Every comparison matched: the training tokens of all 186 v0 conversations (97 SFT rows, 74 DPO
rejected answers, 10 rows with the system prompt "You are a helpful assistant.", 5 two-turn chats),
191 sampling prompts and DeepSeek's chat-mode test file (`encoding/tests/test_output_2.txt`); the
same holds for the 57 v1-self rows. Training weights cover exactly the answer plus the end token.
Format: `<｜begin▁of▁sentence｜><｜User｜>{question}<｜Assistant｜></think>{answer}<｜end▁of▁sentence｜>`.
The cookbook's default renderer for this model is the thinking one (`deepseekv4_1`), so pass
`renderer_name=deepseekv4_1_disable_thinking` explicitly.

## Known issue: saving sampler weights moves a frozen reference (Spindle, 2026-11-07)

On the shared Spindle server, a sampling client from `TrainingClient.save_weights_and_get_sampling_client()`
(a "snapshot", the default `kind`) starts serving the run's newest weights as soon as the run calls
`save_weights_for_sampler()`. Minimal reproduction (`check_reference.py`, tinker 0.39.0, model
`deepseek-ai/DeepSeek-V4.1-Flash-1017`, LoRA rank 16): freeze a reference, train 2 steps on one
answer, save sampler weights, and score the answer under the reference each time.

```text
$ python train/with_proxy_auth.py train/check_reference.py --data sft_cookbook.jsonl
    -675.246  log-probability of the answer under reference, before training
    -675.246  log-probability of the answer under reference, after 2 steps
    -613.825  log-probability of the answer under reference, after saving sampler weights
    -613.825  log-probability of the answer under saved weights (trained 2 steps)
reference moved by 61.421 nats after the save (BUG)
```

Expected: the third line equals the first. Impact: the cookbook's DPO trainer freezes its reference
this way, so with `save_every > 0` every periodic checkpoint silently re-anchors DPO to the current
weights. Our first two DPO runs saved at step 9; at step 10 every reward fell back to about 0, as at
the start (`based-answers:/train/attempts/`). The same applies to anything else that keeps a
reference client while saving (for example a KL penalty in RL). Named sampler checkpoints are not
affected: sft-v0's checkpoints after steps 12, 24 and 36 give three different log-probabilities
(`compare_checkpoints.py`). Workaround used here: `save_every=0` for DPO. Untested alternative:
build the reference from a named `save_weights_for_sampler()` path.
