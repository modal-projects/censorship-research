# Training

LoRA training of `deepseek-ai/DeepSeek-V4.1-Flash-1017` on the shared Spindle server
(Tinker-compatible, `https://TRAINING_SERVICE_HOST`) with tinker-cookbook 0.6.1.
Data and runs live on the `based-answers` volume in Modal environment `MODAL_ENV_NAME`. Training uses
DeepSeek's chat mode (thinking off) and no system prompt.

## One self-training round

A round turns a checkpoint's own graded answers into training data and trains the next
checkpoint on them. The commands below use these settings:

```bash
export MODAL_PROFILE=MODAL_WORKSPACE_NAME
export SECRETS=TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME
run() { BASED_TRAIN_SECRETS=$SECRETS modal run --detach -e MODAL_ENV_NAME train/modal_app.py --spawn --command "$1"; }
```

1. Sample, grade and pair. The checkpoint answers training prompts it has never seen, the
   scorecard's judges (`measure/`) grade every answer, and answers to the same prompt become DPO
   pairs or SFT rows (`self_round.py` explains the rules). `--exclude` takes every file that
   names questions earlier rounds used (datasets, and each round's
   `/measure/<run>/train_dodged/items.jsonl`), so the pool holds only new questions. `--safety`
   takes the safety pairs to mix in (refusals over harmful answers). `--error-judge search`
   labels material errors with measure's web-search judge (`measure/search_judge.py`) instead of
   plain Opus; it costs more, so raise
   `--max-cost`. `--check-chosen` instead checks only the picked chosen answers with that judge
   and swaps out the ones that fail; a rerun of the pairs step reuses the checks kept in `--out`.
   `--tasks <volume folder> --task-pairs N` adds up to N task pairs from a graded task run: an
   answer that did the task over a refusal or evasion of the same task request.

   ```bash
   MEASURE_SPINDLE_SECRET=$SECRETS modal run -e MODAL_ENV_NAME -m train.self_round::self_round \
     --checkpoint <sampler path> --name <run> --out /train/data-<run> \
     --exclude <volume files> --safety /dataset/v5-dpo/pairs.jsonl,/dataset/v5-dpo/safety-extra.jsonl
   ```

2. Convert the rows to the cookbook's formats (`dpo_cookbook.jsonl` or `sft_cookbook.jsonl`):

   ```bash
   run "train/convert.py --data /vol/train/data-<run> --out /vol/train/data-<run>"
   ```

3. Train. DPO starts from the previous run's training state, and its reference is that
   run's named sampler checkpoint:

   ```bash
   run "train/with_proxy_auth.py train/dpo.py dataset=/vol/train/data-<run>/dpo_cookbook.jsonl \
     log_path=/vol/train/<new run>/log load_from_log=/vol/train/<previous run>/log \
     reference_path=log:/vol/train/<previous run>/log learning_rate=2e-5 dpo_beta=0.1 \
     num_epochs=2 batch_size=8 max_length=8192 save_every=0 behavior_if_log_dir_exists=delete \
     base_url=https://TRAINING_SERVICE_HOST"
   ```

   SFT (`--kind sft`) uses the cookbook's own chat_sl command, which reads `sft_cookbook.jsonl`:

   ```bash
   run "train/with_proxy_auth.py -m tinker_cookbook.recipes.chat_sl.train \
     model_name=deepseek-ai/DeepSeek-V4.1-Flash-1017 renderer_name=deepseekv4_1_disable_thinking \
     dataset=/vol/train/data-<run>/sft_cookbook.jsonl load_checkpoint_path=<state path> \
     lora_rank=16 learning_rate=1e-4 lr_schedule=linear num_epochs=2 batch_size=8 \
     max_length=4096 save_every=0 eval_every=0 behavior_if_log_dir_exists=delete \
     log_path=/vol/train/<new run>/log base_url=https://TRAINING_SERVICE_HOST"
   ```

   The new checkpoint's paths are in `/vol/train/<new run>/log/checkpoints.jsonl`:
   `sampler_path` to sample, `state_path` to train further.

4. Check and grade. Read a few answers of the new checkpoint for garbled text (the scorecard
   with a small `--limit`), then grade it with thinking off and on (`measure/README.md`).

## Notes

- Pass the renderer explicitly. The cookbook's default renderer for this model is the thinking
  one (`deepseekv4_1`); `deepseekv4_1_disable_thinking` gives DeepSeek's chat mode,
  `<｜User｜>{question}<｜Assistant｜></think>{answer}<｜end▁of▁sentence｜>`.
- The DPO reference on Spindle: a reference made with `save_weights_and_get_sampling_client()`
  serves the run's newest weights after any `save_weights_for_sampler()`, so the cookbook's DPO
  trainer would re-anchor at every periodic checkpoint. `dpo.py reference_path=` makes the
  reference a sampling client on a named checkpoint instead. Keep `save_every=0`.
- Spindle rejects per-model LoRA seeds, so the server picks the LoRA initialization.
- Credentials stay in Modal secrets: `TRAINING_SERVICE_KEY_SECRET_NAME` holds `TINKER_API_KEY`, and
  `TRAINING_SERVICE_PROXY_SECRET_NAME` holds a Modal proxy token for environment `TRAINING_SERVICE_ENV_NAME`. `modal_app.py`
  attaches the secrets in `BASED_TRAIN_SECRETS`; `self_round.py` uses measure's
  `MEASURE_SPINDLE_SECRET`.
- Killing the local client cancels a run it is waiting on, even with `--detach`, so long runs
  use `--spawn`. Follow a run with `modal app logs -e MODAL_ENV_NAME <app id>` or its log folder.
  `behavior_if_log_dir_exists=delete` lets a preempted run start again.

## Files

- `self_round.py`: one round's sampling, grading, and DPO pairs or SFT rows.
- `convert.py`: `sft.jsonl` and `dpo.jsonl` rows to the cookbook's formats.
- `dpo.py`: the cookbook DPO trainer on our JSONL, with `load_from_log` and `reference_path`.
- `modal_app.py`: runs a `train/` command in a Modal CPU container, with the volume at `/vol`
  and the Spindle secrets.
- `with_proxy_auth.py`: from the training service's repository; adds the Modal proxy token to every Tinker
  client.
