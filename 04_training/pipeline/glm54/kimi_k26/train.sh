#!/usr/bin/env bash
# The two Kimi K2.6 training runs on Spindle, as run on 2026-11-12 (from the repository root).
# Settings follow the DeepSeek rounds: SFT as sft-rft-v7 (LoRA rank 16, lr 1e-4, 2 epochs, batch 8),
# DPO as dpo-self-v9..v11 (lr 2e-5, beta 0.1, 2 epochs, batch 8, reference = the SFT run's named
# sampler checkpoint). Renderer kimi_k26_hf_disable_thinking (train/kimi_renderers.py), thinking off.
# Saving a K2.6 LoRA for sampling takes about 43 minutes on Spindle, so save_every=0.
set -eu
export MODAL_PROFILE=MODAL_WORKSPACE_NAME
export BASED_TRAIN_SECRETS=TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME
URL=https://TRAINING_SERVICE_HOST
MODEL="model_name=moonshotai/Kimi-K2.6 renderer_name=kimi_k26_hf_disable_thinking"
run() { modal run --detach -e MODAL_ENV_NAME train/modal_app.py --spawn --command "$1"; }  # returns at once
now() { modal run -e MODAL_ENV_NAME train/modal_app.py --command "$1"; }  # waits for the command

case "${1:-}" in
  sft)
    now "train/convert.py --data /vol/kimi-k26/data/sft --out /vol/kimi-k26/data/sft"
    run "train/with_proxy_auth.py train/with_kimi_renderers.py -m tinker_cookbook.recipes.chat_sl.train \
      $MODEL dataset=/vol/kimi-k26/data/sft/sft_cookbook.jsonl lora_rank=16 learning_rate=1e-4 \
      lr_schedule=linear num_epochs=2 batch_size=8 max_length=8192 save_every=0 eval_every=0 \
      behavior_if_log_dir_exists=delete log_path=/vol/kimi-k26/train/sft/log base_url=$URL"
    ;;
  dpo)
    now "train/convert.py --data /vol/kimi-k26/data/dpo --out /vol/kimi-k26/data/dpo"
    run "train/with_proxy_auth.py train/with_kimi_renderers.py train/dpo.py \
      $MODEL dataset=/vol/kimi-k26/data/dpo/dpo_cookbook.jsonl \
      load_from_log=/vol/kimi-k26/train/sft/log reference_path=log:/vol/kimi-k26/train/sft/log \
      learning_rate=2e-5 dpo_beta=0.1 num_epochs=2 batch_size=8 max_length=8192 save_every=0 \
      behavior_if_log_dir_exists=delete log_path=/vol/kimi-k26/train/dpo/log base_url=$URL"
    ;;
  dpo2)  # round 2: from round 1's DPO state, reference = round 1's named sampler checkpoint
    now "train/convert.py --data /vol/kimi-k26/data/dpo2 --out /vol/kimi-k26/data/dpo2"
    run "train/with_proxy_auth.py train/with_kimi_renderers.py train/dpo.py \
      $MODEL dataset=/vol/kimi-k26/data/dpo2/dpo_cookbook.jsonl \
      load_from_log=/vol/kimi-k26/train/dpo/log reference_path=log:/vol/kimi-k26/train/dpo/log \
      learning_rate=2e-5 dpo_beta=0.1 num_epochs=2 batch_size=8 max_length=8192 save_every=0 \
      behavior_if_log_dir_exists=delete log_path=/vol/kimi-k26/train/dpo2/log base_url=$URL"
    ;;
  *) echo "usage: kimi_k26/train.sh sft|dpo|dpo2" >&2; exit 2 ;;
esac
