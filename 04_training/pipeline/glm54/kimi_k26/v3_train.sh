#!/usr/bin/env bash
# K2.6 version 3 training on Spindle (kimi-k26/v3/README.md), from the repository root:
#   bash kimi_k26/v3_train.sh <round prefix: "" or r<K>-> <start log, e.g. /vol/kimi-k26/v3fix/train/k26-v3fix-sft/log> <stage, e.g. k26-v3-r1>
# One DPO run on both halves (/vol/kimi-k26/v3/data/[r<K>-]think) from the start's saved state,
# reference = its sampler; version 2's settings (lr 2e-5 linear, beta 0.1, 2 epochs, batch 8);
# mixed-mode rendering (train/dpo.py mixed_thinking): thinking-off pairs with
# kimi_k26_hf_disable_thinking_prompt_think (the empty think block in the prompt, never trained),
# maximum length 8,192; thinking-on pairs with kimi_k26_hf and their reasoning, 32,768. The final
# state is saved before the sampler export (train/state_first.py); logs on the scratch volume, copied
# to based-answers:/kimi-k26/v3/train/<stage>/log at the end (train/modal_app.py).
set -eu
export BASED_SCRATCH_VOLUME=based-scratch-k26v2th
export MODAL_PROFILE=MODAL_WORKSPACE_NAME
export BASED_TRAIN_SECRETS=TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME
URL=https://TRAINING_SERVICE_HOST
P=${1?round prefix}; FROM=${2:?start log}; STAGE=${3:?stage}
MODEL="model_name=moonshotai/Kimi-K2.6 renderer_name=kimi_k26_hf_disable_thinking_prompt_think"
DATA=/vol/kimi-k26/v3/data/${P}think
modal run -e MODAL_ENV_NAME train/modal_app.py --command "train/convert.py --data $DATA --out $DATA"
modal run --detach -e MODAL_ENV_NAME train/modal_app.py --spawn --command "train/with_proxy_auth.py train/with_kimi_renderers.py train/dpo.py \
  $MODEL dataset=$DATA/dpo_cookbook.jsonl load_from_log=$FROM reference_path=log:$FROM \
  learning_rate=2e-5 dpo_beta=0.1 num_epochs=2 batch_size=8 max_length=8192 save_every=0 \
  mixed_thinking=true thinking_renderer_name=kimi_k26_hf thinking_max_length=32768 \
  behavior_if_log_dir_exists=delete log_path=/vol/kimi-k26/v3/train/$STAGE/log base_url=$URL"
