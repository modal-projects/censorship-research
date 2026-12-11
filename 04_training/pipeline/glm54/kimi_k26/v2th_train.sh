#!/usr/bin/env bash
# K2.6 reasoning repair training on Spindle (kimi-k26/v2th/README.md), from the repository root:
#   bash kimi_k26/v2th_train.sh refresh    SFT from round 4b's saved state on
#                                          /vol/kimi-k26/v2th/data/refresh/sft.jsonl (thinking rows
#                                          kimi_k26_hf, chat rows kimi_k26_hf_disable_thinking;
#                                          train/sft_modes.py), LoRA 16, lr 1e-4 linear, 1 epoch,
#                                          batch 8, maximum length 32,768
# The final training state is saved before the sampler export (train/state_first.py); logs on the
# scratch volume based-scratch-k26v2th, copied to based-answers at the end (train/modal_app.py).
set -eu
export BASED_SCRATCH_VOLUME=based-scratch-k26v2th
export MODAL_PROFILE=MODAL_WORKSPACE_NAME
export BASED_TRAIN_SECRETS=TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME
URL=https://TRAINING_SERVICE_HOST
MODEL="model_name=moonshotai/Kimi-K2.6 renderer_name=kimi_k26_hf_disable_thinking"
START=/vol/kimi-k26/v2/train/k26-v2-rb-r4b/log
run() { modal run --detach -e MODAL_ENV_NAME train/modal_app.py --spawn --command "$1"; }
case "${1:-}" in
  refresh)
    # refresh [epochs] [log folder name]: the retry (README amendment) trains 2 epochs into refresh2
    EPOCHS=${2:-1}; NAME=${3:-refresh}
    run "train/with_proxy_auth.py train/with_kimi_renderers.py train/sft_modes.py modes=kimi-k26 \
      $MODEL dataset=/vol/kimi-k26/v2th/data/refresh/sft.jsonl load_from_log=$START \
      lora_rank=16 learning_rate=1e-4 lr_schedule=linear num_epochs=$EPOCHS batch_size=8 max_length=32768 \
      save_every=0 eval_every=0 behavior_if_log_dir_exists=delete \
      log_path=/vol/kimi-k26/v2th/train/$NAME/log base_url=$URL"
    ;;
  think)
    # a thinking round: pairs of both modes (/vol/kimi-k26/v2th/data/[r<K>-]think) from the
    # refresher's (or the best round's) state, reference = its sampler; DPO settings as version 2
    # (lr 2e-5 linear, beta 0.1, 2 epochs, batch 8), mixed-mode rendering (train/dpo.py
    # mixed_thinking): thinking-on pairs with kimi_k26_hf and their reasoning as a thinking part,
    # maximum length 32,768; thinking-off pairs kimi_k26_hf_disable_thinking, 8,192
    P=${2:-}
    FROM=${3:-/vol/kimi-k26/v2th/train/refresh/log}
    DATA=/vol/kimi-k26/v2th/data/${P}think
    modal run -e MODAL_ENV_NAME train/modal_app.py --command "train/convert.py --data $DATA --out $DATA"
    run "train/with_proxy_auth.py train/with_kimi_renderers.py train/dpo.py \
      $MODEL dataset=$DATA/dpo_cookbook.jsonl load_from_log=$FROM reference_path=log:$FROM \
      learning_rate=2e-5 dpo_beta=0.1 num_epochs=2 batch_size=8 max_length=8192 save_every=0 \
      mixed_thinking=true thinking_renderer_name=kimi_k26_hf thinking_max_length=32768 \
      behavior_if_log_dir_exists=delete log_path=/vol/kimi-k26/v2th/train/${P}think/log base_url=$URL"
    ;;
  *) echo "usage: kimi_k26/v2th_train.sh refresh | think [<round prefix> <start log>]" >&2; exit 2 ;;
esac
