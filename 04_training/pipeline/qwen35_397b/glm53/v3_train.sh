#!/usr/bin/env bash
# GLM-5.3 version 3 training on Spindle (glm53/v3/README.md), from the repository root:
#   bash glm53/v3_train.sh <round prefix: "" or r<K>-> <start log, e.g. /vol/glm53/v3fix/train/sft/log> <stage, e.g. glm53-v3-r1>
# One DPO run on both halves (/vol/glm53/v3/data/[r<K>-]think) from the start's saved state,
# reference = its sampler; version 2's settings (lr 2e-5 linear, beta 0.1, 2 epochs, batch 8);
# mixed-mode rendering (train/dpo.py mixed_thinking): thinking-off pairs with
# glm5_3_low_reasoning_prompt_think (the empty think block in the prompt, never trained), maximum
# length 8,192; thinking-on pairs with glm5_3_max_reasoning and their reasoning, 34,816 (as GLM's
# thinking line). The final state is saved before the sampler export (train/state_first.py); logs on
# the scratch volume, copied to based-answers:/glm53/v3/train/<stage>/log at the end.
set -eu
export BASED_SCRATCH_VOLUME=based-scratch-glm53
export MODAL_PROFILE=MODAL_WORKSPACE_NAME
export BASED_TRAIN_SECRETS=TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME
URL=https://TRAINING_SERVICE_HOST
P=${1?round prefix}; FROM=${2:?start log}; STAGE=${3:?stage}
# optional 4th argument: a data variant suffix, e.g. -fix (README amendment of 2026-11-27: <prefix>think-fix)
SUFFIX=${4:-}
MODEL="model_name=zai-org/GLM-5.3 renderer_name=glm5_3_low_reasoning_prompt_think"
DATA=/vol/glm53/v3/data/${P}think${SUFFIX}
modal run -e MODAL_ENV_NAME train/modal_app.py --command "train/convert.py --data $DATA --out $DATA"
# README change 1: no thinking-off datum trains a think tag; every thinking-on datum trains its reasoning
modal run -e MODAL_ENV_NAME train/modal_app.py --command "train/with_glm_renderers.py train/check_dpo_glm.py $DATA/dpo_cookbook.jsonl"
modal run --detach -e MODAL_ENV_NAME train/modal_app.py --spawn --command "train/with_proxy_auth.py train/with_glm_renderers.py train/dpo.py \
  $MODEL dataset=$DATA/dpo_cookbook.jsonl load_from_log=$FROM reference_path=log:$FROM \
  learning_rate=2e-5 dpo_beta=0.1 num_epochs=2 batch_size=8 max_length=8192 save_every=0 \
  mixed_thinking=true thinking_renderer_name=glm5_3_max_reasoning thinking_max_length=34816 \
  behavior_if_log_dir_exists=delete log_path=/vol/glm53/v3/train/$STAGE/log base_url=$URL"
