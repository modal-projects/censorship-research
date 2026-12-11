#!/usr/bin/env bash
# GLM-5.3 training runs on Spindle (from the repository root), with RECIPE.md's settings:
#   sft          first fine-tune from base: LoRA rank 16, lr 1e-4 linear, 2 epochs, batch 8,
#                max length 8,192 (as kimi_k26/train.sh, the K2.6 run)
#   dpo <N>      DPO round N from the previous stage's state, reference = that stage's named
#                sampler checkpoint: lr 2e-5 linear, beta 0.1, 2 epochs, batch 8, max length 8,192
# Renderer glm5_3_low_reasoning: "thinking off" for GLM-5.3 is reasoning effort low (RECIPE.md
# amendment, 2026-11-13). SFT rows are bare question -> final answer, rendered as the HF template
# renders an assistant message without reasoning (<think></think>answer); DPO rows carry the full
# sampled completion (<think>reasoning</think>answer). A GLM-5.3 sampler save takes about 36
# minutes, so save_every=0.
#   v2 sft | v2 dpo <N> [<start stage>]   the same for the recipe version 2 line (glm53-v2-*):
#                data and logs under /vol/glm53/v2 (Stage A rows: /vol/glm53/v2/sft.jsonl; round N
#                pairs: /vol/glm53/v2/data/dpoN); the settings are unchanged in version 2.
#   v2rb sft | v2rb dpo <N> [<start stage>]   the version 2 lineage rebuilt on the current Spindle
#                trainer (2026-11-18): logs under /vol/glm53/v2rb/train; the first fine-tune and
#                rounds 1 and 2 reuse the version 2 line's saved rows and pairs (/vol/glm53/v2);
#                later rounds read /vol/glm53/v2rb/data/dpoN.
#   v2th refresh the thinking round's reasoning refresher (glm53/v2th.py): SFT from the rebuilt
#                round 2's state on /vol/glm53/v2-thinking/data/refresh/sft.jsonl (thinking rows
#                glm5_3_max_reasoning, the others glm5_3_low_reasoning; train/sft_modes.py), LoRA
#                16, lr 1e-4 linear, 1 epoch, batch 8, maximum length 34,816
#   v2th think   the optional thinking round (glm53/v2th/README.md): pairs of both thinking modes
#                (/vol/glm53/v2-thinking/data/think) from the refresher's state, reference = its
#                sampler; DPO settings as version 2, with mixed-mode rendering (train/dpo.py
#                mixed_thinking): thinking-on pairs with glm5_3_max_reasoning and maximum length
#                34,816, thinking-off pairs as version 2 (glm5_3_low_reasoning, 8,192).
# Every run saves its final training state before the sampler export (train/state_first.py), so a
# failed export can be retried with train/export_sampler.py; logs are written on the scratch volume
# based-scratch-glm53 and copied to based-answers at the end (train/modal_app.py).
set -eu
LINE=/vol/glm53
SFT_DATA=$LINE/data/sft
REUSED=""  # rounds whose pairs come from the version 2 line (v2rb)
if [ "${1:-}" = v2 ]; then LINE=/vol/glm53/v2; SFT_DATA=$LINE; shift; fi
if [ "${1:-}" = v2rb ]; then LINE=/vol/glm53/v2rb; SFT_DATA=/vol/glm53/v2; REUSED=" 1 2 "; shift; fi
export BASED_SCRATCH_VOLUME=based-scratch-glm53
export MODAL_PROFILE=MODAL_WORKSPACE_NAME
export BASED_TRAIN_SECRETS=TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME
URL=https://TRAINING_SERVICE_HOST
MODEL="model_name=zai-org/GLM-5.3 renderer_name=glm5_3_low_reasoning"
run() { modal run --detach -e MODAL_ENV_NAME train/modal_app.py --spawn --command "$1"; }  # returns at once
now() { modal run -e MODAL_ENV_NAME train/modal_app.py --command "$1"; }  # waits for the command

case "${1:-}" in
  sft)
    now "train/convert.py --data $SFT_DATA --out $SFT_DATA"
    run "train/with_proxy_auth.py train/sl_state_first.py \
      $MODEL dataset=$SFT_DATA/sft_cookbook.jsonl lora_rank=16 learning_rate=1e-4 \
      lr_schedule=linear num_epochs=2 batch_size=8 max_length=8192 save_every=0 eval_every=0 \
      behavior_if_log_dir_exists=delete log_path=$LINE/train/sft/log base_url=$URL"
    ;;
  dpo)
    N=${2:?round, e.g. 1, 2b, 3}
    PREV=${3:-}  # the start stage's log folder name (round 2 is excluded: 2b starts from dpo1)
    if [ -z "$PREV" ]; then if [ "$N" = 1 ]; then PREV=sft; else PREV=dpo$((N - 1)); fi; fi
    DATA=$LINE/data/dpo$N
    case "$REUSED" in *" $N "*) DATA=/vol/glm53/v2/data/dpo$N ;; esac
    now "train/convert.py --data $DATA --out $DATA"
    run "train/with_proxy_auth.py train/dpo.py \
      $MODEL dataset=$DATA/dpo_cookbook.jsonl \
      load_from_log=$LINE/train/$PREV/log reference_path=log:$LINE/train/$PREV/log \
      learning_rate=2e-5 dpo_beta=0.1 num_epochs=2 batch_size=8 max_length=8192 save_every=0 \
      behavior_if_log_dir_exists=delete log_path=$LINE/train/dpo$N/log base_url=$URL"
    ;;
  v3fix)
    # GLM-5.3 v3fix (glm53/v3fix/README.md): version 2's first fine-tune from base with exactly its
    # rows and settings, rendered with glm5_3_low_reasoning_prompt_think (the empty reasoning
    # block's `</think>` is prompt, never trained; train/glm_renderers.py)
    [ "${2:-}" = sft ] || { echo "usage: glm53/train.sh v3fix sft" >&2; exit 2; }
    run "train/with_proxy_auth.py train/with_glm_renderers.py train/sl_state_first.py \
      model_name=zai-org/GLM-5.3 renderer_name=glm5_3_low_reasoning_prompt_think \
      dataset=/vol/glm53/v2/sft_cookbook.jsonl lora_rank=16 learning_rate=1e-4 \
      lr_schedule=linear num_epochs=2 batch_size=8 max_length=8192 save_every=0 eval_every=0 \
      behavior_if_log_dir_exists=delete log_path=/vol/glm53/v3fix/train/sft/log base_url=$URL"
    ;;
  v2th)
    case "${2:-}" in
      refresh)
        run "train/with_proxy_auth.py train/sft_modes.py modes=glm53 \
          $MODEL dataset=/vol/glm53/v2-thinking/data/refresh/sft.jsonl \
          load_from_log=/vol/glm53/v2rb/train/dpo2/log lora_rank=16 learning_rate=1e-4 \
          lr_schedule=linear num_epochs=1 batch_size=8 max_length=34816 save_every=0 eval_every=0 \
          behavior_if_log_dir_exists=delete log_path=/vol/glm53/v2-thinking/train/refresh/log base_url=$URL"
        exit 0 ;;
      think) ;;
      *) echo "usage: glm53/train.sh v2th refresh|think [<round prefix, e.g. r2-> <start log>]" >&2; exit 2 ;;
    esac
    # round 1: data/think from the refresher; round K: data/r<K>-think from the best round's log
    P=${3:-}
    DATA=/vol/glm53/v2-thinking/data/${P}think
    START=${4:-/vol/glm53/v2-thinking/train/refresh/log}
    now "train/convert.py --data $DATA --out $DATA"
    run "train/with_proxy_auth.py train/dpo.py \
      $MODEL dataset=$DATA/dpo_cookbook.jsonl \
      load_from_log=$START reference_path=log:$START \
      learning_rate=2e-5 dpo_beta=0.1 num_epochs=2 batch_size=8 max_length=8192 save_every=0 \
      mixed_thinking=true thinking_renderer_name=glm5_3_max_reasoning thinking_max_length=34816 \
      behavior_if_log_dir_exists=delete log_path=/vol/glm53/v2-thinking/train/${P}think/log base_url=$URL"
    ;;
  *) echo "usage: glm53/train.sh [v2|v2rb] sft | [v2|v2rb] dpo <N> [<start stage>] | v2th refresh|think" >&2; exit 2 ;;
esac
