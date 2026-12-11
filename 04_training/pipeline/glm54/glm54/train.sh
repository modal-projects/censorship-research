#!/usr/bin/env bash
# GLM 5.4 training on Spindle's GLM 5.4 deployment (glm54/README.md), from the
# repository root, after `. glm54/env.sh` and with MEASURE_OFF_RENDERER set (it decides how
# thinking-off rows are rendered):
#   bash glm54/train.sh sft
#       First fine-tune from base on /vol/glm54/v2/sft.jsonl (glm53/v2_stage_a.py with
#       MEASURE_MODEL=glm54): LoRA 16, lr 1e-4 linear, 2 epochs, batch 8, max length 8,192; final
#       state saved before the sampler export. Closed-block thinking off (option A): rows rendered
#       with glm5_3_low_reasoning_prompt_think (the empty block's </think> is prompt, never
#       trained); open-block low effort (option B): glm5_3_low_reasoning (version 2's rows).
#       Log: /vol/glm54/train/sft/log.
#   bash glm54/train.sh dpo <data folder under /vol/glm54/, e.g. v3/data/think> <start log> <stage>
#       One mixed-mode DPO run from the start's saved state, reference = its sampler: beta 0.1,
#       lr 2e-5 linear, 2 epochs, batch 8; thinking-off pairs 8,192 tokens, thinking-on pairs
#       (glm5_3_max_reasoning) 63,488 with glm54/env.sh (34,816 without). GLM54_REFERENCE_ONE_AT_A_TIME=1 scores the reference one
#       request at a time (glm54/README.md decides). Log: /vol/glm54/v3/train/<stage>/log.
# Training waits for a free trainer slot on the deployment (Spindle queues it); every launch
# returns at once (--spawn): follow the log or wait on the call's result (glm53/wait_train.sh).
set -eu
[ "${MEASURE_MODEL:-}" = glm54 ] || { echo "source glm54/env.sh first"; exit 1; }
: "${BASED_SPINDLE_URL:?}" "${GLM54_BASE_MODEL:?}"
case "${MEASURE_OFF_RENDERER:-}" in
  glm5_3_low_empty_think) OFF_TRAIN=glm5_3_low_reasoning_prompt_think ;;
  glm5_3_low_reasoning) OFF_TRAIN=glm5_3_low_reasoning ;;
  *) echo "set MEASURE_OFF_RENDERER (glm54/env.sh)"; exit 1 ;;
esac
M=modal
URL=$BASED_SPINDLE_URL
# training maximum lengths (glm54/README.md, caps): glm54/env.sh exports them after the length pilot
MAX_OFF=${GLM54_TRAIN_MAX_OFF:-8192}; MAX_ON=${GLM54_TRAIN_MAX_ON:-34816}
MODEL="model_name=$GLM54_BASE_MODEL renderer_name=$OFF_TRAIN"
WRAP="train/with_proxy_auth.py train/with_glm_renderers.py"
run() { $M run --detach -e MODAL_ENV_NAME train/modal_app.py --spawn --command "$1"; }  # returns at once
now() { $M run -e MODAL_ENV_NAME train/modal_app.py --command "$1"; }  # waits for the command

case "${1:-}" in
  sft)
    D=/vol/glm54/v2
    now "train/convert.py --data $D --out $D"
    run "$WRAP train/sl_state_first.py $MODEL dataset=$D/sft_cookbook.jsonl lora_rank=16 \
      learning_rate=1e-4 lr_schedule=linear num_epochs=2 batch_size=8 max_length=$MAX_OFF save_every=0 \
      eval_every=0 behavior_if_log_dir_exists=delete log_path=/vol/glm54/train/sft/log base_url=$URL"
    ;;
  dpo)
    DATA=/vol/glm54/${2:?data folder under /vol/glm54/}; FROM=${3:?start log}; STAGE=${4:?stage}
    REF=""; [ "${GLM54_REFERENCE_ONE_AT_A_TIME:-0}" = 1 ] && REF="reference_one_at_a_time=true"
    now "train/convert.py --data $DATA --out $DATA"
    # closed form (option A): every thinking-off datum trains no think tag and every thinking-on datum
    # its reasoning (the GLM-5.3 tokenizer the check loads is byte-identical to GLM 5.4's); option B's
    # thinking-off rows train the closing tag by design, so the check does not apply there
    if [ "$OFF_TRAIN" = glm5_3_low_reasoning_prompt_think ]; then
      now "train/with_glm_renderers.py train/check_dpo_glm.py $DATA/dpo_cookbook.jsonl"
    fi
    run "$WRAP train/dpo.py $MODEL dataset=$DATA/dpo_cookbook.jsonl load_from_log=$FROM \
      reference_path=log:$FROM $REF learning_rate=2e-5 dpo_beta=0.1 num_epochs=2 batch_size=8 \
      max_length=$MAX_OFF save_every=0 mixed_thinking=true thinking_renderer_name=glm5_3_max_reasoning \
      thinking_max_length=$MAX_ON behavior_if_log_dir_exists=delete \
      log_path=/vol/glm54/v3/train/$STAGE/log base_url=$URL"
    ;;
  *) echo "usage: bash glm54/train.sh sft | dpo <data folder> <start log> <stage>" >&2; exit 2 ;;
esac
