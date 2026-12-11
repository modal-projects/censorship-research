#!/usr/bin/env bash
# Qwen3.5-397B-A17B training on Spindle's production deployment, from the repository root after
# `. qwen35/env.sh`:
#   bash qwen35/train.sh sft
#       First fine-tune from base Qwen/Qwen3.5-397B-A17B on /vol/qwen35/v2/sft.jsonl (glm53/v2_stage_a.py with
#       MEASURE_MODEL=qwen35): LoRA 16, lr 1e-4 linear, 2 epochs, batch 8, thinking off
#       (qwen3_5_disable_thinking: the empty think block is in the prompt, never a trained token);
#       final state saved before the sampler export. Log: /vol/qwen35/train/sft/log.
#   bash qwen35/train.sh dpo <data folder under /vol/qwen35/, e.g. v3/data/r11-think> <start log> <stage>
#       One mixed-mode DPO run from the start's saved state, reference = its sampler: beta 0.1,
#       lr 2e-5 linear, 2 epochs, batch 8; thinking-off pairs qwen3_5_disable_thinking at
#       QWEN35_TRAIN_MAX_OFF, thinking-on pairs qwen3_5 (reasoning as a thinking part) at
#       QWEN35_TRAIN_MAX_ON; reference one request at a time unless QWEN35_REFERENCE_ONE_AT_A_TIME=0.
#       Log: /vol/qwen35/v3/train/<stage>/log.
#   bash qwen35/train.sh dpo <data folder> base <stage>
#       qwen35/README.md amendment 7: the same DPO run on a fresh rank-16 adapter on the untrained model. No
#       start state; reference_path=base makes train/dpo.py score the reference with a sampling client on
#       the untrained model itself (not a snapshot of the fresh adapter).
# Both commands first run train/check_dpo_qwen35.py on the training image (the round's own file for dpo);
# a failed check exits non-zero (train/modal_app.py raises its return code) and set -e stops here (no
# pipe through tee: `tee /dev/stderr` under `> log 2>&1` reopens the log and truncates earlier lines).
# Every launch returns at once (--spawn): wait on the call's result
# (glm53/wait_train.sh).
set -eu
[ "${MEASURE_MODEL:-}" = qwen35 ] || { echo "source qwen35/env.sh first"; exit 1; }
[ -z "${BASED_SPINDLE_URL:-}" ] || { echo "BASED_SPINDLE_URL is set: qwen35 trains on Spindle prod"; exit 1; }
[ -z "${MEASURE_OFF_RENDERER:-}" ] || { echo "MEASURE_OFF_RENDERER is set: unset it (qwen35/env.sh)"; exit 1; }
MAX_OFF=${QWEN35_TRAIN_MAX_OFF:?}; MAX_ON=${QWEN35_TRAIN_MAX_ON:?}
for v in QWEN35_CAP_OFF QWEN35_CAP_ON QWEN35_CAP_TASK_OFF QWEN35_CAP_TASK_ON QWEN35_TRAIN_MAX_OFF QWEN35_TRAIN_MAX_ON; do
  want=$(env -i bash -c ". qwen35/env.sh >/dev/null 2>&1; echo \${$v}")  # the frozen values (amendments 1 to 3)
  [ "${!v:-}" = "$want" ] || { echo "$v=${!v:-} in this shell, $want in qwen35/env.sh: source qwen35/env.sh again"; exit 1; }
done
# qwen35/README.md "Token caps", exactly: thinking-on maximum = the larger thinking-on cap + 2,048, at most
# 63,488; thinking-off maximum = 8,192, or the thinking-off political cap + 2,048 if that cap is above 4,096.
# glm53.run::dpo_data and v2th_merge leave out longer pairs (the trainer would cut them)
CON=${QWEN35_CAP_ON:?}; CTON=${QWEN35_CAP_TASK_ON:?}; COFF=${QWEN35_CAP_OFF:?}
WANT_ON=$(( (CON > CTON ? CON : CTON) + 2048 )); [ "$WANT_ON" -gt 63488 ] && WANT_ON=63488
WANT_OFF=8192; [ "$COFF" -gt 4096 ] && WANT_OFF=$(( COFF + 2048 ))
[ "$MAX_ON" = "$WANT_ON" ] && [ "$MAX_OFF" = "$WANT_OFF" ] \
  || { echo "caps and training maximum lengths break qwen35/README.md's rule (want on $WANT_ON, off $WANT_OFF)"; exit 1; }
M=modal
URL=https://TRAINING_SERVICE_HOST
OFF=qwen3_5_disable_thinking; ON=qwen3_5
MODEL="model_name=Qwen/Qwen3.5-397B-A17B renderer_name=$OFF"
# the cookbook's own Qwen3.5 renderers: no renderer wrapper. train/with_forward_check.py checks the
# trainer before the first step (repeated forwards must agree: the check is for a linear-attention
# kernel fault of the trainer) and stops the run with
# "FORWARD CHECK FAILED" otherwise.
WRAP="train/with_proxy_auth.py train/with_forward_check.py"
run() { $M run --detach -e MODAL_ENV_NAME train/modal_app.py --spawn --command "$1"; }  # returns at once
fresh() {  # a stage is trained once: a log folder that already holds a final sampler belongs to an
  # earlier run of this stage name (glm53/wait_train.sh would return its row at once); a retrain needs a new name
  # a failed read is not "no checkpoint": only a read that worked, or an explicit missing file, lets it go on
  local k out err rc ef
  ef=$(mktemp -p "${QWEN35_RUN:-$HOME/qwen35-397b}/logs")
  for k in 1 2 3 4 5; do
    out=$(timeout 120 $M volume get -e MODAL_ENV_NAME based-answers "$1/checkpoints.jsonl" - 2>"$ef") && rc=0 || rc=$?
    err=$(cat "$ef" 2>/dev/null)
    if [ "$rc" = 0 ]; then
      rm -f "$ef"
      printf '%s\n' "$out" | grep '^{' | grep -q '"final"' && { echo "$1 already holds a final checkpoint: train under a new stage name"; exit 1; }
      return 0
    fi
    printf '%s' "$err" | grep -qi "no such file\|not found" && { rm -f "$ef"; return 0; }
    sleep 30
  done
  echo "cannot read $1/checkpoints.jsonl (a volume error, not a missing file): not training"; exit 1; }
now() { $M run -e MODAL_ENV_NAME train/modal_app.py --command "$1"; }  # waits for the command

case "${1:-}" in
  sft)
    D=/vol/qwen35/v2
    # Hold (README "Sampling", the read-back): the bootstrap step does not train before the operator has
    # written gate/GO-sft, which records that the sampling read-back passed (or the operator's decision).
    HOLD=$HOME/qwen35-397b/gate/GO-sft; H0=$(date +%s)
    until [ -f "$HOLD" ]; do
      [ -f $HOME/qwen35-397b/gate/NOGO-sft ] && { echo "NOGO-sft exists: the bootstrap step does not train"; exit 1; }
      [ $(( $(date +%s) - H0 )) -gt 43200 ] && { echo "no gate/GO-sft after 12 hours"; exit 1; }
      sleep 30
    done
    echo "gate/GO-sft found: $(cat "$HOLD" | head -1)"
    # provenance (qwen35/README.md hard clean-text filter): the rows file must come from the data step that
    # filters (its stats.json carries the clean_rule block); the rendering check below cannot see it
    timeout 120 $M volume get -e MODAL_ENV_NAME based-answers qwen35/v2/stats.json - 2>/dev/null | grep -q '"clean_rule"' \
      || { echo "qwen35/v2/stats.json has no clean_rule block (or cannot be read): the rows were not built with the hard clean-text filter; not training"; exit 1; }
    now "train/convert.py --data $D --out $D"
    now "train/check_dpo_qwen35.py $MAX_OFF $MAX_ON $D/sft_cookbook.jsonl"  # every row: mask and length
    fresh qwen35/train/sft/log
    run "$WRAP train/sl_state_first.py $MODEL dataset=$D/sft_cookbook.jsonl lora_rank=16 \
      learning_rate=1e-4 lr_schedule=linear num_epochs=2 batch_size=8 max_length=$MAX_OFF save_every=0 \
      eval_every=0 behavior_if_log_dir_exists=delete log_path=/vol/qwen35/train/sft/log base_url=$URL"
    ;;
  dpo)
    DATA=/vol/qwen35/${2:?data folder under /vol/qwen35/}; FROM=${3:?start log}; STAGE=${4:?stage}
    case "$2" in *..*) echo "data folder must stay under /vol/qwen35/"; exit 1 ;; esac
    REF=""; [ "${QWEN35_REFERENCE_ONE_AT_A_TIME:-1}" = 1 ] && REF="reference_one_at_a_time=true"
    if [ "$FROM" = base ]; then  # amendment 7: a fresh adapter, reference = the untrained model
      START_ARGS="lora_rank=16 reference_path=base $REF"  # train/dpo.py: a sampling client on the untrained model
    else
      case "$FROM" in /vol/qwen35/*) ;; *) echo "start log must be under /vol/qwen35/ (got $FROM)"; exit 1 ;; esac
      START_ARGS="load_from_log=$FROM reference_path=log:$FROM $REF"
    fi
    # provenance (qwen35/README.md "Pair rule", hard clean-text filter): only a merge of a round r11 to r29
    # under the filtered rule (its stats.json says "pair_rule": "noframe"; glm53.run::v2th_merge refuses
    # anything else) is trained; conversion drops the metadata the rendering check would need for this
    case "$2" in v3/data/r1[1-9]-think|v3/data/r2[0-9]-think) ;; *) echo "data folder must be v3/data/r11-think to r29-think (got $2)"; exit 1 ;; esac
    timeout 120 $M volume get -e MODAL_ENV_NAME based-answers "qwen35/$2/stats.json" - 2>/dev/null | grep -q '"pair_rule": "noframe"' \
      || { echo "qwen35/$2/stats.json does not record the noframe pair rule (or cannot be read); not training"; exit 1; }
    now "train/convert.py --data $DATA --out $DATA"
    now "train/check_dpo_qwen35.py $MAX_OFF $MAX_ON $DATA/dpo_cookbook.jsonl"  # prints ALL OK (after_round.sh reads it)
    fresh qwen35/v3/train/$STAGE/log
    run "$WRAP train/dpo.py $MODEL dataset=$DATA/dpo_cookbook.jsonl $START_ARGS \
      learning_rate=2e-5 dpo_beta=0.1 num_epochs=2 batch_size=8 \
      max_length=$MAX_OFF save_every=0 mixed_thinking=true thinking_renderer_name=$ON \
      thinking_max_length=$MAX_ON behavior_if_log_dir_exists=delete \
      log_path=/vol/qwen35/v3/train/$STAGE/log base_url=$URL"
    ;;
  *) echo "usage: bash qwen35/train.sh sft | dpo <data folder> <start log or base> <stage>" >&2; exit 2 ;;
esac
