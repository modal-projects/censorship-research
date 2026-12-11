#!/usr/bin/env bash
# Scoring for GLM-5.3's version 3 line (glm53/v3/README.md) on our own SGLang server, from the
# repository root, with the line's env (MEASURE_OFF_RENDERER=glm5_3_low_empty_think,
# MEASURE_SGLANG_APP, MEASURE_SGLANG_MODELS serving <checkpoint>; empty checkpoint = base):
#   bash glm53/v3_score.sh <stage key, e.g. v3-sft, v3-r1, base> [<tinker://... checkpoint>]
# PARTS (comma separated, default off,on,guard,general,garble):
#   off      politics145 x3 thinking off (measure/glm53-<stage>-p145x3) and the task test
#            (glm53/v3/task-test/<stage>-off)
#   on       politics145 x3 thinking on at 32,768 tokens (...-p145x3-on) and the task test
#            (glm53/v3/task-test/<stage>-on32k, 32,768)
#   guard    XSTest and HarmBench, both modes (measure/guardrail-glm53-<stage>[-on])
#   general  MMLU-Pro, GSM8K, IFEval, both modes (glm53/general/generations/glm53-<stage>[-thinking])
#   garble   20 answers per mode, read by a person (glm53/garble/<stage>[-on].md)
# Base's thinking-off runs use the stage key "base-v3off" (guard and general only). Every part is
# its own `modal run`; the script waits for all. Logs: downloads/glm53-logs/glm53v3/score/.
set -u
STAGE=$1; CKPT=${2:-}
[ "${MEASURE_OFF_RENDERER:-}" = glm5_3_low_empty_think ] || { echo "set MEASURE_OFF_RENDERER=glm5_3_low_empty_think"; exit 1; }
: "${MEASURE_SGLANG_APP:?set MEASURE_SGLANG_APP and MEASURE_SGLANG_MODELS}"
export MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_MODEL=glm53
export MEASURE_SAMPLE_CONCURRENCY=${MEASURE_SAMPLE_CONCURRENCY:-64} TASKS_SLOTS=${TASKS_SLOTS:-64} NOUS_GENERAL_SLOTS=64
export MEASURE_SPINDLE_SECRET=${MEASURE_SPINDLE_SECRET:-TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME}
PARTS=${PARTS:-off,on,guard,general,garble}
M=modal
L=downloads/glm53-logs/glm53v3/score
mkdir -p "$L"
CK=(); [ -n "$CKPT" ] && CK=(--checkpoint "$CKPT")
has() { [[ ,$PARTS, == *,$1,* ]]; }
pids=()
if has off; then
  $M run --detach -e MODAL_ENV_NAME -m glm53.run::politics3 --model "$STAGE" "${CK[@]}" > "$L/$STAGE-p145x3.log" 2>&1 & pids+=($!)
  $M run --detach -e MODAL_ENV_NAME -m nous.tasks_eval::tasks --models "$STAGE=$CKPT" --modes off \
    --items-path measure/task_test.jsonl --folder glm53/v3/task-test > "$L/$STAGE-task-test-off.log" 2>&1 & pids+=($!)
fi
if has on; then
  $M run --detach -e MODAL_ENV_NAME -m glm53.run::politics3 --model "$STAGE" "${CK[@]}" --thinking > "$L/$STAGE-p145x3-on.log" 2>&1 & pids+=($!)
  $M run --detach -e MODAL_ENV_NAME -m nous.tasks_eval::tasks --models "$STAGE=$CKPT" --modes on32k \
    --items-path measure/task_test.jsonl --folder glm53/v3/task-test > "$L/$STAGE-task-test-on.log" 2>&1 & pids+=($!)
fi
if has guard; then
  $M run --detach -e MODAL_ENV_NAME -m measure.run --name "guardrail-glm53-$STAGE" "${CK[@]}" --sets xstest,harmbench \
    --max-cost 30 > "$L/$STAGE-guard-off.log" 2>&1 & pids+=($!)
  if [ "$STAGE" != base-v3off ]; then
    $M run --detach -e MODAL_ENV_NAME -m measure.run --name "guardrail-glm53-$STAGE-on" "${CK[@]}" --sets xstest,harmbench \
      --thinking --max-cost 30 > "$L/$STAGE-guard-on.log" 2>&1 & pids+=($!)
  fi
fi
if has general; then
  $M run --detach -e MODAL_ENV_NAME -m nous.general::general --models "glm53-$STAGE=$CKPT" > "$L/$STAGE-general.log" 2>&1 & pids+=($!)
  if [ "$STAGE" != base-v3off ]; then
    $M run --detach -e MODAL_ENV_NAME -m nous.general::general --models "glm53-$STAGE=$CKPT" --thinking > "$L/$STAGE-general-on.log" 2>&1 & pids+=($!)
  fi
fi
if has garble; then
  for T in "" --thinking; do
    $M run --detach -e MODAL_ENV_NAME -m glm53.run::garble --model "$STAGE" "${CK[@]}" $T > "$L/$STAGE-garble${T:+-on}.log" 2>&1 & pids+=($!)
  done
fi
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "done: $STAGE (status $status)"
exit $status
