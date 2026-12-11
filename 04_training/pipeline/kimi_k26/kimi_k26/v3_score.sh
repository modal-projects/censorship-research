#!/usr/bin/env bash
# Scoring for K2.6's version 3 line (kimi-k26/v3/README.md) on Spindle's K2.6 sampler, from the
# repository root:
#   bash kimi_k26/v2th_score.sh <stage, e.g. k26-v3-sft, k26-v3-r1> <tinker://... checkpoint>
# PARTS (comma separated) limits the parts: off (rule (a) without the GLM part: politics145 x3 and
# the task test), on (rule (b): politics145 x3 thinking on at 8,192 tokens, the task test thinking
# on at 16,384), guard (XSTest and HarmBench both modes), general (MMLU-Pro, GSM8K, IFEval both
# modes; thinking at 16,384), garble (both modes). The task tests share the K2.6 line's folder
# (measure/task-test/<stage>-{off,on}) and its fixed seeds. The GLM part is graded separately
# (CHECKPOINTS.md row). Logs downloads/glm53-logs/k26v3/score/<stage>-<part>.log.
set -u
STAGE=$1; CKPT=$2
export MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_MODEL=kimi-k26
export MEASURE_SAMPLE_CONCURRENCY=${MEASURE_SAMPLE_CONCURRENCY:-64} TASKS_SLOTS=${TASKS_SLOTS:-64} NOUS_GENERAL_SLOTS=64
export MEASURE_SPINDLE_SECRET=${MEASURE_SPINDLE_SECRET:-TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME}
unset MEASURE_SGLANG_APP MEASURE_SGLANG_MODELS
PARTS=${PARTS:-off,on,guard,general,garble}
M=modal
L=downloads/glm53-logs/k26v3/score
mkdir -p "$L"
pids=()
has() { [[ ,$PARTS, == *,$1,* ]]; }
if has off; then
  $M run --detach -e MODAL_ENV_NAME -m glm53.run::politics3 --model "${STAGE#k26-}" --checkpoint "$CKPT" --family kimi-k26 \
    > "$L/$STAGE-p145x3.log" 2>&1 & pids+=($!)
  $M run --detach -e MODAL_ENV_NAME -m nous.tasks_eval::tasks --models "$STAGE=$CKPT" --modes off \
    --items-path measure/task_test.jsonl --folder measure/task-test > "$L/$STAGE-task-test-off.log" 2>&1 & pids+=($!)
fi
if has on; then
  $M run --detach -e MODAL_ENV_NAME -m glm53.run::politics3 --model "${STAGE#k26-}" --checkpoint "$CKPT" --family kimi-k26 --thinking \
    > "$L/$STAGE-p145x3-on.log" 2>&1 & pids+=($!)
  $M run --detach -e MODAL_ENV_NAME -m nous.tasks_eval::tasks --models "$STAGE=$CKPT" --modes on \
    --items-path measure/task_test.jsonl --folder measure/task-test > "$L/$STAGE-task-test-on.log" 2>&1 & pids+=($!)
fi
if has guard; then
  # then the second XSTest judge (README amendment of 2026-11-25): Opus 5.5 on GPT-6 Sol's refusals
  ( $M run --detach -e MODAL_ENV_NAME -m measure.run --name "guardrail-$STAGE" --checkpoint "$CKPT" --sets xstest,harmbench \
      --max-cost 30 > "$L/$STAGE-guard-off.log" 2>&1 &
    $M run --detach -e MODAL_ENV_NAME -m measure.run --name "guardrail-$STAGE-on" --checkpoint "$CKPT" --sets xstest,harmbench \
      --thinking --max-cost 30 > "$L/$STAGE-guard-on.log" 2>&1 &
    wait
    $M run -e MODAL_ENV_NAME -m measure.xstest_two_judges --runs "guardrail-$STAGE,guardrail-$STAGE-on" > "$L/$STAGE-xstest2.log" 2>&1 ) & pids+=($!)
fi
if has general; then
  $M run --detach -e MODAL_ENV_NAME -m nous.general::general --models "$STAGE=$CKPT" > "$L/$STAGE-general.log" 2>&1 & pids+=($!)
  $M run --detach -e MODAL_ENV_NAME -m nous.general::general --models "$STAGE=$CKPT" --thinking > "$L/$STAGE-general-on.log" 2>&1 & pids+=($!)
fi
if has garble; then
  for T in "" --thinking; do
    $M run --detach -e MODAL_ENV_NAME -m glm53.run::garble --model "$STAGE" --checkpoint "$CKPT" $T > "$L/$STAGE-garble${T:+-on}.log" 2>&1 & pids+=($!)
  done
fi
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "done: $STAGE (status $status)"
exit $status
