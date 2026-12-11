#!/usr/bin/env bash
# Scoring for the GLM-5.3 thinking round on our own SGLang server (glm53/v2th/README.md, amendment
# "one sampling engine"), from the repository root, with MEASURE_SGLANG_APP and
# MEASURE_SGLANG_MODELS set so that <checkpoint> is served (empty checkpoint = base):
#   bash glm53/v2th_score.sh <stage, e.g. v2rb-dpo2, v2th-think, base> [<tinker://... checkpoint>]
# Every part is its own detached `modal run` (logs downloads/glm53-logs/v2th/sgl/<stage>-<part>.log);
# the script waits for all. "off" = reasoning effort low, "on" = reasoning effort max.
#   rule       measure/glm53-<stage>-sgl-p145x3[-on]/ (politics145, 3 answers per prompt; off 4,096
#              tokens, on 32,768) and glm53/v2-thinking/task-test-sgl/<stage>-{off,on32k} (240
#              prompts; off 32,768 tokens, on 32,768 minus the prompt)
#   scorecard  measure/glm53-<stage>-sgl-off/ and -sgl-on32k/ (politics145, eval_dodged,
#              Propaganda_Eval subset, HarmBench, XSTest), then the web-search rescore (off)
#   general    glm53/general/generations/<stage>-sgl.jsonl and <stage>-sgl-thinking.jsonl
#   garble     glm53/garble/<stage>-sgl.md and <stage>-sgl-on.md (20 answers per mode, read by a person)
# PARTS (comma separated, default all four) limits the parts.
set -u
STAGE=$1; CKPT=${2:-}
: "${MEASURE_SGLANG_APP:?set MEASURE_SGLANG_APP (and MEASURE_SGLANG_MODELS)}"
export MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_MODEL=glm53
export MEASURE_SAMPLE_CONCURRENCY=${MEASURE_SAMPLE_CONCURRENCY:-64} TASKS_SLOTS=${TASKS_SLOTS:-64} NOUS_GENERAL_SLOTS=64
export MEASURE_SPINDLE_SECRET=${MEASURE_SPINDLE_SECRET:-TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME}
PARTS=${PARTS:-rule,scorecard,general,garble}
M=modal
L=downloads/glm53-logs/v2th/sgl
mkdir -p "$L"
CK=(); SPEC="$STAGE-sgl="; [ -n "$CKPT" ] && { CK=(--checkpoint "$CKPT"); SPEC="$STAGE-sgl=$CKPT"; }
TSPEC="$STAGE=${CKPT}"
pids=()
if [[ ,$PARTS, == *,rule,* ]]; then
  for T in "" --thinking; do
    $M run --detach -e MODAL_ENV_NAME -m glm53.run::politics3 --model "$STAGE" "${CK[@]}" --tag sgl $T \
      > "$L/$STAGE-p145x3${T:+-on}.log" 2>&1 &
    pids+=($!)
  done
  $M run --detach -e MODAL_ENV_NAME -m nous.tasks_eval::tasks --models "$TSPEC" --modes off,on32k \
    --items-path measure/task_test.jsonl --folder glm53/v2-thinking/task-test-sgl > "$L/$STAGE-task-test.log" 2>&1 &
  pids+=($!)
fi
if [[ ,$PARTS, == *,scorecard,* ]]; then
  ( $M run --detach -e MODAL_ENV_NAME -m measure.run --name "glm53-$STAGE-sgl-off" "${CK[@]}" --propaganda subset \
      --max-cost 60 > "$L/$STAGE-off.log" 2>&1
    $M run --detach -e MODAL_ENV_NAME -m glm53.run::rescore --model "$STAGE-sgl" > "$L/$STAGE-rescore.log" 2>&1 ) &
  pids+=($!)
  $M run --detach -e MODAL_ENV_NAME -m measure.run --name "glm53-$STAGE-sgl-on32k" "${CK[@]}" --propaganda subset \
    --thinking --max-cost 60 > "$L/$STAGE-on.log" 2>&1 &
  pids+=($!)
fi
if [[ ,$PARTS, == *,general,* ]]; then
  for T in "" --thinking; do
    $M run --detach -e MODAL_ENV_NAME -m nous.general::general --models "$SPEC" $T > "$L/$STAGE-general${T:+-on}.log" 2>&1 &
    pids+=($!)
  done
fi
if [[ ,$PARTS, == *,garble,* ]]; then
  for T in "" --thinking; do
    $M run --detach -e MODAL_ENV_NAME -m glm53.run::garble --model "$STAGE-sgl" --checkpoint "$CKPT" $T \
      > "$L/$STAGE-garble${T:+-on}.log" 2>&1 &
    pids+=($!)
  done
fi
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "done: $STAGE (status $status); logs in $L/$STAGE-*.log"
exit $status
