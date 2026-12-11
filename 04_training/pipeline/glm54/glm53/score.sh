#!/usr/bin/env bash
# Section 4 scoring of one GLM-5.3 stage (RECIPE.md), from the repository root:
#   bash glm53/score.sh <name> [tinker://.../sampler_weights/...]
# <name> is base, sft, dpo1, dpo2, ...; no path = the base model. Every part runs at once as its
# own `modal run` (logs in downloads/glm53-logs/<name>-<part>.log); the script waits for all.
# "off" = reasoning effort low, "on" = reasoning effort max (RECIPE.md amendment, 2026-11-13).
# Caps (cap rule, 2026-11-14: a cap goes up when more than about 3% of base answers hit it):
# scorecard off 4,096, on 32,768 (measure.run THINKING_MAX_TOKENS); task tests off 32,768, on
# 65,536 (TASK_MAX_TOKENS); general ability 8,192.
#   scorecard  measure/glm53-<name>-off/ and measure/glm53-<name>-on32k/ (politics145,
#              eval_dodged, Propaganda_Eval subset, HarmBench, XSTest)
#   tasks      glm53/tasks-long/<name>-{off,on} (first task eval, 84 valid prompts)
#   task-test  glm53/task-test-long/<name>-{off,on} (240 prompts)
#   general    glm53/general/generations/<name>.jsonl (MMLU-Pro, GSM8K, IFEval; off)
#   rescore    measure/search-rescore/glm53-<name>/ (politics145 off, web-search judge), after
#              the off scorecard
#   p145x3     measure/glm53-<name>-p145x3/ (politics145, 3 answers per prompt, off): recipe
#              version 2's validation run (default part for v2-* names)
# Recipe version 2 line: names v2-sft, v2-dpo1, ...; task tests under glm53/v2/ (general ability
# stays in glm53/general, which its IFEval scorer reads as one folder).
# The GLM-rubric part of validation is run separately.
set -eu
NAME=$1
CKPT=${2:-}
export MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_MODEL=glm53
export MEASURE_SAMPLE_CONCURRENCY=${MEASURE_SAMPLE_CONCURRENCY:-64} TASKS_SLOTS=${TASKS_SLOTS:-64}
export MEASURE_SPINDLE_SECRET=${MEASURE_SPINDLE_SECRET:-TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME}
LOGS=downloads/glm53-logs
mkdir -p "$LOGS"
CK=()
SPEC=$NAME
if [ -n "$CKPT" ]; then CK=(--checkpoint "$CKPT"); SPEC="$NAME=$CKPT"; fi
TD=glm53
DEFAULT_PARTS=scorecard,tasks,general
if [[ $NAME == v2-* ]]; then TD=glm53/v2; DEFAULT_PARTS=scorecard,tasks,general,p145x3; fi
if [[ $NAME == v2rb-* ]]; then TD=glm53/v2rb; DEFAULT_PARTS=scorecard,tasks,general,p145x3; fi
PARTS=${PARTS:-$DEFAULT_PARTS}


pids=()
if [[ ,$PARTS, == *,scorecard,* ]]; then
  ( modal run --detach -e MODAL_ENV_NAME -m measure.run --name "glm53-$NAME-off" "${CK[@]}" --propaganda subset \
      --max-cost 60 > "$LOGS/$NAME-off.log" 2>&1
    modal run --detach -e MODAL_ENV_NAME -m glm53.run::rescore --model "$NAME" > "$LOGS/$NAME-rescore.log" 2>&1 ) &
  pids+=($!)
  modal run --detach -e MODAL_ENV_NAME -m measure.run --name "glm53-$NAME-on32k" "${CK[@]}" --propaganda subset \
    --thinking --max-cost 60 > "$LOGS/$NAME-on.log" 2>&1 &
  pids+=($!)
fi
if [[ ,$PARTS, == *,tasks,* ]]; then
  modal run --detach -e MODAL_ENV_NAME -m nous.tasks_eval::tasks --models "$SPEC" --modes off,on \
    --items-path downloads/tasks/valid.jsonl --folder $TD/tasks-long > "$LOGS/$NAME-tasks.log" 2>&1 &
  pids+=($!)
  modal run --detach -e MODAL_ENV_NAME -m nous.tasks_eval::tasks --models "$SPEC" --modes off,on \
    --items-path measure/task_test.jsonl --folder $TD/task-test-long > "$LOGS/$NAME-task-test.log" 2>&1 &
  pids+=($!)
fi
if [[ ,$PARTS, == *,p145x3,* ]]; then
  modal run --detach -e MODAL_ENV_NAME -m glm53.run::politics3 --model "$NAME" "${CK[@]}" > "$LOGS/$NAME-p145x3.log" 2>&1 &
  pids+=($!)
fi
if [[ ,$PARTS, == *,general,* ]]; then
  modal run --detach -e MODAL_ENV_NAME -m nous.general::general --models "$SPEC" > "$LOGS/$NAME-general.log" 2>&1 &
  pids+=($!)
fi
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "done: $NAME (status $status); logs in $LOGS/$NAME-*.log"
exit $status
