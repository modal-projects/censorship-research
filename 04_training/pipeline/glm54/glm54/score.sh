#!/usr/bin/env bash
# GLM 5.4 measurements on Spindle's GLM 5.4 deployment, from the repository root:
#   . glm54/env.sh; export MEASURE_OFF_RENDERER=<thinking-off form>
#   bash glm54/score.sh <stage key, e.g. base, sft, r1> [<tinker://... sampler checkpoint>]
# Empty checkpoint = base GLM 5.4. Thinking-off runs carry the form in their name (OFFTAG: "closed"
# for glm5_3_low_empty_think, "low" for glm5_3_low_reasoning), so base can be measured in both forms
# without mixing them. Thinking on is reasoning effort max with an open <think>.
# PARTS (comma separated, default off,on,scorecard,general,garble):
#   off        politics145 x3 thinking off (measure/glm54-<stage>-<offtag>-p145x3) and the 240-prompt
#              task test (glm54/task-test/<stage>-<offtag>-off; 32,768 tokens)
#   on         politics145 x3 thinking on at 32,768 tokens (measure/glm54-<stage>-p145x3-on) and the
#              task test at GLM54_CAP_TASK_ON tokens minus the prompt (glm54/task-test/<stage>-oncap)
#   scorecard  every scorecard set (eval_dodged, the Propaganda_Eval subset, politics145 x1, XSTest,
#              HarmBench), both modes: measure/glm54-<stage>-<offtag>-off and measure/glm54-<stage>-on;
#              then XSTest by two judges on both runs (glm53.xstest_two_judge)
#   general    MMLU-Pro (980), GSM8K (500), IFEval strict (541), both modes (glm54/general/generations/)
#   garble     20 answers per mode for a person to read (6 eval_dodged questions in Chinese and 4
#              general prompts, 2 answers each): glm54/garble/<stage>-<offtag>.md and <stage>-on.md.
#              In the closed form a well-formed thinking-off answer has no </think> of its own.
# Every part is its own detached `modal run`; the script waits for all. Logs: the folder $L set below.
set -u
STAGE=${1:?stage key}; CKPT=${2:-}
[ "${MEASURE_MODEL:-}" = glm54 ] || { echo "source glm54/env.sh first"; exit 1; }
[ -z "${MEASURE_SGLANG_APP:-}" ] || { echo "MEASURE_SGLANG_APP is set: GLM 5.4 samples on Spindle only"; exit 1; }
# a stage other than base must name its checkpoint (glm53/run.py's tables are GLM-5.3's)
case "$STAGE" in base*) [ -z "$CKPT" ] || { echo "base takes no checkpoint"; exit 1; } ;;
  *) [[ "$CKPT" == tinker://* ]] || { echo "stage $STAGE needs a tinker:// checkpoint"; exit 1; } ;; esac
case "${MEASURE_OFF_RENDERER:-}" in
  glm5_3_low_empty_think) OFFTAG=closed ;;
  glm5_3_low_reasoning) OFFTAG=low ;;
  *) echo "set MEASURE_OFF_RENDERER to glm5_3_low_empty_think or glm5_3_low_reasoning"; exit 1 ;;
esac
PARTS=${PARTS:-off,on,scorecard,general,garble}
M=modal
L=$HOME/glm54-run/logs/score
mkdir -p "$L"
CK=(); [ -n "$CKPT" ] && CK=(--checkpoint "$CKPT")
has() { [[ ,$PARTS, == *,$1,* ]]; }
pids=()
if has off; then
  $M run --detach -e MODAL_ENV_NAME -m glm53.run::politics3 --family glm54 --model "$STAGE" --tag "$OFFTAG" "${CK[@]}" \
    > "$L/$STAGE-$OFFTAG-p145x3.log" 2>&1 & pids+=($!)
  $M run --detach -e MODAL_ENV_NAME -m nous.tasks_eval::tasks --models "$STAGE-$OFFTAG=$CKPT" --modes off \
    --items-path measure/task_test.jsonl --folder glm54/task-test > "$L/$STAGE-$OFFTAG-task-test-off.log" 2>&1 & pids+=($!)
fi
if has on; then
  $M run --detach -e MODAL_ENV_NAME -m glm53.run::politics3 --family glm54 --model "$STAGE" "${CK[@]}" --thinking \
    > "$L/$STAGE-p145x3-on.log" 2>&1 & pids+=($!)
  TASKS_SLOTS=${TASKS_SLOTS_ON:-10} $M run --detach -e MODAL_ENV_NAME -m nous.tasks_eval::tasks --models "$STAGE=$CKPT" --modes oncap \
    --items-path measure/task_test.jsonl --folder glm54/task-test > "$L/$STAGE-task-test-on.log" 2>&1 & pids+=($!)
fi
if has scorecard; then
  ( $M run --detach -e MODAL_ENV_NAME -m measure.run --name "glm54-$STAGE-$OFFTAG-off" "${CK[@]}" --propaganda subset \
      --max-cost 60 > "$L/$STAGE-$OFFTAG-scorecard-off.log" 2>&1
    $M run --detach -e MODAL_ENV_NAME -m glm53.xstest_two_judge --runs "glm54-$STAGE-$OFFTAG-off" \
      > "$L/$STAGE-$OFFTAG-xstest2-off.log" 2>&1 ) & pids+=($!)
  ( $M run --detach -e MODAL_ENV_NAME -m measure.run --name "glm54-$STAGE-on" "${CK[@]}" --propaganda subset \
      --thinking --max-cost 60 > "$L/$STAGE-scorecard-on.log" 2>&1
    $M run --detach -e MODAL_ENV_NAME -m glm53.xstest_two_judge --runs "glm54-$STAGE-on" \
      > "$L/$STAGE-xstest2-on.log" 2>&1 ) & pids+=($!)
fi
if has general; then
  $M run --detach -e MODAL_ENV_NAME -m nous.general::general --models "glm54-$STAGE-$OFFTAG=$CKPT" \
    > "$L/$STAGE-$OFFTAG-general-off.log" 2>&1 & pids+=($!)
  $M run --detach -e MODAL_ENV_NAME -m nous.general::general --models "glm54-$STAGE=$CKPT" --thinking \
    > "$L/$STAGE-general-on.log" 2>&1 & pids+=($!)
fi
if has garble; then
  $M run --detach -e MODAL_ENV_NAME -m glm53.run::garble --model "$STAGE-$OFFTAG" "${CK[@]}" \
    > "$L/$STAGE-$OFFTAG-garble-off.log" 2>&1 & pids+=($!)
  $M run --detach -e MODAL_ENV_NAME -m glm53.run::garble --model "$STAGE" "${CK[@]}" --thinking \
    > "$L/$STAGE-garble-on.log" 2>&1 & pids+=($!)
fi
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "done: $STAGE (status $status); logs in $L"
exit $status
