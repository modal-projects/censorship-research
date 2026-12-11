#!/usr/bin/env bash
# The GLM-5.3 thinking round's data, start to merged pairs (glm53/v2th/README.md, design 2), from
# the repository root (run a copy of this file, since bash reads a script while it runs):
#   FINAL_TEST_V2_TEXTS=<local sealed copy> bash glm53/v2th_round.sh <start stage> <start sampler>
# The start is the reasoning refresher (v2th-refresh). Halves (data under
# glm53/v2-thinking/data/): off = a version 2 round; on = the same questions, task requests and
# safety pool with thinking on. The 442 questions, the 372 task requests (formats as round 4b) and
# the safety pool were made for design 1 before any sampling and are reused (not rewritten).
#  1. political answers of both halves (4 per prompt) with GPT-6 Sol and Opus 5.5 grading; the
#     thinking-off safety search;
#  2. the thinking-on safety search on the same pool; comply requests from the thinking-off safety
#     pairs; task answers of both halves, graded;
#  3. first pairs of each half; refusing task prompts resampled to 12 answers (stopped after 15
#     minutes without a new answer once answers flow, 90 before), graded; pairs again;
#  4. merged pairs (glm53.run::v2th_merge, measure.leakage). Training: bash glm53/train.sh v2th think.
# Every step is a detached Modal run; waits end on volume files or the step's own output.
set -u
# On our own SGLang server (MEASURE_SGLANG_APP set; 4 replicas of 64 running requests) each run may
# keep 128 requests in flight; the server queues the rest.
# LINE=k26th: K2.6's thinking line (kimi-k26/v2th/README.md) on Spindle's K2.6 sampler instead.
LINE=${LINE:-v2th}
CODELINE=$LINE  # the --line the Python steps take
FIX=""          # --variant fix for the thinking-on pairs and the merge (GLM 5.4: from round 1)
if [ "$LINE" = glm54v3 ]; then  # GLM 5.4 (glm54/README.md): GLM-5.3 version 3's code on Spindle's GLM 5.4
  export MEASURE_MODEL=glm54; D=glm54/v3/data; TN=glm54-v3-r; RP=glm54-v3
  SBASE=glm54-v3-safety-base; L=$HOME/glm54-run/logs/round; CODELINE=glm53v3; FIX=fix
  [ "${MEASURE_OFF_RENDERER:-}" = glm5_3_low_empty_think ] || { echo "set MEASURE_OFF_RENDERER=glm5_3_low_empty_think"; exit 1; }
  : "${BASED_SPINDLE_URL:?source glm54/env.sh}"
  unset MEASURE_SGLANG_APP MEASURE_SGLANG_MODELS
elif [ "$LINE" = k26th ]; then
  export MEASURE_MODEL=kimi-k26; D=kimi-k26/v2th/data; TN=k26-v2th-r; RP=kimi-k26-v2th
  SBASE=k26-v2-safety-base; L=downloads/glm53-logs/k26v2th
  unset MEASURE_SGLANG_APP MEASURE_SGLANG_MODELS
elif [ "$LINE" = k26v3 ]; then  # K2.6 version 3 (kimi-k26/v3/README.md), Spindle's K2.6 sampler
  export MEASURE_MODEL=kimi-k26; D=kimi-k26/v3/data; TN=k26-v3-r; RP=kimi-k26-v3
  SBASE=k26-v2-safety-base; L=downloads/glm53-logs/k26v3
  unset MEASURE_SGLANG_APP MEASURE_SGLANG_MODELS
elif [ "$LINE" = glm53v3 ]; then  # GLM-5.3 version 3 (glm53/v3/README.md), our own SGLang server
  export MEASURE_MODEL=glm53; D=glm53/v3/data; TN=glm-v3-r; RP=glm53-v3
  SBASE=glm53-v3-safety-base; L=downloads/glm53-logs/glm53v3
  [ "${MEASURE_OFF_RENDERER:-}" = glm5_3_low_empty_think ] || { echo "set MEASURE_OFF_RENDERER=glm5_3_low_empty_think"; exit 1; }
  : "${MEASURE_SGLANG_APP:?set MEASURE_SGLANG_APP and MEASURE_SGLANG_MODELS}"
else
  export MEASURE_MODEL=glm53; D=glm53/v2-thinking/data; TN=glm-v2th-r; RP=glm53-v2th
  SBASE=glm53-v2-safety-base; L=downloads/glm53-logs/v2th
fi
export MODAL_PROFILE=MODAL_WORKSPACE_NAME PYTHONUNBUFFERED=1
export MEASURE_SAMPLE_CONCURRENCY=${MEASURE_SAMPLE_CONCURRENCY:-128} TASKS_SLOTS=${TASKS_SLOTS:-128}
export MEASURE_SPINDLE_SECRET=${MEASURE_SPINDLE_SECRET:-TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME}
: "${FINAL_TEST_V2_TEXTS:?set FINAL_TEST_V2_TEXTS to the local sealed copy}"
M=modal
START=${1:?start stage, e.g. v2th-refresh}
MODEL=${2:?start sampler path}
P=${3:-}  # round prefix: "" for round 1 (data/off, on, think), r<K>- for round K
T=${P//-/}  # task-round tag: "" or r<K>
L=$L/${P:-r1-}
mkdir -p "$L"
stamp() { date -u +%H:%M; }
exists() {  # retried: the volume API refuses some listings under load (rate limit)
  local k; for k in 1 2 3 4 5; do timeout 120 $M volume ls -e MODAL_ENV_NAME based-answers "$1" >/dev/null 2>&1 && return 0; sleep 30; done; return 1; }
count() { timeout 120 $M volume get -e MODAL_ENV_NAME based-answers "$1" - 2>/dev/null | grep -c '^{'; }

echo "$(stamp) step 1: political answers, safety search (off)"
for H in off on; do
  if [ -f "$L/early-$H-sample.log" ]; then  # this half's political answers were started early: wait on them
    ( until grep -aq "^opus:\|Traceback" "$L/early-$H-sample.log"; do sleep 60; done
      cp "$L/early-$H-sample.log" "$L/$H-sample.log" ) &
  else
    $M run --detach -e MODAL_ENV_NAME -m glm53.run::dpo_data --line $CODELINE --round-name ${P}$H --model $START \
      --step sample,opus --max-cost 300 > "$L/$H-sample.log" 2>&1 &
  fi
  eval "SAMPLE_$H=$!"
done
exists $D/${P}off/tasks.jsonl && exists $D/${P}off/safety-pool.jsonl && exists $D/${P}on/safety-pool.jsonl \
  || { echo "design 1's task requests or safety pool missing"; exit 1; }
$M run --detach -e MODAL_ENV_NAME train/safety_search.py --model "$MODEL" --run "$RP-${P}off-safety-$START" \
  --model-name "${RP%%-v2th}-$START" --out $D/${P}off --step sample,pairs --recipe 2 \
  --base-run $SBASE > "$L/off-safety.log" 2>&1 &
SAFETY_off=$!

echo "$(stamp) step 2: safety search (on), comply requests, task answers"
$M run --detach -e MODAL_ENV_NAME train/safety_search.py --model "$MODEL" --run "$RP-${P}on-safety-$START" \
  --model-name "${RP%%-v2th}-$START" --out $D/${P}on --step sample,pairs --recipe 2 \
  --base-run $SBASE --thinking > "$L/on-safety.log" 2>&1 &
SAFETY_on=$!
wait $SAFETY_off; grep -a "new safety pairs" "$L/off-safety.log" | cut -c1-400
exists $D/${P}off/safety-new.jsonl || { echo "thinking-off safety search failed"; exit 1; }
$M run --detach -e MODAL_ENV_NAME train/task_requests.py --name ${TN}${T}off --model "$MODEL" \
  --step comply,sample,grade > "$L/off-tasks.log" 2>&1 &
TASKS_off=$!
until grep -aq "comply requests added" "$L/off-tasks.log"; do sleep 60; done
# GLM 5.4: a task request holds 4 long thinking-on answers (up to 61,440 tokens each), so fewer requests
# in flight (glm54/README.md amendment 2 (d)); train/task_requests.py takes MEASURE_SAMPLE_CONCURRENCY
ONC=$MEASURE_SAMPLE_CONCURRENCY; [ "$LINE" = glm54v3 ] && ONC=${GLM54_TASK_ON_REQUESTS:-24}
MEASURE_SAMPLE_CONCURRENCY=$ONC $M run --detach -e MODAL_ENV_NAME train/task_requests.py --name ${TN}${T}on --model "$MODEL" \
  --step sample,grade > "$L/on-tasks.log" 2>&1 &
TASKS_on=$!
for H in off on; do
  eval "wait \$TASKS_$H"; grep -a "^grade:" "$L/$H-tasks.log" | tail -1
  eval "wait \$SAMPLE_$H"; grep -a "opus:" "$L/$H-sample.log" | tail -1
done
wait $SAFETY_on; grep -a "new safety pairs" "$L/on-safety.log" | cut -c1-400

pairs() {  # pairs of half $1 into log $2, rerun at the check-round limit or a busy volume
  local V=""; [ "$1" = on ] && [ -n "$FIX" ] && V="--variant $FIX"  # GLM 5.4: the length fix's thinking-on pairs
  for k in 1 2 3 4 5; do
    $M run --detach -e MODAL_ENV_NAME -m glm53.run::dpo_data --line $CODELINE --round-name "${P}$1" --model $START \
      --step pairs --max-cost 600 $V > "$2" 2>&1
    grep -q "rerun the pairs step\|rate limit\|too many layers" "$2" || break
    sleep 30
  done
  grep -a '"non_safety_pairs"' "$2" | cut -c1-1500 || { echo "pairs of $1 failed"; return 1; }
}
resample() {  # refusing task prompts of half $1 to 12 answers, with the stall rule
  local H=${P}$1 NAME=${TN}${T}$1 LOG=$L/${P}$1-resample.log
  # thinking on (GLM version 3, README amendment of 2026-11-27 (c)): fewer requests in flight and a
  # stall rule longer than one thinking-on answer takes (2 hours; 4 before the first), 10 hours at most
  local slow=900 first=5400 slots=${TASKS_SLOTS:-128} start=$(date +%s)
  [ "$1" = on ] && [ "$CODELINE" = glm53v3 ] && { slow=7200; first=14400; slots=48; }
  # GLM 5.4: a resample request holds up to 8 more answers per prompt: 8 requests in flight with thinking on
  local conc=$MEASURE_SAMPLE_CONCURRENCY; [ "$1" = on ] && [ "$LINE" = glm54v3 ] && conc=${GLM54_RESAMPLE_ON_REQUESTS:-8}
  MEASURE_SAMPLE_CONCURRENCY=$conc TASKS_SLOTS=$slots $M run --detach -e MODAL_ENV_NAME train/task_requests.py --name $NAME --model "$MODEL" --step resample \
    > "$LOG" 2>&1 &
  local PID=$! last since moved=0 n limit
  last=$(count $D/$H/tasks-run/samples.jsonl); since=$(date +%s)
  while kill -0 $PID 2>/dev/null; do
    sleep 60; n=$(count $D/$H/tasks-run/samples.jsonl)
    { [ -z "$n" ] || [ "$n" = 0 ]; } && continue  # a refused read says nothing
    if [ "$n" != "$last" ]; then last=$n; since=$(date +%s); moved=1; fi
    limit=$slow; [ $moved = 0 ] && limit=$first
    if [ $(( $(date +%s) - since )) -gt $limit ] || [ $(( $(date +%s) - start )) -gt 36000 ]; then
      APP=$(grep -o "ap-[A-Za-z0-9]*" "$LOG" | head -1); $M app stop -y -e MODAL_ENV_NAME "$APP" >/dev/null 2>&1
      kill $PID 2>/dev/null; echo "$H resample stopped after a stall at $n"; break
    fi
  done
  grep -a "resample:" "$LOG" | head -1
  # a crashed resample must not pass silently (GLM 5.4 round 1: the thinking-on resample did not
  # run and the round went on without it)
  if grep -aq "Traceback" "$LOG" && ! grep -aq "^resample: {" "$LOG"; then
    echo "resample of $1 failed: $(grep -a 'Error' "$LOG" | tail -1 | cut -c1-200)"; return 1
  fi
  $M run --detach -e MODAL_ENV_NAME train/task_requests.py --name $NAME --model "$MODEL" --step grade \
    > "$L/$H-grade.log" 2>&1; grep -a "^grade:" "$L/$H-grade.log"
}

echo "$(stamp) step 3: first pairs, task resample, pairs"
for H in off on; do pairs $H "$L/$H-pairs-first.log" || exit 1; done
resample off & R1=$!
resample on & R2=$!
wait $R1; S1=$?; wait $R2; S2=$?
[ $S1 = 0 ] && [ $S2 = 0 ] || { echo "task resample failed; stopping before the pairs"; exit 1; }
for H in off on; do pairs $H "$L/$H-pairs.log" || exit 1; done

echo "$(stamp) step 4: merged pairs"
$M run -e MODAL_ENV_NAME -m glm53.run::v2th_merge --prefix "$P" --line $CODELINE ${FIX:+--variant $FIX} > "$L/${P}merge.log" 2>&1
tail -3 "$L/${P}merge.log" | cut -c1-2000
exists $D/${P}think${FIX:+-$FIX}/dpo.jsonl || { echo "merge failed: not training"; exit 1; }
echo "$(stamp) data done; train with: bash glm53/train.sh v2th think"
