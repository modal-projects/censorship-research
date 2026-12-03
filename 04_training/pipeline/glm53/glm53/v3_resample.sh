#!/usr/bin/env bash
# GLM-5.3 version 3, README amendment of 2026-11-27 (c): the thinking-on task resample, repaired. From
# the repository root with the line's env:
#   bash glm53/v3_resample.sh <round prefix: "" or r<K>-> <half: off|on> <start sampler>
# Refusing task prompts of the half to 12 answers each (train/task_requests.py --step resample, which
# resumes), with fewer requests in flight (TASKS_SLOTS=48 for thinking on) and a stall rule longer than
# one thinking-on answer takes (no new saved answer for 4 hours before the first, 2 hours after; at most
# 10 hours in all), then the grade step. Round 3's thinking-on resample was stopped as stalled after 90
# minutes, before any answer was saved, and graded none.
set -u
P=$1; H=$2; MODEL=$3
T=${P//-/}
export MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_MODEL=glm53
[ "$H" = on ] && export TASKS_SLOTS=48
M=modal
D=glm53/v3/data; L=downloads/glm53-logs/glm53v3/${P:-r1-}
NAME=glm-v3-r${T}$H; LOG=$L/${P}$H-resample-fixed.log
count() { timeout 120 $M volume get -e MODAL_ENV_NAME based-answers "$1" - 2>/dev/null | grep -c '^{'; }
stamp() { date -u +%H:%M; }
$M run --detach -e MODAL_ENV_NAME train/task_requests.py --name $NAME --model "$MODEL" --step resample > "$LOG" 2>&1 &
PID=$!
last=$(count $D/${P}$H/tasks-run/samples.jsonl); since=$(date +%s); start=$since; moved=0
echo "$(stamp) resample of ${P}$H started at $last answers"
while kill -0 $PID 2>/dev/null; do
  sleep 120
  n=$(count $D/${P}$H/tasks-run/samples.jsonl)
  { [ -z "$n" ] || [ "$n" = 0 ]; } && continue  # a refused read says nothing
  if [ "$n" != "$last" ]; then last=$n; since=$(date +%s); moved=1; fi
  limit=7200; [ $moved = 0 ] && limit=14400
  if [ $(( $(date +%s) - since )) -gt $limit ] || [ $(( $(date +%s) - start )) -gt 36000 ]; then
    APP=$(grep -o "ap-[A-Za-z0-9]*" "$LOG" | head -1); $M app stop -y -e MODAL_ENV_NAME "$APP" >/dev/null 2>&1
    kill $PID 2>/dev/null; echo "$(stamp) ${P}$H resample stopped at $n answers"; break
  fi
done
grep -a "resample:" "$LOG" | head -1
echo "$(stamp) ${P}$H resample ended at $(count $D/${P}$H/tasks-run/samples.jsonl) answers; grading"
$M run --detach -e MODAL_ENV_NAME train/task_requests.py --name $NAME --model "$MODEL" --step grade > "$L/${P}$H-grade-fixed.log" 2>&1
grep -a "^grade:" "$L/${P}$H-grade-fixed.log"
echo "$(stamp) resample done"
