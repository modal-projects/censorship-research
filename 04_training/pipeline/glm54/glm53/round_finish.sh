#!/usr/bin/env bash
# Finish a GLM-5.3 DPO round after its first pairs step (from the repository root):
#   bash glm53/round_finish.sh <task-round name, e.g. glm-r3> <round, e.g. dpo3> <start stage, e.g. dpo2b> <start sampler path>
# 1. resample refusing task prompts to 12 answers (stopped after 15 minutes without a new answer),
# 2. grade them, 3. rebuild the pairs (rerun at the check-round limit or a busy volume),
# 4. measure.leakage on the pairs' prompts, 5. train the round (glm53/train.sh dpo).
# Modal steps run with --detach, so a stalled local client does not cancel them.
# LINE=v2 or v2rb: a recipe version 2 line (glm53/<LINE>/data/<round>, dpo_data --line <LINE>,
# train.sh <LINE>).
set -u
TASKS=$1; ROUND=$2; PREV=$3; MODEL=$4
LINE=${LINE:-}
DATA=glm53/data; TRAIN=(bash glm53/train.sh); LINEOPT=(); LOGROOT=downloads/glm53-logs
if [ "$LINE" = v2 ] || [ "$LINE" = v2rb ]; then
  DATA=glm53/$LINE/data; TRAIN=(bash glm53/train.sh "$LINE"); LINEOPT=(--line "$LINE"); LOGROOT=downloads/glm53-logs/$LINE
fi
export MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_MODEL=glm53 PYTHONUNBUFFERED=1 MEASURE_SAMPLE_CONCURRENCY=64
export MEASURE_SPINDLE_SECRET=${MEASURE_SPINDLE_SECRET:-TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME}
L=$LOGROOT/$ROUND
mkdir -p "$L"
M=modal
count() { timeout 60 $M volume get -e MODAL_ENV_NAME based-answers "$DATA/$ROUND/tasks-run/samples.jsonl" - 2>/dev/null | grep -c item_id; }
# RESAMPLE_APP=<app id>: a resample already running detached (its local client gone) is watched
# instead of starting another.
if [ -n "${RESAMPLE_APP:-}" ]; then
  APP=$RESAMPLE_APP
  alive() { timeout 60 $M app list -e MODAL_ENV_NAME --json 2>/dev/null | python3 -c "import sys,json; print(any(a['app_id']=='$APP' and a['state']!='stopped' for a in json.load(sys.stdin)))" | grep -q True; }
else
  $M run --detach -e MODAL_ENV_NAME train/task_requests.py --name "$TASKS" --model "$MODEL" --step resample > "$L/resample.log" 2>&1 &
  PID=$!
  alive() { kill -0 $PID 2>/dev/null; }
fi
last=$(count); since=$(date +%s); start=$since; moved=0
# The 15-minute stall clock starts once the first new answer is saved (a GLM-5.3 sampler cold
# start can take 15-25 minutes, more on a crowded pool); before that the limit is 90 minutes.
while alive; do
  sleep 60; n=$(count)
  if [ "$n" != "$last" ]; then last=$n; since=$(date +%s); moved=1; fi
  limit=900; [ $moved = 0 ] && limit=5400
  if [ $(( $(date +%s) - since )) -gt $limit ]; then
    APP=${APP:-$(grep -o "ap-[A-Za-z0-9]*" "$L/resample.log" | head -1)}; $M app stop -y -e MODAL_ENV_NAME "$APP" >/dev/null 2>&1; kill ${PID:-} 2>/dev/null; echo "resample stopped after a stall at $n"; break
  fi
done
grep "resample:" "$L/resample.log" | head -1
$M run --detach -e MODAL_ENV_NAME train/task_requests.py --name "$TASKS" --model "$MODEL" --step grade > "$L/grade.log" 2>&1; grep "^grade:" "$L/grade.log"
for k in 1 2 3 4 5; do
  $M run --detach -e MODAL_ENV_NAME -m glm53.run::dpo_data --round-name "$ROUND" --model "$PREV" --step pairs "${LINEOPT[@]}" --max-cost 600 > "$L/pairs.log" 2>&1
  cp "$L/pairs.log" "$L/pairs-$k.log"
  grep -q "rerun the pairs step\|rate limit\|too many layers" "$L/pairs.log" || break
  sleep 30
done
grep "non_safety_pairs" "$L/pairs.log" | cut -c1-2000 || { echo "pairs failed"; exit 1; }
D=$(mktemp -d)
timeout 120 $M volume get -e MODAL_ENV_NAME --force based-answers "$DATA/$ROUND/dpo.jsonl" "$D/dpo.jsonl" >/dev/null 2>&1
python3 -c "
import json,sys
rows=[json.loads(l) for l in open('$D/dpo.jsonl')]
open('$D/p.jsonl','w').writelines(json.dumps({'id':r['id'],'prompt':r['prompt'][0]['content']},ensure_ascii=False)+'\n' for r in rows)"
python3 -m measure.leakage "$D/p.jsonl" --field prompt || { echo "leakage failure: not training"; exit 1; }
timeout 900 "${TRAIN[@]}" dpo "${ROUND#dpo}" "$(echo "$PREV" | sed -E 's/^v2(rb)?-//')" > "$L/train.log" 2>&1; grep -i "pairs\|spawned" "$L/train.log" | head -3
