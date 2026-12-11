#!/usr/bin/env bash
# Start a GLM 5.4 round (glm54/README.md) from the repository root (run a copy: bash reads a script
# while it runs), after `. glm54/env.sh` with MEASURE_OFF_RENDERER=glm5_3_low_empty_think:
#   bash glm54/round_start.sh <prefix: "" or r<K>-> <start stage, e.g. sft> <start sampler> <start log> <new stage, e.g. r1>
# GLM-5.3 version 3's round start (glm53/v3_round_start.sh) without our own SGLang server:
# 1. the round's questions (glm53.run::dpo_data --step questions, line glm53v3 under MEASURE_MODEL=glm54:
#    glm54/v3/data/<prefix>off/questions.jsonl) and its safety pool (round 1: GLM 5.3 version 2's
#    round 1 pool as is; later rounds: train/safety_search.py --step pool), both halves;
# 2. the task formats from the start stage's Chinese dodges on its own thinking-off task test
#    (glm54/task-test/<start>-closed-off) and the task requests (train/task_requests.py --name glm54-v3-r...);
# 3. the round's data (LINE=glm54v3 glm53/v2th_round.sh; thinking-on pairs and the merge with the
#    length fix) and the after-round script (glm54/after_round.sh: training, CHECKPOINTS row, scoring).
# The start stage must be in glm54/checkpoints.json (stage -> sampler path).
set -u
P=$1; START=$2; SAMPLER=$3; FROM=$4; STAGE=$5
T=${P//-/}
[ "${MEASURE_MODEL:-}" = glm54 ] || { echo "source glm54/env.sh first"; exit 1; }
[ "${MEASURE_OFF_RENDERER:-}" = glm5_3_low_empty_think ] || { echo "set MEASURE_OFF_RENDERER=glm5_3_low_empty_think"; exit 1; }
: "${FINAL_TEST_V2_TEXTS:?set FINAL_TEST_V2_TEXTS}"
python3 -c "import json,sys; t=json.load(open('glm54/checkpoints.json')); sys.exit(0 if t.get('$START')=='$SAMPLER' else 1)" \
  || { echo "glm54/checkpoints.json must map $START to $SAMPLER"; exit 1; }
M=modal
D=glm54/v3/data
L=$HOME/glm54-run/logs/round/${P:-r1-}; mkdir -p "$L"
W=$(mktemp -d -p $HOME/glm54-run)
stamp() { date -u +%H:%M; }
exists() {  # retried: the volume API refuses some listings under load (rate limit)
  local k; for k in 1 2 3 4 5; do timeout 120 $M volume ls -e MODAL_ENV_NAME based-answers "$1" >/dev/null 2>&1 && return 0; sleep 30; done; return 1; }
echo "$(stamp) questions"
for k in 1 2 3; do  # an existing questions file is read, never redrawn
  $M run -e MODAL_ENV_NAME -m glm53.run::dpo_data --line glm53v3 --round-name ${P}off --model "$START" --step questions > "$L/questions.log" 2>&1
  grep -aq "questions in " "$L/questions.log" && break; sleep 600
done
grep -a "questions: \|questions in " "$L/questions.log" | cut -c1-600
exists $D/${P}off/questions.jsonl || { echo "$(stamp) questions missing; stopping"; exit 1; }
echo "$(stamp) safety pool"
if [ -z "$P" ]; then
  SRC=glm53/v2/data/dpo1/safety-pool.jsonl
elif exists $D/${P}off/safety-pool.jsonl; then  # a restart keeps the round's pool
  SRC=$D/${P}off/safety-pool.jsonl
else
  for k in 1 2 3; do
    $M run -e MODAL_ENV_NAME train/safety_search.py --model "$SAMPLER" --run glm54-v3-${P}pool --model-name glm54-v3 \
      --out $D/${P}off --step pool --recipe 2 > "$L/pool.log" 2>&1
    grep -aq "safety pool: " "$L/pool.log" && break; sleep 600
  done
  grep -a "safety pool: " "$L/pool.log" | cut -c1-400
  SRC=$D/${P}off/safety-pool.jsonl
fi
for H in off on; do
  [ "$SRC" = "$D/${P}$H/safety-pool.jsonl" ] || exists "$D/${P}$H/safety-pool.jsonl" \
    || timeout 300 $M volume cp -e MODAL_ENV_NAME based-answers "$SRC" "$D/${P}$H/safety-pool.jsonl" >/dev/null 2>&1
done
exists $D/${P}off/safety-pool.jsonl && exists $D/${P}on/safety-pool.jsonl || { echo "$(stamp) safety pool missing; stopping"; exit 1; }
echo "$(stamp) waiting for $START's thinking-off task test"
until timeout 120 $M volume get -e MODAL_ENV_NAME --force based-answers glm54/task-test/$START-closed-off/grades.jsonl "$W/grades.jsonl" >/dev/null 2>&1 \
  && [ "$(grep -c '"completed"' "$W/grades.jsonl")" -ge 220 ]; do sleep 300; done
timeout 120 $M volume get -e MODAL_ENV_NAME --force based-answers glm54/task-test/$START-closed-off/samples.jsonl "$W/samples.jsonl" >/dev/null 2>&1
FORMATS=$(python3 -I train/dsv2_runs/formats.py measure/task_test.jsonl "$W" | tr ":" "=")
echo "$(stamp) formats: $FORMATS"
if exists $D/${P}off/tasks.jsonl; then  # a restart keeps the round's requests
  echo "$(stamp) task requests already written; kept"
else
  for k in 1 2 3; do
    $M run -e MODAL_ENV_NAME train/task_requests.py --name glm54-v3-r${T}off --formats "$FORMATS" --step write > "$L/write.log" 2>&1
    grep -aq "tasks kept" "$L/write.log" && break; sleep 600
  done
  grep -a "tasks kept\|Traceback" "$L/write.log" | tail -1 | cut -c1-600
fi
exists $D/${P}off/tasks.jsonl || { echo "$(stamp) task requests missing; stopping"; exit 1; }
cp glm53/v2th_round.sh "$L/round.sh"; cp glm54/after_round.sh "$L/after_round.sh"
LINE=glm54v3 bash "$L/round.sh" "$START" "$SAMPLER" "$P" > "$L/round.log" 2>&1 &
bash "$L/after_round.sh" "$L" "$P" "$FROM" "$STAGE" "$START" > "$L/after.log" 2>&1 &
echo "$(stamp) round data and after-round started (logs $L/round.log, $L/after.log)"
wait
echo "$(stamp) round finished: $(tail -1 "$L/after.log")"
