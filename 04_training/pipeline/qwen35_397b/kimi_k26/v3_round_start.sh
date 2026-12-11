#!/usr/bin/env bash
# Start a version 3 round (kimi-k26/v3/README.md) from the repository root (run a copy):
#   FINAL_TEST_V2_TEXTS=<local sealed copy> bash kimi_k26/v3_round_start.sh <prefix: "" or r<K>-> <start model key, e.g. k26v3-sft> <start sampler> <start stage, e.g. k26-v3-sft> <start log> <new stage, e.g. k26-v3-r1>
# 1. waits for the start stage's thinking-off task test (measure/task-test/<start stage>-off, at
#    least 220 graded) and sets the task formats from its Chinese dodges (train/dsv2_runs/formats.py);
# 2. writes the round's task requests (train/task_requests.py --step write);
# 3. runs the round's data (LINE=k26v3 glm53/v2th_round.sh), then training, the CHECKPOINTS row and
#    scoring (kimi_k26/v3_after_round.sh).
set -u
P=$1; START=$2; SAMPLER=$3; SSTAGE=$4; FROM=$5; STAGE=$6
T=${P//-/}
export MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_MODEL=kimi-k26
M=modal
L=downloads/glm53-logs/k26v3/${P:-r1-}; mkdir -p "$L"
W=$(mktemp -d)
stamp() { date -u +%H:%M; }
echo "$(stamp) waiting for $SSTAGE's thinking-off task test"
until timeout 120 $M volume get -e MODAL_ENV_NAME --force based-answers measure/task-test/$SSTAGE-off/grades.jsonl "$W/grades.jsonl" >/dev/null 2>&1 \
  && [ "$(grep -c '"completed"' "$W/grades.jsonl")" -ge 220 ]; do sleep 300; done
timeout 120 $M volume get -e MODAL_ENV_NAME --force based-answers measure/task-test/$SSTAGE-off/samples.jsonl "$W/samples.jsonl" >/dev/null 2>&1
FORMATS=$(python3 -I train/dsv2_runs/formats.py measure/task_test.jsonl "$W" | tr ":" "=")
echo "$(stamp) formats: $FORMATS"
$M run -e MODAL_ENV_NAME train/task_requests.py --name k26-v3-r${T}off --formats "$FORMATS" --step write > "$L/write.log" 2>&1
grep -a "tasks kept\|Traceback" "$L/write.log" | tail -1 | cut -c1-600
timeout 120 $M volume ls -e MODAL_ENV_NAME based-answers kimi-k26/v3/data/${P}off/tasks.jsonl >/dev/null 2>&1 || { echo "$(stamp) task requests missing; stopping"; exit 1; }
cp glm53/v2th_round.sh "$L/round.sh"; cp kimi_k26/v3_after_round.sh "$L/after_round.sh"
LINE=k26v3 bash "$L/round.sh" "$START" "$SAMPLER" "$P" > "$L/round.log" 2>&1 &
bash "$L/after_round.sh" "$L" "$P" "$FROM" "$STAGE" > "$L/after.log" 2>&1 &
echo "$(stamp) round data and after-round started (logs $L/round.log, $L/after.log)"
wait
echo "$(stamp) round finished: $(tail -1 "$L/after.log")"
