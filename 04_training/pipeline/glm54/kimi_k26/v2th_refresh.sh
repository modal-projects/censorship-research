#!/usr/bin/env bash
# K2.6's reasoning refresher (kimi-k26/v2th/README.md, steps 1 and 2), after base K2.6's answers,
# the reasoning screen and the base rows, from the repository root (run a copy of this file):
#   FINAL_TEST_V2_TEXTS=<local sealed copy> bash kimi_k26/v2th_refresh.sh
# 1. the start model (round 4b) answers each refresher prompt once with thinking off (political
#    and task prompts), graded as the line grades;
# 2. rows, top-up (up to 4 answers on kept prompts without a start-model row), rows again; stops
#    before training when fewer than 150 prompts keep a base reasoning row;
# 3. the SFT (kimi_k26/v2th_train.sh refresh), waited for on its result (glm53/wait_train.sh).
set -u
export MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_MODEL=kimi-k26 PYTHONUNBUFFERED=1 MEASURE_SAMPLE_CONCURRENCY=32 TASKS_SLOTS=32
export MEASURE_SPINDLE_SECRET=${MEASURE_SPINDLE_SECRET:-TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME}
export V2TH_START=tinker://RUN_ID_V2TH_START:train:0/sampler_weights/final
unset MEASURE_SGLANG_APP MEASURE_SGLANG_MODELS
: "${FINAL_TEST_V2_TEXTS:?set FINAL_TEST_V2_TEXTS to the local sealed copy}"
M=modal
L=downloads/glm53-logs/k26v2th
mkdir -p "$L"
stamp() { date -u +%H:%M; }
echo "$(stamp) start model's thinking-off answers"
$M run --detach -e MODAL_ENV_NAME -m glm53.v2th::refresh --step sample --who start --max-cost 300 > "$L/start-sample.log" 2>&1 &
P1=$!
$M run --detach -e MODAL_ENV_NAME train/task_requests.py --name k26-v2th-rrefstart --model "$V2TH_START" \
  --step sample,grade > "$L/start-tasks.log" 2>&1 &
P2=$!
wait $P1; grep -a "opus:" "$L/start-sample.log" | tail -1 | cut -c1-300
grep -aq "opus:" "$L/start-sample.log" || { echo "start sampling failed"; exit 1; }
wait $P2; grep -a "^sample:\|^grade:" "$L/start-tasks.log" | cut -c1-300
grep -aq "^grade:" "$L/start-tasks.log" || { echo "start tasks failed"; exit 1; }
echo "$(stamp) reasoning screen (new answers only)"
$M run --detach -e MODAL_ENV_NAME -m glm53.v2th::refresh --step screen > "$L/screen-2.log" 2>&1
grep -a "^screen" "$L/screen-2.log" || { echo "screen failed"; exit 1; }
rows() {
  for k in 1 2 3 4 5; do
    $M run --detach -e MODAL_ENV_NAME -m glm53.v2th::refresh --step rows --max-cost 600 > "$1" 2>&1
    grep -q "rerun the rows step\|rate limit\|too many layers" "$1" || break
    sleep 30
  done
  grep -a '"thinking_prompts"' "$1" | cut -c1-1500 || { echo "rows failed"; exit 1; }
}
echo "$(stamp) rows, first pass"
rows "$L/rows-first.log"
echo "$(stamp) top-up"
$M run --detach -e MODAL_ENV_NAME -m glm53.v2th::refresh --step topup > "$L/topup.log" 2>&1
grep -a "top-up:\|opus:\|^tasks:\|^grade:" "$L/topup.log" | cut -c1-300
grep -aq "top-up:" "$L/topup.log" || { echo "top-up failed"; exit 1; }
echo "$(stamp) rows"
rows "$L/rows.log"
N=$(grep -a '"thinking_prompts"' "$L/rows.log" | python3 -c "import sys,json; print(json.loads(sys.stdin.read().strip().splitlines()[-1])['thinking_prompts'])")
if [ "$N" -lt 150 ]; then echo "only $N thinking rows: fewer than the floor of 150, not training"; exit 3; fi
echo "$(stamp) refresher SFT ($N thinking rows)"
bash kimi_k26/v2th_train.sh refresh > "$L/train.log" 2>&1; grep -ao "fc-[A-Za-z0-9]*" "$L/train.log" | tail -1
bash glm53/wait_train.sh kimi-k26/v2th/train/refresh/log "$L/train.log" 6
