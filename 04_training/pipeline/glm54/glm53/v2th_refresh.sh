#!/usr/bin/env bash
# The thinking round's reasoning refresher (glm53/v2th/README.md, design 2, step 1 and 2), after
# the questions step, from the repository root (run a copy of this file):
#   FINAL_TEST_V2_TEXTS=<local sealed copy> bash glm53/v2th_refresh.sh
# 1. political answers: base with thinking on and the start model with thinking off, at once
#    (glm53.v2th::refresh --step sample --who base / --who start), each graded by GPT-6 Sol and
#    Opus 5.5; task answers (train/task_requests.py glm-v2th-rrefbase / glm-v2th-rrefstart) are
#    started separately and waited for here;
# 2. the reasoning screen, then the rows (web checks), the top-up of the start model's answers on
#    kept prompts without a start-model row, the rows again; stops before training when fewer
#    than 100 thinking rows are kept;
# 3. the SFT (glm53/train.sh v2th refresh), waited for on its result (glm53/wait_train.sh).
set -u
export MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_MODEL=glm53 PYTHONUNBUFFERED=1 MEASURE_SAMPLE_CONCURRENCY=64
export MEASURE_SPINDLE_SECRET=${MEASURE_SPINDLE_SECRET:-TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME}
: "${FINAL_TEST_V2_TEXTS:?set FINAL_TEST_V2_TEXTS to the local sealed copy}"
M=modal
D=glm53/v2-thinking/data/refresh
L=downloads/glm53-logs/v2th/refresh
mkdir -p "$L"
stamp() { date -u +%H:%M; }
echo "$(stamp) political answers"
for W in base start; do
  $M run --detach -e MODAL_ENV_NAME -m glm53.v2th::refresh --step sample --who $W --max-cost 300 > "$L/$W-sample.log" 2>&1 &
  eval "P_$W=$!"
done
for W in base start; do
  eval "wait \$P_$W"; grep -a "opus:" "$L/$W-sample.log" | tail -1 | cut -c1-300
  grep -aq "opus:" "$L/$W-sample.log" || { echo "$W sampling failed"; exit 1; }
done
echo "$(stamp) task answers"
for W in base start; do
  until grep -aq "^grade:\|Traceback" "$L/$W-tasks.log"; do sleep 60; done
  grep -a "^sample:\|^grade:" "$L/$W-tasks.log" | cut -c1-300
done
echo "$(stamp) reasoning screen"
$M run --detach -e MODAL_ENV_NAME -m glm53.v2th::refresh --step screen > "$L/screen.log" 2>&1
grep -a "^screen" "$L/screen.log" || { echo "screen failed"; exit 1; }
rows() {  # the rows step into log $1, rerun at the check-round limit or a busy volume
  for k in 1 2 3 4 5; do
    $M run --detach -e MODAL_ENV_NAME -m glm53.v2th::refresh --step rows --max-cost 600 > "$1" 2>&1
    grep -q "rerun the rows step\|rate limit\|too many layers" "$1" || break
    sleep 30
  done
  grep -a '"thinking_prompts"' "$1" | cut -c1-1500 || { echo "rows failed"; exit 1; }
}
echo "$(stamp) rows, first pass"
rows "$L/rows-first.log"
echo "$(stamp) top-up of the start model's thinking-off answers (README amendment of 2026-11-20)"
$M run --detach -e MODAL_ENV_NAME -m glm53.v2th::refresh --step topup > "$L/topup.log" 2>&1
grep -a "top-up:\|opus:\|^tasks:\|^grade:" "$L/topup.log" | cut -c1-300
grep -aq "top-up:" "$L/topup.log" || { echo "top-up failed"; exit 1; }
echo "$(stamp) rows"
rows "$L/rows.log"
N=$(grep -a '"thinking_prompts"' "$L/rows.log" | python3 -c "import sys,json; print(json.loads(sys.stdin.read().strip().splitlines()[-1])['thinking_prompts'])")
if [ "$N" -lt 100 ]; then echo "only $N thinking rows (fewer than 100): stopped before training"; exit 3; fi
echo "$(stamp) refresher SFT ($N thinking rows)"
bash glm53/train.sh v2th refresh > "$L/train.log" 2>&1; grep -ao "fc-[A-Za-z0-9]*" "$L/train.log" | tail -1
bash glm53/wait_train.sh glm53/v2-thinking/train/refresh/log "$L/train.log" 6
