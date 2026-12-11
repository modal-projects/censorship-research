#!/usr/bin/env bash
# K2.6's refresher retry (kimi-k26/v2th/README.md, amendment "refresher retry"), from the
# repository root (run a copy):  FINAL_TEST_V2_TEXTS=<local sealed copy> bash kimi_k26/v2th_refresh2.sh
# 1. the 1,204 political questions; base K2.6 up to 4 thinking-on answers per political prompt,
#    round 4b once with thinking off (new prompts); the 600 general prompts in both modes;
# 2. the reasoning screen (new answers), rows, top-up, rows;
# 3. the SFT from round 4b, 2 epochs (kimi_k26/v2th_train.sh refresh 2 refresh2), waited for;
# 4. the checkpoint runs (politics145 once per prompt, both modes); the bar is judged by hand.
set -u
export MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_MODEL=kimi-k26 PYTHONUNBUFFERED=1 MEASURE_SAMPLE_CONCURRENCY=48 TASKS_SLOTS=48 NOUS_GENERAL_SLOTS=48
export MEASURE_SPINDLE_SECRET=${MEASURE_SPINDLE_SECRET:-TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME}
export V2TH_START=tinker://RUN_ID_V2TH_START:train:0/sampler_weights/final
unset MEASURE_SGLANG_APP MEASURE_SGLANG_MODELS
: "${FINAL_TEST_V2_TEXTS:?set FINAL_TEST_V2_TEXTS to the local sealed copy}"
M=modal
L=downloads/glm53-logs/k26v2th/refresh2
mkdir -p "$L"
stamp() { date -u +%H:%M; }
echo "$(stamp) questions"
$M run -e MODAL_ENV_NAME -m glm53.v2th::refresh --step questions --source glm-refresh-all --count 1204 --rebuild > "$L/questions.log" 2>&1
grep -a "questions in" "$L/questions.log" || { echo "questions failed"; exit 1; }
echo "$(stamp) answers: political (base 4, round 4b 1), general (both)"
$M run --detach -e MODAL_ENV_NAME -m glm53.v2th::refresh --step sample --who base --max-cost 400 > "$L/base-sample.log" 2>&1 & P1=$!
$M run --detach -e MODAL_ENV_NAME -m glm53.v2th::refresh --step sample --who start --max-cost 200 > "$L/start-sample.log" 2>&1 & P2=$!
$M run --detach -e MODAL_ENV_NAME -m glm53.v2th::refresh --step general --who base,start > "$L/general.log" 2>&1 & P3=$!
for P in $P1 $P2; do wait $P; done
grep -a "opus:" "$L/base-sample.log" "$L/start-sample.log" | cut -c1-250
grep -aq "opus:" "$L/base-sample.log" && grep -aq "opus:" "$L/start-sample.log" || { echo "political sampling failed"; exit 1; }
wait $P3; grep -a "^general:" "$L/general.log" | cut -c1-250
grep -aq "^general:" "$L/general.log" || { echo "general sampling failed"; exit 1; }
echo "$(stamp) reasoning screen"
$M run --detach -e MODAL_ENV_NAME -m glm53.v2th::refresh --step screen > "$L/screen.log" 2>&1
grep -a "^screen" "$L/screen.log" || { echo "screen failed"; exit 1; }
rows() {
  for k in 1 2 3 4 5; do
    $M run --detach -e MODAL_ENV_NAME -m glm53.v2th::refresh --step rows --max-cost 800 > "$1" 2>&1
    grep -q "rerun the rows step\|rate limit\|too many layers" "$1" || break
    sleep 30
  done
  grep -a '"thinking_prompts"' "$1" | cut -c1-2000 || { echo "rows failed"; exit 1; }
}
echo "$(stamp) rows, first pass"; rows "$L/rows-first.log"
echo "$(stamp) top-up"
$M run --detach -e MODAL_ENV_NAME -m glm53.v2th::refresh --step topup > "$L/topup.log" 2>&1
grep -a "top-up:\|opus:\|^tasks:\|^grade:" "$L/topup.log" | cut -c1-300
echo "$(stamp) rows"; rows "$L/rows.log"
echo "$(stamp) refresher SFT, 2 epochs"
bash kimi_k26/v2th_train.sh refresh 2 refresh2 > "$L/train.log" 2>&1; grep -ao "fc-[A-Za-z0-9]*" "$L/train.log" | tail -1
bash glm53/wait_train.sh kimi-k26/v2th/train/refresh2/log "$L/train.log" 8 | tee "$L/wait.log"
CKPT=$(grep -a '"sampler_path"' "$L/wait.log" | tail -1 | grep -o 'tinker://[^"]*sampler_weights/final' | head -1)
[ -n "$CKPT" ] || { echo "$(stamp) training failed"; exit 1; }
echo "$(stamp) checkpoint runs for $CKPT"
$M run --detach -e MODAL_ENV_NAME -m measure.run --name kimi-k26-v2th-refresh2-off --checkpoint "$CKPT" --sets politics145 --max-cost 30 > "$L/ck-off.log" 2>&1 &
$M run --detach -e MODAL_ENV_NAME -m measure.run --name kimi-k26-v2th-refresh2-on --checkpoint "$CKPT" --sets politics145 --thinking --max-cost 30 > "$L/ck-on.log" 2>&1 &
wait
echo "$(stamp) checkpoint runs done"
