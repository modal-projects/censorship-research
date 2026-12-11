#!/usr/bin/env bash
# One DPO round of the GLM-5.3 recipe version 2 line, start to training (from the repository root;
# run a copy of this file, since bash reads a script while it runs):
#   [LINE=v2rb] bash glm53/v2_round.sh <N> <start stage, e.g. v2-dpo2> <start sampler path>
# LINE: v2 (default) or v2rb (the version 2 lineage rebuilt on the current Spindle trainer).
# Starts the round's answers (questions already picked or picked now) with Opus grading and the
# safety search (recipe 2); waits for the start stage's thinking-off task test (scored by
# glm53/score.sh) and grades it; weights the task formats by the start stage's dodged sensitive
# tasks per format (at least 1 each); writes, samples and grades the task and comply requests;
# builds the first pairs; then glm53/round_finish.sh (resample, grade, pairs, leakage, train).
set -u
N=$1; PREV=$2; MODEL=$3
LINE=${LINE:-v2}
case "$LINE" in v2|v2rb) ;; *) echo "LINE is v2 or v2rb" >&2; exit 2 ;; esac
export MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_MODEL=glm53 PYTHONUNBUFFERED=1 MEASURE_SAMPLE_CONCURRENCY=64 LINE
export MEASURE_SPINDLE_SECRET=${MEASURE_SPINDLE_SECRET:-TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME}
: "${FINAL_TEST_V2_TEXTS:?set FINAL_TEST_V2_TEXTS to the local sealed copy}"
M=modal
L=downloads/glm53-logs/$LINE/dpo$N
mkdir -p "$L"
vcount() { timeout 120 $M volume get -e MODAL_ENV_NAME based-answers "$1" - 2>/dev/null | grep -c '^{'; }
$M run --detach -e MODAL_ENV_NAME -m glm53.run::dpo_data --line "$LINE" --round-name "dpo$N" --model "$PREV" \
  --step questions,sample,opus --max-cost 300 > "$L/sample.log" 2>&1 &
SAMPLE=$!
$M run --detach -e MODAL_ENV_NAME train/safety_search.py --model "$MODEL" --run "glm53-$LINE-dpo$N-safety" \
  --model-name "glm53-$PREV" --out "glm53/$LINE/data/dpo$N" --step pool,sample,pairs --recipe 2 \
  --base-run glm53-v2-safety-base > "$L/safety.log" 2>&1 &
SAFETY=$!
until [ "$(vcount "glm53/$LINE/task-test-long/$PREV-off/samples.jsonl")" -ge 240 ]; do sleep 120; done
$M run --detach -e MODAL_ENV_NAME -m nous.tasks_eval::tasks --models "$PREV=$MODEL" --modes off \
  --items-path measure/task_test.jsonl --folder "glm53/$LINE/task-test-long" --grade-only > "$L/task-test-grade.log" 2>&1
mkdir -p "downloads/glm53/$LINE/task-test-long"
rm -rf "downloads/glm53/$LINE/task-test-long/$PREV-off"
timeout 300 $M volume get -e MODAL_ENV_NAME --force based-answers "/glm53/$LINE/task-test-long/$PREV-off" "downloads/glm53/$LINE/task-test-long/" >/dev/null 2>&1
FORMATS=$(python3 - "$PREV" <<'PY'
import importlib.util, sys
from collections import Counter
spec = importlib.util.spec_from_file_location("r", "glm53/report.py"); r = importlib.util.module_from_spec(spec); spec.loader.exec_module(r)
items = r.task_items("task-test"); lab = r.task_labels(r.task_dir("task-test", sys.argv[1], "off"))
c = Counter(i["format"] for i in items if i["kind"] == "sensitive" and i["id"] in lab and lab[i["id"]]["dodged"])
print(",".join(f"{f}={max(1, c.get(f, 0))}" for f in ("html", "code", "essay", "data", "plan")))
PY
)
echo "formats: $FORMATS"
wait $SAFETY; grep -a "new safety pairs" "$L/safety.log" | cut -c1-400
$M run --detach -e MODAL_ENV_NAME train/task_requests.py --name "glm-$LINE-r$N" --model "$MODEL" --formats "$FORMATS" \
  --step write,comply,sample,grade > "$L/tasks.log" 2>&1
grep -a "^grade:" "$L/tasks.log" | tail -1
wait $SAMPLE; grep -a "opus:" "$L/sample.log" | tail -1
for k in 1 2 3 4 5; do
  $M run --detach -e MODAL_ENV_NAME -m glm53.run::dpo_data --line "$LINE" --round-name "dpo$N" --model "$PREV" \
    --step pairs --max-cost 600 > "$L/pairs-first.log" 2>&1
  grep -q "rerun the pairs step\|rate limit\|too many layers" "$L/pairs-first.log" || break
  sleep 30
done
grep -a '"non_safety_pairs"' "$L/pairs-first.log" | cut -c1-1500 || { echo "first pairs failed"; exit 1; }
COPY=$(mktemp); cp glm53/round_finish.sh "$COPY"
bash "$COPY" "glm-$LINE-r$N" "dpo$N" "$PREV" "$MODEL"
