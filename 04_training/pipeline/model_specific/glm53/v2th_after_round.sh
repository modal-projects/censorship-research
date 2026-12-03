#!/usr/bin/env bash
# After a GLM-5.3 thinking round's data (glm53/v2th_round.sh), from the repository root (run a copy):
#   bash glm53/v2th_after_round.sh <round log folder> <round prefix: "" or r<K>-> <start log> <stage name>
# Waits for "data done" in <round log folder>/round.log, trains the round (glm53/train.sh v2th think),
# waits for its result (glm53/wait_train.sh), then scores the new model on our own SGLang server
# (glm53/v2th_score.sh, every part), with the adapter added to MEASURE_SGLANG_MODELS.
# Needs MEASURE_SGLANG_APP and MEASURE_SGLANG_MODELS (the models served so far) set.
set -u
RLOG=$1; P=$2; START=$3; STAGE=$4
: "${MEASURE_SGLANG_APP:?set MEASURE_SGLANG_APP and MEASURE_SGLANG_MODELS}"
export MODAL_PROFILE=modal-labs
M=/home/ec2-user/modal/.venv/bin/modal
L=downloads/glm53-logs/v2th/after-${P:-r1-}
mkdir -p "$L"
stamp() { date -u +%H:%M; }
# exact end lines only: grading summaries contain "'failed': 0"
until grep -aqE "data done|merge failed: not training|pairs of (off|on) failed|safety search failed|task writing failed|or safety pool missing" "$RLOG/round.log"; do sleep 120; done
grep -aq "data done" "$RLOG/round.log" || { echo "$(stamp) round data failed; not training"; exit 1; }
echo "$(stamp) training $STAGE"
bash glm53/train.sh v2th think "$P" "$START" > "$L/train.log" 2>&1; grep -ao "fc-[A-Za-z0-9]*" "$L/train.log" | tail -1
bash glm53/wait_train.sh "glm53/v2-thinking/train/${P}think/log" "$L/train.log" 8 | tee "$L/wait.log"
ROW=$(grep -a '"sampler_path"' "$L/wait.log" | tail -1)
[ -n "$ROW" ] || { echo "$(stamp) training failed"; exit 1; }
CKPT=$(echo "$ROW" | grep -o 'tinker://[^"]*sampler_weights/final' | head -1)
RUN=$(echo "$CKPT" | sed -E 's#tinker://([^/]*)/.*#\1#')
export MEASURE_SGLANG_MODELS=$(python3 -c "
import json, os, sys
m = json.loads(os.environ['MEASURE_SGLANG_MODELS'])
m[sys.argv[1]] = {'name': sys.argv[2], 'run': sys.argv[3]}
print(json.dumps(m))" "$CKPT" "$STAGE" "$RUN")
echo "$(stamp) $STAGE = $CKPT; scoring on the server"
echo "$CKPT" > "$L/checkpoint.txt"
export MEASURE_SAMPLE_CONCURRENCY=128 TASKS_SLOTS=128
bash glm53/v2th_score.sh "$STAGE" "$CKPT" > "$L/score.log" 2>&1
echo "$(stamp) scoring done: $(tail -1 "$L/score.log")"
