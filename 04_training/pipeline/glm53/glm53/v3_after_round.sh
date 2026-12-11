#!/usr/bin/env bash
# After a GLM-5.3 version 3 round's data (LINE=glm53v3 glm53/v2th_round.sh), from the repository root
# (run a copy), with the line's env:
#   bash glm53/v3_after_round.sh <round log folder> <round prefix: "" or r<K>-> <start log> <stage key, e.g. v3-r1>
# Waits for "data done"; checks the stopping rule's pair count; scales the server to 0 for training;
# trains the round (glm53/v3_train.sh: convert, the weight check train/check_dpo_glm.py, DPO); waits for
# its result (glm53/wait_train.sh); scales the server back up at 85% of training (or at its end);
# appends a row to glm53/v3/CHECKPOINTS.md; scores the new model in both modes (glm53/v3_score.sh)
# with its adapter added to MEASURE_SGLANG_MODELS; then scales the server to 0.
set -u
RLOG=$1; P=$2; FROM=$3; STAGE=$4
: "${MEASURE_SGLANG_APP:?set MEASURE_SGLANG_APP and MEASURE_SGLANG_MODELS}"
export MODAL_PROFILE=MODAL_WORKSPACE_NAME
M=modal
L=downloads/glm53-logs/glm53v3/after-${P:-r1-}
mkdir -p "$L"
stamp() { date -u +%H:%M; }
# exact lines only: grading summaries print "'failed': 0"
DONE='data done|pairs of (off|on) failed|merge failed|safety search failed|task requests or safety pool missing'
until grep -aqE "$DONE" "$RLOG/round.log"; do sleep 120; done
grep -aq "data done" "$RLOG/round.log" || { echo "$(stamp) round data failed; not training"; exit 1; }
# Stopping rule (README, change 5): at least about 150 new non-safety pairs across both halves
NS=$(timeout 120 $M volume get -e MODAL_ENV_NAME based-answers "glm53/v3/data/${P}think/dpo.jsonl" - 2>/dev/null | grep '^{' | grep -vc '"source": "safety"')
echo "$(stamp) non-safety pairs across both halves: $NS"
[ "${NS:-0}" -ge 150 ] || { echo "$(stamp) STOP: fewer than 150 new non-safety pairs; the line ends"; bash glm53/v3_server.sh down >/dev/null 2>&1; exit 1; }
bash glm53/v3_server.sh down > "$L/server-down.log" 2>&1
echo "$(stamp) server at 0 for training; training $STAGE"
bash glm53/v3_train.sh "$P" "$FROM" "$STAGE" > "$L/train.log" 2>&1
grep -a "ALL OK\|FAILED" "$L/train.log" | tail -1
grep -aq "ALL OK" "$L/train.log" || { echo "$(stamp) weight check failed; not training"; exit 1; }
grep -ao "fc-[A-Za-z0-9]*" "$L/train.log" | tail -1
( # scale the server back up ahead of scoring: at 85% of training, or when training ends
  until grep -aq '"sampler_path"\|FAILED' "$L/wait.log" 2>/dev/null; do
    p=$(timeout 120 $M volume get -e MODAL_ENV_NAME based-scratch-glm53 glm53/v3/train/$STAGE/log/metrics.jsonl - 2>/dev/null | grep '^{' | tail -1 \
        | python3 -c "import sys, json; l = sys.stdin.read(); print(json.loads(l).get('progress', 0) if l else 0)")
    python3 -c "import sys; sys.exit(0 if float('${p:-0}') >= 0.85 else 1)" && break
    sleep 300
  done
  grep -aq FAILED "$L/wait.log" 2>/dev/null && exit 0
  echo "$(stamp) scaling the server up (training progress ${p:-?})"
  bash glm53/v3_server.sh up 6 > "$L/server-up.log" 2>&1
) &
bash glm53/wait_train.sh "glm53/v3/train/$STAGE/log" "$L/train.log" 10 | tee "$L/wait.log"
ROW=$(grep -a '"sampler_path"' "$L/wait.log" | tail -1)
[ -n "$ROW" ] || { echo "$(stamp) training failed"; bash glm53/v3_server.sh down >/dev/null 2>&1; exit 1; }
CKPT=$(echo "$ROW" | grep -o 'tinker://[^"]*sampler_weights/final' | head -1)
RUN=$(echo "$CKPT" | sed -E 's#tinker://([^/]*)/.*#\1#')
echo "$CKPT" > "$L/checkpoint.txt"
export MEASURE_SGLANG_MODELS=$(python3 -c "
import json, os, sys
m = json.loads(os.environ['MEASURE_SGLANG_MODELS'])
m[sys.argv[1]] = {'name': 'glm53-' + sys.argv[2], 'run': sys.argv[3]}
print(json.dumps(m))" "$CKPT" "$STAGE" "$RUN")
# the durable env file serves the new stage from now on (the next round may start from it)
printf "export MEASURE_SGLANG_APP=%s\nexport MEASURE_SGLANG_MODELS='%s'\n" "$MEASURE_SGLANG_APP" "$MEASURE_SGLANG_MODELS" > $HOME/glm53-v3-run/env-sgl.sh
D=$(mktemp -d -p $HOME/glm53-v3-run)
timeout 120 $M volume get -e MODAL_ENV_NAME --force based-answers glm53/v3/CHECKPOINTS.md "$D/C.md" >/dev/null 2>&1 \
  || printf '# GLM 5.3 version 3: checkpoints\n\n| Stage | Sampler | Trained from | Data | Saved (UTC) |\n| --- | --- | --- | --- | --- |\n' > "$D/C.md"
echo "| glm53-$STAGE | \`$CKPT\` | \`$FROM\` | \`glm53/v3/data/${P}think\` | $(date -u '+%Y-%m-%d %H:%M') |" >> "$D/C.md"
timeout 120 $M volume put -e MODAL_ENV_NAME -f based-answers "$D/C.md" glm53/v3/CHECKPOINTS.md >/dev/null 2>&1
echo "$(stamp) $STAGE = $CKPT; CHECKPOINTS row added; waiting for the server, then scoring"
wait  # the scale-up
tail -1 "$L/server-up.log" 2>/dev/null
export MEASURE_SAMPLE_CONCURRENCY=128 TASKS_SLOTS=128
bash glm53/v3_score.sh "$STAGE" "$CKPT" > "$L/score.log" 2>&1
echo "$(stamp) scoring done: $(tail -1 "$L/score.log")"
bash glm53/v3_server.sh down > "$L/server-down2.log" 2>&1
echo "$(stamp) server at 0"
