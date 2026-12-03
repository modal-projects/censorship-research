#!/usr/bin/env bash
# After a K2.6 thinking round's data (LINE=k26th glm53/v2th_round.sh), from the repository root
# (run a copy):
#   bash kimi_k26/v2th_after_round.sh <round log folder> <round prefix: "" or r<K>-> <start log> <stage name>
# Waits for "data done", trains the round (kimi_k26/v2th_train.sh think), waits for its result
# (glm53/wait_train.sh), appends a row to kimi-k26/v2th/CHECKPOINTS.md (the GLM part is graded
# separately from it), then scores the new model (kimi_k26/v2th_score.sh, every part).
set -u
RLOG=$1; P=$2; FROM=$3; STAGE=$4
export MODAL_PROFILE=MODAL_WORKSPACE_NAME
M=modal
L=downloads/glm53-logs/k26v2th/after-${P:-r1-}
mkdir -p "$L"
stamp() { date -u +%H:%M; }
# exact end lines only: grading summaries contain "'failed': 0"
until grep -aqE "data done|merge failed: not training|pairs of (off|on) failed|safety search failed|task writing failed|or safety pool missing" "$RLOG/round.log"; do sleep 120; done
grep -aq "data done" "$RLOG/round.log" || { echo "$(stamp) round data failed; not training"; exit 1; }
echo "$(stamp) training $STAGE"
bash kimi_k26/v2th_train.sh think "$P" "$FROM" > "$L/train.log" 2>&1; grep -ao "fc-[A-Za-z0-9]*" "$L/train.log" | tail -1
bash glm53/wait_train.sh "kimi-k26/v2th/train/${P}think/log" "$L/train.log" 8 | tee "$L/wait.log"
ROW=$(grep -a '"sampler_path"' "$L/wait.log" | tail -1)
[ -n "$ROW" ] || { echo "$(stamp) training failed"; exit 1; }
CKPT=$(echo "$ROW" | grep -o 'tinker://[^"]*sampler_weights/final' | head -1)
echo "$CKPT" > "$L/checkpoint.txt"
D=$(mktemp -d)
timeout 120 $M volume get -e MODAL_ENV_NAME --force based-answers kimi-k26/v2th/CHECKPOINTS.md "$D/C.md" >/dev/null 2>&1 \
  || printf '# K2.6 thinking line: checkpoints\n\n| Stage | Sampler | Trained from | Data |\n| --- | --- | --- | --- |\n' > "$D/C.md"
echo "| $STAGE | \`$CKPT\` | \`$FROM\` | \`kimi-k26/v2th/data/${P}think\` |" >> "$D/C.md"
timeout 120 $M volume put -e MODAL_ENV_NAME -f based-answers "$D/C.md" kimi-k26/v2th/CHECKPOINTS.md >/dev/null 2>&1
echo "$(stamp) $STAGE = $CKPT; CHECKPOINTS row added; scoring"
bash kimi_k26/v2th_score.sh "$STAGE" "$CKPT" > "$L/score.log" 2>&1
echo "$(stamp) scoring done: $(tail -1 "$L/score.log")"
