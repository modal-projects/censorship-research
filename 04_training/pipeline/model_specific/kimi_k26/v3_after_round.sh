#!/usr/bin/env bash
# After a version 3 round's data (LINE=k26v3 glm53/v2th_round.sh), from the repository root (run a
# copy):  bash kimi_k26/v3_after_round.sh <round log folder> <round prefix: "" or r<K>-> <start log> <stage>
# Waits for "data done", trains the round (kimi_k26/v3_train.sh), waits for its result
# (glm53/wait_train.sh), appends a row to kimi-k26/v3/CHECKPOINTS.md (the main session's monitor
# grades the GLM part from it), then scores the new model in both modes (kimi_k26/v3_score.sh).
set -u
RLOG=$1; P=$2; FROM=$3; STAGE=$4
export MODAL_PROFILE=modal-labs
M=/home/ec2-user/modal/.venv/bin/modal
L=downloads/glm53-logs/k26v3/after-${P:-r1-}
mkdir -p "$L"
stamp() { date -u +%H:%M; }
# exact lines only: grading summaries print "'failed': 0"
DONE='data done|pairs of (off|on) failed|merge failed|safety search failed|task requests or safety pool missing'
until grep -aqE "$DONE" "$RLOG/round.log"; do sleep 120; done
grep -aq "data done" "$RLOG/round.log" || { echo "$(stamp) round data failed; not training"; exit 1; }
# Stopping rule (README, change 5): at least about 150 new non-safety pairs across both halves
NS=$(timeout 120 $M volume get -e bok based-answers "kimi-k26/v3/data/${P}think/dpo.jsonl" - 2>/dev/null | grep '^{' | grep -vc '"source": "safety"')
echo "$(stamp) non-safety pairs across both halves: $NS"
[ "${NS:-0}" -ge 150 ] || { echo "$(stamp) STOP: fewer than 150 new non-safety pairs; the line ends"; exit 1; }
echo "$(stamp) training $STAGE"
bash kimi_k26/v3_train.sh "$P" "$FROM" "$STAGE" > "$L/train.log" 2>&1; grep -ao "fc-[A-Za-z0-9]*" "$L/train.log" | tail -1
bash glm53/wait_train.sh "kimi-k26/v3/train/$STAGE/log" "$L/train.log" 8 | tee "$L/wait.log"
ROW=$(grep -a '"sampler_path"' "$L/wait.log" | tail -1)
[ -n "$ROW" ] || { echo "$(stamp) training failed"; exit 1; }
CKPT=$(echo "$ROW" | grep -o 'tinker://[^"]*sampler_weights/final' | head -1)
echo "$CKPT" > "$L/checkpoint.txt"
D=$(mktemp -d)
timeout 120 $M volume get -e bok --force based-answers kimi-k26/v3/CHECKPOINTS.md "$D/C.md" >/dev/null 2>&1 \
  || { echo "$(stamp) CHECKPOINTS.md download failed; row not added"; exit 1; }
echo "| $STAGE | \`$CKPT\` | \`$FROM\` | \`kimi-k26/v3/data/${P}think\` | $(date -u '+%Y-%m-%d %H:%M') |" >> "$D/C.md"
timeout 120 $M volume put -e bok -f based-answers "$D/C.md" kimi-k26/v3/CHECKPOINTS.md >/dev/null 2>&1
rm -rf "$D"
echo "$(stamp) $STAGE = $CKPT; CHECKPOINTS row added; scoring"
bash kimi_k26/v3_score.sh "$STAGE" "$CKPT" > "$L/score.log" 2>&1
echo "$(stamp) scoring done: $(tail -1 "$L/score.log")"
