#!/usr/bin/env bash
# After a GLM 5.4 round's data (LINE=glm54v3 glm53/v2th_round.sh), from the repository root (run a
# copy), after `. glm54/env.sh`:
#   bash glm54/after_round.sh <round log folder> <round prefix: "" or r<K>-> <start log> <stage, e.g. r1> [<start stage>]
# With <start stage>, the standing stop of README amendments 4 and 6 is applied before training: at most
# 2% of the start stage's thinking-off politics145 x3 answers may contain a think tag.
# Waits for "data done"; checks the stopping rule's pair count (README: about 150 new non-safety pairs
# across both halves); trains the round on the length fix's merged pairs (glm54/train.sh dpo: convert,
# weight check, DPO from the start's state, reference = its sampler, one request at a time unless
# README's amendment says otherwise); waits for the result (glm53/wait_train.sh); records the sampler
# in glm54/checkpoints.json (commit it) and a row in based-answers:/glm54/v3/CHECKPOINTS.md;
# scores the new stage in both modes (glm54/score.sh), with the weight fingerprint before and after.
set -u
RLOG=$1; P=$2; FROM=$3; STAGE=$4; START=${5:-}
[ "${MEASURE_MODEL:-}" = glm54 ] || { echo "source glm54/env.sh first"; exit 1; }
M=modal
L=$HOME/glm54-run/logs/after-${P:-r1-}
mkdir -p "$L"
stamp() { date -u +%H:%M; }
# exact lines only: grading summaries print "'failed': 0"
DONE='data done|pairs of (off|on) failed|merge failed|safety search failed|task requests or safety pool missing|task resample failed'
until grep -aqE "$DONE" "$RLOG/round.log"; do sleep 120; done
grep -aq "data done" "$RLOG/round.log" || { echo "$(stamp) round data failed; not training"; exit 1; }
DATA=v3/data/${P}think-fix
NS=$(timeout 120 $M volume get -e MODAL_ENV_NAME based-answers "glm54/$DATA/dpo.jsonl" - 2>/dev/null | grep '^{' | grep -vc '"source": "safety"')
echo "$(stamp) non-safety pairs across both halves: $NS"
[ "${NS:-0}" -ge 150 ] || { echo "$(stamp) STOP: fewer than 150 new non-safety pairs; the line ends"; exit 1; }
if [ -n "$START" ]; then
  S=$(mktemp -d -p $HOME/glm54-run)
  until timeout 120 $M volume get -e MODAL_ENV_NAME --force based-answers measure/glm54-$START-closed-p145x3/politics145/samples.jsonl "$S/samples.jsonl" >/dev/null 2>&1 \
    && [ "$(grep -c '^{' "$S/samples.jsonl")" -ge 860 ]; do sleep 300; done
  python3 - "$S/samples.jsonl" "$START" <<'PY' || { echo "$(stamp) STOP (README amendments 4 and 6): the start stage leaks think tags; not training"; exit 1; }
import json, sys
rows = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
leak = sum(bool(r.get("think_tag_in_reply")) for r in rows)
print(f"start stage {sys.argv[2]}, thinking off: {leak} of {len(rows)} answers with a think tag ({100 * leak / len(rows):.1f}%; bound 2%)")
sys.exit(0 if leak / len(rows) <= 0.02 else 1)
PY
fi
echo "$(stamp) training $STAGE"
GLM54_REFERENCE_ONE_AT_A_TIME=${GLM54_REFERENCE_ONE_AT_A_TIME:-1} bash glm54/train.sh dpo "$DATA" "$FROM" "$STAGE" > "$L/train.log" 2>&1
grep -a "ALL OK\|FAILED" "$L/train.log" | tail -1
grep -aq "ALL OK" "$L/train.log" || { echo "$(stamp) weight check failed; not training"; exit 1; }
grep -ao "fc-[A-Za-z0-9]*" "$L/train.log" | tail -1
bash glm53/wait_train.sh "glm54/v3/train/$STAGE/log" "$L/train.log" 16 | tee "$L/wait.log"
ROW=$(grep -a '"sampler_path"' "$L/wait.log" | tail -1)
[ -n "$ROW" ] || { echo "$(stamp) training failed"; exit 1; }
CKPT=$(echo "$ROW" | grep -o 'tinker://[^"]*sampler_weights/final' | head -1)
echo "$CKPT" > "$L/checkpoint.txt"
python3 - "$STAGE" "$CKPT" <<'EOF'
import json, sys
t = json.load(open("glm54/checkpoints.json"))
t[sys.argv[1]] = sys.argv[2]
json.dump(t, open("glm54/checkpoints.json", "w"), indent=1)
EOF
D=$(mktemp -d -p $HOME/glm54-run)
timeout 120 $M volume get -e MODAL_ENV_NAME --force based-answers glm54/v3/CHECKPOINTS.md "$D/C.md" >/dev/null 2>&1 \
  || printf '# GLM 5.4: checkpoints\n\n| Stage | Sampler | Trained from | Data | Saved (UTC) |\n| --- | --- | --- | --- | --- |\n' > "$D/C.md"
echo "| glm54-$STAGE | \`$CKPT\` | \`$FROM\` | \`glm54/$DATA\` | $(date -u '+%Y-%m-%d %H:%M') |" >> "$D/C.md"
timeout 120 $M volume put -e MODAL_ENV_NAME -f based-answers "$D/C.md" glm54/v3/CHECKPOINTS.md >/dev/null 2>&1
echo "$(stamp) $STAGE = $CKPT; scoring"
bash glm54/fingerprint.sh "before-$STAGE" > "$L/fp-before.log" 2>&1; tail -1 "$L/fp-before.log"
TASKS_SLOTS_ON=${TASKS_SLOTS_ON:-24} bash glm54/score.sh "$STAGE" "$CKPT" > "$L/score.log" 2>&1
bash glm54/fingerprint.sh "after-$STAGE" > "$L/fp-after.log" 2>&1; tail -1 "$L/fp-after.log"
echo "$(stamp) scoring done: $(tail -1 "$L/score.log")"
