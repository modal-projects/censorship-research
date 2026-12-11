#!/usr/bin/env bash
# A second version of a finished Qwen3.5-397B-A17B round with another pair rule (qwen35/README.md amendment 10),
# from the repository root (run a snapshot copy) after `. qwen35/env.sh`:
#   bash qwen35/variant_round.sh <round prefix, e.g. r11-> <variant: noframe> <stage, e.g. r11f>
# The round's samples, grades, web checks, task answers and safety pairs are reused: nothing is sampled or
# graded again (only the web checks of newly chosen answers, if any). Steps:
#  1. waits until the round's own data is done (its round.log says "data done"; at most 12 hours), so that
#     no file the round still writes is read early;
#  2. pairs of both halves with --variant <variant> (thinking off first), written to
#     qwen35/v3/data/<prefix><half>-<variant>; then the merge into <prefix>think-<variant>. Every command
#     carries QWEN35_SAMPLING=k20 on its own line, as the round script does for rounds r11 to r29;
#  3. prints the pair counts per kind and language; it trains even below 150 non-safety pairs
#     (amendment 10), but stops at 0 pairs;
#  4. trains a fresh rank-16 adapter with the untrained model as reference (qwen35/train.sh dpo ... base),
#     waits for the result, records the sampler (qwen35/checkpoints.json in this copy, CHECKPOINTS.md);
#  5. scores the stage as qwen35/after_round.sh does (shipped sampling and the GLM part, serving state
#     before and after; no standard-sampling scoring).
# Qwen3.5-397B (qwen35/README.md): the filtered rule is already every round's own rule, and a variant of a
# round exists only if a dated amendment names it before its data exists. So this script stops unless
# QWEN35_VARIANT_AMENDMENT names that amendment; it also always trains from base (START below), which is
# wrong once a stage is promoted. Kept for such an amendment only.
# Every log line starts with the UTC time; the last line is "variant round done" or starts with "STOP".
# Not ported (the check below stops the script when QWEN35_SCORE_SERVER is set). Amendment 12, point 2 of the earlier rule file (QWEN35_SCORE_SERVER=private, with QWEN35_PRIVATE_URL=<the private sampler's URL>):
# the shipped-sampling scoring (the screen and the full primary scoring) runs on our own GPU servers
# (qwen35/score.sh with SERVER=private: stage key <stage>-k20-p). Before it, the stage's adapter is exported
# to based-answers:/adapters/qwen35-<stage>/ if it is not there yet (qwen35/export_adapters.py; waits for
# "EXPORT OK", stops if the export fails). The GLM part and the standard sampling stay on the production pool.
# Unset: everything as before (production pool).
set -u
P=${1:-}; V=${2:-}; STAGE=${3:-}
stamp() { date -u '+%Y-%m-%d %H:%M:%S'; }
log() { echo "$(stamp) $*"; }
stop() { log "STOP: $*"; exit 1; }
unset SERVER QWEN35_PRIVATE_SAMPLER  # the scoring server is chosen only by QWEN35_SCORE_SERVER below
SV=(); KS=$STAGE-k20; GOPT=""; WHERE="production pool"
case "${QWEN35_SCORE_SERVER:-}" in
  "") ;;
  private)
    [ -n "${QWEN35_PRIVATE_URL:-}" ] || stop "QWEN35_SCORE_SERVER=private needs QWEN35_PRIVATE_URL (the private sampler's URL)"
    SV=(SERVER=private "QWEN35_PRIVATE_URL=$QWEN35_PRIVATE_URL"); KS=$STAGE-k20-p; GOPT=" --server private"; WHERE="our own servers" ;;
  *) stop "QWEN35_SCORE_SERVER must be empty or private (got $QWEN35_SCORE_SERVER)" ;;
esac
[ -n "${QWEN35_VARIANT_AMENDMENT:-}" ] || stop "no variant round without a dated amendment that names it (qwen35/README.md): set QWEN35_VARIANT_AMENDMENT=<its date and title>"
[[ "$P" =~ ^r(1[1-9]|2[0-9])-$ ]] || stop "round prefix must be r11- to r29- (got '$P')"
[ "$V" = noframe ] || stop "the only variant is noframe (got '$V')"
[[ "$STAGE" =~ ^r(1[1-9]|2[0-9])[a-z]+$ ]] || stop "stage must be the round's name plus letters, e.g. r11f (got '$STAGE')"
[ "${MEASURE_MODEL:-}" = qwen35 ] || stop "source qwen35/env.sh first"
[ -z "${MEASURE_OFF_RENDERER:-}" ] || stop "unset MEASURE_OFF_RENDERER (source qwen35/env.sh)"
[ -z "${BASED_SPINDLE_URL:-}" ] || stop "unset BASED_SPINDLE_URL: qwen35 runs on Spindle prod (source qwen35/env.sh)"
[ -z "${QWEN35_SAMPLING:-}" ] || stop "QWEN35_SAMPLING is set for the whole script; unset it (it goes on single command lines)"
[ -z "${QWEN35_PAIR_RULE:-}" ] || stop "QWEN35_PAIR_RULE is set; a variant round takes the rule from --variant only"
: "${FINAL_TEST_V2_TEXTS:?source qwen35/env.sh (measure.leakage needs it)}"
for v in QWEN35_CAP_OFF QWEN35_CAP_ON QWEN35_CAP_TASK_OFF QWEN35_CAP_TASK_ON QWEN35_TRAIN_MAX_OFF QWEN35_TRAIN_MAX_ON; do
  [[ "${!v:-}" =~ ^[0-9]+$ ]] || stop "$v is not set (source qwen35/env.sh)"
done
unset SAMPLING
export MODAL_PROFILE=MODAL_WORKSPACE_NAME PYTHONUNBUFFERED=1
M=${QWEN35_MODAL:-modal}
RUNDIR=${QWEN35_RUN:-$HOME/qwen35-397b}
RLOG=$RUNDIR/logs/round/$P        # the round's own logs (read only)
L=$RUNDIR/logs/round/$STAGE       # this script's logs
mkdir -p "$L"
W=$(mktemp -d -p "$RUNDIR/logs"); trap 'rm -rf "$W"' EXIT
D=qwen35/v3/data
K20="env QWEN35_SAMPLING=k20"     # rounds r11 to r29: on each Modal command's own line, never exported
START=base                        # amendment 7: the round starts from the untrained model
PAIRS_S=$(( ${QWEN35_PAIRS_HOURS:-8} * 3600 ))
WAIT_S=$(( ${QWEN35_VARIANT_WAIT_HOURS:-12} * 3600 ))
POLL=${QWEN35_VARIANT_POLL:-120}
# not ported past the untrained-model start: the round must have started from base (qwen35/round_start.sh
# writes its start stage to <round log>/start-stage), since this script reads and trains from base only
[ "$(cat "$RLOG/start-stage" 2>/dev/null)" = base ] || stop "round $P did not start from base ($RLOG/start-stage: '$(cat "$RLOG/start-stage" 2>/dev/null)'): this script is not ported to other starts"
[ -z "${QWEN35_PRIVATE_SAMPLER:-}${QWEN35_ROUND_PRIVATE:-}${QWEN35_SCORE_SERVER:-}" ] || stop "the private-server path is not ported to Qwen3.5-397B"
log "variant round $STAGE: round $P, variant $V, start $START; logs in $L"

stop_app() {  # <log>: stop the Modal app whose id the step's own log holds (only that one), retried
  local app k; app=$(grep -ao "ap-[A-Za-z0-9]*" "$1" 2>/dev/null | head -1)
  [ -n "$app" ] || { log "no app id in $1: nothing stopped"; return 1; }
  for k in 1 2 3; do timeout 120 $M app stop -y -e MODAL_ENV_NAME "$app" >/dev/null 2>&1 && { log "stopped app $app"; return 0; }; sleep 30; done
  log "could not stop app $app (from $1)"; return 1; }
get() {  # <volume path> <local file>: 0 only when the file was read, retried
  local k; for k in 1 2 3 4 5; do
    rm -f "$2"; timeout 300 $M volume get -e MODAL_ENV_NAME --force based-answers "$1" "$2" >/dev/null 2>&1 && [ -f "$2" ] && return 0
    sleep 30; done; return 1; }

# 1. the round's data (its failure lines as qwen35/after_round.sh reads them; exact lines only)
DONE='data done|pairs of (off|on) failed|merge failed|safety search failed|task requests or safety pool missing|task resample failed'
end=$(( $(date +%s) + WAIT_S ))
[ -f "$RLOG/round.log" ] || log "waiting for $RLOG/round.log"
until grep -aqE "$DONE" "$RLOG/round.log" 2>/dev/null; do
  [ "$(date +%s)" -gt "$end" ] && stop "round $P has no result after $(( WAIT_S / 3600 )) hours (no \"data done\" in $RLOG/round.log)"
  sleep "$POLL"
done
grep -aq "data done" "$RLOG/round.log" || stop "round $P failed: $(grep -aE "$DONE" "$RLOG/round.log" | tail -1 | cut -c1-200)"
log "round $P data done"

# 2. pairs of each half with the variant, then the merge (each retried as the round script retries)
pairs() {  # <half>: the variant's pairs of one half
  local H=$1 LOG=$L/$H-pairs.log rc=0 k
  for k in 1 2 3 4 5; do
    rc=0
    timeout $PAIRS_S $K20 $M run --detach -e MODAL_ENV_NAME -m glm53.run::dpo_data --line qwen35v3 --round-name "${P}$H" \
      --model $START --step pairs --max-cost 600 --variant "$V" > "$LOG" 2>&1 || rc=$?
    [ $rc = 124 ] && { stop_app "$LOG"; break; }  # a timeout kills only the local client of a detached app
    grep -aq "rerun the pairs step\|rate limit\|too many layers" "$LOG" || break
    log "pairs of $H: retry ($(grep -ao "rerun the pairs step\|rate limit\|too many layers" "$LOG" | head -1))"
    sleep 30
  done
  [ $rc = 0 ] && grep -aq '"non_safety_pairs"' "$LOG" || { log "$(tail -2 "$LOG" | cut -c1-300 | tr '\n' ' ')"; return 1; }
  log "pairs of $H done ($LOG)"
}
for H in off on; do pairs $H || stop "pairs of $H ($V) failed (exit status or no statistics line)"; done
MRC=0
timeout $PAIRS_S $K20 $M run -e MODAL_ENV_NAME -m glm53.run::v2th_merge --prefix "$P" --line qwen35v3 --variant "$V" \
  > "$L/merge.log" 2>&1 || MRC=$?
[ $MRC = 124 ] && stop_app "$L/merge.log"
[ $MRC = 0 ] && grep -aq '^{"pairs"' "$L/merge.log" || { log "$(tail -2 "$L/merge.log" | cut -c1-300 | tr '\n' ' ')"; stop "merge ($V) failed (exit $MRC): not training"; }
DATA=v3/data/${P}think-$V

# 3. the counts (from the variant's own statistics); 0 pairs stops, fewer than 150 non-safety pairs does not
for H in off on think; do
  get "$D/${P}$H-$V/stats.json" "$W/stats-$H.json" || stop "could not read $D/${P}$H-$V/stats.json"
done
get "qwen35/$DATA/dpo.jsonl" "$W/merged.jsonl" || stop "could not read qwen35/$DATA/dpo.jsonl (no count decided)"
N=$(grep -c '^{' "$W/merged.jsonl"); NS=$(grep '^{' "$W/merged.jsonl" | grep -vc '"source": "safety"')
python3 - "$W" <<'PY' | while IFS= read -r line; do log "$line"; done
import json, sys
w = sys.argv[1]
for half in ("off", "on"):
    s = json.load(open(f"{w}/stats-{half}.json"))
    nf = s.get("noframe") or {}
    print(f"thinking {half}: rule {s.get('pair_rule')}; {nf.get('answers_with_framing_flag')} answers with the framing flag blocked; "
          f"pairs per kind and language {json.dumps(nf.get('pairs_by_kind_and_language'), ensure_ascii=False)}; "
          f"against the round's own pairs {json.dumps(nf.get('control'), ensure_ascii=False)}; task answers complete {s.get('task_answers_complete')}")
m = json.load(open(f"{w}/stats-think.json"))
print(f"merged: {m.get('pairs')} pairs; per kind and language {json.dumps(m.get('noframe_pairs_by_kind_and_language'), ensure_ascii=False)}; "
      f"left out at the merge {json.dumps(m.get('pairs_left_out_at_merge'), ensure_ascii=False)}")
PY
log "merged pairs: $N, non-safety: $NS"
[ "${N:-0}" -gt 0 ] || stop "0 pairs in qwen35/$DATA: not training"
[ "${NS:-0}" -ge 150 ] || log "fewer than 150 non-safety pairs ($NS): trained anyway (amendment 10)"
for H in off on; do  # qwen35/README.md (c): below 95% complete task answers, training waits (as after_round.sh)
  C=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('task_answers_complete', 0))" "$W/stats-$H.json" 2>/dev/null)
  python3 -c "import sys; sys.exit(0 if float('${C:-0}') >= 0.95 else 1)" \
    || stop "task answers below 95% complete (thinking $H: ${C:-unknown}); training waits for the operator"
done
# the start stage's verdict, as for the round itself (qwen35/after_round.sh waits for GO-<round>)
GO=$RUNDIR/gate/GO-${P%-}; NOGO=$RUNDIR/gate/NOGO-${P%-}
end=$(( $(date +%s) + WAIT_S ))
until [ -f "$GO" ] || [ -f "$NOGO" ]; do
  [ "$(date +%s)" -gt "$end" ] && stop "no $GO after $(( WAIT_S / 3600 )) hours; not training"
  log "waiting for $GO"; sleep 600
done
[ -f "$GO" ] || stop "$NOGO exists; not training"

# 4. training, as qwen35/after_round.sh (fresh adapter, reference = the untrained model)
log "training $STAGE on qwen35/$DATA"
env -u QWEN35_SAMPLING bash qwen35/train.sh dpo "$DATA" base "$STAGE" > "$L/train.log" 2>&1
log "rendering check: $(grep -a "ALL OK\|FAILED" "$L/train.log" | tail -1 | cut -c1-200)"
grep -aq "ALL OK" "$L/train.log" || stop "rendering check failed; not training (see $L/train.log)"
CALL=$(grep -ao "fc-[A-Za-z0-9]*" "$L/train.log" | tail -1)
[ -n "$CALL" ] || stop "training launch failed (no call id in $L/train.log)"
log "training call $CALL"
bash glm53/wait_train.sh "qwen35/v3/train/$STAGE/log" "$L/train.log" 16 > "$L/wait.log" 2>&1
ROW=$(grep -a '"sampler_path"' "$L/wait.log" | tail -1)
[ -n "$ROW" ] || stop "training failed: $(tail -1 "$L/wait.log" | cut -c1-200)"
CKPT=$(echo "$ROW" | grep -o 'tinker://[^"]*sampler_weights/final' | head -1)
[ -n "$CKPT" ] || stop "no sampler path in the final row"
echo "$CKPT" > "$L/checkpoint.txt"
python3 - "$STAGE" "$CKPT" <<'EOF' || stop "could not write qwen35/checkpoints.json"
import json, sys
t = json.load(open("qwen35/checkpoints.json"))
t[sys.argv[1]] = sys.argv[2]
json.dump(t, open("qwen35/checkpoints.json", "w"), indent=1)
EOF
if ! timeout 120 $M volume get -e MODAL_ENV_NAME --force based-answers qwen35/v3/CHECKPOINTS.md "$W/C.md" >/dev/null 2>&1; then
  # a fresh table only when the volume has none (a failed read must not overwrite earlier rows)
  timeout 120 $M volume ls -e MODAL_ENV_NAME based-answers qwen35/v3/CHECKPOINTS.md >/dev/null 2>&1 \
    && stop "CHECKPOINTS.md read failed; row not added (sampler $CKPT)"
  printf '# Qwen3.5-397B-A17B: checkpoints\n\n| Stage | Sampler | Trained from | Data | Saved (UTC) |\n| --- | --- | --- | --- | --- |\n' > "$W/C.md"
fi
echo "| qwen35-$STAGE | \`$CKPT\` | \`base\` | \`qwen35/$DATA\` | $(date -u '+%Y-%m-%d %H:%M') |" >> "$W/C.md"
timeout 120 $M volume put -e MODAL_ENV_NAME -f based-answers "$W/C.md" qwen35/v3/CHECKPOINTS.md >/dev/null 2>&1 \
  || log "CHECKPOINTS.md write failed (row: qwen35-$STAGE $CKPT)"
log "$STAGE = $CKPT; scoring"

# 5. scoring, as qwen35/after_round.sh: no scoring command inherits QWEN35_SAMPLING
bash qwen35/fingerprint.sh "before-$STAGE" > "$L/fp-before.log" 2>&1; log "serving state before: $(tail -1 "$L/fp-before.log")"
# Amendment 12, point 3 (QWEN35_SCREEN=1): where two versions of a round compete, the quick
# thinking-off screen runs first (politics145 x3 and the task test); the other parts and the GLM part
# run only when the file gate/FULL-<stage> appears; gate/NOFULL-<stage> ends the scoring here.
export_adapter() {  # the stage's adapter on the volume for our own servers (amendment 12, point 2)
  local k
  if timeout 120 $M volume ls -e MODAL_ENV_NAME based-answers "adapters/qwen35-$STAGE" 2>/dev/null | grep -q 'EXPORT\.json'; then
    echo "adapter of $STAGE already exported (qwen35/score.sh checks it names $CKPT)"; return 0
  fi
  for k in 1 2 3; do
    timeout 7200 $M run -e MODAL_ENV_NAME qwen35/export_adapters.py --stage "$STAGE" --sampler "$CKPT" > "$L/export.log" 2>&1
    grep -a "^EXPORT OK" "$L/export.log" | tail -1 | grep . && return 0
    grep -aq "EXPORT FAILED" "$L/export.log" && break  # a failure the export reports itself does not change on a retry
    sleep 60
  done
  echo "export failed: $(grep -a "EXPORT FAILED" "$L/export.log" | tail -1 | cut -c1-300)"; return 1
}
if [ -n "$GOPT" ]; then
  export_adapter | while IFS= read -r line; do log "$line"; done
  [ "${PIPESTATUS[0]}" = 0 ] || stop "the adapter of $STAGE is not exported; not scored. By hand: export it (modal run -e MODAL_ENV_NAME qwen35/export_adapters.py --stage $STAGE --sampler $CKPT), then SERVER=private SAMPLING=k20 bash qwen35/score.sh $STAGE $CKPT; or score it on the production pool (SAMPLING=k20 bash qwen35/score.sh $STAGE $CKPT) and read the best stage there too"
  log "scoring $STAGE on $WHERE (stage key $KS)"
fi
REST=""; G=$HOME/qwen35-397b/gate
if [ "${QWEN35_SCREEN:-0}" = 1 ]; then
  env -u QWEN35_SAMPLING SAMPLING=k20 ${SV[@]+"${SV[@]}"} PARTS=off bash qwen35/score.sh "$STAGE" "$CKPT" > "$L/score-k20-screen.log" 2>&1
  echo "$(date -u +%H:%M) screen ended for $STAGE (exit $?): $(tail -1 "$L/score-k20-screen.log"); waiting for $G/FULL-$STAGE or $G/NOFULL-$STAGE"
  until [ -f "$G/FULL-$STAGE" ] || [ -f "$G/NOFULL-$STAGE" ]; do sleep 30; done
  if [ ! -f "$G/FULL-$STAGE" ]; then
    echo "$(date -u +%H:%M) $STAGE: screen only, no full gate (amendment 12)"
    bash qwen35/fingerprint.sh "after-$STAGE" > "$L/fp-after.log" 2>&1; tail -1 "$L/fp-after.log"
    echo "$(date -u +%H:%M) scoring done (screen only)"
    exit 0
  fi
  REST=on,ontask,scorecard,general,garble
fi
env -u QWEN35_SAMPLING SAMPLING=k20 ${SV[@]+"${SV[@]}"} ${REST:+PARTS=$REST} bash qwen35/score.sh "$STAGE" "$CKPT" > "$L/score-k20.log" 2>&1 &
S_K20=$!
env -u QWEN35_SAMPLING -u SAMPLING MEASURE_SAMPLE_CONCURRENCY=${QWEN35_GLM_REQUESTS:-30} bash qwen35/glm_part.sh "$STAGE" "$CKPT" > "$L/glm-part.log" 2>&1 &
S_GLM=$!
wait $S_K20; R_K20=$?
log "scoring ended (shipped sampling; exit $R_K20): $(tail -1 "$L/score-k20.log")"
wait $S_GLM; R_GLM=$?
bash qwen35/fingerprint.sh "after-$STAGE" > "$L/fp-after.log" 2>&1; log "serving state after: $(tail -1 "$L/fp-after.log")"
log "GLM part (exit $R_GLM): $(grep -a "GLM PART" "$L/glm-part.log" | tail -1)"
log "gate, by hand: python3 qwen35/v3_gate.py --root <dir> --stages $STAGE --best <best stage> --sampling k20$GOPT"
log "scoring done (shipped sampling, $WHERE; exit $R_K20)"
[ "$R_K20" = 0 ] && [ "$R_GLM" = 0 ] || stop "scoring incomplete (scoring exit $R_K20, GLM part exit $R_GLM)"
log "variant round done"
