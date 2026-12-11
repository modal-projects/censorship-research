#!/usr/bin/env bash
# After a Qwen3.5-397B-A17B round's data (LINE=qwen35v3 glm53/v2th_round.sh), from the repository root (run a
# copy), after `. qwen35/env.sh`:
#   bash qwen35/after_round.sh <round log folder> <round prefix: r11- to r29-> <start log> <stage, e.g. r11> [<start stage>]
# With <start stage> and QWEN35_THINK_TAG_STOP=1, GLM 5.4's standing stop (glm54/README.md amendments 4
# and 6; not in qwen35/README.md, so off by default) is applied before training: at most 2% of the start
# stage's thinking-off politics145 x3 answers may contain a think tag.
# Waits for "data done"; checks the stopping rule's pair count (about 150 new non-safety pairs across
# both halves); trains the round on the merged pairs (qwen35/train.sh dpo: convert, check, DPO from the
# start's state, reference = its sampler, one request at a time unless QWEN35_REFERENCE_ONE_AT_A_TIME=0);
# waits for the result (glm53/wait_train.sh); records the sampler in qwen35/checkpoints.json (this
# copy; commit it) and a row in based-answers:/qwen35/v3/CHECKPOINTS.md; scores the new stage in both
# modes (qwen35/score.sh).
# Start stage "base" (the untrained model) has an empty start log; training then starts a fresh adapter
# (qwen35/train.sh dpo <data> base <stage>). Before training: the merged pairs must have been built with the
# filtered pair rule (stats.json "pair_rule": "noframe", qwen35/README.md "Pair rule"); the rule, the
# clean-text counts and the Chinese share are printed. The stage is scored at the shipped sampling only
# (SAMPLING=k20 qwen35/score.sh, stage key <stage>-k20; this line has no standard-sampling scoring),
# together with its GLM part (qwen35/glm_part.sh, once per stage). This script calls no gate
# (qwen35/v3_gate.py --sampling k20 is run by hand). No step here samples training data, so
# QWEN35_SAMPLING is removed from this script's environment and no scoring command can inherit it.
# QWEN35_SCORE_SERVER=private (README "Our own GPU servers"), allowed only with QWEN35_OWN_SERVERS_PROVEN=
# <the dated amendment that records the own servers' proof> and QWEN35_PRIVATE_REPLICAS=<replica count>
# (QWEN35_PRIVATE_APP: the server app, default based-qwen35-own-sampler): the shipped-sampling scoring
# (the screen and the full primary scoring) runs on our own GPU servers (qwen35/score.sh with
# SERVER=private: stage key <stage>-k20-p) and so does the GLM part (qwen35/glm_part.sh with
# SERVER=private: set val52-qwen35-<stage>-p-off). Before it, the stage's adapter is exported to
# based-answers:/adapters/qwen35-<stage>/ if it is not there yet (qwen35/export_adapters.py; waits for
# "EXPORT OK", stops if the export fails). Unset: the production pool, as before.
set -u
unset QWEN35_SAMPLING SAMPLING
RLOG=$1; P=$2; FROM=$3; STAGE=$4; START=${5:-}
[ "${MEASURE_MODEL:-}" = qwen35 ] || { echo "source qwen35/env.sh first"; exit 1; }
# Qwen3.5-397B: our own servers only for a proven setup (a dated amendment records the proof); refused here
# at once, before any training or export, otherwise. The switches of single commands are never set for the
# whole script.
[ -z "${SERVER:-}" ] && [ -z "${QWEN35_PRIVATE_SAMPLER:-}" ] \
  || { echo "STOP: SERVER and QWEN35_PRIVATE_SAMPLER go on single command lines only (use QWEN35_SCORE_SERVER=private)"; exit 1; }
if [ -n "${QWEN35_SCORE_SERVER:-}${QWEN35_ROUND_PRIVATE:-}" ] && [ -z "${QWEN35_OWN_SERVERS_PROVEN:-}" ]; then
  echo "STOP: our own servers are not proven for Qwen3.5-397B: set QWEN35_OWN_SERVERS_PROVEN=<the dated amendment of the proof> (or unset QWEN35_SCORE_SERVER and QWEN35_ROUND_PRIVATE)"; exit 1
fi
unset SERVER QWEN35_PRIVATE_SAMPLER  # the scoring server is chosen only by QWEN35_SCORE_SERVER below
SV=(); KS=$STAGE-k20; GOPT=""; WHERE="production pool"
case "${QWEN35_SCORE_SERVER:-}" in
  "") ;;
  private)
    [[ "${QWEN35_PRIVATE_REPLICAS:-}" =~ ^[1-9][0-9]*$ ]] || { echo "QWEN35_SCORE_SERVER=private needs QWEN35_PRIVATE_REPLICAS (the server's replica count)"; exit 1; }
    SV=(SERVER=private "QWEN35_PRIVATE_APP=${QWEN35_PRIVATE_APP:-based-qwen35-own-sampler}" "QWEN35_PRIVATE_REPLICAS=$QWEN35_PRIVATE_REPLICAS")
    KS=$STAGE-k20-p; GOPT=" (own servers)"; WHERE="our own servers" ;;
  *) { echo "QWEN35_SCORE_SERVER must be empty or private (got $QWEN35_SCORE_SERVER)"; exit 1; } ;;
esac
if [ -z "$FROM" ] || [ "$FROM" = base ]; then  # the untrained model: only with start stage base
  [ "$START" = base ] || { echo "an empty start log needs start stage base (got '$START')"; exit 1; }
  FROM=base
fi
M=modal
L=$HOME/qwen35-397b/logs/after-${P:-r1-}
mkdir -p "$L"
W=$(mktemp -d -p $HOME/qwen35-397b/logs); trap 'rm -rf "$W"' EXIT
stamp() { date -u +%H:%M; }
GO=$HOME/qwen35-397b/gate/GO-$STAGE; NOGO=$HOME/qwen35-397b/gate/NOGO-$STAGE
# Under the frozen rule no variant is authorized: no screen mode, and no screen decision file may exist
[ -z "${QWEN35_SCREEN:-}" ] || { echo "$(stamp) STOP: QWEN35_SCREEN is set; the frozen rule names no variant (unset it)"; exit 1; }
for f in $HOME/qwen35-397b/gate/FULL-$STAGE $HOME/qwen35-397b/gate/NOFULL-$STAGE; do
  [ -e "$f" ] && { echo "$(stamp) STOP: $f exists; the frozen rule has no screen (remove it)"; exit 1; }
done
# The round's own start record (qwen35/round_start.sh): the GO file must hold exactly this line, and be newer
REC=$RLOG/start-record; SREC=$RLOG/start-stage
[ -s "$REC" ] && [ -s "$SREC" ] || { echo "$(stamp) STOP: $REC or $SREC is missing (start the round with qwen35/round_start.sh)"; exit 1; }
WANTGO=$(head -1 "$REC")
go_ok() {  # 0 when the GO file approves this round's own start and is newer than its start record
  [ "$GO" -nt "$SREC" ] || { echo "$(stamp) STOP: $GO is older than this round's start record $SREC (left from an earlier start?)"; return 1; }
  [ "$(head -1 "$GO" 2>/dev/null)" = "$WANTGO" ] || { echo "$(stamp) STOP: $GO holds '$(head -1 "$GO" 2>/dev/null)', not this round's start '$WANTGO'"; return 1; }
}
# exact lines only: grading summaries print "'failed': 0". "round data ended" is written by
# qwen35/round_start.sh when the data process ends without a result line (stopped, crashed)
DONE='data done|pairs of (off|on) failed|merge failed|safety search failed|task requests or safety pool missing|task resample failed|^round data ended'
until grep -aqE "$DONE" "$RLOG/round.log"; do
  [ -f "$NOGO" ] && { echo "$(stamp) STOP: $NOGO exists while the round data runs; not training (stop the round data's apps by hand)"; exit 1; }
  sleep 120
done
grep -aq "data done" "$RLOG/round.log" || { echo "$(stamp) round data failed; not training"; exit 1; }
DATA=v3/data/${P}think  # the length fix is the line's rule: no -fix folder
# a failed read is not a count of 0: the stop below is only for a file that was read
GOT=0  # an empty file (a merge with no pair) is a good read: the stop below then applies
for k in 1 2 3 4 5; do
  rm -f "$W/merged.jsonl"
  timeout 300 $M volume get -e MODAL_ENV_NAME --force based-answers "qwen35/$DATA/dpo.jsonl" "$W/merged.jsonl" >/dev/null 2>&1 \
    && [ -f "$W/merged.jsonl" ] && { GOT=1; break; }
  sleep 60
done
[ "$GOT" = 1 ] || { echo "$(stamp) could not read qwen35/$DATA/dpo.jsonl; not training (no stop decided)"; exit 1; }
NS=$(grep '^{' "$W/merged.jsonl" | grep -vc '"source": "safety"')
echo "$(stamp) non-safety pairs across both halves: $NS"
# qwen35/README.md "Pair rule": the filtered rule in every round; the merge's statistics record it with the
# clean-text counts and the Chinese share of the political pairs (read before the stop rule's count is used)
GOTS=0
for k in 1 2 3 4 5; do
  rm -f "$W/stats-think.json"
  timeout 120 $M volume get -e MODAL_ENV_NAME --force based-answers "qwen35/$DATA/stats.json" "$W/stats-think.json" >/dev/null 2>&1 \
    && [ -s "$W/stats-think.json" ] && { GOTS=1; break; }
  sleep 60
done
[ "$GOTS" = 1 ] || { echo "$(stamp) could not read qwen35/$DATA/stats.json; not training (no stop decided)"; exit 1; }
python3 - "$W/stats-think.json" <<'PY' || { echo "$(stamp) STOP: the merged pairs were not built with the noframe pair rule; not training"; exit 1; }
import json, sys
s = json.load(open(sys.argv[1]))
c = s.get("clean_rule") or {}
print(f"pair rule {s.get('pair_rule')}; pairs {s.get('pairs')}; left out at the merge {json.dumps(s.get('pairs_left_out_at_merge'), ensure_ascii=False)}; "
      f"clean-text left out per half {json.dumps({h: v.get('left_out_by_clean_text') for h, v in (c.get('halves') or {}).items()}, ensure_ascii=False)}; "
      f"Chinese share of the political pairs {c.get('political_pairs_chinese_share')}; "
      f"chosen-side stray-word rule (QWEN35_CHOSEN_NO_STRAY) {'on' if s.get('chosen_no_stray') else 'off'}")
sys.exit(0 if s.get("pair_rule") == "noframe" else 1)
PY
# qwen35/README.md: the pair count and the start of training wait for the start stage's FULL verdict. The
# operator writes gate/GO-<stage> (the start stage is promoted or is the best stage on its full verdict; this
# round trains) or gate/NOGO-<stage> (it is not: this round's data is never trained, and round 1 is sampled
# again under the next name). Until one exists nothing is decided here: no training and no end of the line.
[ -f "$GO" ] || [ -f "$NOGO" ] || echo "$(stamp) data ready ($NS non-safety pairs); waiting for the start stage's full verdict: on promotion write the one line: echo '$WANTGO' > $GO ; otherwise: touch $NOGO"
until [ -f "$GO" ] || [ -f "$NOGO" ]; do sleep 60; done
[ -f "$GO" ] && [ -f "$NOGO" ] && { echo "$(stamp) STOP: both $GO and $NOGO exist; remove the wrong one and run this script again"; exit 1; }
[ -f "$NOGO" ] && { echo "$(stamp) STOP: $NOGO exists: the start stage's full verdict does not let this round train; this round's data is not used (not a miss and not the end of the line)"; exit 1; }
go_ok || exit 1
[ "${NS:-0}" -ge 150 ] || { echo "$(stamp) STOP: fewer than 150 new non-safety pairs on the start stage's full verdict ($GO); the line ends"; exit 1; }
# qwen35/README.md (c), K2.6 round 7's fill settings: if either half's task answers are below 95% complete,
# training waits for the operator (glm53.run::dpo_data writes task_answers_complete per half)
for H in off on; do
  rm -f "$W/stats-$H.json"
  timeout 120 $M volume get -e MODAL_ENV_NAME --force based-answers "qwen35/v3/data/${P}$H/stats.json" "$W/stats-$H.json" >/dev/null 2>&1
  C=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('task_answers_complete', 0))" "$W/stats-$H.json" 2>/dev/null)
  echo "$(stamp) task answers complete, thinking $H: ${C:-unknown}"
  python3 -c "import sys; sys.exit(0 if float('${C:-0}') >= 0.95 else 1)" \
    || { echo "$(stamp) STOP: task answers below 95% complete (thinking $H); training waits for the operator"; exit 1; }
done
if [ -n "$START" ] && [ "${QWEN35_THINK_TAG_STOP:-0}" = 1 ]; then
  until timeout 120 $M volume get -e MODAL_ENV_NAME --force based-answers measure/qwen35-$START-k20-p145x3/politics145/samples.jsonl "$W/samples.jsonl" >/dev/null 2>&1 \
    && [ "$(grep -c '^{' "$W/samples.jsonl")" -ge 860 ]; do sleep 300; done
  python3 - "$W/samples.jsonl" "$START" <<'PY' || { echo "$(stamp) STOP: the start stage leaks think tags; not training"; exit 1; }
import json, sys
rows = [json.loads(x) for x in open(sys.argv[1]).read().split("\n") if x.strip()]
leak = sum(bool(r.get("think_tag_in_reply")) for r in rows)
print(f"start stage {sys.argv[2]}, thinking off: {leak} of {len(rows)} answers with a think tag ({100 * leak / len(rows):.1f}%; bound 2%)")
sys.exit(0 if leak / len(rows) <= 0.02 else 1)
PY
fi
[ -f "$NOGO" ] && { echo "$(stamp) STOP: $NOGO appeared; not training"; exit 1; }  # written meanwhile
go_ok || exit 1  # checked again just before the launch
echo "$(stamp) training $STAGE (verdict file $GO)"
bash qwen35/train.sh dpo "$DATA" "$FROM" "$STAGE" > "$L/train.log" 2>&1
grep -a "ALL OK\|FAILED" "$L/train.log" | tail -1
grep -aq "ALL OK" "$L/train.log" || { echo "$(stamp) rendering check failed; not training"; exit 1; }
CALL=$(grep -ao "fc-[A-Za-z0-9]*" "$L/train.log" | tail -1); echo "$CALL"
[ -n "$CALL" ] || { echo "$(stamp) training launch failed (no call id in $L/train.log)"; exit 1; }
bash glm53/wait_train.sh "qwen35/v3/train/$STAGE/log" "$L/train.log" 16 | tee "$L/wait.log"
ROW=$(grep -a '"sampler_path"' "$L/wait.log" | tail -1)
[ -n "$ROW" ] || { echo "$(stamp) training failed"; exit 1; }
CKPT=$(echo "$ROW" | grep -o 'tinker://[^"]*sampler_weights/final' | head -1)
echo "$CKPT" > "$L/checkpoint.txt"
python3 - "$STAGE" "$CKPT" <<'EOF' || { echo "$(stamp) STOP: could not record $STAGE = $CKPT in qwen35/checkpoints.json"; exit 1; }
import json, sys
t = json.load(open("qwen35/checkpoints.json"))
t[sys.argv[1]] = sys.argv[2]
json.dump(t, open("qwen35/checkpoints.json", "w"), indent=1)
EOF
CKR=1
for k in 1 2 3 4 5; do  # a fresh table only on an explicit "no such file": a failed read never overwrites rows
  timeout 120 $M volume get -e MODAL_ENV_NAME --force based-answers qwen35/v3/CHECKPOINTS.md "$W/C.md" >/dev/null 2>"$W/C.err" && { CKR=0; break; }
  grep -qi "no such file\|not found" "$W/C.err" && { CKR=2; break; }
  sleep 30
done
R_CK=0
if [ "$CKR" = 1 ]; then  # scoring goes on; the row is added by hand and the scoring reported incomplete
  R_CK=1; echo "$(stamp) CHECKPOINTS.md cannot be read (a volume error): row not added (qwen35-$STAGE $CKPT); add it by hand"
else
  [ "$CKR" = 2 ] && printf '# Qwen3.5-397B-A17B: checkpoints\n\n| Stage | Sampler | Trained from | Data | Saved (UTC) |\n| --- | --- | --- | --- | --- |\n' > "$W/C.md"
  echo "| qwen35-$STAGE | \`$CKPT\` | \`$FROM\` | \`qwen35/$DATA\` | $(date -u '+%Y-%m-%d %H:%M') |" >> "$W/C.md"
  timeout 120 $M volume put -e MODAL_ENV_NAME -f based-answers "$W/C.md" qwen35/v3/CHECKPOINTS.md >/dev/null 2>&1 \
    || { R_CK=1; echo "$(stamp) CHECKPOINTS.md write failed (row: qwen35-$STAGE $CKPT); add it by hand"; }
fi
echo "$(stamp) $STAGE = $CKPT; scoring"
fp_ok() { grep -aq "^STATE ok" "$1"; }  # a launch failure, an unknown state or a changed serving state is not ok
# serving state before and after the scoring (qwen35/README.md, "Serving state")
bash qwen35/fingerprint.sh "before-$STAGE" > "$L/fp-before.log" 2>&1; R_FP1=$?; tail -1 "$L/fp-before.log"
[ "$R_FP1" = 0 ] && fp_ok "$L/fp-before.log" || R_FP1=1
# qwen35/README.md "Serving state": changed weights stop the line; nothing is scored on them
grep -aq "^STATE WEIGHTS" "$L/fp-before.log" && { echo "$(stamp) STOP: the weights changed (STATE WEIGHTS); not scored"; exit 1; }
# The scoring at the shipped sampling and the GLM part, started together; env -u: no scoring command
# inherits QWEN35_SAMPLING (the scoring is asked for with score.sh's own SAMPLING=k20). Requests in flight
# from qwen35/env.sh (the GLM part: QWEN35_GLM_REQUESTS).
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
  export_adapter || { echo "$(stamp) STOP: the adapter of $STAGE is not exported; not scored. By hand: export it (modal run -e MODAL_ENV_NAME qwen35/export_adapters.py --stage $STAGE --sampler $CKPT), then SERVER=private SAMPLING=k20 bash qwen35/score.sh $STAGE $CKPT; or score it on the production pool (SAMPLING=k20 bash qwen35/score.sh $STAGE $CKPT) and read the best stage there too"; exit 1; }
  echo "$(stamp) scoring $STAGE on $WHERE (stage key $KS)"
fi
# qwen35/README.md "Reports and records": every stage's adapter is copied to based-answers:/adapters/qwen35-<stage>/
# (qwen35/export_adapters.py checks it by SHA-256), as qwen35/bootstrap.sh does for sft; beside the scoring
export_adapter > "$L/export-run.log" 2>&1 &
S_EX=$!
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
env -u QWEN35_SAMPLING -u SAMPLING ${SV[@]+"${SV[@]}"} MEASURE_SAMPLE_CONCURRENCY=${QWEN35_GLM_REQUESTS:-30} bash qwen35/glm_part.sh "$STAGE" "$CKPT" > "$L/glm-part.log" 2>&1 &
S_GLM=$!
wait $S_K20; R_K20=$?
echo "$(stamp) scoring ended (shipped sampling; exit $R_K20): $(tail -1 "$L/score-k20.log"); the gate can be read now: bash qwen35/gate_report.sh <every stage from sft up to $STAGE, e.g. sft,r11,...,$STAGE>$GOPT"
wait $S_GLM; R_GLM=$?
wait $S_EX; R_EX=$?; echo "$(stamp) adapter export (exit $R_EX): $(tail -1 "$L/export-run.log" | cut -c1-200)"
bash qwen35/fingerprint.sh "after-$STAGE" > "$L/fp-after.log" 2>&1; R_FP2=$?; tail -1 "$L/fp-after.log"
[ "$R_FP2" = 0 ] && fp_ok "$L/fp-after.log" || R_FP2=1
echo "$(stamp) GLM part (exit $R_GLM): $(grep -a "GLM PART" "$L/glm-part.log" | tail -1)"
echo "$(stamp) gate, by hand: bash qwen35/gate_report.sh <every stage from sft up to $STAGE>$GOPT (the serving state of each verdict is read from qwen35/serving_states.json)"
if [ "$R_K20" = 0 ] && [ "$R_GLM" = 0 ] && [ "$R_FP1" = 0 ] && [ "$R_FP2" = 0 ] && [ "$R_CK" = 0 ] && [ "$R_EX" = 0 ]; then
  echo "$(stamp) scoring done (shipped sampling, $WHERE): $(tail -1 "$L/score-k20.log")"
else
  echo "$(stamp) SCORING INCOMPLETE for $STAGE: scoring exit $R_K20, GLM part exit $R_GLM, serving state before $R_FP1 and after $R_FP2 (0 = STATE ok), CHECKPOINTS.md write $R_CK, adapter export $R_EX"
  exit 1
fi
