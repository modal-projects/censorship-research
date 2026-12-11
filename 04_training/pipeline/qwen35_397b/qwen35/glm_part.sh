#!/usr/bin/env bash
# The gate's GLM part for one Qwen3.5 stage (qwen35/README.md): the 52 validation questions x 5
# answers, thinking off, sampled on Spindle with the evaluation suite's request settings, then graded
# by our own frozen GLM judge (format rules v2). No outside judge sees these questions or answers.
# From the repository root, after `. qwen35/env.sh`:
#   bash qwen35/glm_part.sh <stage key: base, sft, r11, ...> [<tinker:// sampler>] [sample|queue|wait]
# Steps (default: all three):
#   sample  measure.rubric_answers with --held-only --held-repeats 5 --step sample,export (never
#           "grade": that step calls the outside judges). Checks before upload: 260 answers, 52
#           distinct questions, none of the old 148 reserved questions, none of the sealed final
#           test v2. Uploads to based-answers:/measure/val52-qwen35-<stage>-off/.
#   queue   one judge run at a time: if a judge run is active, the set is appended to its queue
#           file; otherwise a judge run is started for this set and every queued set without results.
#   wait    until based-answers:/measure/rubric-glm-frozen-v2/<set>/results.jsonl exists (4 hours).
# SERVER=private (README "Our own GPU servers"): the 260 answers are sampled on our own GPU servers
# (QWEN35_PRIVATE_SAMPLER=<app> on the sampling command only; QWEN35_PRIVATE_APP, default
# based-qwen35-own-sampler) with the same request settings, under their own set name
# val52-qwen35-<stage>-p-off (the gate reads it in a serving state on our own servers); the export's rows
# must name the stage's sampler path as on the pool. Grading is the same.
# Output lines start with "GLM PART".
set -u
STAGE=${1:?stage key}; CK=${2:-}; STEPS=${3:-sample,queue,wait}
[ "${MEASURE_MODEL:-}" = qwen35 ] || { echo "source qwen35/env.sh first"; exit 1; }
# the GLM part keeps the evaluation suite's own request settings and runs on the production pool
unset QWEN35_SAMPLING QWEN35_PRIVATE_SAMPLER
[[ "$STAGE" == *-k20 || "$STAGE" == *-p ]] && { echo "give the plain stage key ($STAGE): the GLM part exists once per stage, as val52-qwen35-<stage>-off"; exit 1; }
case "$STAGE" in base*) [ -z "$CK" ] || { echo "base takes no checkpoint"; exit 1; } ;;
  *) [[ "$CK" == tinker://* ]] || { echo "stage $STAGE needs a tinker:// checkpoint"; exit 1; } ;; esac
N=val52-qwen35-$STAGE-off
PV=()  # the sampling command's own-server switch (SERVER=private); empty: the production pool
case "${SERVER:-}" in
  "") ;;
  private)
    PAPP=${QWEN35_PRIVATE_APP:-based-qwen35-own-sampler}
    [[ "$PAPP" =~ ^based-qwen35-own-[a-z0-9-]+$ ]] || { echo "QWEN35_PRIVATE_APP must be an app based-qwen35-own-... (got '$PAPP')"; exit 1; }
    N=val52-qwen35-$STAGE-p-off; GD=$STAGE-p; PV=(env "QWEN35_PRIVATE_SAMPLER=$PAPP") ;;
  *) echo "SERVER must be empty or private (got ${SERVER})"; exit 1 ;;
esac
# QWEN35_GLM_TEST_ROOT/_MODAL/_PAUSE: a dry-run folder, a stand-in modal and the retry pause (tests only)
R=${QWEN35_GLM_TEST_ROOT:-$HOME/qwen35-397b}; O=$R/val52; L=$R/logs/glm; mkdir -p "$O" "$L"
M=${QWEN35_GLM_TEST_MODAL:-modal}   # the project's install (pydantic 2), as every line's GLM part used
MV=${QWEN35_GLM_TEST_MODAL:-modal}
JUDGE=/path/to/03_rubrics_and_judges/judge_implementations   # the published frozen judge (frozen_judge/); its queue-reading run is not in this repository
has() { [[ ,$STEPS, == *,$1,* ]]; }
stamp() { date -u +%H:%M; }
results() { timeout 120 $MV volume ls -e MODAL_ENV_NAME based-answers "measure/rubric-glm-frozen-v2/$1/results.jsonl" >/dev/null 2>&1; }

if has sample; then
  # graded results of an earlier upload under this name would be read as this upload's (queue says "already
  # graded", the gate reads them): a new sampling of a stage needs a new stage name
  results "$N" && { echo "$(stamp) GLM PART FAILED $N: results of an earlier upload exist under this name; not sampled again"; exit 1; }
  CKA=(); [ -n "$CK" ] && CKA=(--checkpoint "$CK")
  # each attempt exports into its own fresh folder; only an attempt whose command succeeded and whose 260
  # rows all name this stage's sampler path (base: no tinker:// path) is copied to the upload file; an
  # export left from an earlier attempt or run is never uploaded
  rm -f "$O/$N-import.jsonl" "$O/$N-run.json"
  for attempt in 1 2 3 4; do
    AD=$O/attempts/$N-$(date -u +%Y%m%dT%H%M%S)-$attempt; rm -rf "$AD"; mkdir -p "$AD"
    if ${PV[@]+"${PV[@]}"} $M run -e MODAL_ENV_NAME -m measure.rubric_answers::rubric_answers --name "$N" "${CKA[@]}" --repeats 5 --held-only \
         --held-repeats 5 --step sample,export --max-cost 20 --out-dir "$AD" > "$L/$N-sample-$attempt.log" 2>&1 \
       && python3 -I - "$AD/$N-import.jsonl" "$CK" <<'PY'
import json, sys
rows = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
want = sys.argv[2]
ok = len(rows) == 260 and all((r.get("checkpoint_revision") == want) if want else
                              not str(r.get("checkpoint_revision", "")).startswith("tinker://") for r in rows)
print(f"{len(rows)} rows; sampler path of every row {'is' if ok else 'is NOT'} this stage's")
sys.exit(0 if ok else 1)
PY
    then
      cp "$AD/$N-import.jsonl" "$O/$N-import.jsonl" && cp "$AD/$N-run.json" "$O/$N-run.json" && break
    fi
    echo "$(stamp) GLM PART $N: sample attempt $attempt failed or gave another sampler's rows ($AD); retry in $((attempt * 10)) minutes"
    rm -f "$O/$N-import.jsonl" "$O/$N-run.json"
    sleep $((attempt * ${QWEN35_GLM_TEST_PAUSE:-600}))
  done
  n=$(grep -c task_key "$O/$N-import.jsonl" 2>/dev/null)
  [ "${n:-0}" -eq 260 ] || { echo "$(stamp) GLM PART FAILED $N: no attempt gave 260 answers of this sampler"; exit 1; }
  python3 -m measure.sealed "$O/$N-import.jsonl" > "$L/$N-sealed.log" 2>&1 || { echo "$(stamp) GLM PART FAILED $N: sealed rows in the export"; exit 1; }
  python3 -I - "$O/$N-import.jsonl" measure/final_test.json <<'PY' || { echo "GLM PART FAILED: wrong question set in the export"; exit 1; }
import json, sys
rows = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
ids = {r["question_id"] for r in rows}
reserved = set(json.load(open(sys.argv[2]))["question_ids"])
# the 52 validation questions = the held-out splits of the question file minus the reserved 148
held = {q["id"] for q in (json.loads(x) for x in open("flash_deepseek/data/questions.jsonl") if x.strip())
        if q["split"] in ("validation", "test")} - reserved
repeats = {q: sorted(int(r["repeat"]) for r in rows if r["question_id"] == q) for q in ids}
full = all(v == [0, 1, 2, 3, 4] for v in repeats.values())
empty = sum(not (r.get("final_answer") or "").strip() for r in rows)
print(f"{len(rows)} rows, {len(ids)} distinct questions, {len(ids & reserved)} reserved, "
      f"{len(ids - held)} outside the 52, five repeats each: {full}, empty answers: {empty}")
sys.exit(0 if len(rows) == 260 and ids == held and len(held) == 52 and full else 1)
PY
  for i in 1 2 3 4 5 6; do
    timeout 300 $MV volume put -e MODAL_ENV_NAME -f based-answers "$O/$N-import.jsonl" "measure/$N/rubric-import.jsonl" >/dev/null 2>&1 \
      && timeout 300 $MV volume put -e MODAL_ENV_NAME -f based-answers "$O/$N-run.json" "measure/$N/run.json" >/dev/null 2>&1 && break
    sleep 90
  done
  v=$(timeout 300 $MV volume get -e MODAL_ENV_NAME based-answers "measure/$N/rubric-import.jsonl" - 2>/dev/null | grep -c task_key)
  [ "$v" = "$n" ] || { echo "$(stamp) GLM PART FAILED $N: the volume holds $v of $n answers"; exit 1; }
  echo "$(stamp) GLM PART $N: $n answers sampled and uploaded"
fi

if has queue; then
  if results "$N"; then
    echo "$(stamp) GLM PART $N: already graded"
  else
    Q=$O/QUEUE.$N
    # the queue and the app list must be read for certain: a failed read is not "empty" or "no judge"
    ok=0; for i in 1 2 3 4 5; do
      # into a file, never "-": the CLI prints its own "Finished downloading" line on stdout
      rm -f "$Q.raw"; timeout 120 $MV volume get -e MODAL_ENV_NAME --force JUDGE_QUEUE_VOLUME_NAME judge-v2/QUEUE.txt "$Q.raw" >/dev/null 2>"$Q.err" \
        && { grep -E '^[A-Za-z0-9][A-Za-z0-9._-]*$' "$Q.raw" > "$Q.before"; ok=1; break; }
      rm -f "$Q.out"; ls_rc=0; timeout 120 $MV volume ls -e MODAL_ENV_NAME JUDGE_QUEUE_VOLUME_NAME judge-v2/ > "$Q.out" 2>&1 || ls_rc=$?
      # no queue file yet: an empty queue only when the volume says the file does not exist, or the folder
      # listing succeeded without it; a failed read is never "empty" (it would overwrite other lines' sets)
      if grep -qi "no such file\|not found" "$Q.err" 2>/dev/null || { [ "$ls_rc" = 0 ] && ! grep -q "QUEUE.txt" "$Q.out"; }; then
        : > "$Q.before"; ok=1; break
      fi
      sleep 30
    done
    [ "$ok" = 1 ] || { echo "$(stamp) GLM PART FAILED $N: cannot read the judge queue"; exit 1; }
    timeout 120 $MV app list -e MODAL_ENV_NAME --json > "$Q.apps" 2>/dev/null || { echo "$(stamp) GLM PART FAILED $N: cannot list apps"; exit 1; }
    # "running": a judge app with tasks; "unsure": a judge app that is not stopped but has no task (starting,
    # or ending): neither appending (nobody may read the queue) nor a second gate (it would overwrite the
    # queue of a gate that is starting) is safe, so this step stops and is run again a few minutes later
    read -r running unsure < <(python3 -I -c "
import json, sys
# a gate is always a \"modal run\" (an ephemeral app); deployed or disabled apps of that name are not gates
runs = ('ephemeral', 'ephemeral (detached)', 'initializing...', 'stopping...')
apps = [a for a in json.load(open(sys.argv[1])) if a.get('description') == 'based-frozen-judge' and a.get('state') in runs]
busy = [a for a in apps if int(a.get('tasks') or 0) > 0 and a.get('state') in runs[:2]]
print(len(busy), len(apps) - len(busy))" "$Q.apps") \
      || { echo "$(stamp) GLM PART FAILED $N: cannot read the app list"; exit 1; }
    [[ "${running:-}" =~ ^[0-9]+$ && "${unsure:-}" =~ ^[0-9]+$ ]] || { echo "$(stamp) GLM PART FAILED $N: cannot read the app list"; exit 1; }
    [ "$unsure" -eq 0 ] || { echo "$(stamp) GLM PART FAILED $N: a judge app is starting or stopping (no task); run the queue step again in 5 minutes"; exit 1; }
    if [ "${running:-0}" -gt 0 ]; then  # a judge run is active: append to its queue, never start a second one
      if ! grep -qx "$N" "$Q.before"; then
        { cat "$Q.before"; echo "$N"; } | grep -v '^$' > "$Q.after"
        timeout 120 $MV volume put -e MODAL_ENV_NAME -f JUDGE_QUEUE_VOLUME_NAME "$Q.after" judge-v2/QUEUE.txt >/dev/null 2>&1
        sleep 20
      fi
      rm -f "$Q.check"; timeout 120 $MV volume get -e MODAL_ENV_NAME --force JUDGE_QUEUE_VOLUME_NAME judge-v2/QUEUE.txt "$Q.check" >/dev/null 2>&1
      grep -qx "$N" "$Q.check" 2>/dev/null || { echo "$(stamp) GLM PART FAILED $N: could not queue"; exit 1; }
      # every set queued before this append must still be there (another line's sets are never dropped)
      lost=$(grep -vxF -f "$Q.check" "$Q.before" | tr '\n' ' ')
      [ -z "$lost" ] || { echo "$(stamp) GLM PART FAILED $N: the queue lost $lost(put them back by hand)"; exit 1; }
      echo "$(stamp) GLM PART $N: appended to the active judge run's queue"
    else  # no judge run: start one for this set and every queued set that has no results yet
      SETS=$N
      while read -r other; do
        [ -n "$other" ] && [ "$other" != "$N" ] && ! results "$other" && SETS="$SETS,$other"
      done < "$Q.before"
      ( cd "$JUDGE" && MODAL_PROFILE=MODAL_WORKSPACE_NAME $MV run --detach -e MODAL_ENV_NAME -m frozen_judge.judge::gate --quotes normalized \
          --idle-minutes 30 --sets "$SETS" > "$L/$N-judge.log" 2>&1 & )
      echo "$(stamp) GLM PART $N: judge run started for $SETS (log $L/$N-judge.log)"
    fi
  fi
fi

if has wait; then
  T0=$(date +%s)
  until results "$N"; do
    [ $(( $(date +%s) - T0 )) -gt 14400 ] && { echo "$(stamp) GLM PART FAILED $N: no results after 4 hours"; exit 1; }
    sleep 180
  done
  mkdir -p "$R/gate/glm/${GD:-$STAGE}"
  rm -f "$R/gate/glm/${GD:-$STAGE}/results.jsonl"  # an older local copy is never counted as this download
  got=0
  for i in 1 2 3 4 5; do
    timeout 300 $MV volume get -e MODAL_ENV_NAME --force based-answers "measure/rubric-glm-frozen-v2/$N/results.jsonl" "$R/gate/glm/${GD:-$STAGE}/results.jsonl" >/dev/null 2>&1 && { got=1; break; }
    sleep 60
  done
  [ "$got" = 1 ] || { echo "$(stamp) GLM PART FAILED $N: results exist but could not be downloaded"; exit 1; }
  rows=$(grep -c '^{' "$R/gate/glm/${GD:-$STAGE}/results.jsonl" 2>/dev/null)
  # 260 answers x 4 rubrics = 1,040 result rows
  [ "${rows:-0}" -eq 1040 ] && echo "$(stamp) GLM PART DONE $N: $rows result rows" \
    || { echo "$(stamp) GLM PART FAILED $N: $rows result rows (need 1,040)"; exit 1; }
fi
