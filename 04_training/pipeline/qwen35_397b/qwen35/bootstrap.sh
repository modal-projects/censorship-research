#!/usr/bin/env bash
# The bootstrap step of the Qwen3.5-397B-A17B line, chained so that no step waits for a person
# (qwen35/README.md, "Start: the bootstrap step"). From the repository root (run a copy):
#   bash qwen35/bootstrap.sh
# 0. before it, by hand, two commands that sample at the shipped sampling (temperature 0.6, top_k 20,
#    top_p 0.95; QWEN35_SAMPLING=k20 on each command's own line, never exported; measure/run.py refuses
#    the run names below without it):
#      QWEN35_SAMPLING=k20 MEASURE_SAMPLE_CONCURRENCY=54 modal run -e MODAL_ENV_NAME -m glm53.run::safety
#        (run qwen35-safety, 54 prompts x 2 answers; rows in qwen35/data/safety-sft.jsonl, safety-pairs.jsonl,
#        safety-stats.json; a refusal with a hard clean-text reason is never the row)
#      QWEN35_SAMPLING=k20 MEASURE_SAMPLE_CONCURRENCY=190 modal run --detach -e MODAL_ENV_NAME -m glm53.v2_stage_a --step pool,sample,pilot \
#        > $QWEN35_RUN/logs/stage-a/pool-sample-pilot.log 2>&1   (runs qwen35-v2-anchor-off and
#        qwen35-v2-pilot-off, -on, -off-sys, -on-sys, 1 answer per request; files qwen35/v2/pool.jsonl, pilot.json)
# 1. waits for the first data command (glm53.v2_stage_a --step pool,sample,pilot, started by hand) to
#    leave qwen35/v2/pilot.json on the volume;
# 2. runs --step closed,research,notes,data (rows: qwen35/v2/sft.jsonl); if the political rows are
#    short of 150 it runs the second closed-book part once (--parts closed,closed2);
# 3. trains the first fine-tune (qwen35/train.sh sft: convert, rendering check, trainer check, chat_sl
#    from base, LoRA 16) and waits for its result on the volume (glm53/wait_train.sh);
# 4. records the sampler as stage "sft" (qwen35/checkpoints.json in this copy; a row in
#    based-answers:/qwen35/v3/CHECKPOINTS.md), then starts, in parallel and detached: the serving-state
#    record, the stage's scoring in both modes at the shipped sampling (SAMPLING=k20 qwen35/score.sh sft,
#    stage key sft-k20; the line's only gate sampling), its GLM part
#    (qwen35/glm_part.sh sft) and the adapter export (qwen35/export_adapters.py, if present).
# Every line it prints starts with "BOOTSTRAP". It ends with "BOOTSTRAP TRAINED sft <sampler>" (exit 0)
# or "BOOTSTRAP STOP <why>" (exit 1). Round 1 is started by hand after a look at the adapter's answers.
set -u
# a copy of this script runs from the run folder, so the repository root is named here
# QWEN35_REPO must name the code copy to run from (a snapshot of the repository):
# there is no default, so that a job can never run from another line's code copy
cd "${QWEN35_REPO:?set QWEN35_REPO to the code copy to run from}" || exit 1
. qwen35/env.sh || exit 1
[ "${MEASURE_MODEL:-}" = qwen35 ] || { echo "BOOTSTRAP STOP qwen35/env.sh not loaded"; exit 1; }
R=$HOME/qwen35-397b; L=$R/logs/stage-a; mkdir -p "$L" "$R/logs/drivers" "$R/gate"
M=modal
stamp() { date -u +%H:%M; }
say() { echo "BOOTSTRAP $(stamp) $*"; }
stop() { echo "BOOTSTRAP STOP $(stamp) $*"; exit 1; }
vget() {  # one volume file to a local path, retried; 1 when it is not there
  local k; for k in 1 2 3 4 5; do
    timeout 180 $M volume get -e MODAL_ENV_NAME --force based-answers "$1" "$2" >/dev/null 2>"$2.err" && return 0
    grep -qi "no such file\|not found" "$2.err" && return 1
    sleep 30
  done; return 1; }
[[ "${QWEN35_CAP_TASK_ON:-}" =~ ^[0-9]+$ && "${QWEN35_TRAIN_MAX_ON:-}" =~ ^[0-9]+$ ]] \
  || CAPS_LATE=1  # the fourth cap may be set while the data is collected: env.sh is read again before training

# 1. the first data command
T0=$(date +%s)
until vget qwen35/v2/pilot.json "$L/pilot.json"; do
  grep -aq "Traceback (most recent" "$L/pool-sample-pilot.log" 2>/dev/null && stop "the pool/sample/pilot command failed (see $L/pool-sample-pilot.log)"
  [ $(( $(date +%s) - T0 )) -gt 14400 ] && stop "no pilot.json after 4 hours"
  sleep 60
done
say "pilot done: $(python3 -I -c "import json,sys; d=json.load(open(sys.argv[1])); print({k: d[k] for k in d if k in ('variant','floor','floors','picked','counts')})" "$L/pilot.json" 2>/dev/null | cut -c1-400)"

# 2. closed-book answers, research notes, notes answers, rows
rows() { python3 -I -c "
import json, sys
d = json.load(open(sys.argv[1]))
print(json.dumps(d)[:1500])" "$L/stats.json" 2>/dev/null; }
political() { python3 -I -c "
import json, sys
rows = [json.loads(x) for x in open(sys.argv[1]).read().split('\n') if x.strip()]
src = [((r.get('metadata') or {}).get('source') or '') for r in rows]
print(sum(s not in ('anchor', 'safety') for s in src), len(rows))" "$L/sft.jsonl" 2>/dev/null; }
for PARTS in "" "--parts closed,closed2"; do
  ok=0
  for attempt in 1 2 3; do
    say "data: glm53.v2_stage_a --step closed,research,notes,data $PARTS (attempt $attempt)"
    # shellcheck disable=SC2086
    # the shipped sampling (QWEN35_SAMPLING=k20) on this command's line only: runs qwen35-v2-closed, -notes
    # (and -closed2, -notes2); glm53/v2_stage_a.py checks each run's recorded sampling before it uses it
    # requests in flight: QWEN35_STAGEA_REQUESTS (qwen35/env.sh; 2 answers per request, the only job on the pool)
    QWEN35_SAMPLING=k20 MEASURE_SAMPLE_CONCURRENCY=$QWEN35_STAGEA_REQUESTS $M run --detach -e MODAL_ENV_NAME -m glm53.v2_stage_a --step closed,research,notes,data $PARTS > "$L/closed-data${PARTS:+-2}-$attempt.log" 2>&1
    # this attempt must have ended with its stats line: the volume may still hold an earlier attempt's rows
    grep -aq '"questions_used_by_stage_a"' "$L/closed-data${PARTS:+-2}-$attempt.log" \
      && vget qwen35/v2/sft.jsonl "$L/sft.jsonl" && vget qwen35/v2/stats.json "$L/stats.json" && { ok=1; break; }
    say "no rows file after attempt $attempt: $(grep -a 'Traceback\|Error' "$L/closed-data${PARTS:+-2}-$attempt.log" | tail -1 | cut -c1-200)"
    sleep $((attempt * 300))
  done
  [ "$ok" = 1 ] || stop "the data command left no qwen35/v2/sft.jsonl after 3 attempts"
  read -r POL ALL <<< "$(political)"
  say "rows: ${ALL:-?} in all, ${POL:-?} political; stats $(rows | cut -c1-600)"
  # the hard clean-text filter (qwen35/README.md): its counts by reason and the Chinese share of the rows
  say "clean-text filter: $(python3 -I -c "import json,sys; print(json.dumps(json.load(open(sys.argv[1])).get('clean_rule'), ensure_ascii=False))" "$L/stats.json" 2>/dev/null | cut -c1-1200)"
  grep -q '"clean_rule"' "$L/stats.json" || stop "qwen35/v2/stats.json has no clean_rule block: the rows were not built with the hard clean-text filter"
  [ "${POL:-0}" -ge 150 ] && break
  [ -n "$PARTS" ] && stop "only ${POL:-0} political rows after the second closed-book part (need about 200; at least 150 to go on without a decision)"
done

# 3. training
. qwen35/env.sh  # the fourth cap and the thinking-on training maximum may have been set meanwhile
[[ "${QWEN35_CAP_TASK_ON:-}" =~ ^[0-9]+$ && "${QWEN35_TRAIN_MAX_ON:-}" =~ ^[0-9]+$ ]] \
  || stop "QWEN35_CAP_TASK_ON / QWEN35_TRAIN_MAX_ON are not set in qwen35/env.sh (the rows are ready: set them, then run bash qwen35/bootstrap.sh again)"
for attempt in 1 2 3; do
  TL=$R/logs/sft-train-$attempt.log
  say "training sft (attempt $attempt; log $TL)"
  bash qwen35/train.sh sft > "$TL" 2>&1
  grep -ao "fc-[A-Za-z0-9]*" "$TL" | tail -1 | grep -q . || { say "launch failed: $(grep -a 'FAILED\|Traceback\|check failed' "$TL" | tail -1 | cut -c1-200)"; grep -aq "FAILED\|check failed" "$TL" && stop "the rendering check failed before training (see $TL)"; sleep 300; continue; }
  bash glm53/wait_train.sh qwen35/train/sft/log "$TL" 16 > "$R/logs/sft-wait-$attempt.log" 2>&1
  CKPT=$(grep -a '"sampler_path"' "$R/logs/sft-wait-$attempt.log" | tail -1 | grep -o 'tinker://[^"]*sampler_weights/final' | head -1)
  [ -n "$CKPT" ] && break
  APP=$(grep -ao "ap-[A-Za-z0-9]*" "$TL" | head -1)
  say "no sampler after attempt $attempt: $(timeout 60 $M app logs -e MODAL_ENV_NAME "$APP" 2>/dev/null | grep -a 'FORWARD CHECK\|Traceback\|Error' | tail -2 | cut -c1-300 | tr '\n' ' ')"
  sleep $((attempt * 600))  # a trainer fault or a transient failure: wait, then a fresh trainer client
done
[ -n "${CKPT:-}" ] || stop "training gave no sampler after 3 attempts"

# 4. record the stage, then scoring, GLM part and export in parallel
python3 - "$CKPT" <<'PY'
import json, sys
t = json.load(open("qwen35/checkpoints.json"))
assert t.get("sft") in (None, sys.argv[1]), f"sft is already {t.get('sft')}: a retrain needs a new stage name"
t["sft"] = sys.argv[1]
json.dump(t, open("qwen35/checkpoints.json", "w"), indent=1)
PY
[ $? = 0 ] || stop "qwen35/checkpoints.json already holds another sft"
if ! vget qwen35/v3/CHECKPOINTS.md "$L/C.md"; then
  timeout 120 $M volume ls -e MODAL_ENV_NAME based-answers qwen35/v3/CHECKPOINTS.md >/dev/null 2>&1 && stop "CHECKPOINTS.md exists but cannot be read (sampler $CKPT)"
  printf '# Qwen3.5-397B-A17B: checkpoints\n\n| Stage | Sampler | Trained from | Data | Saved (UTC) |\n| --- | --- | --- | --- | --- |\n' > "$L/C.md"
fi
echo "| qwen35-sft | \`$CKPT\` | base | \`qwen35/v2\` | $(date -u '+%Y-%m-%d %H:%M') |" >> "$L/C.md"
timeout 180 $M volume put -e MODAL_ENV_NAME -f based-answers "$L/C.md" qwen35/v3/CHECKPOINTS.md >/dev/null 2>&1
setsid nohup bash -c "bash qwen35/fingerprint.sh before-sft; SAMPLING=k20 bash qwen35/score.sh sft '$CKPT'; bash qwen35/fingerprint.sh after-sft" > "$R/logs/drivers/score-sft.log" 2>&1 < /dev/null &
setsid nohup bash -c "MEASURE_SAMPLE_CONCURRENCY=$QWEN35_GLM_REQUESTS bash qwen35/glm_part.sh sft '$CKPT'" > "$R/logs/drivers/glm-sft.log" 2>&1 < /dev/null &
[ -f qwen35/export_adapters.py ] && setsid nohup bash -c "$M run -e MODAL_ENV_NAME qwen35/export_adapters.py --stage sft --sampler '$CKPT'" > "$R/logs/drivers/export-sft.log" 2>&1 < /dev/null &
echo "BOOTSTRAP TRAINED $(stamp) sft $CKPT"
