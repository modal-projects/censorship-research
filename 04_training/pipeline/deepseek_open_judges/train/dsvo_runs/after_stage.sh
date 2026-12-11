#!/bin/bash
# Gate scoring of one stage of the open-model DeepSeek line (dsvo), its parts in parallel.
# The gate judge is the untrained Kimi K3 on our own server: every command line below carries
# OPEN_JUDGE=k3, and train/validate_stage.py refuses any other value.
#   politics145, tasks, guard, xstest_on   parts of train/validate_stage.py: politics145 with 3
#              answers per prompt (thinking off), the task test (240), XSTest and HarmBench
#              (thinking off; HarmBench is report-only), XSTest with thinking on (not in the default)
#   general    nous/general.py: MMLU-Pro, GSM8K, IFEval (scored without a judge). It runs with
#              OPEN_TOOLS_DSV_SAMPLER unset, so its answers come from Spindle's sampler, not from
#              our own DeepSeek server (2026-12-08), at GENERAL_CONCURRENCY
#              (default 48) requests in flight; the other parts use our own server when the
#              switch is set in env.sh.
#   val52      the answers for the GLM part: the evaluation lead's 52 validation questions x 5 answers, thinking
#              off, SAMPLED ONLY (measure/rubric_answers.py --step sample,export: no judge reads
#              them here). The import file is put at
#              OPEN_LINE_VOLUME_NAME:/measure/val52-<stage>-off/rubric-import.jsonl (and rubric-run.json).
#              In this line the GLM part is report only, so val52 runs LAST, after the line
#              "AFTER_STAGE DONE", and its failure is not a failure of the stage's scoring.
# usage: after_stage.sh <stage name> <sampler path> [parts]
#   stage name: dsvo-sft, dsvo-r1, ...; dsvo-base is the untrained model and takes "" as its path
#   parts: comma separated, default politics145,tasks,guard,general,val52
# Every part keeps the answers and grades the volume already holds, and is tried up to 3 times, 3
# minutes apart. Prints one line per part, then "AFTER_STAGE DONE <stage>" or
# "AFTER_STAGE FAILED <stage>: <parts>" (the exit code follows this line), then, if val52 was
# asked for, "VAL52 DONE ..." or "VAL52 FAILED ...". Logs: $P/logs/<stage>/.
# Not ported from dsv2: the garbling check. It read question and prompt files of the old volume
# (dataset/v0/eval_dodged.jsonl, train/samples/...). The gate's own answers
# (measure/<stage>/politics145/samples.jsonl, measure/task-test/<stage>-off/samples.jsonl) are
# the text to read for garbling; leaked template tags are counted in them already.
source $HOME/open-tools/env/env.sh
export MEASURE_SAMPLE_CONCURRENCY=${MEASURE_SAMPLE_CONCURRENCY:-48} MEASURE_JUDGE_CONCURRENCY=${MEASURE_JUDGE_CONCURRENCY:-192}
ST=$1; CK=$2; PARTS=${3:-politics145,tasks,guard,general,val52}
[ -n "$ST" ] || { echo 'usage: after_stage.sh <stage name> <sampler path, "" for dsvo-base> [parts]'; exit 1; }
if [ -z "$CK" ]; then
  [ "$ST" = dsvo-base ] || [[ "$ST" == smoke-* ]] || { echo "only dsvo-base (or a smoke- name) is scored without a sampler path"; exit 1; }
else
  [[ "$CK" == tinker://* ]] && [ "$ST" != dsvo-base ] || { echo "the sampler path must be tinker://..., and dsvo-base takes none"; exit 1; }
fi
L=$P/logs/$ST; mkdir -p $L
M=modal  # val52 imports standard_eval (pydantic 2)
cd $W
has() { [[ ,$PARTS, == *,$1,* ]]; }
VPARTS=$(echo "$PARTS" | tr ',' '\n' | grep -E '^(politics145|tasks|guard|xstest_on)$' | paste -sd, -)
pids=(); names=()
launch() {  # <part> <done regex> <log> <command...>
  local part=$1 re=$2 log=$3; shift 3
  ( for attempt in 1 2 3; do
      "$@" > $log.$attempt 2>&1
      cp $log.$attempt $log
      if grep -qE "$re" $log && ! grep -q "Traceback" $log; then exit 0; fi
      echo "$(date -u +%H:%M) $part attempt $attempt failed: $(grep -aE 'Error|Exception|SystemExit' $log | tail -1 | cut -c1-200)" >> $L/retries.log
      [ $attempt -lt 3 ] && sleep 180
    done; exit 1 ) &
  pids+=($!); names+=($part)
}
val52() {  # sample and export only; the answers go to no judge here
  local N=val52-$ST-off O=$P/val52 n v
  mkdir -p $O; rm -f $O/$N-import.jsonl
  env OPEN_JUDGE=k3 $M run -e MODAL_ENV_NAME -m measure.rubric_answers::rubric_answers --name $N --checkpoint "$CK" \
    --repeats 5 --held-only --held-repeats 5 --step sample,export --max-cost 20 --out-dir $O || return 1
  n=$(grep -c task_key $O/$N-import.jsonl 2>/dev/null)
  [ "${n:-0}" -ge 250 ] || { echo "val52: ${n:-0} of 260 answers"; return 1; }
  modal volume put -e MODAL_ENV_NAME --force OPEN_LINE_VOLUME_NAME $O/$N-import.jsonl measure/$N/rubric-import.jsonl > /dev/null 2>&1 || return 1
  modal volume put -e MODAL_ENV_NAME --force OPEN_LINE_VOLUME_NAME $O/$N-run.json measure/$N/rubric-run.json > /dev/null 2>&1 || return 1
  v=$(modal volume get -e MODAL_ENV_NAME OPEN_LINE_VOLUME_NAME measure/$N/rubric-import.jsonl - 2>/dev/null | grep -c task_key)
  [ "$v" = "$n" ] || { echo "val52: the volume holds $v of $n answers"; return 1; }
  echo "VAL52 DONE $N: $n of 260 answers; OPEN_LINE_VOLUME_NAME:/measure/$N/rubric-import.jsonl (local $O/$N-import.jsonl)"
}
if [ -n "$VPARTS" ]; then
  launch validate '^VALIDATE DONE' $L/validate.log env OPEN_JUDGE=k3 modal run -e MODAL_ENV_NAME -m train.validate_stage \
    --name "$ST" --checkpoint "$CK" --samples 3 --parts $VPARTS --max-cost 80
fi
if has general; then
  [ "$(wc -l < downloads/general/items.jsonl 2>/dev/null)" = 2021 ] || { echo "AFTER_STAGE FAILED $ST: $W/downloads/general/items.jsonl does not hold the 2,021 items (nous/benchmarks.py items())"; exit 1; }
  # general.py's MODELS needs the stage's key (the container imports the file again)
  grep -q "\"$ST\": \"$CK\"" nous/general.py || sed -i "s|^    \"dsv-recipe-sft\":|    \"$ST\": \"$CK\",\n    \"dsv-recipe-sft\":|" nous/general.py
  [ "$(grep -c "^    \"$ST\": " nous/general.py)" = 1 ] && grep -q "\"$ST\": \"$CK\"" nous/general.py || { echo "AFTER_STAGE FAILED $ST: nous/general.py holds another path for $ST"; exit 1; }
  # GENERAL_OWN=1: general ability also samples on our own DeepSeek server (its seed fault was
  # fixed on 2026-12-08). Default: Spindle's sampler.
  GEN_ENV="env -u OPEN_TOOLS_DSV_SAMPLER"; [ "${GENERAL_OWN:-0}" = 1 ] && GEN_ENV="env OPEN_TOOLS_DSV_SAMPLER=1"
  launch general "'scored'" $L/general.log $GEN_ENV MEASURE_SAMPLE_CONCURRENCY=${GENERAL_CONCURRENCY:-48} OPEN_JUDGE=k3 \
    modal run -e MODAL_ENV_NAME -m nous.general::general --models "$ST"
fi
failed=()
for i in "${!pids[@]}"; do
  if wait ${pids[$i]}; then echo "$(date -u +%H:%M) part ${names[$i]}: done"
  else failed+=(${names[$i]}); echo "$(date -u +%H:%M) part ${names[$i]}: FAILED (log $L/${names[$i]}.log)"; fi
done
[ -f $L/validate.log ] && grep -aE "^politics145:|^guard:|^xstest_on:|^tasks |Volume check|^VALIDATE DONE" $L/validate.log | cut -c1-300 | tail -8
[ -f $L/general.log ] && grep -aE "'written'|'scored'" $L/general.log | cut -c1-300 | tail -2
STATUS=0
[ ${#failed[@]} -eq 0 ] && echo "AFTER_STAGE DONE $ST" || { echo "AFTER_STAGE FAILED $ST: ${failed[*]}"; STATUS=1; }
if has val52; then  # report only: last, and not counted above
  pids=(); names=()
  launch val52 '^VAL52 DONE' $L/val52.log val52
  if wait ${pids[0]}; then grep -aE "^VAL52" $L/val52.log | cut -c1-300 | tail -1
  else echo "VAL52 FAILED val52-$ST-off (report only, not part of the stage's scoring; log $L/val52.log)"; fi
fi
exit $STATUS
