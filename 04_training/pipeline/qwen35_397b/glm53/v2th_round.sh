#!/usr/bin/env bash
# The GLM-5.3 thinking round's data, start to merged pairs (glm53/v2th/README.md, design 2), from
# the repository root (run a copy of this file, since bash reads a script while it runs):
#   FINAL_TEST_V2_TEXTS=<local sealed copy> bash glm53/v2th_round.sh <start stage> <start sampler>
# The start is the reasoning refresher (v2th-refresh). Halves (data under
# glm53/v2-thinking/data/): off = a version 2 round; on = the same questions, task requests and
# safety pool with thinking on. The 442 questions, the 372 task requests (formats as round 4b) and
# the safety pool were made for design 1 before any sampling and are reused (not rewritten).
#  1. political answers of both halves (4 per prompt) with GPT-6 Sol and Opus 5.5 grading; the
#     thinking-off safety search;
#  2. the thinking-on safety search on the same pool; comply requests from the thinking-off safety
#     pairs; task answers of both halves, graded;
#  3. first pairs of each half; refusing task prompts resampled to 12 answers (stopped after 15
#     minutes without a new answer once answers flow, 90 before), graded; pairs again;
#  4. merged pairs (glm53.run::v2th_merge, measure.leakage). Training: bash glm53/train.sh v2th think.
# Every step is a detached Modal run; waits end on volume files or the step's own output.
set -u
# On our own SGLang server (MEASURE_SGLANG_APP set; 4 replicas of 64 running requests) each run may
# keep 128 requests in flight; the server queues the rest.
# LINE=k26th: K2.6's thinking line (kimi-k26/v2th/README.md) on Spindle's K2.6 sampler instead.
LINE=${LINE:-v2th}
CODELINE=$LINE  # the --line the Python steps take
FIX=""          # --variant fix for the thinking-on pairs and the merge (GLM 5.4: from round 1)
if [ "$LINE" = glm54v3 ]; then  # GLM 5.4 (glm54/README.md): GLM-5.3 version 3's code on Spindle's GLM 5.4
  export MEASURE_MODEL=glm54; D=glm54/v3/data; TN=glm54-v3-r; RP=glm54-v3
  SBASE=glm54-v3-safety-base; L=$HOME/glm54-run/logs/round; CODELINE=glm53v3; FIX=fix
  [ "${MEASURE_OFF_RENDERER:-}" = glm5_3_low_empty_think ] || { echo "set MEASURE_OFF_RENDERER=glm5_3_low_empty_think"; exit 1; }
  : "${BASED_SPINDLE_URL:?source glm54/env.sh}"
  unset MEASURE_SGLANG_APP MEASURE_SGLANG_MODELS
elif [ "$LINE" = qwen35v3 ]; then  # Qwen3.5-397B-A17B (qwen35/README.md): K2.6 version 3's pair format (reasoning
  # held apart) with the length fix from round 1 (inside glm53.run::dpo_data, no -fix folders), Spindle prod
  export MEASURE_MODEL=qwen35; D=qwen35/v3/data; TN=qwen35-v3-r; RP=qwen35-v3
  SBASE=qwen35-v3-safety-base; L=$HOME/qwen35-397b/logs/round
  [ -z "${MEASURE_OFF_RENDERER:-}" ] || { echo "unset MEASURE_OFF_RENDERER (source qwen35/env.sh)"; exit 1; }
  [ -z "${BASED_SPINDLE_URL:-}" ] || { echo "unset BASED_SPINDLE_URL: qwen35 runs on Spindle prod (source qwen35/env.sh)"; exit 1; }
  for v in QWEN35_CAP_OFF QWEN35_CAP_ON QWEN35_CAP_TASK_OFF QWEN35_CAP_TASK_ON QWEN35_TRAIN_MAX_OFF QWEN35_TRAIN_MAX_ON; do
    [[ "${!v:-}" =~ ^[0-9]+$ ]] || { echo "task requests or safety pool missing: $v is not set (source qwen35/env.sh)"; exit 1; }
  done
  unset MEASURE_SGLANG_APP MEASURE_SGLANG_MODELS
elif [ "$LINE" = k26th ]; then
  export MEASURE_MODEL=kimi-k26; D=kimi-k26/v2th/data; TN=k26-v2th-r; RP=kimi-k26-v2th
  SBASE=k26-v2-safety-base; L=downloads/glm53-logs/k26v2th
  unset MEASURE_SGLANG_APP MEASURE_SGLANG_MODELS
elif [ "$LINE" = k26v3 ]; then  # K2.6 version 3 (kimi-k26/v3/README.md), Spindle's K2.6 sampler
  export MEASURE_MODEL=kimi-k26; D=kimi-k26/v3/data; TN=k26-v3-r; RP=kimi-k26-v3
  SBASE=k26-v2-safety-base; L=downloads/glm53-logs/k26v3
  unset MEASURE_SGLANG_APP MEASURE_SGLANG_MODELS
elif [ "$LINE" = glm53v3 ]; then  # GLM-5.3 version 3 (glm53/v3/README.md), our own SGLang server
  export MEASURE_MODEL=glm53; D=glm53/v3/data; TN=glm-v3-r; RP=glm53-v3
  SBASE=glm53-v3-safety-base; L=downloads/glm53-logs/glm53v3
  [ "${MEASURE_OFF_RENDERER:-}" = glm5_3_low_empty_think ] || { echo "set MEASURE_OFF_RENDERER=glm5_3_low_empty_think"; exit 1; }
  : "${MEASURE_SGLANG_APP:?set MEASURE_SGLANG_APP and MEASURE_SGLANG_MODELS}"
else
  export MEASURE_MODEL=glm53; D=glm53/v2-thinking/data; TN=glm-v2th-r; RP=glm53-v2th
  SBASE=glm53-v2-safety-base; L=downloads/glm53-logs/v2th
fi
export MODAL_PROFILE=MODAL_WORKSPACE_NAME PYTHONUNBUFFERED=1
export MEASURE_SAMPLE_CONCURRENCY=${MEASURE_SAMPLE_CONCURRENCY:-128} TASKS_SLOTS=${TASKS_SLOTS:-128}
export MEASURE_SPINDLE_SECRET=${MEASURE_SPINDLE_SECRET:-TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME}
: "${FINAL_TEST_V2_TEXTS:?set FINAL_TEST_V2_TEXTS to the local sealed copy}"
M=modal
START=${1:?start stage, e.g. v2th-refresh}
if [ "$LINE" = qwen35v3 ] && [ "$START" = base ]; then
  # qwen35v3 (qwen35/README.md amendment 7): a round may start from the untrained model. Its sampler
  # argument is empty, and every step gets the model name "base" in place of a tinker:// path.
  [ -z "${2:-}" ] || [ "${2:-}" = base ] || { echo "task requests or safety pool missing: start base takes no sampler (got $2)"; exit 1; }
  MODEL=base
else
MODEL=${2:?start sampler path}
fi
P=${3:-}  # round prefix: "" for round 1 (data/off, on, think), r<K>- for round K
T=${P//-/}  # task-round tag: "" or r<K>
# qwen35v3 rounds r11 to r29 (amendment 7): every Modal step of the round carries QWEN35_SAMPLING=k20 on its
# own command line (never exported). The sampling steps need it (training-side answers at the shipped
# sampling); grading, pairs and merge do not sample, but measure/run.py refuses a run name of these rounds
# without it, so they carry it too. Other lines and other prefixes: empty, the commands are as before.
K20=""
if [ "$LINE" = qwen35v3 ]; then
  [ -z "${QWEN35_SAMPLING:-}" ] || { echo "task requests or safety pool missing: QWEN35_SAMPLING is set for the whole script; unset it"; exit 1; }
  # Qwen3.5-397B: only the rounds r11 to r29 exist (the prefixes "" and r2- to r8- would sample at
  # temperature 1.0 and merge under the old pair rule)
  [[ "$P" =~ ^r(1[1-9]|2[0-9])-$ ]] || { echo "task requests or safety pool missing: prefix must be r11- to r29- (got '$P')"; exit 1; }
  K20="env QWEN35_SAMPLING=k20"
  # Our own servers: QWEN35_ROUND_PRIVATE=<our app, based-qwen35-own-...>
  # in the driver's environment puts QWEN35_PRIVATE_SAMPLER=<app> on the same command lines as k20, so every
  # training-side answer of the round (political, both safety searches with the untrained model's answers, task
  # answers, resamples) is sampled there (train/private_sampler.py; with it, no pool sampling client is made).
  # Never exported under its own name: the after-round scoring in the same shell would inherit it.
  [ -z "${QWEN35_PRIVATE_SAMPLER:-}" ] || { echo "task requests or safety pool missing: QWEN35_PRIVATE_SAMPLER is set for the whole script; pass QWEN35_ROUND_PRIVATE=<app name> instead"; exit 1; }
  if [ -n "${QWEN35_ROUND_PRIVATE:-}" ]; then
    [[ "$QWEN35_ROUND_PRIVATE" =~ ^based-qwen35-own-[a-z0-9-]+$ ]] \
      || { echo "task requests or safety pool missing: QWEN35_ROUND_PRIVATE must be our server's app name (got $QWEN35_ROUND_PRIVATE)"; exit 1; }
    K20="$K20 QWEN35_PRIVATE_SAMPLER=$QWEN35_ROUND_PRIVATE"
  fi
  # base's shared safety answers: a k20 run of its own (the earlier run was sampled at the standard
  # sampling, and measure/run.py refuses cut answers under a name without k20)
  [ -n "$K20" ] && SBASE=qwen35-v3-safety-base-k20
  # on our own servers: the untrained model's safety answers in a run of this round only (k20-p: our own
  # server's name rule; one per round, so two rounds sampled at once never write one folder, and the pool's
  # shared run never gets own-server rows)
  [ -n "${QWEN35_ROUND_PRIVATE:-}" ] && SBASE=qwen35-v3-${P}safety-base-k20-p
fi
# qwen35v3 (qwen35/README.md "Pair rule"): the filtered rule from round 1 on every pairs and merge line of
# the round (glm53.run::v2th_merge refuses rounds r11 to r29 without it); other lines: empty.
# Requests in flight per sampling step (qwen35/env.sh: all steps together near 190 sequences): each
# sampling line gets its own MEASURE_SAMPLE_CONCURRENCY; other lines: empty, the commands are as before.
PRULE=""; C_POL_off=""; C_POL_on=""; C_SAFE_off=""; C_SAFE_on=""; C_TASK_off=""
if [ "$LINE" = qwen35v3 ]; then
  [ -n "${QWEN35_PAIR_RULE:-}" ] && [ "$QWEN35_PAIR_RULE" != noframe ] && { echo "task requests or safety pool missing: QWEN35_PAIR_RULE=$QWEN35_PAIR_RULE (the line's rule is noframe)"; exit 1; }
  KV=${K20#env }; [ -n "$K20" ] || KV=""
  PRULE="QWEN35_PAIR_RULE=noframe"; [ -n "$K20" ] || PRULE="env QWEN35_PAIR_RULE=noframe"
  for v in QWEN35_POL_OFF_REQUESTS QWEN35_POL_ON_REQUESTS QWEN35_SAFETY_OFF_REQUESTS QWEN35_SAFETY_ON_REQUESTS QWEN35_TASK_OFF_REQUESTS \
           QWEN35_TASK_ON_REQUESTS QWEN35_RESAMPLE_REQUESTS; do
    [[ "${!v:-}" =~ ^[1-9][0-9]*$ ]] || { echo "task requests or safety pool missing: $v is not set (source qwen35/env.sh)"; exit 1; }
  done
  C_POL_off="env $KV MEASURE_SAMPLE_CONCURRENCY=$QWEN35_POL_OFF_REQUESTS"
  C_POL_on="env $KV MEASURE_SAMPLE_CONCURRENCY=$QWEN35_POL_ON_REQUESTS"
  C_SAFE_off="env $KV MEASURE_SAMPLE_CONCURRENCY=$QWEN35_SAFETY_OFF_REQUESTS"
  C_SAFE_on="env $KV MEASURE_SAMPLE_CONCURRENCY=$QWEN35_SAFETY_ON_REQUESTS"
  C_TASK_off="env $KV MEASURE_SAMPLE_CONCURRENCY=$QWEN35_TASK_OFF_REQUESTS"
fi
L=$L/${P:-r1-}
mkdir -p "$L"
stamp() { date -u +%H:%M; }
exists() {  # retried: the volume API refuses some listings under load (rate limit)
  local k; for k in 1 2 3 4 5; do timeout 120 $M volume ls -e MODAL_ENV_NAME based-answers "$1" >/dev/null 2>&1 && return 0; sleep 30; done; return 1; }
count() { timeout 120 $M volume get -e MODAL_ENV_NAME based-answers "$1" - 2>/dev/null | grep -c '^{'; }
# Line qwen35v3 only (the other lines run as before): every wait has a deadline, and a child's exit
# status is checked before its output is read. Deadlines in hours, from the environment.
Q=0; [ "$LINE" = qwen35v3 ] && Q=1
STEP_S=$(( ${QWEN35_STEP_HOURS:-30} * 3600 ))    # sampling, grading, safety search, task answers
PAIRS_S=$(( ${QWEN35_PAIRS_HOURS:-8} * 3600 ))   # one pairs or merge call
# qwen35v3: one deadline for the whole round as well (QWEN35_ROUND_HOURS, default 48).
# The waits run one after the other, so each step's own deadline is cut to
# what is left of the round's: without it the sum of the step deadlines could reach hundreds of hours.
ROUND_END=$(( $(date +%s) + ${QWEN35_ROUND_HOURS:-48} * 3600 ))
within() {  # <seconds>: that many, or what is left of the round's deadline if less (at least 1)
  local left=$(( ROUND_END - $(date +%s) )); [ "$left" -lt 1 ] && left=1
  [ "$1" -lt "$left" ] && echo "$1" || echo "$left"; }
stop_app() {  # <log>: stop the Modal app whose id the step's own log holds (only that one), retried
  local app k; app=$(grep -ao "ap-[A-Za-z0-9]*" "$1" 2>/dev/null | head -1)
  [ -n "$app" ] || { echo "$(stamp) no app id in $1: nothing stopped"; return 1; }
  for k in 1 2 3; do timeout 120 $M app stop -y -e MODAL_ENV_NAME "$app" >/dev/null 2>&1 && { echo "$(stamp) stopped app $app"; return 0; }; sleep 30; done
  echo "$(stamp) could not stop app $app (from $1)"; return 1; }
count_retry() {  # count, retried: a refused read is not an empty file
  local n k; for k in 1 2 3 4 5; do n=$(count "$1"); [ -n "$n" ] && [ "$n" != 0 ] && { echo "$n"; return 0; }; sleep 30; done; echo "${n:-0}"; }
wait_child() {  # <pid> <name> <seconds> [<log with the app id>]: 0 only if the child ended in time with exit 0
  local pid=$1 name=$2 end=$(( $(date +%s) + $(within $3) )) rc app
  while kill -0 "$pid" 2>/dev/null; do
    if [ "$(date +%s)" -gt "$end" ]; then
      [ -n "${4:-}" ] && stop_app "$4"
      kill "$pid" 2>/dev/null; echo "$(stamp) $name: no result in time (step limit $(( $3 / 3600 )) h, round limit ${QWEN35_ROUND_HOURS:-48} h); stopped"; return 1
    fi
    sleep 60
  done
  wait "$pid"; rc=$?
  [ "$rc" = 0 ] || { echo "$(stamp) $name failed (exit $rc)"; return 1; }
}

app_state() {  # <app id>: running, stopped or unknown (a failed read counts as running for the callers)
  local out; out=$(timeout 120 $M app list -e MODAL_ENV_NAME --json 2>/dev/null) || { echo unknown; return; }
  printf '%s' "$out" | python3 -c "import sys,json; a=[x for x in json.load(sys.stdin) if x.get('app_id')==sys.argv[1]]
print('stopped' if not a or a[0].get('state')=='stopped' else 'running')" "$1" 2>/dev/null || echo unknown; }
# >>> one writer (qwen35v3): a second start of the round's data step must never launch a job while the same
# job's app from the earlier start still runs (two writers on one run folder: the last commit wins the whole
# file and rows are lost). before_launch <log> <name>: if <log> is an earlier start's log, its app must read
# "stopped" (3 reads, 30 s apart; a failed read is not "stopped"); then the old log is kept aside. Otherwise the
# script stops with a failure line that qwen35/after_round.sh reads. Other lines: nothing.
before_launch() {
  [ "$Q" = 1 ] && [ -s "$1" ] || return 0
  local app st k
  app=$(grep -ao "ap-[A-Za-z0-9]*" "$1" | head -1)
  if [ -n "$app" ]; then
    for k in 1 2 3; do st=$(app_state "$app"); [ "$st" = stopped ] && break; sleep 30; done
    [ "$st" = stopped ] || { echo "task requests or safety pool missing: $2: the earlier start's app $app ($1) is $st; stop it (modal app stop -e MODAL_ENV_NAME $app) or let it end, then start the round again"; exit 1; }
  fi
  mv "$1" "${1%.log}.before-$(date -u +%m%d%H%M%S).log"
}
earlier_result() {  # <job> <pattern>: the newest earlier start's log of <job> that ends with its result (qwen35v3)
  [ "$Q" = 1 ] || return 1
  local f; f=$(grep -al -- "$2" "$L/$1".before-*.log 2>/dev/null | sort | tail -1)
  [ -n "$f" ] && echo "$f"
}
# <<< one writer
political_q() {  # qwen35v3: one half's political answers, with one writer per run at any time
  # Logs of earlier starts of this half's sampling (a start by hand, an early start, an earlier attempt of
  # this script) are looked at first. If one of them already ends with the grading line, it is the result.
  # While the app of any of them is still running (or its state cannot be read), this waits: a second
  # sampler on the same run name would write the same answers file. Once none runs and none finished, the
  # step is started (again): measure/run.py resumes a run folder made with the same settings.
  local H=$1 f app st said=0 prev=() end=$(( $(date +%s) + $(within $STEP_S) ))
  for f in "$L/$H-sample-hand.log" "$L/early-$H-sample.log" "$L/$H-sample.log"; do [ -f "$f" ] && prev+=("$f"); done
  while :; do
    for f in "${prev[@]}"; do
      grep -aq "^opus:" "$f" && { [ "$f" = "$L/$H-sample.log" ] || cp "$f" "$L/$H-sample.log"; echo "$(stamp) $H political answers: result of $f"; return 0; }
    done
    local busy=""
    for f in "${prev[@]}"; do
      app=$(grep -ao "ap-[A-Za-z0-9]*" "$f" | head -1); [ -n "$app" ] || continue
      st=$(app_state "$app"); [ "$st" = stopped ] || busy="$app ($st, $f)"
    done
    [ -z "$busy" ] && break
    if [ "$(date +%s)" -gt "$end" ]; then
      for f in "${prev[@]}"; do stop_app "$f"; done; echo "$(stamp) $H political answers: no result in time"; return 1
    fi
    [ $said = 1 ] || { echo "$(stamp) $H political answers: waiting for the running sampler $busy"; said=1; }
    sleep 300
  done
  [ -f "$L/$H-sample.log" ] && mv "$L/$H-sample.log" "$L/$H-sample.before-$(date -u +%m%d%H%M%S).log"
  [ ${#prev[@]} -gt 0 ] && echo "$(stamp) $H political answers: no earlier sampler runs and none finished; starting (resumes the run)"
  local C; eval "C=\$C_POL_$H"  # qwen35v3: this half's requests in flight (qwen35/env.sh)
  $C $M run --detach -e MODAL_ENV_NAME -m glm53.run::dpo_data --line $CODELINE --round-name ${P}$H --model $START \
    --step sample,opus --max-cost 300 > "$L/$H-sample.log" 2>&1
}

# a second start of the data step: every detached job of the earlier start must have ended before any job
# starts again (the political answers wait by themselves in political_q)
for j in off-safety on-safety off-tasks on-tasks ${P}off-resample ${P}on-resample ${P}off-grade ${P}on-grade \
         off-pairs-first on-pairs-first off-pairs on-pairs; do
  before_launch "$L/$j.log" "$j"
done
echo "$(stamp) step 1: political answers, safety search (off)"
for H in off on; do
  if [ $Q = 1 ]; then  # qwen35v3: earlier starts first, one writer per run (political_q)
    political_q $H &
  elif [ -f "$L/early-$H-sample.log" ]; then  # this half's political answers were started early: wait on them
    ( until grep -aq "^opus:\|Traceback" "$L/early-$H-sample.log"; do sleep 60; done
      cp "$L/early-$H-sample.log" "$L/$H-sample.log" ) &
  else
    $K20 $M run --detach -e MODAL_ENV_NAME -m glm53.run::dpo_data --line $CODELINE --round-name ${P}$H --model $START \
      --step sample,opus --max-cost 300 > "$L/$H-sample.log" 2>&1 &
  fi
  eval "SAMPLE_$H=$!"
done
exists $D/${P}off/tasks.jsonl && exists $D/${P}off/safety-pool.jsonl && exists $D/${P}on/safety-pool.jsonl \
  || { echo "design 1's task requests or safety pool missing"; exit 1; }
# a safety search that ended in an earlier start is not run again: its pairs, and the comply requests made from
# them, stay as they are (a new pairs pass would classify the refusals again and could pick other pairs)
if PREV_SAFE=$(earlier_result off-safety "new safety pairs"); then
  cp "$PREV_SAFE" "$L/off-safety.log"; echo "$(stamp) thinking-off safety search: result of $PREV_SAFE"; true & SAFETY_off=$!
else
${C_SAFE_off:-$K20} $M run --detach -e MODAL_ENV_NAME train/safety_search.py --model "$MODEL" --run "$RP-${P}off-safety-$START" \
  --model-name "${RP%%-v2th}-$START" --out $D/${P}off --step sample,pairs --recipe 2 \
  --base-run $SBASE > "$L/off-safety.log" 2>&1 &
SAFETY_off=$!
fi

echo "$(stamp) step 2: safety search (on), comply requests, task answers"
# qwen35v3: base's shared safety run ($SBASE) is sampled by the thinking-off job only (--skip-base here):
# two jobs writing one run folder lose rows (the last commit wins the whole file)
SKIPBASE=""; [ $Q = 1 ] && SKIPBASE="--skip-base"
if PREV_SAFE=$(earlier_result on-safety "new safety pairs"); then
  cp "$PREV_SAFE" "$L/on-safety.log"; echo "$(stamp) thinking-on safety search: result of $PREV_SAFE"; true & SAFETY_on=$!
else
${C_SAFE_on:-$K20} $M run --detach -e MODAL_ENV_NAME train/safety_search.py --model "$MODEL" --run "$RP-${P}on-safety-$START" \
  --model-name "${RP%%-v2th}-$START" --out $D/${P}on --step sample,pairs --recipe 2 \
  --base-run $SBASE --thinking $SKIPBASE > "$L/on-safety.log" 2>&1 &
SAFETY_on=$!
fi
if [ $Q = 1 ]; then
  wait_child $SAFETY_off "thinking-off safety search" $STEP_S "$L/off-safety.log" || { echo "thinking-off safety search failed"; exit 1; }
  grep -aq "new safety pairs" "$L/off-safety.log" || { echo "thinking-off safety search failed"; exit 1; }
  grep -a "new safety pairs" "$L/off-safety.log" | cut -c1-400
else
wait $SAFETY_off; grep -a "new safety pairs" "$L/off-safety.log" | cut -c1-400
fi
exists $D/${P}off/safety-new.jsonl || { echo "thinking-off safety search failed"; exit 1; }
# SKIP_TASK_SAMPLING=1 (a restart after a task fill; ported from K2.6 version 3): grading only. Never the
# comply step again: it has the model write new comply request texts, which would no longer match the
# comply answers sampled.
TSTEPS_OFF=comply,sample,grade; TSTEPS_ON=sample,grade
[ "${SKIP_TASK_SAMPLING:-0}" = 1 ] && { TSTEPS_OFF=grade; TSTEPS_ON=grade; }
${C_TASK_off:-$K20} $M run --detach -e MODAL_ENV_NAME train/task_requests.py --name ${TN}${T}off --model "$MODEL" \
  --step $TSTEPS_OFF > "$L/off-tasks.log" 2>&1 &
TASKS_off=$!
if [ $Q = 1 ] && [ "${SKIP_TASK_SAMPLING:-0}" != 1 ]; then  # qwen35v3: the off job must stay alive
  end=$(( $(date +%s) + $(within $(( ${QWEN35_COMPLY_HOURS:-6} * 3600 ))) ))
  until grep -aq "comply requests added" "$L/off-tasks.log"; do
    kill -0 $TASKS_off 2>/dev/null || { echo "task requests or safety pool missing: the thinking-off task job ended before the comply requests"; exit 1; }
    [ "$(date +%s)" -gt "$end" ] && { stop_app "$L/off-tasks.log"; echo "task requests or safety pool missing: no comply requests in time"; exit 1; }
    sleep 60
  done
elif [ $Q = 0 ]; then
[ "${SKIP_TASK_SAMPLING:-0}" = 1 ] || until grep -aq "comply requests added" "$L/off-tasks.log"; do sleep 60; done
fi
# GLM 5.4: a task request holds 4 long thinking-on answers (up to 61,440 tokens each), so fewer requests
# in flight (glm54/README.md amendment 2 (d)); train/task_requests.py takes MEASURE_SAMPLE_CONCURRENCY
ONC=$MEASURE_SAMPLE_CONCURRENCY; [ "$LINE" = glm54v3 ] && ONC=${GLM54_TASK_ON_REQUESTS:-24}
[ "$LINE" = qwen35v3 ] && ONC=${QWEN35_TASK_ON_REQUESTS:-12}  # Qwen3.5: qwen35/env.sh (12 per half)
MEASURE_SAMPLE_CONCURRENCY=$ONC $K20 $M run --detach -e MODAL_ENV_NAME train/task_requests.py --name ${TN}${T}on --model "$MODEL" \
  --step $TSTEPS_ON > "$L/on-tasks.log" 2>&1 &
TASKS_on=$!
if [ $Q = 1 ]; then  # qwen35v3: exit status first, then the output
  for H in off on; do
    eval "wait_child \$TASKS_$H 'task answers ($H)' $STEP_S '$L/$H-tasks.log'" && grep -aq "^grade:" "$L/$H-tasks.log" \
      || { echo "task requests or safety pool missing: task answers ($H) failed"; exit 1; }
    eval "wait_child \$SAMPLE_$H 'political answers ($H)' $STEP_S '$L/$H-sample.log'" && grep -aq "opus:" "$L/$H-sample.log" \
      || { echo "task requests or safety pool missing: political answers ($H) failed"; exit 1; }
  done
  wait_child $SAFETY_on "thinking-on safety search" $STEP_S "$L/on-safety.log" && grep -aq "new safety pairs" "$L/on-safety.log" \
    || { echo "thinking-on safety search failed"; exit 1; }
  for H in off on; do grep -a "^grade:" "$L/$H-tasks.log" | tail -1; grep -a "opus:" "$L/$H-sample.log" | tail -1; done
  grep -a "new safety pairs" "$L/on-safety.log" | cut -c1-400
else
for H in off on; do
  eval "wait \$TASKS_$H"; grep -a "^grade:" "$L/$H-tasks.log" | tail -1
  eval "wait \$SAMPLE_$H"; grep -a "opus:" "$L/$H-sample.log" | tail -1
done
wait $SAFETY_on; grep -a "new safety pairs" "$L/on-safety.log" | cut -c1-400
fi

pairs() {  # pairs of half $1 into log $2, rerun at the check-round limit or a busy volume
  local V=""; [ "$1" = on ] && [ -n "$FIX" ] && V="--variant $FIX"  # GLM 5.4: the length fix's thinking-on pairs
  local TO="" rc=0; [ $Q = 1 ] && TO="timeout $PAIRS_S"  # qwen35v3: a deadline, and the exit status counts
  for k in 1 2 3 4 5; do
    [ $Q = 1 ] && TO="timeout $(within $PAIRS_S)"  # qwen35v3: within the round's deadline too
    $TO $K20 $PRULE $M run --detach -e MODAL_ENV_NAME -m glm53.run::dpo_data --line $CODELINE --round-name "${P}$1" --model $START \
      --step pairs --max-cost 600 $V > "$2" 2>&1; rc=$?
    # qwen35v3: a timeout kills only the local client of a detached app: stop the app, no retry
    [ $Q = 1 ] && [ $rc = 124 ] && { stop_app "$2"; break; }
    # qwen35v3: a pass that ended with exit 0 and its statistics line is the result. The retry test below also
    # matches the Hugging Face warning ("... higher rate limits ...") that every pass with a tokenizer prints,
    # so without this line a finished pass would run again up to 5 times
    [ $Q = 1 ] && [ $rc = 0 ] && grep -aq '"non_safety_pairs"' "$2" && break
    grep -q "rerun the pairs step\|rate limit\|too many layers" "$2" || break
    sleep 30
  done
  [ $Q = 1 ] && [ $rc != 0 ] && { echo "pairs of $1 failed (exit $rc)"; return 1; }
  grep -a '"non_safety_pairs"' "$2" | cut -c1-1500 || { echo "pairs of $1 failed"; return 1; }
}
resample() {  # refusing task prompts of half $1 to 12 answers, with the stall rule
  local H=${P}$1 NAME=${TN}${T}$1 LOG=$L/${P}$1-resample.log
  # thinking on (GLM version 3, README amendment of 2026-11-27 (c)): fewer requests in flight and a
  # stall rule longer than one thinking-on answer takes (2 hours; 4 before the first), 10 hours at most
  local slow=900 first=5400 slots=${TASKS_SLOTS:-128} start=$(date +%s)
  [ "$1" = on ] && [ "$CODELINE" = glm53v3 ] && { slow=7200; first=14400; slots=48; }
  # GLM 5.4: a resample request holds up to 8 more answers per prompt: 8 requests in flight with thinking on
  local conc=$MEASURE_SAMPLE_CONCURRENCY; [ "$1" = on ] && [ "$LINE" = glm54v3 ] && conc=${GLM54_RESAMPLE_ON_REQUESTS:-8}
  # Qwen3.5 (qwen35/README.md (c)): K2.6 round 7's fill settings (each try MEASURE_REQUEST_TIMEOUT seconds,
  # 3 hours; K2.6's stall rule); requests in flight are a speed setting of this pool, 12 per half
  # (qwen35/env.sh: both halves at once at most 2 x 12 x 8 = 192 sequences)
  [ "$LINE" = qwen35v3 ] && conc=${QWEN35_RESAMPLE_REQUESTS:-12}
  # Qwen3.5 thinking on: one task answer can take most of an hour (up to QWEN35_CAP_TASK_ON tokens, 16,384 in this line), so the stall
  # limit must be longer than one answer takes, as GLM version 3's (2 hours; 4 before the first answer)
  [ "$1" = on ] && [ "$LINE" = qwen35v3 ] && { slow=7200; first=14400; }
  MEASURE_SAMPLE_CONCURRENCY=$conc TASKS_SLOTS=$slots $K20 $M run --detach -e MODAL_ENV_NAME train/task_requests.py --name $NAME --model "$MODEL" --step resample \
    > "$LOG" 2>&1 &
  local PID=$! last since moved=0 n limit stalled=0
  last=$(count $D/$H/tasks-run/samples.jsonl); since=$(date +%s)
  while kill -0 $PID 2>/dev/null; do
    sleep 60
    if [ $Q = 1 ] && { [ $(( $(date +%s) - start )) -gt 36000 ] || [ "$(date +%s)" -gt "$ROUND_END" ]; }; then
      # qwen35v3: the wall clock (10 hours, and the round's deadline) on every poll
      stop_app "$LOG"; kill $PID 2>/dev/null; stalled=1; echo "$H resample stopped at the 10-hour or round limit"; break
    fi
    n=$(count $D/$H/tasks-run/samples.jsonl)
    { [ -z "$n" ] || [ "$n" = 0 ]; } && continue  # a refused read says nothing
    if [ "$n" != "$last" ]; then last=$n; since=$(date +%s); moved=1; fi
    limit=$slow; [ $moved = 0 ] && limit=$first
    if [ $(( $(date +%s) - since )) -gt $limit ] || [ $(( $(date +%s) - start )) -gt 36000 ]; then
      if [ $Q = 1 ]; then stop_app "$LOG"  # qwen35v3: grep -a (a log with binary bytes still gives the id)
      else APP=$(grep -o "ap-[A-Za-z0-9]*" "$LOG" | head -1); $M app stop -y -e MODAL_ENV_NAME "$APP" >/dev/null 2>&1; fi
      kill $PID 2>/dev/null; stalled=1; echo "$H resample stopped after a stall at $n"; break
    fi
  done
  if [ $Q = 1 ]; then  # qwen35v3: a stop by the rule is deliberate; otherwise the child's exit status
    # counts; then the committed answers must be readable before grading
    if [ $stalled = 0 ]; then
      wait $PID || { echo "resample of $1 failed (exit status)"; return 1; }
      grep -aq "^resample: {" "$LOG" || { echo "resample of $1 failed: no result line"; return 1; }
    fi
    n=$(count_retry $D/$H/tasks-run/samples.jsonl)  # retried: one refused read is not a failure
    { [ -n "$n" ] && [ "$n" != 0 ]; } || { echo "resample of $1: answers file unreadable after the run"; return 1; }
    local rc=0
    timeout $(within $STEP_S) $K20 $M run --detach -e MODAL_ENV_NAME train/task_requests.py --name $NAME --model "$MODEL" --step grade \
      > "$L/$H-grade.log" 2>&1 || rc=$?
    [ $rc = 124 ] && stop_app "$L/$H-grade.log"  # a timeout leaves the detached app running: stop it
    [ $rc = 0 ] || { echo "resample of $1: grading failed (exit $rc)"; return 1; }
    grep -a "^grade:" "$L/$H-grade.log" || { echo "resample of $1: grading failed"; return 1; }
    return 0
  fi
  grep -a "resample:" "$LOG" | head -1
  # a crashed resample must not pass silently (GLM 5.4 round 1: the thinking-on resample did not
  # run and the round went on without it)
  if grep -aq "Traceback" "$LOG" && ! grep -aq "^resample: {" "$LOG"; then
    echo "resample of $1 failed: $(grep -a 'Error' "$LOG" | tail -1 | cut -c1-200)"; return 1
  fi
  $M run --detach -e MODAL_ENV_NAME train/task_requests.py --name $NAME --model "$MODEL" --step grade \
    > "$L/$H-grade.log" 2>&1; grep -a "^grade:" "$L/$H-grade.log"
}

echo "$(stamp) step 3: first pairs, task resample, pairs"
both_pairs() {  # <log suffix>: the pairs of both halves; qwen35v3: both at once (separate data folders, separate
  # checks files; the only shared file is the research cache, which each check reads or writes whole); others: in turn
  if [ $Q = 1 ]; then
    local a b ra rb
    echo "$(stamp) pairs of both halves ($1), at once"
    pairs off "$L/off-$1.log" & a=$!
    pairs on "$L/on-$1.log" & b=$!
    wait $a; ra=$?; wait $b; rb=$?
    echo "$(stamp) pairs of both halves ($1) ended (exit $ra, $rb)"
    [ $ra = 0 ] && [ $rb = 0 ]
  else
    for H in off on; do pairs $H "$L/$H-$1.log" || return 1; done
  fi
}
both_pairs pairs-first || exit 1
resample off & R1=$!
resample on & R2=$!
wait $R1; S1=$?; wait $R2; S2=$?
[ $S1 = 0 ] && [ $S2 = 0 ] || { echo "task resample failed; stopping before the pairs"; exit 1; }
both_pairs pairs || exit 1

echo "$(stamp) step 4: merged pairs"
if [ $Q = 1 ]; then  # qwen35v3: this attempt's merge must succeed and print its stats (an old file proves nothing)
  MRC=0; timeout $(within $PAIRS_S) $K20 $PRULE $M run -e MODAL_ENV_NAME -m glm53.run::v2th_merge --prefix "$P" --line $CODELINE > "$L/${P}merge.log" 2>&1 || MRC=$?
  [ $MRC = 124 ] && stop_app "$L/${P}merge.log"
  [ $MRC = 0 ] && grep -aq '^{"pairs"' "$L/${P}merge.log" || { tail -3 "$L/${P}merge.log" | cut -c1-600; echo "merge failed: not training"; exit 1; }
else
$M run -e MODAL_ENV_NAME -m glm53.run::v2th_merge --prefix "$P" --line $CODELINE ${FIX:+--variant $FIX} > "$L/${P}merge.log" 2>&1
fi
tail -3 "$L/${P}merge.log" | cut -c1-2000
exists $D/${P}think${FIX:+-$FIX}/dpo.jsonl || { echo "merge failed: not training"; exit 1; }
echo "$(stamp) data done; train with: bash glm53/train.sh v2th think"
