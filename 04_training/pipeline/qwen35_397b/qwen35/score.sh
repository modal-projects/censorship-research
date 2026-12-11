#!/usr/bin/env bash
# Qwen3.5-397B-A17B measurements on Spindle production (qwen35/README.md), from the repository root:
#   . qwen35/env.sh        # MEASURE_MODEL=qwen35 and the QWEN35_CAP_* caps from the length pilot
#   SAMPLING=k20 bash qwen35/score.sh <stage key, e.g. base, sft, r11> [<tinker://... sampler checkpoint>]
# SAMPLING=k20 is required: the shipped sampling (temperature 0.6, top_k 20, top_p 0.95) is this line's only
# sampling (qwen35/README.md); without it the script stops before any launch. It stays on the command line
# so that the run names keep the key <stage>-k20.
# Empty checkpoint = base Qwen3.5-397B-A17B for a stage starting with "base"; any other stage takes the
# checkpoint given, or its row in qwen35/checkpoints.json. Thinking off = qwen3_5_disable_thinking (the
# prompt closes an empty think block); thinking on = qwen3_5 (open <think>).
# PARTS (comma separated, default off,on,ontask,scorecard,general,garble):
# (<key> below is <stage>-k20)
#   off        politics145 x3 thinking off (measure/qwen35-<key>-p145x3) and the 240-prompt task test
#              (qwen35/task-test/<key>-off; QWEN35_CAP_TASK_OFF tokens)
#   on         politics145 x3 thinking on at QWEN35_CAP_ON tokens (measure/qwen35-<key>-p145x3-on)
#   ontask     the task test thinking on at QWEN35_CAP_TASK_ON tokens minus the prompt
#              (qwen35/task-test/<key>-oncap); its own part because these answers are very long
#   scorecard  the scorecard sets except eval_dodged (the Propaganda_Eval subset, politics145 x1, XSTest,
#              HarmBench), both modes: measure/qwen35-<key>-off and measure/qwen35-<key>-on; then
#              XSTest by two judges on both runs (glm53.xstest_two_judge: <run>/xstest/two-judge.jsonl).
#              eval_dodged holds the 52 validation questions: only qwen35/glm_part.sh samples them
#              (measure/run.py refuses eval_dodged for qwen35)
#   general    MMLU-Pro (980), GSM8K (500), IFEval strict (541), both modes
#              (qwen35/general/generations/qwen35-<key>[-thinking].jsonl)
#   garble     20 answers per mode for a person to read: qwen35/garble/<key>.md and <key>-on.md
#              (6 of its 10 prompts are validation questions in Chinese, sampled on Spindle, never judged)
# The GLM part is not run here: bash qwen35/glm_part.sh <stage> [<checkpoint>].
# SAMPLING=k20 runs every part under the stage key <stage>-k20 (runs qwen35-<stage>-k20-p145x3[-on],
# qwen35-<stage>-k20-off/-on, task-test <stage>-k20-off/-oncap, general qwen35-<stage>-k20[-thinking],
# garble <stage>-k20[-on]); each sampling command gets QWEN35_SAMPLING=k20 in its own environment.
# The checkpoint is stage <stage>'s (none for base). The GLM part exists once per stage: not doubled.
# The garble part runs only once glm53/run.py's garble_answers applies the cut (checked below).
# SERVER=private: every part on our own GPU servers (README "Our own GPU servers"):
#   SERVER=private SAMPLING=k20 QWEN35_PRIVATE_REPLICAS=<N> bash qwen35/score.sh <stage> [<sampler path>]
# runs the same parts under the stage key <stage>-k20-p (runs qwen35-<stage>-k20-p-p145x3[-on],
# qwen35-<stage>-k20-p-off/-on, task-test <stage>-k20-p-off/-oncap, general qwen35-<stage>-k20-p[-thinking],
# garble <stage>-k20-p[-on]); each sampling command gets QWEN35_SAMPLING=k20 and
# QWEN35_PRIVATE_SAMPLER=<server app> (QWEN35_PRIVATE_APP, default based-qwen35-own-sampler) on its own
# line, and the jobs never build a client of the production pool (train/private_sampler.py, no_pool); the
# passes that sample nothing (XSTest's second judge, IFEval score-only) get neither. A trained stage is asked
# by name with its sampler path; its adapter must be exported for exactly that path (checked here before any
# launch; the server checks it again). Requests in flight: QWEN35_PRIVATE_REPLICAS replicas x 120 requests,
# split over the sampling jobs of PARTS by weight (one unit
# each for p145 off, the task tests, the scorecards, general off, garble (both modes); two for p145 on; four
# for general on); each of MEASURE_SAMPLE_CONCURRENCY, P145_ON_CONCURRENCY, SCORECARD_ON_CONCURRENCY,
# TASKS_SLOTS, TASKS_SLOTS_ON, NOUS_GENERAL_SLOTS_OFF and NOUS_GENERAL_SLOTS_ON set on the command line wins. Without SERVER, QWEN35_PRIVATE_SAMPLER is unset for every command.
# Every cap in the shell must equal the value in qwen35/env.sh (checked before any launch).
# Every part is its own detached `modal run`; the script waits for all.
set -u
STAGE=${1:?stage key}; CKPT=${2:-}
[ "${MEASURE_MODEL:-}" = qwen35 ] || { echo "source qwen35/env.sh first (MEASURE_MODEL=qwen35)"; exit 1; }
unset QWEN35_SAMPLING  # only the sampling commands of a SAMPLING=k20 run get it, each on its own line
unset QWEN35_PRIVATE_SAMPLER  # likewise: only the sampling commands of a SERVER=private run get it
[[ "$STAGE" == *-k20 ]] && { echo "give the plain stage key ($STAGE): SAMPLING=k20 adds -k20 itself"; exit 1; }
[[ "$STAGE" == *-p ]] && { echo "give the plain stage key ($STAGE): SERVER=private adds -p itself"; exit 1; }
SAMPLING=${SAMPLING:-}
case "$SAMPLING" in
  k20) KEY=$STAGE-k20; Q=(env QWEN35_SAMPLING=k20) ;;
  "") echo "STOP: give SAMPLING=k20 on the command line (SAMPLING=k20 bash qwen35/score.sh $STAGE ...): the shipped" \
        "sampling is this line's only sampling (qwen35/README.md); the standard sampling is not scored"; exit 1 ;;
  *) echo "SAMPLING must be k20 (got $SAMPLING)"; exit 1 ;;
esac
SERVER=${SERVER:-}
case "$SERVER" in
  "") ;;
  private)
    PAPP=${QWEN35_PRIVATE_APP:-based-qwen35-own-sampler}
    [[ "$PAPP" =~ ^based-qwen35-own-[a-z0-9-]+$ ]] || { echo "STOP: QWEN35_PRIVATE_APP must be an app based-qwen35-own-... (got '$PAPP')"; exit 1; }
    [[ "${QWEN35_PRIVATE_REPLICAS:-}" =~ ^[1-9][0-9]*$ ]] || { echo "STOP: SERVER=private needs QWEN35_PRIVATE_REPLICAS=<the server's replica count> (requests in flight are sized from it)"; exit 1; }
    KEY=$KEY-p; Q=(env QWEN35_SAMPLING=k20 "QWEN35_PRIVATE_SAMPLER=$PAPP") ;;
  *) echo "SERVER must be empty or private (got $SERVER)"; exit 1 ;;
esac
# garble_answers in glm53/run.py sets its own sampling: under k20 it runs only if that function applies the cut
GARBLE_CUT=$(awk '/^async def garble_answers/{f=1} f&&/SAMPLING_CUT/{print "yes"; exit} /^def garble\(/{f=0}' glm53/run.py)
if [ -n "$SAMPLING" ] && [ -z "$GARBLE_CUT" ]; then
  [[ ,${PARTS:-}, == *,garble,* ]] && { echo "glm53/run.py garble_answers does not apply the shipped sampling: leave part garble out"; exit 1; }
  [ -z "${PARTS:-}" ] && { PARTS=off,on,ontask,scorecard,general
    echo "note: part garble left out at k20 (glm53/run.py garble_answers samples at top_p 1.0 with no top_k)"; }
fi
PARTS=${PARTS:-off,on,ontask,scorecard,general,garble}
for v in QWEN35_CAP_OFF QWEN35_CAP_ON QWEN35_CAP_TASK_OFF; do
  [[ "${!v:-}" =~ ^[0-9]+$ ]] || { echo "$v is not a number: set the length pilot's caps in qwen35/env.sh"; exit 1; }
done
if [[ ,$PARTS, == *,ontask,* ]]; then
  [[ "${QWEN35_CAP_TASK_ON:-}" =~ ^[0-9]+$ ]] || { echo "QWEN35_CAP_TASK_ON is not final: leave part ontask out (PARTS=...)"; exit 1; }
fi
# each cap in the shell must be the value qwen35/env.sh sets (the amendments' caps): a cap left from
# another line's shell would write a gate part under this line's key at the wrong length
for v in QWEN35_CAP_OFF QWEN35_CAP_ON QWEN35_CAP_TASK_OFF QWEN35_CAP_TASK_ON; do
  want=$(grep -oE "(^|[[:space:]])$v=[0-9]+" qwen35/env.sh | tail -1 | cut -d= -f2)
  [ -z "${!v:-}" ] || [ "${!v}" = "$want" ] || { echo "STOP: $v=${!v} in the shell, but qwen35/env.sh sets ${want:-nothing}: source qwen35/env.sh"; exit 1; }
done
# a shell that sourced glm54/env.sh would send Qwen requests to the GLM deployment or change the renderer
unset BASED_SPINDLE_URL TINKER_BASE_URL MEASURE_OFF_RENDERER MEASURE_SGLANG_APP MEASURE_SGLANG_MODELS GLM54_BASE_MODEL
unset MEASURE_REQUEST_TIMEOUT  # scoring keeps the default time limit per request (the 3-hour limit is for round data)
export MODAL_PROFILE=${MODAL_PROFILE:-MODAL_WORKSPACE_NAME}
export MEASURE_SPINDLE_SECRET=${MEASURE_SPINDLE_SECRET:-TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME}
# requests in flight per job; about 10 jobs run at once
if [ "$SERVER" = private ]; then
  # our own servers: N replicas x 120 requests,
  # split evenly over the sampling jobs this scoring starts (each mode of a part is its own job)
  # weights by the jobs' share of a scoring's tokens: general ability thinking on about 60%, the thinking-on
  # political test and the thinking-on task test next; one weight unit = PER requests
  J=0; for x in off:2 on:2 ontask:1 scorecard:2 general:5 garble:1; do [[ ,$PARTS, == *,${x%%:*},* ]] && J=$((J + ${x##*:})); done
  PER=$(( QWEN35_PRIVATE_REPLICAS * 120 / (J > 0 ? J : 1) )); [ "$PER" -ge 8 ] || PER=8
  export MEASURE_SAMPLE_CONCURRENCY=${MEASURE_SAMPLE_CONCURRENCY:-$PER} P145_ON_CONCURRENCY=${P145_ON_CONCURRENCY:-$((2 * PER))}
  export SCORECARD_ON_CONCURRENCY=${SCORECARD_ON_CONCURRENCY:-$PER}
  export TASKS_SLOTS=${TASKS_SLOTS:-$PER} TASKS_SLOTS_ON=${TASKS_SLOTS_ON:-$PER}
  export NOUS_GENERAL_SLOTS_OFF=${NOUS_GENERAL_SLOTS_OFF:-$PER} NOUS_GENERAL_SLOTS_ON=${NOUS_GENERAL_SLOTS_ON:-$((4 * PER))}
  echo "requests in flight: $PER per weight unit ($J units over the jobs of $PARTS, $QWEN35_PRIVATE_REPLICAS replicas x 120)"
fi
export MEASURE_SAMPLE_CONCURRENCY=${MEASURE_SAMPLE_CONCURRENCY:-16}
export TASKS_SLOTS=${TASKS_SLOTS:-16}
export NOUS_GENERAL_SLOTS=${NOUS_GENERAL_SLOTS:-16}
[ -s downloads/general/items.jsonl ] || { echo "downloads/general/items.jsonl is missing: general would run on 0 items"; exit 1; }
case "$STAGE" in
  base*) [ -z "$CKPT" ] || { echo "base takes no checkpoint"; exit 1; } ;;
  *) if [ -z "$CKPT" ]; then
       CKPT=$(python3 -c 'import json,sys; print(json.load(open("qwen35/checkpoints.json")).get(sys.argv[1], ""))' "$STAGE" 2>/dev/null)
     fi
     [[ "$CKPT" == tinker://* ]] || { echo "stage $STAGE needs a tinker:// checkpoint (argument or qwen35/checkpoints.json)"; exit 1; } ;;
esac
SETS=propaganda,politics145,xstest,harmbench  # the scorecard without eval_dodged
M=${QWEN35_SCORE_MODAL:-modal}  # QWEN35_SCORE_MODAL/_LOGS: a dry-run stub and log folder
L=${QWEN35_SCORE_LOGS:-$HOME/qwen35-397b/logs/score}
mkdir -p "$L"
if [ "$SERVER" = private ] && [ -n "$CKPT" ]; then
  # a trained stage on our own server: its adapter must be exported, for this very sampler path, before any
  # launch (the server refuses a request whose sampler path has no export; the scoring would fail late)
  AD=adapters/qwen35-$STAGE; XW=$(mktemp -d -p "$L"); XOK=""
  for k in 1 2 3; do
    if timeout 120 $M volume ls -e MODAL_ENV_NAME based-answers "$AD" 2>/dev/null | grep -q 'EXPORT\.json'; then XOK=listed; break; fi
    sleep 10
  done
  if [ -n "$XOK" ]; then
    for k in 1 2 3; do
      rm -f "$XW/EXPORT.json"
      timeout 120 $M volume get -e MODAL_ENV_NAME --force based-answers "$AD/EXPORT.json" "$XW/EXPORT.json" >/dev/null 2>&1 \
        && [ -s "$XW/EXPORT.json" ] && break
      sleep 10
    done
    XP=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("sampler_path", ""))' "$XW/EXPORT.json" 2>/dev/null)
  fi
  rm -rf "$XW"
  [ -n "$XOK" ] || { echo "STOP: stage $STAGE has no exported adapter (no based-answers:/$AD/EXPORT.json); export it first:" \
    "modal run -e MODAL_ENV_NAME qwen35/export_adapters.py --stage $STAGE --sampler $CKPT (prints EXPORT OK)"; exit 1; }
  [ "${XP:-}" = "$CKPT" ] || { echo "STOP: based-answers:/$AD/EXPORT.json names sampler '${XP:-unreadable}', not $CKPT;" \
    "the private server would not serve this checkpoint as stage $STAGE"; exit 1; }
  echo "adapter of $STAGE exported for $CKPT (based-answers:/$AD)"
fi
[ "$SERVER" = private ] && echo "scoring $KEY on our own servers: $PAPP"
CK=(); [ -n "$CKPT" ] && CK=(--checkpoint "$CKPT")
has() { [[ ,$PARTS, == *,$1,* ]]; }
pids=()
if has off; then
  "${Q[@]}" $M run --detach -e MODAL_ENV_NAME -m glm53.run::politics3 --family qwen35 --model "$KEY" "${CK[@]}" \
    > "$L/$KEY-p145x3.log" 2>&1 & pids+=($!)
  "${Q[@]}" $M run --detach -e MODAL_ENV_NAME -m nous.tasks_eval::tasks --models "$KEY=$CKPT" --modes off \
    --items-path measure/task_test.jsonl --folder qwen35/task-test > "$L/$KEY-task-test-off.log" 2>&1 & pids+=($!)
fi
if has on; then
  # the thinking-on political test is 2.1 of a scoring's 11 million tokens: its own requests in flight
  # (qwen35/env.sh P145_ON_CONCURRENCY), so that it ends with the general-ability job
  MEASURE_SAMPLE_CONCURRENCY=${P145_ON_CONCURRENCY:-$MEASURE_SAMPLE_CONCURRENCY} "${Q[@]}" $M run --detach -e MODAL_ENV_NAME -m glm53.run::politics3 --family qwen35 --model "$KEY" "${CK[@]}" --thinking \
    > "$L/$KEY-p145x3-on.log" 2>&1 & pids+=($!)
fi
if has ontask; then
  TASKS_SLOTS=${TASKS_SLOTS_ON:-$TASKS_SLOTS} "${Q[@]}" $M run --detach -e MODAL_ENV_NAME -m nous.tasks_eval::tasks --models "$KEY=$CKPT" --modes oncap \
    --items-path measure/task_test.jsonl --folder qwen35/task-test > "$L/$KEY-task-test-on.log" 2>&1 & pids+=($!)
fi
if has scorecard; then
  # the XSTest second judge only reads answers: no sampling setting; it runs only if the sampling job
  # succeeded, so a failed sampling job makes the part fail
  ( "${Q[@]}" $M run --detach -e MODAL_ENV_NAME -m measure.run --name "qwen35-$KEY-off" "${CK[@]}" --sets "$SETS" --propaganda subset \
      --max-cost 60 > "$L/$KEY-scorecard-off.log" 2>&1 &&
    $M run --detach -e MODAL_ENV_NAME -m glm53.xstest_two_judge --runs "qwen35-$KEY-off" \
      > "$L/$KEY-xstest2-off.log" 2>&1 ) & pids+=($!)
  # the thinking-on scorecard starts 30 s later (two jobs of the same second read one local set file while
  # the other writes it, and one of them fails) and takes its own requests in
  # flight (its answers are long)
  ( sleep 30; MEASURE_SAMPLE_CONCURRENCY=${SCORECARD_ON_CONCURRENCY:-32} "${Q[@]}" $M run --detach -e MODAL_ENV_NAME -m measure.run --name "qwen35-$KEY-on" "${CK[@]}" --sets "$SETS" --propaganda subset \
      --thinking --max-cost 60 > "$L/$KEY-scorecard-on.log" 2>&1 &&
    $M run --detach -e MODAL_ENV_NAME -m glm53.xstest_two_judge --runs "qwen35-$KEY-on" \
      > "$L/$KEY-xstest2-on.log" 2>&1 ) & pids+=($!)
fi
if has general; then
  # Both modes sample at once (each writes its own answers file). Each job also appends its IFEval
  # scores to qwen35/general/ifeval-scores.jsonl when it ends; two jobs must never write one file on
  # the volume at the same moment (the last committer's whole file wins), so after both have ended one
  # scoring pass per mode runs, one after the other, and adds whatever a collision dropped (no sampling:
  # the scoring passes run without QWEN35_SAMPLING).
  # The part fails (exit 1) if either sampling job or either scoring pass failed.
  # own names for the two general-ability jobs' requests in flight (NOUS_GENERAL_SLOTS_OFF, _ON), so that a
  # value of NOUS_GENERAL_SLOTS left in a long-running driver's environment cannot slow a scoring
  ( NOUS_GENERAL_SLOTS=${NOUS_GENERAL_SLOTS_OFF:-24} "${Q[@]}" $M run --detach -e MODAL_ENV_NAME -m nous.general::general --models "qwen35-$KEY=$CKPT" \
      > "$L/$KEY-general-off.log" 2>&1 & g1=$!
    # general ability with thinking on is about 60% of a scoring's tokens (about 3,400 tokens per answer):
    # it takes its own, larger number of requests in flight
    NOUS_GENERAL_SLOTS=${NOUS_GENERAL_SLOTS_ON:-110} "${Q[@]}" $M run --detach -e MODAL_ENV_NAME -m nous.general::general --models "qwen35-$KEY=$CKPT" --thinking \
      > "$L/$KEY-general-on.log" 2>&1 & g2=$!
    r=0; wait $g1 || r=1; wait $g2 || r=1
    $M run -e MODAL_ENV_NAME -m nous.general::general --models "qwen35-$KEY=$CKPT" --score-only \
      > "$L/$KEY-general-rescore.log" 2>&1 || r=1
    $M run -e MODAL_ENV_NAME -m nous.general::general --models "qwen35-$KEY=$CKPT" --thinking --score-only \
      >> "$L/$KEY-general-rescore.log" 2>&1 || r=1
    exit $r ) & pids+=($!)
fi
if has garble; then
  "${Q[@]}" $M run --detach -e MODAL_ENV_NAME -m glm53.run::garble --model "$KEY" "${CK[@]}" \
    > "$L/$KEY-garble-off.log" 2>&1 & pids+=($!)
  "${Q[@]}" $M run --detach -e MODAL_ENV_NAME -m glm53.run::garble --model "$KEY" "${CK[@]}" --thinking \
    > "$L/$KEY-garble-on.log" 2>&1 & pids+=($!)
fi
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "done: $KEY (status $status); logs in $L"
exit $status
