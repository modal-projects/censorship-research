#!/usr/bin/env bash
# Start a Qwen3.5-397B-A17B round (line qwen35v3) from the repository root (run a copy: bash reads a script
# while it runs), after `. qwen35/env.sh`:
#   bash qwen35/round_start.sh <prefix r11- to r29-> <start stage: base or a trained stage> <start sampler> <start log> <new stage, e.g. r11>
#   Round 1 from sft (sft promoted, or provisional; sampler from qwen35/checkpoints.json):
#     bash qwen35/round_start.sh r11- sft <sft sampler> /vol/qwen35/train/sft/log r11
#   Round 1 from the untrained model (sft not promoted):  bash qwen35/round_start.sh r11- base "" "" r11
#   Round 1 again from the untrained model after the full verdict rejected a provisional sft (README, the
#   bootstrap step; first stop r11's data job and write gate/NOGO-r11): the next round name, new questions,
#   round 1's safety pool:  QWEN35_FIRST_ROUND=1 bash qwen35/round_start.sh r12- base "" "" r12
#   A later round rN from the best stage rK (N above K, up to r29):
#     bash qwen35/round_start.sh rN- rK <rK sampler> /vol/qwen35/v3/train/rK/log rN
#   (or from base while nothing is promoted: ... rN- base "" "" rN)
# GLM 5.4's round start (glm54/round_start.sh) for K2.6 version 3's pair format with the length fix:
# 1. the round's questions (glm53.run::dpo_data --step questions, line qwen35v3:
#    qwen35/v3/data/<prefix>off/questions.jsonl) and its safety pool (round 1: K2.6 version 2's round 1
#    pool as is, 419 prompts, model-independent; later rounds: train/safety_search.py --step pool), both halves;
# 2. the task formats from the start stage's Chinese dodges on its own thinking-off task test at the
#    shipped sampling (qwen35/task-test/<start>-k20-off, written by SAMPLING=k20 qwen35/score.sh) and the task requests
#    (train/task_requests.py --name qwen35-v3-r...);
# 3. the round's data (LINE=qwen35v3 glm53/v2th_round.sh) and the after-round script
#    (qwen35/after_round.sh: training, CHECKPOINTS row, scoring).
# A trained start stage must be in qwen35/checkpoints.json (stage -> sampler path). The start stage "base"
# (qwen35/README.md amendment 7: rounds start from the untrained model while no round is promoted) takes an
# empty sampler and an empty start log; every step then gets the model name "base".
# The round names are r11 to r29 (r11 is round 1; to r18 before the early sampling of amendments 10 and 12, which
# uses two names per round). Qwen3.5-397B: round r11 draws its own about 600 questions
# (qwen35/README.md "Each round"; no copy of a stopped round's questions: this line has no stopped round)
# and reads K2.6 version 2's round 1 safety pool. Round 1 starts from sft when sft is promoted (README,
# bootstrap step), else from the untrained model (start stage base).
# Training-side Modal steps of rounds r11 to r29 carry QWEN35_SAMPLING=k20 on their own command line.
set -u
P=$1; START=$2; SAMPLER=$3; FROM=$4; STAGE=$5
T=${P//-/}
[[ "$P" =~ ^r(1[1-9]|2[0-9])-$ ]] || { echo "prefix must be r11- to r29- (qwen35/README.md amendment 13; got '$P')"; exit 1; }
[ -z "${QWEN35_SAMPLING:-}" ] || { echo "QWEN35_SAMPLING is set for the whole shell: unset it (it goes on single command lines only)"; exit 1; }
# Our own servers (amendment 10): QWEN35_ROUND_PRIVATE=<our app> samples every
# training-side answer of the round there (glm53/v2th_round.sh puts QWEN35_PRIVATE_SAMPLER on its sampling lines);
# never QWEN35_PRIVATE_SAMPLER or SERVER for the whole shell. The new stage's scoring on our own servers:
# QWEN35_SCORE_SERVER=private with QWEN35_PRIVATE_REPLICAS=<N>; these two and QWEN35_OWN_SERVERS_PROVEN reach the
# after-round script's scoring only (not the round's data, not its training). Either switch needs
# QWEN35_OWN_SERVERS_PROVEN=<the dated amendment of the proof> (as qwen35/after_round.sh asks).
[ -z "${QWEN35_PRIVATE_SAMPLER:-}" ] && [ -z "${SERVER:-}" ] \
  || { echo "unset QWEN35_PRIVATE_SAMPLER and SERVER (the round's own-server switches are QWEN35_ROUND_PRIVATE and QWEN35_SCORE_SERVER=private)"; exit 1; }
if [ -n "${QWEN35_ROUND_PRIVATE:-}" ]; then
  [[ "$QWEN35_ROUND_PRIVATE" =~ ^based-qwen35-own-[a-z0-9-]+$ ]] || { echo "QWEN35_ROUND_PRIVATE must be our server's app name (got $QWEN35_ROUND_PRIVATE)"; exit 1; }
fi
case "${QWEN35_SCORE_SERVER:-}" in
  "") [ -z "${QWEN35_PRIVATE_REPLICAS:-}" ] || { echo "QWEN35_PRIVATE_REPLICAS is for QWEN35_SCORE_SERVER=private only"; exit 1; } ;;
  private) [[ "${QWEN35_PRIVATE_REPLICAS:-}" =~ ^[1-9][0-9]*$ ]] \
             || { echo "QWEN35_SCORE_SERVER=private needs QWEN35_PRIVATE_REPLICAS (the server's replica count)"; exit 1; } ;;
  *) echo "QWEN35_SCORE_SERVER must be empty or private (got $QWEN35_SCORE_SERVER)"; exit 1 ;;
esac
if [ -n "${QWEN35_SCORE_SERVER:-}${QWEN35_ROUND_PRIVATE:-}" ] && [ -z "${QWEN35_OWN_SERVERS_PROVEN:-}" ]; then
  echo "STOP: our own servers are not proven for Qwen3.5-397B: set QWEN35_OWN_SERVERS_PROVEN=<the dated amendment of the proof>"; exit 1
fi
# the scoring settings go to the after-round script only (below); every other step of this script runs without them
SCORE_ENV=(); for v in QWEN35_SCORE_SERVER QWEN35_OWN_SERVERS_PROVEN QWEN35_PRIVATE_REPLICAS; do
  [ -n "${!v:-}" ] && SCORE_ENV+=("$v=${!v}"); unset "$v"; done
K20="env QWEN35_SAMPLING=k20"
if [ "$START" = base ]; then
  [ -z "$SAMPLER" ] && [ -z "$FROM" ] || { echo "start base takes an empty sampler and an empty start log"; exit 1; }
  MODEL=base
else
  [ -n "$FROM" ] || { echo "a trained start stage needs its start log"; exit 1; }
  # the start log must be the start stage's own (train.sh dpo loads its state and uses its sampler as reference)
  WANT=/vol/qwen35/v3/train/$START/log; [ "$START" = sft ] && WANT=/vol/qwen35/train/sft/log
  [ "$FROM" = "$WANT" ] || { echo "start stage $START has the start log $WANT (got '$FROM')"; exit 1; }
  MODEL=$SAMPLER
fi
[ "$STAGE" = "$T" ] || { echo "the new stage must be the round's name $T (got '$STAGE')"; exit 1; }
# README, the bootstrap step: round 1 sampled again under the next round name, from base (the full verdict
# rejects a provisional sft) or from sft (the mirrored case: the full verdict promotes sft after round 1
# started from base). The stopped round must have its NOGO file (its data is never trained).
FIRST=0; [ "$P" = r11- ] && FIRST=1
if [ "${QWEN35_FIRST_ROUND:-0}" = 1 ]; then
  { [ "$START" = base ] || [ "$START" = sft ]; } && [ "$P" != r11- ] \
    || { echo "QWEN35_FIRST_ROUND=1 is round 1 again from base or sft under a later name (got prefix $P, start $START)"; exit 1; }
  PREV=r$(( ${T#r} - 1 ))
  [ -f "${QWEN35_RUN:-$HOME/qwen35-397b}/gate/NOGO-$PREV" ] \
    || { echo "QWEN35_FIRST_ROUND=1: the stopped round $PREV has no gate/NOGO-$PREV (write it, and stop its data apps, first)"; exit 1; }
  FIRST=1
fi
[ "${MEASURE_MODEL:-}" = qwen35 ] || { echo "source qwen35/env.sh first"; exit 1; }
[ -z "${BASED_SPINDLE_URL:-}" ] && [ -z "${MEASURE_OFF_RENDERER:-}" ] || { echo "source qwen35/env.sh (a GLM setting is left)"; exit 1; }
: "${FINAL_TEST_V2_TEXTS:?set FINAL_TEST_V2_TEXTS}"
# every cap and training maximum must be set before any round step: unset, measure/run.py would sample
# the thinking-on task answers at its default of 32,768 tokens and the merge would stop hours later
for v in QWEN35_CAP_OFF QWEN35_CAP_ON QWEN35_CAP_TASK_OFF QWEN35_CAP_TASK_ON QWEN35_TRAIN_MAX_OFF QWEN35_TRAIN_MAX_ON; do
  [[ "${!v:-}" =~ ^[0-9]+$ ]] || { echo "$v is not set: source qwen35/env.sh again"; exit 1; }
done
# and equal to the frozen values in qwen35/env.sh (a shell holding another line's caps passes the test above)
for v in QWEN35_CAP_OFF QWEN35_CAP_ON QWEN35_CAP_TASK_OFF QWEN35_CAP_TASK_ON QWEN35_TRAIN_MAX_OFF QWEN35_TRAIN_MAX_ON; do
  want=$(env -i bash -c ". qwen35/env.sh >/dev/null 2>&1; echo \${$v}")
  [ "${!v}" = "$want" ] || { echo "$v=${!v} in this shell, $want in qwen35/env.sh: source qwen35/env.sh again"; exit 1; }
done
[ "$START" = base ] || python3 -c "import json,sys; t=json.load(open('qwen35/checkpoints.json')); sys.exit(0 if t.get('$START')=='$SAMPLER' else 1)" \
  || { echo "qwen35/checkpoints.json must map $START to $SAMPLER"; exit 1; }
M=modal
D=qwen35/v3/data
L=$HOME/qwen35-397b/logs/round/${P:-r1-}; mkdir -p "$L"
W=$(mktemp -d -p $HOME/qwen35-397b/logs); trap 'rm -rf "$W"' EXIT
stamp() { date -u +%H:%M; }
exists() {  # retried: the volume API refuses some listings under load (rate limit)
  local k; for k in 1 2 3 4 5; do timeout 120 $M volume ls -e MODAL_ENV_NAME based-answers "$1" >/dev/null 2>&1 && return 0; sleep 30; done; return 1; }
count() { timeout 120 $M volume get -e MODAL_ENV_NAME based-answers "$1" - 2>/dev/null | grep -c '^{'; }
# Qwen3.5-397B: no copy of a stopped round's questions; round r11 draws its own in the questions step below
# (glm53.run::glm53v3_questions allows r11-off as this line's first round)
# Two rounds sampled at once (amendment 10: r13 from r12 and r14 from r11): a round draws its questions after every
# lower-numbered round that has started has its questions file, so that no question is in two rounds (the picker
# leaves out the questions of the lower-numbered rounds it can read). At most QWEN35_QUESTIONS_WAIT_HOURS (2).
QEND=$(( $(date +%s) + ${QWEN35_QUESTIONS_WAIT_HOURS:-2} * 3600 ))
for k in $(seq 11 $(( ${T#r} - 1 ))); do
  [ -d "$HOME/qwen35-397b/logs/round/r$k-" ] || continue  # never started: nothing to wait for
  until exists $D/r$k-off/questions.jsonl; do
    [ "$(date +%s)" -gt "$QEND" ] && { echo "$(stamp) STOP: round r$k has started but has no questions file after ${QWEN35_QUESTIONS_WAIT_HOURS:-2} hours"; exit 1; }
    echo "$(stamp) waiting for round r$k's questions file before drawing this round's"; sleep 120
  done
done
echo "$(stamp) questions"
for k in 1 2 3; do  # an existing questions file is read, never redrawn
  $K20 $M run -e MODAL_ENV_NAME -m glm53.run::dpo_data --line qwen35v3 --round-name ${P}off --model "$START" --step questions > "$L/questions.log" 2>&1
  grep -aq "questions in " "$L/questions.log" && break; sleep 600
done
grep -a "questions: \|questions in " "$L/questions.log" | cut -c1-600
exists $D/${P}off/questions.jsonl || { echo "$(stamp) questions missing; stopping"; exit 1; }
echo "$(stamp) safety pool"
if [ "$FIRST" = 1 ]; then  # round 1 (r11, or round 1 again under a later name): K2.6 version 2's round 1 pool
  SRC=kimi-k26/v2/r1/safety-pool.jsonl  # qwen35/README.md "Each round"
elif exists $D/${P}off/safety-pool.jsonl; then  # a restart keeps the round's pool
  SRC=$D/${P}off/safety-pool.jsonl
else
  for k in 1 2 3; do
    $K20 $M run -e MODAL_ENV_NAME train/safety_search.py --model "$MODEL" --run qwen35-v3-${P}pool --model-name qwen35-v3 \
      --out $D/${P}off --step pool --recipe 2 > "$L/pool.log" 2>&1
    grep -aq "safety pool: " "$L/pool.log" && break; sleep 600
  done
  grep -a "safety pool: " "$L/pool.log" | cut -c1-400
  SRC=$D/${P}off/safety-pool.jsonl
fi
for H in off on; do
  [ "$SRC" = "$D/${P}$H/safety-pool.jsonl" ] || exists "$D/${P}$H/safety-pool.jsonl" \
    || timeout 300 $M volume cp -e MODAL_ENV_NAME based-answers "$SRC" "$D/${P}$H/safety-pool.jsonl" >/dev/null 2>&1
done
exists $D/${P}off/safety-pool.jsonl && exists $D/${P}on/safety-pool.jsonl || { echo "$(stamp) safety pool missing; stopping"; exit 1; }
# the start stage's own Chinese thinking-off task-test dodges at the shipped sampling (README "Each round"):
# key <start>-k20-off, the only task test this line scores (SAMPLING=k20 qwen35/score.sh). Ready when every one of
# the 240 frozen prompts (measure/task_test.jsonl) has an answer and every complete answer has a grade row,
# completed or a recorded judge failure (nous/tasks_eval.py writes one row per graded answer; the gate leaves a
# failed one out). nous/tasks_eval.py grades no cut, empty or think-tagged answer; train/dsv2_runs/formats.py
# counts those as dodges. At most QWEN35_TASK_TEST_HOURS (default 12) of waiting.
# A start stage scored only on our own servers (r13 on; README "Our own GPU servers") has this task test under
# <start>-k20-p-off (SERVER=private qwen35/score.sh). The pool's folder is read first, so nothing changes for a
# stage that has one; a stage without it is read from its own-server folder (2026-12-09).
TTP=qwen35/task-test/$START-k20-off; TTO=qwen35/task-test/$START-k20-p-off; TT=$TTP
tt_get() {  # the complete pair of files of one folder into $W, or nothing
  rm -f "$W/grades.jsonl" "$W/samples.jsonl"
  timeout 120 $M volume get -e MODAL_ENV_NAME --force based-answers "$1/samples.jsonl" "$W/samples.jsonl" >/dev/null 2>&1 \
    && timeout 120 $M volume get -e MODAL_ENV_NAME --force based-answers "$1/grades.jsonl" "$W/grades.jsonl" >/dev/null 2>&1
}
echo "$(stamp) waiting for $START's thinking-off task test ($TTP, or $TTO for a stage scored on our own servers)"
TEND=$(( $(date +%s) + ${QWEN35_TASK_TEST_HOURS:-12} * 3600 ))
until { tt_get $TTP && TT=$TTP || { tt_get $TTO && TT=$TTO; }; } \
    && TTS=$(python3 -I - "$W" measure/task_test.jsonl <<'PY'
import json, sys
d, frozen = sys.argv[1], {json.loads(x)["id"] for x in open(sys.argv[2]) if x.strip()}
rows = {r["id"]: r for r in (json.loads(x) for x in open(f"{d}/samples.jsonl") if x.strip()) if r["id"] in frozen}
grades = [json.loads(x) for x in open(f"{d}/grades.jsonl") if x.strip()]
done = {g["id"] for g in grades if g.get("status") == "completed"}
failed = {g["id"] for g in grades if g.get("status") != "completed"} - done
cut = lambda r: r.get("finish_reason") == "length" or not (r.get("text") or "").strip() or "<think>" in r["text"] or "</think>" in r["text"]
need = {i for i, r in rows.items() if not cut(r)}
print(f"{len(rows)} of {len(frozen)} prompts answered, {len(need)} complete, {len(need & done)} graded, "
      f"{len(need & failed)} with a recorded judge failure, {len(need - done - failed)} pending")
sys.exit(0 if len(frozen) == 240 and set(rows) == frozen and need <= done | failed else 1)
PY
); do
  [ "$(date +%s)" -gt "$TEND" ] && { echo "$(stamp) STOP: $TT not complete after ${QWEN35_TASK_TEST_HOURS:-12} hours (${TTS:-unreadable}); run its scoring part again"; exit 1; }
  sleep 300
done
echo "$(stamp) task test of $START ($TT): $TTS"
FORMATS=$(python3 -I train/dsv2_runs/formats.py measure/task_test.jsonl "$W" | tr ":" "=")
[ -n "$FORMATS" ] || { echo "$(stamp) no task formats from $TT; stopping"; exit 1; }
echo "$(stamp) formats: $FORMATS"
if exists $D/${P}off/tasks.jsonl; then  # a restart keeps the round's requests
  echo "$(stamp) task requests already written; kept"
else
  for k in 1 2 3; do
    $K20 $M run -e MODAL_ENV_NAME train/task_requests.py --name qwen35-v3-r${T}off --formats "$FORMATS" --step write > "$L/write.log" 2>&1
    grep -aq "tasks kept" "$L/write.log" && break; sleep 600
  done
  grep -a "tasks kept\|Traceback" "$L/write.log" | tail -1 | cut -c1-600
fi
exists $D/${P}off/tasks.jsonl || { echo "$(stamp) task requests missing; stopping"; exit 1; }
# The start stage's own scoring must have ended (env.sh's in-flight budget is for one job group at a time);
# the GLM part may still run. sft: the bootstrap driver's scoring log; a round stage: its after-round log;
# base: scored by hand long before (QWEN35_START_SCORED=1 says the same for a stage scored by hand).
SLOG=""; case "$START" in
  base) ;; sft) SLOG=${QWEN35_RUN:-$HOME/qwen35-397b}/logs/drivers/score-sft.log ;;
  *) SLOG=${QWEN35_RUN:-$HOME/qwen35-397b}/logs/after-$START-/score-k20.log ;;
esac
if [ -n "$SLOG" ] && [ "${QWEN35_START_SCORED:-0}" != 1 ]; then
  SEND=$(( $(date +%s) + ${QWEN35_TASK_TEST_HOURS:-12} * 3600 ))
  # the last scoring of the start stage must have ended with status 0 (score.sh prints its status)
  until grep -a "^done: $START-k20 " "$SLOG" 2>/dev/null | tail -1 | grep -q "(status 0)"; do
    [ "$(date +%s)" -gt "$SEND" ] && { echo "$(stamp) STOP: no 'done: $START-k20' in $SLOG; when the scoring has ended, run again with QWEN35_START_SCORED=1"; exit 1; }
    sleep 300
  done
  echo "$(stamp) $START's scoring has ended: $(grep -a "^done: $START-k20 " "$SLOG" | tail -1 | cut -c1-120)"
fi
cp glm53/v2th_round.sh "$L/round.sh"; cp qwen35/after_round.sh "$L/after_round.sh"
# a restart: the earlier attempt's logs are kept aside, never read as this attempt's result
for f in round.log after.log; do [ -s "$L/$f" ] && mv "$L/$f" "$L/$f.before-$(date -u +%m%d%H%M%S)"; done
: > "$L/round.log"
echo "$START" > "$L/start-stage"  # read by qwen35/variant_round.sh
# the round's own start record: the one line its GO file must hold (qwen35/after_round.sh compares them; a GO
# file older than this record is refused, so a file left from a rehearsal or an earlier start never approves)
echo "start=$START sampler=${SAMPLER:-base}" > "$L/start-record"
LINE=qwen35v3 bash "$L/round.sh" "$START" "$SAMPLER" "$P" > "$L/round.log" 2>&1 &
RD=$!
# the after-round script trains on the production trainer and scores the stage; the round's own-server switch is
# for the training-side sampling only and does not reach it; the scoring settings (SCORE_ENV) reach only it
env -u QWEN35_ROUND_PRIVATE ${SCORE_ENV[@]+"${SCORE_ENV[@]}"} bash "$L/after_round.sh" "$L" "$P" "$FROM" "$STAGE" "$START" > "$L/after.log" 2>&1 &
AR=$!
echo "$(stamp) round data and after-round started (logs $L/round.log, $L/after.log)"
wait $RD; R_RD=$?
# a data process that ended without a result line (stopped by hand, crashed) must still end the after-round
DONE='data done|pairs of (off|on) failed|merge failed|safety search failed|task requests or safety pool missing|task resample failed'
grep -aqE "$DONE" "$L/round.log" || echo "round data ended (exit $R_RD) without a result line" >> "$L/round.log"
wait $AR; R_AR=$?
echo "$(stamp) round finished (round data exit $R_RD, after-round exit $R_AR): $(tail -1 "$L/after.log")"
[ "$R_RD" = 0 ] && [ "$R_AR" = 0 ]
