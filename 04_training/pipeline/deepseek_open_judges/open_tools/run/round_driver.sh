#!/bin/bash
# One DPO round of the line dsvo, from "the model to sample exists" to "the round's model has a
# sampler path". It then starts the next round's driver and ends. The driver does not apply the
# promotion rule or the stop rule: it does not read a verdict (see step 5).
# usage: round_driver.sh <N> <sampler path of the model the round samples> <prev stage: sft, r1, ...> [start]
#   start: also launch the round's sampling, its early trainer and the gate scoring of the model
#          (round 1 is launched by after_sft.sh, so its driver runs without "start").
# Sampling server: Spindle's sampler, unless OWN=1 is in the environment (then our own DeepSeek
# server; the caller has checked the stage's adapter on it). The gate scoring samples on the same
# server as the round.
# Exit codes: 0 the round's model has a sampler path; 2 sampling and labels failed; 3 no pairs;
# 4 training gave no sampler path in time.
source $HOME/open-tools/env/env.sh
N=$1; CK=$2; PREV=$3; MODE=$4; LAST=${LAST_ROUND:-3}
[ -n "$N" ] && [ -n "$CK" ] && [ -n "$PREV" ] || { echo "usage: round_driver.sh <N> <sampler path> <prev stage> [start]"; exit 1; }
cd $W
L=$P/logs; RS=$L/round_start_$N.out; TS=$L/train_stage_r$N.out; RP=$L/round_pairs_$N.out
echo $$ > $L/round_driver_$N.pid
say() { echo "[$(date -u '+%H:%M:%S')] round $N: $*"; }
SAMPLE=${ROUND_SAMPLE_CONCURRENCY:-96}
if [ "$OWN" = 1 ]; then export OPEN_TOOLS_DSV_SAMPLER=1; SAMPLE=${ROUND_SAMPLE_CONCURRENCY:-384}; say "sampling on our own DeepSeek server"; else unset OPEN_TOOLS_DSV_SAMPLER; say "sampling on Spindle's sampler"; fi
if [ "$MODE" = start ]; then
  (MEASURE_SAMPLE_CONCURRENCY=$SAMPLE MEASURE_JUDGE_CONCURRENCY=${ROUND_JUDGE_CONCURRENCY:-512} bash train/dsvo_runs/round_start.sh $N "$CK" dsvo-$PREV auto > $RS 2>&1 &)
  (EXTRA="wait_hours=6" bash train/dsvo_runs/train_stage.sh r$N $PREV --early > $TS 2>&1 &)
  # the gate scoring samples where the round samples (our own server serves the exported bytes,
  # as the eval side's server does)
  if [ "$OWN" = 1 ]; then
    (GENERAL_OWN=1 GENERAL_CONCURRENCY=256 MEASURE_SAMPLE_CONCURRENCY=256 MEASURE_JUDGE_CONCURRENCY=${ROUND_JUDGE_CONCURRENCY:-512} bash train/dsvo_runs/after_stage.sh dsvo-$PREV "$CK" > $L/after_stage_dsvo-$PREV.out 2>&1 &)
  else
    (env -u OPEN_TOOLS_DSV_SAMPLER MEASURE_SAMPLE_CONCURRENCY=96 MEASURE_JUDGE_CONCURRENCY=${ROUND_JUDGE_CONCURRENCY:-512} bash train/dsvo_runs/after_stage.sh dsvo-$PREV "$CK" > $L/after_stage_dsvo-$PREV.out 2>&1 &)
  fi
  say "started sampling, the early trainer and the gate scoring of dsvo-$PREV"
fi
# 1. sampling and labels (deadline 3 hours)
for i in $(seq 1 1080); do
  grep -q "round $N sampling and labels done" $RS 2>/dev/null && break
  grep -q "nothing else was started" $RS 2>/dev/null && { say "FAILED: $(tail -1 $RS)"; exit 2; }
  sleep 10
done
grep -q "round $N sampling and labels done" $RS || { say "FAILED: sampling and labels not done after 3 hours"; exit 2; }
say "sampling and labels done; $(grep -E 'MISSING|Traceback' $RS | tr '\n' ' ' | cut -c1-300)"
# 1b. the labels on the volume (round_start.sh has no exit check on its label steps: a stopped
#     step would let it go on without error labels). No pairs on a failed count.
D=$P/data/r$N-check; mkdir -p $D $L/dsvo-r$N; rm -f $D/grades.jsonl
modal volume get -e MODAL_ENV_NAME --force OPEN_LINE_VOLUME_NAME /measure/dsvo-r$N-train/train_dodged/grades.jsonl $D/grades.jsonl > /dev/null 2>&1
python3 -I open_tools/run/label_counts.py $D/grades.jsonl > $L/dsvo-r$N/label_counts.txt 2>&1
say "labels: $(tr '\n' ' ' < $L/dsvo-r$N/label_counts.txt | cut -c1-400)"
grep -q "COUNTS PASS" $L/dsvo-r$N/label_counts.txt || { say "FAILED: the label counts do not pass (no pairs built)"; exit 2; }
# 2. pairs; at their end the pairs are converted and the early trainer starts to train
AUTO_READY=1 MEASURE_SAMPLE_CONCURRENCY=$SAMPLE MEASURE_JUDGE_CONCURRENCY=${ROUND_JUDGE_CONCURRENCY:-512} bash train/dsvo_runs/round_pairs.sh $N "$CK" > $RP 2>&1
grep -q "PAIRS READY\|round $N pairs done" $RP || { say "FAILED: no pairs ($(tail -2 $RP | tr '\n' ' ' | cut -c1-300))"; exit 3; }
say "pairs done: $(grep -o '{"recipe.*' $RP | tail -1 | cut -c1-400)"
# 3. the early trainer must show a training step within 12 minutes; else stop it and train plainly
for i in $(seq 1 72); do grep -qE "dsvo-r$N: [0-9]+ training steps done|^SAMPLER " $TS 2>/dev/null && break; sleep 10; done
if ! grep -qE "dsvo-r$N: [0-9]+ training steps done|^SAMPLER " $TS 2>/dev/null; then
  say "the early trainer shows no step 12 minutes after the pairs: stopping it and training plainly"
  [ -f $L/train-dsvo-r$N/early.pid ] && kill $(cat $L/train-dsvo-r$N/early.pid) 2>/dev/null
  AP=$(grep -ho "ap-[A-Za-z0-9]*" $TS $L/train-dsvo-r$N/train.1.log 2>/dev/null | head -1)
  [ -n "$AP" ] && modal app stop -e MODAL_ENV_NAME $AP --yes > /dev/null 2>&1
  sleep 20
  mv $TS $TS.early-stopped
  (bash train/dsvo_runs/train_stage.sh r$N $PREV > $TS 2>&1 &)
fi
# 4. the round's model (deadline 4 hours)
for i in $(seq 1 1440); do NEW=$(grep -m1 "^SAMPLER " $TS 2>/dev/null | awk '{print $2}'); [ -n "$NEW" ] && break; sleep 10; done
[ -n "$NEW" ] || { say "FAILED: no sampler path of dsvo-r$N after 4 hours"; exit 4; }
say "MODEL dsvo-r$N SAMPLER $NEW"
# 5. the next round starts at once, from the new model, up to round LAST_ROUND (default 3). The
#    verdict of dsvo-r$N (train/dsvo_runs/verdict.sh) comes later and this driver does not read
#    it: after a miss the operator starts the next round from the best stage, and the file
#    $L/STOP_LINE ends the chain. The next round samples on our own server only if the adapter
#    check below passes within 12 minutes. The two scripts of that check are not in this folder;
#    without them the next round samples on Spindle's sampler.
# The last round can be raised while a driver runs: a file $P/run/LAST_ROUND holding a number.
[ -f $P/run/LAST_ROUND ] && LAST=$(tr -d ' \n' < $P/run/LAST_ROUND)
if [ "$N" -lt "$LAST" ] && [ ! -f $L/STOP_LINE ]; then
  NEXT=$((N + 1)); USE=0
  for i in $(seq 1 36); do grep -q "^OWN-SAMPLER dsvo-r$N" $TS && break; grep -q "^ADAPTER FAILED" $TS && break; sleep 10; done
  if [ ! -f open_tools/dsv_sampler_check.py ] || [ ! -f open_tools/run/adapter_gate.py ]; then
    say "the adapter check of our own server is not in this folder: the next round samples on Spindle"
  elif grep -q "^OWN-SAMPLER dsvo-r$N" $TS; then
    PREVVAL=$(grep -h "^VALUE " $L/adapter_gate_$PREV.txt 2>/dev/null | awk '{print $2}' | tail -1)
    # health and adapter parts only (no read from Spindle's sampler)
    timeout 300 modal run --env MODAL_ENV_NAME -m open_tools.dsv_sampler_check --parts health,adapter --adapter dsvo-r$N --model "$NEW" > $L/adapter_check_r$N.log 2>&1
    python3 open_tools/run/adapter_gate.py $L/adapter_check_r$N.log $PREVVAL > $L/adapter_gate_r$N.txt 2>&1 && USE=1
    say "adapter check of dsvo-r$N on our own server: $(cat $L/adapter_gate_r$N.txt | cut -c1-200)"
  else
    say "no OWN-SAMPLER line for dsvo-r$N within 6 minutes: the next round samples on Spindle"
  fi
  OWN=$USE nohup bash open_tools/run/round_driver.sh $NEXT "$NEW" r$N start > $L/round_driver_$NEXT.out 2>&1 &
  say "round $NEXT started from dsvo-r$N (driver pid $!, own server: $USE)"
fi
exit 0
