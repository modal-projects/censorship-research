#!/bin/bash
# The moment the first fine-tune has a sampler path: start round 1 (sampling and labels), open
# round 1's training client early, and score the first fine-tune at the gate. Nothing here waits
# for another step. Logs: round_start_1.out, train_stage_r1.out, after_stage_dsvo-sft.out
source $HOME/open-tools/env/env.sh
OUT=$P/logs/train_stage_sft.out
for i in $(seq 1 720); do
  CK=$(grep -m1 "^SAMPLER " $OUT 2>/dev/null | awk '{print $2}')
  [ -n "$CK" ] && break
  sleep 10
done
[ -n "$CK" ] || { echo "no SAMPLER line after 2 hours"; exit 1; }
echo "SAMPLER $CK at $(date -u)"
cd $W
FORMATS=html:1,code:1,essay:1,data:1,plan:1
(MEASURE_SAMPLE_CONCURRENCY=${ROUND_SAMPLE_CONCURRENCY:-96} MEASURE_JUDGE_CONCURRENCY=256 bash train/dsvo_runs/round_start.sh 1 "$CK" dsvo-sft $FORMATS > $P/logs/round_start_1.out 2>&1 &)
(bash train/dsvo_runs/train_stage.sh r1 sft --early > $P/logs/train_stage_r1.out 2>&1 &)
(MEASURE_SAMPLE_CONCURRENCY=96 MEASURE_JUDGE_CONCURRENCY=256 bash train/dsvo_runs/after_stage.sh dsvo-sft "$CK" > $P/logs/after_stage_dsvo-sft.out 2>&1 &)
echo "round 1 sampling, the early trainer of r1 and the gate scoring of dsvo-sft started at $(date -u)"
