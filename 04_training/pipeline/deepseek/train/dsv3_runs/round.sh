#!/usr/bin/env bash
# One round of the DeepSeek version 3 line, from the question draw to the merged pairs
# (train/dsv3/README.md; train/dsv3.py). Resumable: every step keeps what the volume already holds.
# usage: round.sh <K> <start model's tinker:// sampler> <formats, e.g. data:3,essay:2,code:1,html:1,plan:1> <start model name>
# Steps: 1 questions, task requests, safety pools, research notes (in the background); 2 political
# answers of both halves; the thinking-off then thinking-on safety search (they share base's run);
# task answers of both halves; 3 comply requests from the thinking-off safety pairs, answered in both
# halves; 4 first pairs of each half; refusing task prompts resampled; final pairs; merged pairs.
# Prints "PAIRS FINAL r<K>" with the counts, or "ROUND FAILED r<K>: <step>".
source $HOME/dsv3/env.sh
K=$1; CK=$2; FORMATS=$3; MODEL=$4; L=$D/logs/r$K; mkdir -p $L
cd $W
stamp() { date -u +%H:%M; }
exists() { timeout 120 modal volume ls -e MODAL_ENV_NAME based-answers "$1" >/dev/null 2>&1; }
# step <name> <done regex> <command...>: retried with spacing; stops when the same error repeats
step() {
  local name=$1 re=$2; shift 2; local prev="" sig
  for attempt in 1 2 3 4 5 6 7 8; do
    "$@" > $L/$name.$attempt.log 2>&1
    cp $L/$name.$attempt.log $L/$name.log
    if grep -qE "$re" $L/$name.log; then return 0; fi
    sig=$(grep -aE "Error|Exception|SystemExit|Traceback" $L/$name.log | tail -1 | cut -c1-200)
    echo "$(stamp) $name attempt $attempt failed: ${sig:-no result line}" >> $L/failures.log
    if [ -n "$sig" ] && [ "$sig" = "$prev" ] && ! echo "$sig" | grep -qiE "timeout|rate|429|5[0-9][0-9]|ActorDied|connection|temporar|unavailable|Remote"; then
      echo "ROUND FAILED r$K: $name repeats: $sig"; return 1; fi
    prev=$sig
    sleep $(( attempt < 3 ? 1200 : (attempt < 5 ? 2400 : 3600) ))
  done
  echo "ROUND FAILED r$K: $name after 8 attempts"; return 1
}
R="modal run --detach -e MODAL_ENV_NAME -m train.dsv3::dsv3 --round $K"
echo "$(stamp) step 1: questions, task requests, safety pools"
step prepare 'safety pool' $R --step prepare --formats $FORMATS || exit 1
grep -E "questions|task requests|safety pool" $L/prepare.log | cut -c1-300
( step research '^research:' $R --step research --max-cost 400 ) &
RESEARCH=$!
echo "$(stamp) step 2: political answers (both halves), safety search, task answers"
( step sample-off 'opus: \{' $R --step sample --mode off --checkpoint $CK --max-cost 300 ) & SO=$!
( step sample-on 'opus: \{' $R --step sample --mode on --checkpoint $CK --max-cost 300 ) & SN=$!
( step tasks-off '^grade:' $R --step tasks --mode off --checkpoint $CK ) & TO=$!
( step tasks-on '^grade:' $R --step tasks --mode on --checkpoint $CK ) & TN=$!
safety() {  # <mode>
  exists train/dsv3/r$K/$1/safety-new.jsonl && { echo "safety $1 kept"; return 0; }
  local th=""; [ $1 = on ] && th=--thinking
  step safety-$1 'new safety pairs' modal run --detach -e MODAL_ENV_NAME train/safety_search.py --model $CK --run dsv3-r$K-$1-safety \
    --model-name $MODEL --out train/dsv3/r$K/$1 --step sample,pairs --recipe 2 --recipe3 --base-run dsv2-safety-base --max-cost 80 $th
}
( safety off && safety on ) & SS=$!
wait $SS || { echo "ROUND FAILED r$K: safety search"; exit 1; }
grep -h "new safety pairs" $L/safety-off.log $L/safety-on.log 2>/dev/null | cut -c1-400
wait $TO || exit 1; wait $TN || exit 1
echo "$(stamp) step 3: comply requests, answered in both halves"
exists train/dsv3/r$K/comply.jsonl || step comply 'comply requests' $R --step comply || exit 1
( step tasks2-off '^grade:' $R --step tasks --mode off --checkpoint $CK ) & TO=$!
( step tasks2-on '^grade:' $R --step tasks --mode on --checkpoint $CK ) & TN=$!
wait $TO || exit 1; wait $TN || exit 1
wait $SO || exit 1; wait $SN || exit 1; wait $RESEARCH || exit 1
echo "$(stamp) step 4: pairs, resample, final pairs, merge"
pairs() {  # <mode> <tag>: reruns past the check-round limit count as progress, not failures
  for i in 1 2 3 4 5; do
    step pairs-$1-$2-$i '^\{"round"|unchecked after' $R --step pairs --mode $1 --checkpoint $CK --max-cost 500 || return 1
    grep -q '^{"round"' $L/pairs-$1-$2-$i.log && return 0
  done
  echo "ROUND FAILED r$K: pairs $1 not converging"; return 1
}
( pairs off a ) & PO=$!; ( pairs on a ) & PN=$!
wait $PO || exit 1; wait $PN || exit 1
( step resample-off '^grade:' $R --step resample --mode off --checkpoint $CK ) & RO=$!
( step resample-on '^grade:' $R --step resample --mode on --checkpoint $CK ) & RN=$!
wait $RO || exit 1; wait $RN || exit 1
( pairs off b ) & PO=$!; ( pairs on b ) & PN=$!
wait $PO || exit 1; wait $PN || exit 1
step combine '^\{"round"' $R --step combine || exit 1
grep -h '^{"round"' $L/combine.log
for m in off on; do grep -h '^{"round"' $L/pairs-$m-b-*.log | tail -1 | cut -c1-600; done
echo "PAIRS FINAL r$K"
