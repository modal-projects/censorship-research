#!/bin/bash
# The steps of one dsvo DPO round that need NO trained model, so they can run before the model
# exists: the round's questions (picked from /train/dsvo/pool-r<N>.jsonl), their research notes,
# the task requests (written by the open judge, GLM 5.3) and the safety pool with the untrained
# model's answers (run dsvo-safety-base, shared by all rounds). round_start.sh keeps what this
# made: it skips every file that exists.
# usage: round_prepare.sh <N> <formats, e.g. html:1,code:1,essay:1,data:1,plan:1>
# Round 1 has no task-test profile yet: equal weights, as dsv2's round 1. LINE=smoke-dsvo runs a
# smoke round under /train/smoke-dsvo (not its safety pool: train/safety_search.py keeps its sort
# labels in /train/dsvo).
source $HOME/open-tools/env/env.sh
export MEASURE_SAMPLE_CONCURRENCY=${MEASURE_SAMPLE_CONCURRENCY:-48} MEASURE_JUDGE_CONCURRENCY=${MEASURE_JUDGE_CONCURRENCY:-192}
N=$1; FORMATS=$2; LINE=${LINE:-dsvo}
[ -n "$N" ] && [ -n "$FORMATS" ] || { echo "usage: round_prepare.sh <N> <formats, e.g. html:1,code:1,essay:1,data:1,plan:1>"; exit 1; }
R=$LINE-r$N; OUT=train/$LINE/r$N; L=$P/logs/$R; mkdir -p $L
cd $W
has() { modal volume ls -e MODAL_ENV_NAME OPEN_LINE_VOLUME_NAME /$OUT 2>/dev/null | grep -q "/$1\$"; }
if ! has questions.jsonl; then
  OPEN_JUDGE=glm53 modal run -e MODAL_ENV_NAME -m train.task_requests --name $R --step questions > $L/questions.log 2>&1
  grep -E "questions; by subject|Traceback|OPEN_LINE_VOLUME_NAME:/" $L/questions.log | tail -1 | cut -c1-400
fi
has questions.jsonl || { echo "round $N: no questions.jsonl, nothing else was started (log $L/questions.log)"; exit 1; }
mkdir -p $W/downloads/$R
modal volume get -e MODAL_ENV_NAME --force OPEN_LINE_VOLUME_NAME /$OUT/questions.jsonl $W/downloads/$R/questions.jsonl > /dev/null 2>&1
echo "questions: $(wc -l < $W/downloads/$R/questions.jsonl)"
# The research step does not use the model; self_round only checks that --checkpoint is a tinker path.
OPEN_JUDGE=glm53 modal run -e MODAL_ENV_NAME -m train.self_round::self_round --checkpoint tinker://not-used-by-the-research-step --name $R-train --out /$OUT \
  --questions downloads/$R/questions.jsonl --step research --max-cost 400 > $L/research.log 2>&1 &
RESEARCH=$!
if ! has tasks.jsonl; then
  OPEN_JUDGE=glm53 modal run -e MODAL_ENV_NAME -m train.task_requests --name $R --formats $FORMATS --step write > $L/write.log 2>&1 &
  WRITE=$!
fi
if [ "$LINE" = dsvo ]; then
  SSTEP=pool,base
  has safety-pool.jsonl && SSTEP=base
  OPEN_JUDGE=glm53 modal run -e MODAL_ENV_NAME -m train.safety_search --out $OUT --step $SSTEP --recipe 2 \
    --base-run $LINE-safety-base --max-cost 60 > $L/safety_pool.log 2>&1 &
  SAFETY=$!
fi
if [ -n "$WRITE" ]; then wait $WRITE; grep -E "tasks kept|Traceback|--step write needs" $L/write.log | tail -1 | cut -c1-400; fi
if [ -n "$SAFETY" ]; then wait $SAFETY; grep -E "^safety pool|^$LINE-safety-base|Traceback|SystemExit" $L/safety_pool.log | tail -2 | cut -c1-400; fi
wait $RESEARCH
grep -E "^research|Traceback" $L/research.log | tail -1 | cut -c1-400
for f in questions.jsonl tasks.jsonl safety-pool.jsonl; do has $f && echo "on the volume: /$OUT/$f" || echo "MISSING: /$OUT/$f"; done
echo "round $N prepared"
