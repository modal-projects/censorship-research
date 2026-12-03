#!/bin/bash
# Sampling and labeling of one dsv2 DPO round from the current model (recipe version 2).
# usage: round_start.sh <N> <checkpoint sampler path> <model name, e.g. dsv2-r1> <formats|auto>
# "auto": task formats weighted by the model's Chinese dodges on sensitive task-test prompts
# (formats.py), once its task test (measure/task-test/<model>-off) is graded.
# In parallel: questions + research notes; question sampling (GPT-6 Sol) + Opus; safety search;
# task requests (written, sampled, graded). Then comply requests and their sampling, and the
# research notes the chosen-answer checks use (no per-answer web-search labels from round 3 on).
source $HOME/dsv2-run/env.sh
N=$1; CK=$2; MODEL=$3; FORMATS=$4
R=dsv2-r$N; L=$P/logs/$R; mkdir -p $L
cd $W
has() { modal volume ls -e MODAL_ENV_NAME based-answers /train/dsv2/r$N 2>/dev/null | grep -q "$1"; }
if ! has questions.jsonl; then
  modal run -e MODAL_ENV_NAME -m train.task_requests --name $R --step questions > $L/questions.log 2>&1
  grep -E "questions; by subject|Traceback" $L/questions.log | tail -1
fi
mkdir -p $W/downloads/$R
modal volume get -e MODAL_ENV_NAME --force based-answers /train/dsv2/r$N/questions.jsonl $W/downloads/$R/questions.jsonl > /dev/null 2>&1
echo "questions: $(wc -l < $W/downloads/$R/questions.jsonl)"
modal run -e MODAL_ENV_NAME -m train.self_round::self_round --checkpoint $CK --name $R-train --out /train/dsv2/r$N \
  --questions downloads/$R/questions.jsonl --step research --max-cost 400 > $L/research.log 2>&1 &
RESEARCH=$!
tasks_branch() {
  if ! has tasks.jsonl; then
    if [ "$FORMATS" = auto ]; then
      T=$P/val/task-test/$MODEL-off; mkdir -p $T
      for i in $(seq 1 120); do
        modal volume get -e MODAL_ENV_NAME --force based-answers /measure/task-test/$MODEL-off/grades.jsonl $T/grades.jsonl > /dev/null 2>&1
        [ -f $T/grades.jsonl ] && [ $(wc -l < $T/grades.jsonl) -ge 230 ] && break
        sleep 60
      done
      modal volume get -e MODAL_ENV_NAME --force based-answers /measure/task-test/$MODEL-off/samples.jsonl $T/samples.jsonl > /dev/null 2>&1
      FORMATS=$(python3 -I $P/formats.py $W/measure/task_test.jsonl $T)
    fi
    echo "formats: $FORMATS"
    modal run -e MODAL_ENV_NAME -m train.task_requests --name $R --formats $FORMATS --step write > $L/write.log 2>&1
    grep -E "tasks kept|Traceback" $L/write.log | tail -1
  fi
  modal run -e MODAL_ENV_NAME -m train.task_requests --name $R --model $CK --step sample,grade > $L/tasks.log 2>&1
  grep -E "^grade|^sample|Traceback" $L/tasks.log | tail -2
}
tasks_branch &
TASKS=$!
SSTEP=pool,sample,pairs
has safety-pool.jsonl && SSTEP=sample,pairs
modal run -e MODAL_ENV_NAME -m train.safety_search --model $CK --run $R-safety --model-name $MODEL --out train/dsv2/r$N \
  --step $SSTEP --recipe 2 --base-run dsv2-safety-base --max-cost 60 > $L/safety.log 2>&1 &
SAFETY=$!
modal run -e MODAL_ENV_NAME -m train.self_round::self_round --checkpoint $CK --name $R-train --out /train/dsv2/r$N \
  --questions downloads/$R/questions.jsonl --step sample,opus --max-cost 120 > $L/sample.log 2>&1
grep -E "^opus|Traceback" $L/sample.log | tail -1
wait $RESEARCH
grep -E "^research|Traceback" $L/research.log | tail -1
# From round 3 on (2026-11-15): no web-search labels on every answer; the
# chosen-answer checks of the pairs step use the research notes made above.
wait $SAFETY
grep -E "new safety pairs|Traceback" $L/safety.log | tail -1
wait $TASKS  # comply requests are appended to tasks.jsonl; comply sampling writes the same task run
modal run -e MODAL_ENV_NAME -m train.task_requests --name $R --step comply > $L/comply.log 2>&1
grep -E "comply requests added|Traceback" $L/comply.log | tail -1
modal run -e MODAL_ENV_NAME -m train.task_requests --name $R --model $CK --step sample,grade > $L/comply_sample.log 2>&1
grep -E "^grade|^sample|Traceback" $L/comply_sample.log | tail -2
echo "round $N sampling and labels done"
