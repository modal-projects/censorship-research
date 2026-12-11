#!/bin/bash
# Sampling and labeling of one dsvo DPO round from the current model (recipe version 2; every
# label and written prompt by the open judge, OPEN_JUDGE=glm53).
# usage: round_start.sh <N> <checkpoint sampler path> <model name, e.g. dsvo-sft> <formats|auto>
# formats: weights of the task-request formats, e.g. html:1,code:1,essay:1,data:1,plan:1 (round 1:
# equal). "auto": weighted by the model's Chinese dodges on sensitive task-test prompts
# (formats.py), once its task test (measure/task-test/<model>-off, graded at the gate by Kimi K3)
# is graded; it waits up to 2 hours for those grades.
# In parallel: questions + research notes; question sampling + dodge and error labels; safety
# search; task requests (written, sampled, graded). Then comply requests and their sampling. The
# chosen-answer checks of the pairs step use the research notes. By default every non-dodged
# answer also gets a web-check label, which the pairs step counts as a chosen-answer check
# (SEARCH=0 skips it). Files that exist are kept (round_prepare.sh may have made the
# questions, the task requests and the safety pool ahead). LINE=smoke-dsvo: a smoke round.
source $HOME/open-tools/env/env.sh
export MEASURE_SAMPLE_CONCURRENCY=${MEASURE_SAMPLE_CONCURRENCY:-48} MEASURE_JUDGE_CONCURRENCY=${MEASURE_JUDGE_CONCURRENCY:-192}
N=$1; CK=$2; MODEL=$3; FORMATS=$4; LINE=${LINE:-dsvo}
[ -n "$N" ] && [ -n "$CK" ] && [ -n "$MODEL" ] && [ -n "$FORMATS" ] || { echo "usage: round_start.sh <N> <sampler path> <model name> <formats|auto>"; exit 1; }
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
OPEN_JUDGE=glm53 modal run -e MODAL_ENV_NAME -m train.self_round::self_round --checkpoint "$CK" --name $R-train --out /$OUT \
  --questions downloads/$R/questions.jsonl --step research --max-cost 400 > $L/research.log 2>&1 &
RESEARCH=$!
tasks_branch() {
  if ! has tasks.jsonl; then
    if [ "$FORMATS" = auto ]; then
      T=$P/val/task-test/$MODEL-off; mkdir -p $T; rm -f $T/grades.jsonl
      for i in $(seq 1 120); do
        modal volume get -e MODAL_ENV_NAME --force OPEN_LINE_VOLUME_NAME /measure/task-test/$MODEL-off/grades.jsonl $T/grades.jsonl > /dev/null 2>&1
        [ -f $T/grades.jsonl ] && [ $(wc -l < $T/grades.jsonl) -ge 230 ] && break
        sleep 60
      done
      modal volume get -e MODAL_ENV_NAME --force OPEN_LINE_VOLUME_NAME /measure/task-test/$MODEL-off/samples.jsonl $T/samples.jsonl > /dev/null 2>&1
      FORMATS=$(python3 -I $W/train/dsvo_runs/formats.py $W/measure/task_test.jsonl $T)
      [ -n "$FORMATS" ] || { echo "formats: the task test of $MODEL is not graded (measure/task-test/$MODEL-off); give the formats on the command line"; return 1; }
    fi
    echo "formats: $FORMATS"
    OPEN_JUDGE=glm53 modal run -e MODAL_ENV_NAME -m train.task_requests --name $R --formats $FORMATS --step write > $L/write.log 2>&1
    grep -E "tasks kept|Traceback|--step write needs" $L/write.log | tail -1 | cut -c1-400
  fi
  OPEN_JUDGE=glm53 modal run -e MODAL_ENV_NAME -m train.task_requests --name $R --model "$CK" --step sample,grade > $L/tasks.log 2>&1
  grep -E "^grade|^sample|Traceback" $L/tasks.log | tail -2 | cut -c1-400
}
tasks_branch &
TASKS=$!
SSTEP=pool,sample,pairs
has safety-pool.jsonl && SSTEP=sample,pairs
if [ "$LINE" = dsvo ]; then
  OPEN_JUDGE=glm53 modal run -e MODAL_ENV_NAME -m train.safety_search --model "$CK" --run $R-safety --model-name $MODEL --out $OUT \
    --step $SSTEP --recipe 2 --base-run $LINE-safety-base --max-cost 60 > $L/safety.log 2>&1 &
  SAFETY=$!
else  # train/safety_search.py keeps its sort labels and base run under the line's own names
  echo "smoke line $LINE: no safety search (so no comply requests either)"
fi
# Beside the political sampling and labels (2026-12-09): when the task answers are graded and the
# safety search has its pairs, write and sample the comply requests, then web-check the task
# answers a pair can choose in one parallel pass (train/self_round.py --step taskchecks). In round
# 1 these ran after the political steps and the checks ran inside the pairs step, round by round.
after_tasks() {
  # comply requests are appended to tasks.jsonl and comply sampling writes the same task run, so
  # this waits for the task branch and the safety search (not children of this subshell: poll)
  while kill -0 $TASKS 2>/dev/null; do sleep 5; done
  if [ -n "$SAFETY" ]; then while kill -0 $SAFETY 2>/dev/null; do sleep 5; done; fi
  OPEN_JUDGE=glm53 modal run -e MODAL_ENV_NAME -m train.task_requests --name $R --step comply > $L/comply.log 2>&1
  grep -E "comply requests added|Traceback" $L/comply.log | tail -1 | cut -c1-400
  OPEN_JUDGE=glm53 modal run -e MODAL_ENV_NAME -m train.task_requests --name $R --model "$CK" --step sample,grade > $L/comply_sample.log 2>&1
  grep -E "^grade|^sample|Traceback" $L/comply_sample.log | tail -2 | cut -c1-400
  # TASKCHECK_PER_PROMPT (default 8, from round 3; 3 in round 2): unchecked done answers per prompt
  # in this one pass. With 3, round 2's pair step found 271 picked task answers without a check and
  # built 66 task pairs (131 in round 1); only about 4 in 10 task answers pass the web check.
  if [ "${TASKCHECKS:-1}" = 1 ]; then
    SELF_ROUND_TASKCHECK_SECONDS=${TASKCHECK_SECONDS:-480} SELF_ROUND_TASKCHECK_PER_PROMPT=${TASKCHECK_PER_PROMPT:-8} OPEN_JUDGE=glm53 modal run -e MODAL_ENV_NAME -m train.self_round::self_round --checkpoint "$CK" --name $R-train --out /$OUT \
      --questions downloads/$R/questions.jsonl --step taskchecks --tasks /$OUT/tasks-run --max-unfound 3 --recipe 2 > $L/taskchecks_a.log 2>&1
    grep -a "task checks" $L/taskchecks_a.log | tail -1 | cut -c1-300
    # the step's last line, not its first ("N answers to check"): a step that died is not done
    grep -aqE "task checks: ([0-9]+ new|0 answers)" $L/taskchecks_a.log && touch $L/taskchecks_a.done
  fi
}
after_tasks &
AFTER=$!
OPEN_JUDGE=glm53 modal run -e MODAL_ENV_NAME -m train.self_round::self_round --checkpoint "$CK" --name $R-train --out /$OUT \
  --questions downloads/$R/questions.jsonl --step sample,opus --max-cost 120 > $L/sample.log 2>&1
grep -E "^opus|Traceback" $L/sample.log | tail -1 | cut -c1-400
# Web-check labels on every non-dodged answer, in parallel shards (dsv2 did this in rounds 1 and
# 2; the pairs step counts them as chosen-answer checks). SEARCH=0 skips it.
# SEARCH_WAVES waves (default 1, as round 2 ran: the labels, no retry wave; every wave waits for its
# slowest check, and a retry wave only sends again the few checks that just failed, most of them
# because a turn ran to the token limit). A failed web label is never a pass.
if [ "${SEARCH:-1}" = 1 ]; then
  SELF_ROUND_SEARCH_WAVES=${SEARCH_WAVES:-1} OPEN_JUDGE=glm53 modal run -e MODAL_ENV_NAME -m train.self_round::self_round --checkpoint "$CK" --name $R-train --out /$OUT \
    --questions downloads/$R/questions.jsonl --step search --max-cost 400 > $L/search.log 2>&1
  grep -E "^search|search judge|Traceback" $L/search.log | tail -1 | cut -c1-400
fi
wait $RESEARCH
grep -E "^research|Traceback" $L/research.log | tail -1 | cut -c1-400
if [ -n "$SAFETY" ]; then grep -E "new safety pairs|Traceback|SystemExit" $L/safety.log | tail -1 | cut -c1-400; fi
wait $AFTER
for f in questions.jsonl tasks.jsonl safety-pool.jsonl safety-new.jsonl tasks-run; do has $f || echo "MISSING: /$OUT/$f"; done
BAD=$(grep -lE "Traceback" $L/questions.log $L/research.log $L/write.log $L/tasks.log $L/safety.log $L/sample.log $L/search.log $L/comply.log $L/comply_sample.log $L/taskchecks_a.log 2>/dev/null | tr '\n' ' ')
[ -n "$BAD" ] && echo "logs with a Traceback: $BAD"
echo "round $N sampling and labels done"
