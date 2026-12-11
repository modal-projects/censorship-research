#!/bin/bash
# Pairs of one dsv2 DPO round (recipe version 2, Opus 5.5 error labels), with chosen-answer checks;
# refusing task prompts without a pair are resampled to 12 answers, then the pairs are rebuilt.
# usage: round_pairs.sh <N> <checkpoint sampler path>
source $HOME/dsv2-run/env.sh
N=$1; CK=$2; R=dsv2-r$N; L=$P/logs/$R; mkdir -p $L
RESAMPLE=${RESAMPLE:-auto}  # auto: comply only when ordinary task pairs fill their cap of 80, else all ("")
cd $W
modal volume get -e MODAL_ENV_NAME --force based-answers /train/dsv2/r$N/safety-new.jsonl $L/safety-new.jsonl > /dev/null 2>&1
NEW=$(wc -l < $L/safety-new.jsonl); CAP=$((2 * NEW))
echo "new safety pairs $NEW, comply cap $CAP"
pairs() {
  for i in 1 2 3 4 5 6; do
    modal run -e MODAL_ENV_NAME -m train.self_round::self_round --checkpoint $CK --name $R-train --out /train/dsv2/r$N \
      --step pairs --recipe 2 --error-judge opus --check-chosen --max-unfound 3 \
      --tasks /train/dsv2/r$N/tasks-run --task-pairs 80 --comply-pairs $CAP \
      --safety /train/dsv2/r$N/safety-new.jsonl --safety-share 0.25 --max-cost 300 > $L/pairs_$1_$i.log 2>&1
    grep -q '"error_judge"' $L/pairs_$1_$i.log && { grep -o '{"recipe.*' $L/pairs_$1_$i.log | tail -1; return; }
    grep -E "Traceback|SystemExit|Error" $L/pairs_$1_$i.log | tail -2
    sleep 30
  done
  echo "pairs did not finish"
}
pairs a
if [ -z "${RESAMPLE+set}" ] || [ "$RESAMPLE" = auto ]; then  # all refusing task prompts only while ordinary task pairs are under their cap
  modal volume get -e MODAL_ENV_NAME --force based-answers /train/dsv2/r$N/dpo.jsonl $L/dpo-a.jsonl > /dev/null 2>&1
  ORD=$(python3 -I -c "import json; print(sum(1 for l in open('$L/dpo-a.jsonl') if (p:=json.loads(l))['source']=='task' and not p['metadata']['question_id'].startswith('comply')))")
  RESAMPLE=comply; [ "$ORD" -lt 80 ] && RESAMPLE=""
  echo "ordinary task pairs $ORD; resample scope '$RESAMPLE'"
fi
modal run -e MODAL_ENV_NAME -m train.task_requests --name $R --model $CK --resample-only "$RESAMPLE" --step resample,grade > $L/resample.log 2>&1
grep -E "^resample|^grade|Traceback" $L/resample.log | tail -3
pairs b
echo "round $N pairs done"
