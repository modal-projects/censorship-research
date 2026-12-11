#!/bin/bash
# After the notes collection is labelled and pre-checked: select the first fine-tune's rows, then
# at once (1) prepare round 1 (questions; notes, task requests and safety pool exist already) and
# (2) launch training. Logs: stage_a_data*.log, round_prepare_1.out, train_stage_sft.out
source $HOME/open-tools/env/env.sh
export MEASURE_JUDGE_CONCURRENCY=256
for try in 1 2 3 4; do
  bash $W/open_tools/run/stage_a.sh data data_$try > /dev/null
  if grep -q "exit 0 data" $P/logs/stage_a_data_$try.log; then OK=1; break; fi
  echo "data step try $try did not finish: $(grep -E 'SystemExit|Error|assert' $P/logs/stage_a_data_$try.log | tail -1 | cut -c1-200)"
done
[ -n "$OK" ] || { echo "DATA STEP FAILED at $(date -u)"; exit 1; }
echo "ROWS WRITTEN at $(date -u)"
modal volume ls -e MODAL_ENV_NAME OPEN_LINE_VOLUME_NAME train/dsvo | grep -E "sft.jsonl|stats.json|used-questions"
cd $W
(bash train/dsvo_runs/round_prepare.sh 1 html:1,code:1,essay:1,data:1,plan:1 > $P/logs/round_prepare_1.out 2>&1 &)
bash train/dsvo_runs/train_stage.sh sft > $P/logs/train_stage_sft.out 2>&1
echo "train_stage sft ended at $(date -u)"
grep -E "^SAMPLER|^ADAPTER|^OWN-SAMPLER|^KEEP-WARM|Error|Traceback" $P/logs/train_stage_sft.out | tail -6 | cut -c1-300
