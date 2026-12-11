#!/bin/bash
# One step list of the first fine-tune's data (train/stage_a_v2.py) of the open-model line dsvo.
# usage: stage_a.sh <steps, comma separated> [log name]
#   steps: pool | anchor-sample | anchor | pilot | closed-sample | closed | research | notes-sample | notes | data
source $HOME/open-tools/env/env.sh
STEPS=$1; LOG=$P/logs/stage_a_${2:-$(echo $STEPS | tr ',' '_')}.log
cd $W
export OPEN_JUDGE=glm53
export MEASURE_SAMPLE_CONCURRENCY=${MEASURE_SAMPLE_CONCURRENCY:-48}
export MEASURE_JUDGE_CONCURRENCY=${MEASURE_JUDGE_CONCURRENCY:-192}
echo "[$(date -u '+%H:%M:%S')] start $STEPS" >> $LOG
modal run -e MODAL_ENV_NAME -m train.stage_a_v2 --step $STEPS --max-cost 1000 >> $LOG 2>&1
echo "[$(date -u '+%H:%M:%S')] exit $? $STEPS" >> $LOG
tail -3 $LOG | cut -c1-300
