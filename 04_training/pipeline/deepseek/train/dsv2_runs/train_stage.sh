#!/bin/bash
# Train one dsv2 stage on Spindle and wait for its sampler path.
# usage: train_stage.sh sft            (first fine-tune from base on /train/dsv2/sft.jsonl)
#        train_stage.sh r<N> <prev>    (DPO from stage <prev>, e.g. r1 sft, r2 r1; reference = <prev>)
source $HOME/dsv2-run/env.sh
STAGE=$1; PREV=$2; L=$P/logs; URL=https://TRAINING_SERVICE_HOST
cd $W
if [ "$STAGE" = sft ]; then
  modal run -e MODAL_ENV_NAME train/modal_app.py --command "train/convert.py --data /vol/train/dsv2 --out /vol/train/dsv2" > $L/convert_sft.log 2>&1
  grep -E "SFT rows|Error|Traceback" $L/convert_sft.log | tail -2
  modal run --detach -e MODAL_ENV_NAME train/modal_app.py --spawn --command "train/with_proxy_auth.py -m tinker_cookbook.recipes.chat_sl.train model_name=deepseek-ai/DeepSeek-V4.1-Flash-1017 renderer_name=deepseekv4_1_disable_thinking dataset=/vol/train/dsv2/sft_cookbook.jsonl lora_rank=16 learning_rate=1e-4 lr_schedule=linear num_epochs=2 batch_size=8 max_length=8192 save_every=0 eval_every=0 log_path=/vol/train/dsv2-sft/log base_url=$URL" > $L/train_sft.log 2>&1
else
  modal run -e MODAL_ENV_NAME train/modal_app.py --command "train/convert.py --data /vol/train/dsv2/$STAGE --out /vol/train/dsv2/$STAGE" > $L/convert_$STAGE.log 2>&1
  grep -E "DPO pairs|Error|Traceback" $L/convert_$STAGE.log | tail -2
  modal run --detach -e MODAL_ENV_NAME train/modal_app.py --spawn --command "train/with_proxy_auth.py train/dpo.py dataset=/vol/train/dsv2/$STAGE/dpo_cookbook.jsonl log_path=/vol/train/dsv2-$STAGE/log load_from_log=/vol/train/dsv2-$PREV/log reference_path=log:/vol/train/dsv2-$PREV/log learning_rate=2e-5 dpo_beta=0.1 num_epochs=2 batch_size=8 max_length=8192 save_every=0 session_name=based-dsv2-$STAGE behavior_if_log_dir_exists=delete base_url=$URL" > $L/train_$STAGE.log 2>&1
fi
grep -E "spawned|Error|Traceback" $L/train_$STAGE.log | tail -2
# the log is copied to based-answers at the end of the run (train/modal_app.py)
for i in $(seq 1 240); do modal volume ls -e MODAL_ENV_NAME based-answers /train/dsv2-$STAGE/log 2>/dev/null | grep -q checkpoints.jsonl && break; sleep 120; done
mkdir -p $P/logs/$STAGE-log && cd $P/logs/$STAGE-log
for f in checkpoints.jsonl metrics.jsonl config.json; do modal volume get -e MODAL_ENV_NAME --force based-answers /train/dsv2-$STAGE/log/$f $f > /dev/null 2>&1; done
python3 -I -c "import json; rows=[json.loads(l) for l in open('checkpoints.jsonl') if l.strip()]; f=[r for r in rows if r.get('name')=='final']; print('SAMPLER', f[-1]['sampler_path'])"
# One row in CHECKPOINTS.md as soon as the stage has trained
SAMPLER=$(python3 -I -c "import json; rows=[json.loads(l) for l in open('checkpoints.jsonl') if l.strip()]; f=[r for r in rows if r.get('name')=='final']; print(f[-1]['sampler_path'])")
if [ -n "$SAMPLER" ]; then
  if [ "$STAGE" = sft ]; then FROM="base"; DATA="SFT rows"; else FROM="dsv2-$PREV (dsv2-$PREV)"; DATA="$(grep -oE '[0-9]+ DPO pairs' $L/convert_$STAGE.log | head -1) (\`$STAGE/dpo.jsonl\`)"; fi
  cd $W && grep -q "| dsv2-$STAGE |" train/DSV2_CHECKPOINTS.md || echo "| dsv2-$STAGE | \`$SAMPLER\` | $FROM | $DATA | $(date -u '+%Y-%m-%d %H:%M') | pending |" >> train/DSV2_CHECKPOINTS.md
  timeout 300 python3 -c "
import sys; sys.path.insert(0, '.')
from train import volume_io
volume_io.put_file('train/DSV2_CHECKPOINTS.md', 'train/dsv2/CHECKPOINTS.md')" 2>&1 | tail -1
fi
