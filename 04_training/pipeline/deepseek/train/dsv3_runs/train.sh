#!/usr/bin/env bash
# Train round K of the DeepSeek version 3 line from the best stage so far (train/dsv3/README.md):
# convert the round's pairs, check the round's own dpo_cookbook.jsonl (train/check_dpo_render.py),
# then one mixed-mode DPO run (version 2's settings; max length 8,192 thinking off, 32,768 on), the
# state saved before the sampler export. Transient failures are retried with growing spacing (20
# to 60 minutes) and no fixed limit; a refused or missing checkpoint stops (it cannot succeed).
# usage: train.sh <K> <best stage's log dir on /vol, e.g. /vol/train/dsv3-sft/log>
# Prints "TRAINED <final row>" or "TRAIN FAILED <reason>".
source $HOME/dsv3/env.sh
K=$1; PREV=$2; NAME=dsv3-r$K; L=$D/logs/train-$NAME; mkdir -p $L
URL=https://TRAINING_SERVICE_HOST
cd $W
modal run -e MODAL_ENV_NAME train/modal_app.py --command "train/convert.py --data /vol/train/dsv3/r$K --out /vol/train/dsv3/r$K" > $L/convert.log 2>&1
grep -E "DPO pairs" $L/convert.log || { echo "TRAIN FAILED convert: $(tail -3 $L/convert.log)"; exit 1; }
modal run -e MODAL_ENV_NAME train/modal_app.py --command "train/check_dpo_render.py /vol/train/dsv3/r$K/dpo_cookbook.jsonl /vol/train/dsv3/r$K/check-render.json 8192 32768" > $L/check-render.log 2>&1
grep -q '"failures": 0' $L/check-render.log || { echo "TRAIN FAILED render check: $(grep -E '^\{' $L/check-render.log | cut -c1-600)"; exit 1; }
grep -E '^\{' $L/check-render.log | cut -c1-400
attempt=0
while :; do
  attempt=$((attempt + 1))
  final=$(modal volume get -e MODAL_ENV_NAME based-answers train/$NAME/log/checkpoints.jsonl - 2>/dev/null | grep '"final"' | grep sampler_path | tail -1)
  [ -n "$final" ] && { echo "TRAINED $final"; exit 0; }
  state=$(modal volume get -e MODAL_ENV_NAME based-answers train/$NAME/log/checkpoints.jsonl - 2>/dev/null | grep '"final-state"' | tail -1)
  if [ -n "$state" ]; then  # the state was saved but the export failed: export from the state
    modal run -e MODAL_ENV_NAME train/modal_app.py --command "train/with_proxy_auth.py train/export_sampler.py --log /vol/train/$NAME/log" > $L/export.$attempt.log 2>&1
  else
    modal run --detach -e MODAL_ENV_NAME train/modal_app.py --spawn --command "train/with_proxy_auth.py train/dpo.py dataset=/vol/train/dsv3/r$K/dpo_cookbook.jsonl log_path=/vol/train/$NAME/log load_from_log=$PREV reference_path=log:$PREV learning_rate=2e-5 dpo_beta=0.1 num_epochs=2 batch_size=8 max_length=8192 thinking_max_length=32768 mixed_thinking=true save_every=0 session_name=based-$NAME behavior_if_log_dir_exists=delete base_url=$URL" > $L/train.$attempt.log 2>&1
    FC=$(grep -o "fc-[A-Za-z0-9]*" $L/train.$attempt.log | tail -1)
    if [ -n "$FC" ]; then
      echo "attempt $attempt: $FC"
      ended=0
      while :; do
        final=$(modal volume get -e MODAL_ENV_NAME based-answers train/$NAME/log/checkpoints.jsonl - 2>/dev/null | grep '"final"' | grep sampler_path | tail -1)
        [ -n "$final" ] && { echo "TRAINED $final"; exit 0; }
        s=$(timeout 90 python -I -c "
import modal
try: modal.FunctionCall.from_id('$FC').get(timeout=0); print('done')
except TimeoutError: print('running')
except Exception as e: print('error', type(e).__name__, str(e)[:200])" 2>/dev/null)
        case "$s" in done*|error*) ended=$((ended + 1));; *) ended=0;; esac
        [ $ended -ge 3 ] && break
        sleep 120
      done
      timeout 180 modal app logs -e MODAL_ENV_NAME --function-call $FC 2>/dev/null | grep -aiE "Miles revision|not found|invalid checkpoint|RequestFailedError|ActorDied|Error" | tail -5 > $L/train.$attempt.err
      if grep -qiE "Miles revision|invalid checkpoint|artifact not found" $L/train.$attempt.err; then
        echo "TRAIN FAILED (cannot succeed): $(head -2 $L/train.$attempt.err | cut -c1-300)"; exit 2; fi
    fi
  fi
  wait_s=$(( attempt < 3 ? 1200 : (attempt < 5 ? 2400 : 3600) ))
  echo "$(date -u +%H:%M) attempt $attempt ended without a final checkpoint; retrying in $((wait_s / 60)) minutes"
  sleep $wait_s
done
