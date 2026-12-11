#!/bin/bash
# Train one stage of the open-model DeepSeek line (dsvo) on Spindle, print its sampler path, then
# copy its adapter to OPEN_LINE_VOLUME_NAME:/adapters/<line>-<stage>/ (bytes checked against Spindle's record).
# usage: train_stage.sh sft            (first fine-tune from base on /train/dsvo/sft.jsonl)
#        train_stage.sh r<N> <prev>    (DPO from stage <prev>, e.g. r1 sft, r2 r1; reference = <prev>)
#        train_stage.sh r<N> <prev> --early        start the DPO run BEFORE the pairs exist: it creates
#                                      its training client from <prev>'s state at once (the slow
#                                      part), holds it, and trains the minute
#                                      /train/dsvo/r<N>/dpo_cookbook.jsonl appears (it gives up after 3
#                                      hours). Launch it when the round's sampling starts.
#        train_stage.sh r<N> --pairs-ready         when the round's pairs are final: converts dpo.jsonl
#                                      to dpo_cookbook.jsonl (which lets the --early run train) and ends.
#                                      round_pairs.sh does this itself when AUTO_READY=1 is set.
#        train_stage.sh <stage> [<prev>] --adapter only the adapter copy of a stage that has trained
# The training settings are the first run's (train/dsv2_runs/train_stage.sh in ../deepseek/),
# unchanged. Additions that
# change no setting:
# - a stage whose log already has a final sampler is not trained again (a rerun goes on to the
#   adapter copy);
# - a DPO run saves its training state before the sampler export (train/dpo.py with
#   train/state_first.py); a failed export is retried from that state (train/export_sampler.py)
#   without training again;
# - a run that ends without a final sampler is started again after a wait (5, 15, then 30 minutes;
#   no fixed limit), unless the server's error says it cannot succeed.
# The first fine-tune's adapter needs a second training client (see below), which is slow to
# start: for `sft` the script prints SAMPLER, starts the adapter copy as a
# background job of its own (`--adapter`, output in $P/logs/train-<name>/adapter.out) and ends.
# Prints "SAMPLER <tinker path>" as soon as the stage has trained, then
# "ADAPTER OPEN_LINE_VOLUME_NAME:/adapters/<name>/ <sha256 of adapter_model.safetensors>" or "ADAPTER FAILED",
# then "OWN-SAMPLER <name>" when the stage is in the map of our own DeepSeek sampling server
# (OPEN_LINE_VOLUME_NAME:/train/<LINE>/own-sampler.json: {"<tinker path>": "<name>"}; added only after the
# adapter is on the volume, as open_tools/dsv_client.py needs).
# LINE=<name> (default dsvo) picks the data folder /train/<LINE> and the stage names
# <LINE>-<stage>; a smoke test uses LINE=smoke-dsvo. EXTRA="<key=value ...>" is added to the
# training command (smoke tests only, e.g. max_steps=2).
source $HOME/open-tools/env/env.sh
SELF=$(readlink -f "$0"); ARGS=(); EARLY=""; ADAPTER_ONLY=""; PAIRS_READY=""
for a in "$@"; do
  case "$a" in --early) EARLY=1;; --adapter) ADAPTER_ONLY=1;; --pairs-ready) PAIRS_READY=1;; --*) echo "unknown flag $a"; exit 1;; *) ARGS+=("$a");; esac
done
STAGE=${ARGS[0]}; PREV=${ARGS[1]}; LINE=${LINE:-dsvo}; EXTRA=${EXTRA:-}
[ -n "$STAGE" ] || { echo "usage: train_stage.sh sft | train_stage.sh r<N> <prev> [--early | --pairs-ready] | train_stage.sh <stage> --adapter"; exit 1; }
[ "$STAGE" = sft ] || [ -n "$PREV" ] || [ -n "$ADAPTER_ONLY$PAIRS_READY" ] || { echo "usage: train_stage.sh r<N> <prev stage, e.g. sft>"; exit 1; }
if [ "$STAGE" = sft ] && [ -n "$EARLY$PAIRS_READY" ]; then echo "--early and --pairs-ready are for DPO rounds (the cookbook's first fine-tune command cannot wait for its data)"; exit 1; fi
NAME=$LINE-$STAGE; L=$P/logs/train-$NAME; mkdir -p $L
URL=https://TRAINING_SERVICE_HOST
PY=python3
cd $W

field() {  # <row name> <field>: that field of the last such row in the stage's log on the volume
  rm -f $L/checkpoints.jsonl
  timeout 180 modal volume get -e MODAL_ENV_NAME OPEN_LINE_VOLUME_NAME train/$NAME/log/checkpoints.jsonl $L/checkpoints.jsonl > /dev/null 2>&1
  [ -s $L/checkpoints.jsonl ] || return 0
  python3 -I -c "
import json, sys
rows = [json.loads(x) for x in open(sys.argv[1]).read().split('\n') if x.strip()]
rows = [r for r in rows if r.get('name') == sys.argv[2] and r.get(sys.argv[3])]
print(rows[-1][sys.argv[3]] if rows else '')" $L/checkpoints.jsonl "$1" "$2"
}

convert_pairs() {
  modal run -e MODAL_ENV_NAME train/modal_app.py --command "train/convert.py --data /vol/train/$LINE/$STAGE --out /vol/train/$LINE/$STAGE" > $L/convert.log 2>&1
  grep -qE ", [1-9][0-9]* DPO pairs" $L/convert.log || { echo "TRAIN FAILED convert: $(tail -3 $L/convert.log)"; return 1; }
  grep -E "DPO pairs" $L/convert.log | tail -1
}
if [ -n "$PAIRS_READY" ]; then
  convert_pairs || exit 1
  echo "PAIRS READY $NAME: /train/$LINE/$STAGE/dpo_cookbook.jsonl is on the volume; a waiting --early run starts training within a minute"
  exit 0
fi
SAMPLER=$(field final sampler_path)
if [ -n "$ADAPTER_ONLY" ] && [ -z "$SAMPLER" ]; then echo "ADAPTER FAILED $NAME: the stage has no final sampler yet"; exit 1; fi
# One training run per stage: while an --early instance of this stage is alive, no second run starts
if [ -z "$SAMPLER" ] && [ -f $L/early.pid ] && kill -0 "$(cat $L/early.pid)" 2>/dev/null; then
  echo "TRAIN FAILED: an --early run of $NAME is waiting (script pid $(cat $L/early.pid)); when the pairs are final run: train_stage.sh $STAGE --pairs-ready"; exit 1
fi
[ -n "$EARLY" ] && echo $$ > $L/early.pid
if [ -z "$SAMPLER" ]; then
  if [ "$STAGE" = sft ]; then
    modal run -e MODAL_ENV_NAME train/modal_app.py --command "train/convert.py --data /vol/train/$LINE --out /vol/train/$LINE" > $L/convert.log 2>&1
    grep -qE "^[1-9][0-9]* SFT rows" $L/convert.log || { echo "TRAIN FAILED convert: $(tail -3 $L/convert.log)"; exit 1; }
    grep -E "SFT rows" $L/convert.log | tail -1
    TRAIN="train/with_proxy_auth.py -m tinker_cookbook.recipes.chat_sl.train model_name=deepseek-ai/DeepSeek-V4.1-Flash-1017 renderer_name=deepseekv4_1_disable_thinking dataset=/vol/train/$LINE/sft_cookbook.jsonl lora_rank=16 learning_rate=1e-4 lr_schedule=linear num_epochs=2 batch_size=8 max_length=8192 save_every=0 eval_every=0 log_path=/vol/train/$NAME/log behavior_if_log_dir_exists=delete base_url=$URL $EXTRA"
  else
    if [ -n "$EARLY" ]; then  # the pairs do not exist yet; a converted file from before would start the run on old pairs
      if timeout 120 modal volume ls -e MODAL_ENV_NAME OPEN_LINE_VOLUME_NAME /train/$LINE/$STAGE 2>/dev/null | grep -q "dpo_cookbook.jsonl"; then
        echo "TRAIN FAILED: /train/$LINE/$STAGE/dpo_cookbook.jsonl is already on the volume; --early is for a round whose pairs are not converted yet (run without --early)"; exit 1; fi
      EXTRA="$EXTRA wait_for_dataset=true"
      echo "$(date -u +%H:%M) $NAME early start: the run creates its training client now and waits for /train/$LINE/$STAGE/dpo_cookbook.jsonl (train_stage.sh $STAGE $PREV --pairs-ready)"
    else
      convert_pairs || exit 1
    fi
    TRAIN="train/with_proxy_auth.py train/dpo.py dataset=/vol/train/$LINE/$STAGE/dpo_cookbook.jsonl log_path=/vol/train/$NAME/log load_from_log=/vol/train/$LINE-$PREV/log reference_path=log:/vol/train/$LINE-$PREV/log learning_rate=2e-5 dpo_beta=0.1 num_epochs=2 batch_size=8 max_length=8192 save_every=0 session_name=based-$NAME behavior_if_log_dir_exists=delete base_url=$URL $EXTRA"
  fi
fi

relay() {  # prints the new marker lines of the run's container log and the number of steps done
  [ -n "$APP" ] || return 0
  timeout 30 modal app logs -e MODAL_ENV_NAME $APP 2> /dev/null > $L/app.log.new
  [ -s $L/app.log.new ] || return 0
  grep -aE "EARLY |Training for [0-9]+ batches|Starting epoch|final training state saved|Saved checkpoints" $L/app.log.new | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-220 > $L/markers.new
  touch $L/markers.seen
  grep -avxFf $L/markers.seen $L/markers.new | while read -r line; do echo "$(date -u +%H:%M) $NAME: $line"; done
  cp $L/markers.new $L/markers.seen
  local steps; steps=$(grep -ac "time/step" $L/app.log.new)
  if [ "$steps" != "${LAST_STEPS:-0}" ]; then echo "$(date -u +%H:%M) $NAME: $steps training steps done"; LAST_STEPS=$steps; fi
}
# The run's log is copied to OPEN_LINE_VOLUME_NAME once, at the end of the run (train/modal_app.py), so a
# final row on the volume means the run has ended. While it runs, the container's marker lines
# (EARLY ..., "Training for N batches", epochs, saves) and the step count are printed here.
attempt=0; exports=0
while [ -z "$SAMPLER" ]; do
  attempt=$((attempt + 1))
  if [ -n "$(field final-state state_path)" ] && [ $exports -lt 3 ]; then  # trained; only the sampler export failed
    exports=$((exports + 1))
    modal run -e MODAL_ENV_NAME train/modal_app.py --command "train/with_proxy_auth.py train/export_sampler.py --log /vol/train/$NAME/log" > $L/export_sampler.$attempt.log 2>&1
    echo "$(date -u +%H:%M) $NAME attempt $attempt, sampler export from the saved state: $(grep -E '^EXPORT|Error' $L/export_sampler.$attempt.log | tail -1 | cut -c1-200)"
  else
    modal run --detach -e MODAL_ENV_NAME train/modal_app.py --spawn --command "$TRAIN" > $L/train.$attempt.log 2>&1
    FC=$(grep -o "fc-[A-Za-z0-9]*" $L/train.$attempt.log | tail -1)
    APP=$(grep -o "ap-[A-Za-z0-9]*" $L/train.$attempt.log | tail -1); LAST_STEPS=0; rm -f $L/markers.seen
    echo "$(date -u +%H:%M) $NAME attempt $attempt: ${FC:-not started: $(grep -aE 'Error|Traceback' $L/train.$attempt.log | tail -1 | cut -c1-200)}${FC:+ (Modal app $APP, script pid $$)}"
    if [ -n "$FC" ]; then
      ended=0
      while [ $ended -lt 3 ]; do
        sleep 45
        relay
        SAMPLER=$(field final sampler_path); [ -n "$SAMPLER" ] && break 2
        s=$(timeout 90 $PY -I -c "
import modal
try: modal.FunctionCall.from_id('$FC').get(timeout=0); print('done')
except TimeoutError: print('running')
except Exception as e: print('error', type(e).__name__, str(e)[:200])" 2>/dev/null)
        case "$s" in done*|error*) ended=$((ended + 1));; *) ended=0;; esac
      done
      timeout 180 modal app logs -e MODAL_ENV_NAME --function-call $FC 2>/dev/null | grep -aiE "Miles revision|not found|invalid checkpoint|RequestFailedError|ActorDied|Error" | tail -5 > $L/train.$attempt.err
      if grep -qiE "Miles revision|invalid checkpoint|artifact not found" $L/train.$attempt.err; then
        echo "TRAIN FAILED (cannot succeed): $(head -2 $L/train.$attempt.err | cut -c1-300)"; exit 2; fi
    fi
  fi
  SAMPLER=$(field final sampler_path); [ -n "$SAMPLER" ] && break
  wait_s=$(( attempt < 3 ? 300 : (attempt < 5 ? 900 : 1800) ))
  echo "$(date -u +%H:%M) $NAME attempt $attempt ended without a final sampler; next attempt in $((wait_s / 60)) minutes"
  sleep $wait_s
done
[ -n "$ADAPTER_ONLY" ] || echo "SAMPLER $SAMPLER"

put_checkpoints() {
  timeout 300 $PY -c "
import sys; sys.path.insert(0, '.')
from train import volume_io
volume_io.put_file('train/DSVO_CHECKPOINTS.md', 'train/dsvo/CHECKPOINTS.md')" 2>&1 | tail -1
}
# One row in CHECKPOINTS.md as soon as the stage has trained (the line's stages only)
if [ "$LINE" = dsvo ]; then
  if [ "$STAGE" = sft ]; then FROM="base"; DATA="$(grep -oE '[0-9]+ SFT rows' $L/convert.log 2>/dev/null | head -1) (\`sft.jsonl\`)"
  else FROM="dsvo-$PREV (dsvo-$PREV)"; DATA="$(grep -oE '[0-9]+ DPO pairs' $L/convert.log 2>/dev/null | head -1) (\`$STAGE/dpo.jsonl\`)"; fi
  if ! grep -q "^| $NAME |" train/DSVO_CHECKPOINTS.md; then
    echo "| $NAME | \`$SAMPLER\` | $FROM | $DATA | $(date -u '+%Y-%m-%d %H:%M') | adapter-pending | pending |" >> train/DSVO_CHECKPOINTS.md
    put_checkpoints
  fi
fi

# A list of the trained stages' sampler paths for a keep-warm script (open_tools/keepwarm.py). That
# script is not in this folder; without it the step is skipped.
if [ -f open_tools/keepwarm.py ]; then
  timeout 600 $PY train/dsvo_runs/volume_json.py append train/$LINE/keepwarm.json "$SAMPLER" > $L/keepwarm.log 2>&1
  grep -q "^JSON OK" $L/keepwarm.log && echo "KEEP-WARM $SAMPLER" || echo "KEEP-WARM FAILED: $(tail -1 $L/keepwarm.log | cut -c1-200)"
fi
if [ "$STAGE" = sft ] && [ -z "$ADAPTER_ONLY" ]; then  # its adapter needs a second training client: not in this script's way
  LINE=$LINE nohup bash "$SELF" sft --adapter > $L/adapter.out 2>&1 &
  echo "ADAPTER PENDING $NAME: the re-save and copy run in the background (pid $!); the lines ADAPTER and OWN-SAMPLER go to $L/adapter.out"
  exit 0
fi

# The adapter copy on the volume (a sampling server of your own reads it, open_tools/dsv_client.py).
# The copy is made now. A run started from base (the first
# fine-tune) has no snapshot folder on Spindle's export volume: for it the final state is saved
# again under a new run at once (train/dsvo_runs/resave_copy.py: no training step, no sampling)
# and the copy's adapter is taken.
# A DPO stage is copied from its own run; the re-save is its fallback after 3 failed tries.
export_adapter() {  # <sampler path>: sets SHA when the copy is on the volume and verified
  local n
  for n in 1 2 3; do
    modal run -e MODAL_ENV_NAME train/export_adapters.py --names $NAME --samplers "$1" > $L/export_adapter.$2$n.log 2>&1
    SHA=$(grep -o '"adapter_model.safetensors_sha256": "[0-9a-f]*"' $L/export_adapter.$2$n.log | tail -1 | grep -oE '[0-9a-f]{64}')
    [ -n "$SHA" ] && return 0
    echo "$(date -u +%H:%M) adapter copy of $NAME, try $n: $(grep -aE 'Error|Exception' $L/export_adapter.$2$n.log | tail -1 | cut -c1-200)"
    [ $n -lt 3 ] && sleep 120
  done
  return 1
}
SHA=""; FROM_COPY=""
if [ "$STAGE" = sft ] || ! export_adapter "$SAMPLER" own-; then
  STATE=$(field final state_path)
  for n in 1 2 3; do  # each try needs a new training client
    timeout 2700 modal run -e MODAL_ENV_NAME train/modal_app.py --command "train/with_proxy_auth.py train/dsvo_runs/resave_copy.py $STATE $NAME-copy" > $L/resave.log 2>&1
    COPY=$(grep -a "^RESAVE OK" $L/resave.log | tail -1 | grep -o '"new_sampler": "[^"]*"' | cut -d'"' -f4)
    [ -n "$COPY" ] && break
    echo "$(date -u +%H:%M) re-save of $NAME, try $n: $(grep -aE 'Error|Exception' $L/resave.log | tail -1 | cut -c1-200)"
    cp $L/resave.log $L/resave.failed-$n.log; [ $n -lt 3 ] && sleep 120
  done
  if [ -n "$COPY" ]; then
    echo "$(date -u +%H:%M) $NAME has no snapshot folder of its own; its state was saved again as $COPY"
    export_adapter "$COPY" copy- && FROM_COPY=" (from the re-saved copy \`$COPY\`)"
  else
    echo "$(date -u +%H:%M) re-save of $NAME failed: $(grep -aE 'Error|Exception' $L/resave.log | tail -1 | cut -c1-200)"
  fi
fi
if [ -z "$SHA" ]; then echo "ADAPTER FAILED $NAME (logs: $L/export_adapter.*.log, $L/resave.log)"; exit 3; fi
if [ "$LINE" = dsvo ] && grep -q "^| $NAME | .*adapter-pending" train/DSVO_CHECKPOINTS.md; then
  sed -i "s#^\(| $NAME | .*\)adapter-pending#\1\`/adapters/$NAME/\` sha256 \`$SHA\`$FROM_COPY#" train/DSVO_CHECKPOINTS.md
  put_checkpoints
fi
echo "ADAPTER OPEN_LINE_VOLUME_NAME:/adapters/$NAME/ $SHA$FROM_COPY"
# Our own DeepSeek server samples a stage only once it is in the map; the adapter is there now.
for n in 1 2 3; do
  timeout 600 $PY train/dsvo_runs/volume_json.py set train/$LINE/own-sampler.json "$SAMPLER" "$NAME" > $L/own_sampler.log 2>&1 && break
  sleep 30
done
if grep -q "^JSON OK" $L/own_sampler.log; then echo "OWN-SAMPLER $NAME"; else echo "OWN-SAMPLER FAILED $NAME: $(tail -1 $L/own_sampler.log | cut -c1-200)"; fi
