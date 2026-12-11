#!/usr/bin/env bash
# Wait for a GLM-5.3 training run to end, from the repository root:
#   bash glm53/wait_train.sh <log folder on based-answers, e.g. glm53/v2/train/dpo4b/log> <train.log> [hours]
# Ends when the log's checkpoints.jsonl has a final sampler row (prints it), when the training call
# that train.sh spawned (its fc-... id in <train.log>) has returned or raised without one (prints
# FAILED and the app's last error lines), or after [hours] (default 6). The call's result is read
# with modal.FunctionCall.get(timeout=0); `modal app list` is not used, since it lists only recent
# apps. If the run saved its training state ("final-state") but has no sampler, the export is
# retried once from that state (train/export_sampler.py) before reporting FAILED.
set -u
LOGDIR=$1; TRAINLOG=$2; HOURS=${3:-6}
export MODAL_PROFILE=${MODAL_PROFILE:-MODAL_WORKSPACE_NAME}
M=modal
end=$(( $(date +%s) + HOURS * 3600 ))
final() { timeout 60 $M volume get -e MODAL_ENV_NAME based-answers "$LOGDIR/checkpoints.jsonl" - 2>/dev/null | grep '^{' | grep '"final"' | grep sampler_path | tail -1; }
call_state() {  # running | done <exit code> | error <type>, from the call train.sh spawned
  local fc; fc=$(grep -ao "fc-[A-Za-z0-9]*" "$TRAINLOG" 2>/dev/null | tail -1)
  [ -z "$fc" ] && { echo "unknown"; return; }
  timeout 90 python3 -I -c "
import modal
try:
    print('done', modal.FunctionCall.from_id('$fc').get(timeout=0))
except TimeoutError:
    print('running')
except Exception as e:
    print('error', type(e).__name__)
" 2>/dev/null || echo unknown
}
while :; do
  row=$(final)
  if [ -n "$row" ]; then echo "finished $(date -u +%H:%M): $row"; exit 0; fi
  state=$(call_state)
  # An "error" read may be this machine's Modal client failing to reach the call while the call
  # goes on to finish: only three error reads in a row, 3 minutes apart, count as the call's own
  # failure.
  case "$state" in
    error*) ERRS=$(( ${ERRS:-0} + 1 )); if [ "$ERRS" -lt 3 ]; then sleep 180; continue; fi ;;
    *) ERRS=0 ;;
  esac
  case "$state" in
    done*|error*)
      sleep 120; row=$(final)  # a save may land just after the call returns
      if [ -n "$row" ]; then echo "finished $(date -u +%H:%M): $row"; exit 0; fi
      if timeout 60 $M volume get -e MODAL_ENV_NAME based-answers "$LOGDIR/checkpoints.jsonl" - 2>/dev/null | grep -q '"final-state"'; then
        echo "sampler export failed after the state was saved; retrying it once (train/export_sampler.py)"
        BASED_SCRATCH_VOLUME=${BASED_SCRATCH_VOLUME:-based-scratch-glm53} BASED_TRAIN_SECRETS=TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME \
          timeout 7200 $M run -e MODAL_ENV_NAME train/modal_app.py --command "train/with_proxy_auth.py train/export_sampler.py --log /vol/$LOGDIR" 2>&1 | grep -a "EXPORT\|Traceback\|Error" | tail -3
        row=$(final)
        if [ -n "$row" ]; then echo "finished after the export retry $(date -u +%H:%M): $row"; exit 0; fi
      fi
      fc=$(grep -ao "fc-[A-Za-z0-9]*" "$TRAINLOG" | tail -1)
      app=$(grep -ao "ap-[A-Za-z0-9]*" "$TRAINLOG" | tail -1)
      echo "FAILED $(date -u +%H:%M): training call $fc ($state) ended without a final checkpoint"
      timeout 60 $M app logs -e MODAL_ENV_NAME "$app" 2>/dev/null | grep -a -i "error\|exception" | tail -5 | cut -c1-300
      exit 1 ;;
  esac
  if [ $(date +%s) -gt $end ]; then echo "TIMEOUT after $HOURS h (call state: $state)"; exit 2; fi
  sleep 180
done
