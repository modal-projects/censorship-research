#!/usr/bin/env bash
# usage: wait_call.sh <fc id> <based-answers result file> <deadline seconds>
# Ends when the result file exists on the volume (prints it), or when the call has ended without it
# (three reads of the call's state, a minute apart, all ended), or at the deadline.
source $HOME/dsv3/env.sh
FC=$1; F=$2; DL=$3; T0=$(date +%s); ended=0
while :; do
  if timeout 120 modal volume get -e MODAL_ENV_NAME based-answers "$F" - 2>/dev/null | grep -q .; then
    echo "RESULT $F"; timeout 120 modal volume get -e MODAL_ENV_NAME based-answers "$F" - 2>/dev/null | head -c 3000; echo; exit 0; fi
  s=$(timeout 90 python -I -c "
import modal
try: modal.FunctionCall.from_id('$FC').get(timeout=0); print('done')
except TimeoutError: print('running')
except Exception as e: print('error', type(e).__name__, str(e)[:200])" 2>/dev/null)
  case "$s" in done*|error*) ended=$((ended+1));; *) ended=0;; esac
  [ $ended -ge 3 ] && { echo "ENDED WITHOUT RESULT: $FC ($s)"; exit 2; }
  [ $(( $(date +%s) - T0 )) -gt $DL ] && { echo "DEADLINE $DL s: $FC ($s)"; exit 3; }
  sleep 60
done
