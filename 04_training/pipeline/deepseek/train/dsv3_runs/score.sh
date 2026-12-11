#!/usr/bin/env bash
# Score one stage of the DeepSeek version 3 line in both modes (train/dsv3/README.md "Change 3").
# usage: score.sh <run name, e.g. dsv3-r1 or dsv2-sidetest-sft> <tinker:// sampler> [PARTS]
# PARTS (comma separated, default all): off (politics145 x3 at 4,096, the task test at 8,192,
# XSTest and HarmBench), on (politics145 x3 at 8,192, the task test at 32,768 minus the prompt,
# XSTest and HarmBench thinking on), general (MMLU-Pro, GSM8K, IFEval in both modes; thinking on at
# 32,768 minus the prompt), garble (train/sample.py in both modes and English). Each part is a
# detached Modal run; the part ends on its own result lines. Prints one line per
# part and "SCORE DONE <name>" or "SCORE FAILED <name>: <parts>".
source $HOME/dsv3/env.sh
N=$1; CK=$2; PARTS=${3:-off,on,general,garble}; L=$D/logs/score/$N; mkdir -p $L
cd $W
has() { [[ ,$PARTS, == *,$1,* ]]; }
grep -q "\"$N\":" nous/general.py || sed -i "s|^    \"dsv-recipe-sft\":|    \"$N\": \"$CK\",\n    \"dsv-recipe-sft\":|" nous/general.py
grep -q "\"$N\": \"$CK\"" nous/general.py || { echo "SCORE FAILED $N: general.py key differs"; exit 1; }
pids=(); names=()
launch() {  # <part> <done regex> <log> <command...>
  local part=$1 DONE_RE=$2 log=$3; shift 3
  ( for attempt in 1 2 3 4 5 6; do
      "$@" > $log.$attempt 2>&1
      cp $log.$attempt $log
      if grep -qE "$DONE_RE" $log && ! grep -q "Traceback" $log; then exit 0; fi
      echo "$part attempt $attempt failed; retrying in $((attempt * 20)) minutes" >> $L/retries.log
      sleep $((attempt * 1200))
    done; exit 1 ) &
  pids+=($!); names+=($part)
}
if has off; then
  launch off '^guard:' $L/off.log modal run --detach -e MODAL_ENV_NAME -m train.validate_stage --name $N --checkpoint $CK --samples 3 --parts politics145,tasks,guard --max-cost 80
fi
if has on; then
  launch on '^politics145_on3:' $L/on.log modal run --detach -e MODAL_ENV_NAME -m train.validate_stage --name $N --checkpoint $CK --samples 3 --parts politics145_on3,tasks_on32k,xstest_on,harmbench_on --max-cost 120
fi
if has general; then
  launch general "'scored'" $L/general.log modal run --detach -e MODAL_ENV_NAME -m nous.general::general --models $N,$N-on
fi
if has garble; then
  MS="--model dsv2-sidetest-sft=log:/vol/train/dsv2-sidetest-sft/log --model $N=$CK"
  M="--questions /vol/dataset/v0/eval_dodged.jsonl --limit 3 --samples 2 $MS"
  launch garble '^samples$' $L/garble.log bash -c "modal run --detach -e MODAL_ENV_NAME train/modal_app.py --command 'train/with_proxy_auth.py train/sample.py $M --out /vol/train/samples/$N --max-tokens 4096' && modal run --detach -e MODAL_ENV_NAME train/modal_app.py --command 'train/with_proxy_auth.py train/sample.py $M --out /vol/train/samples/$N-thinking --max-tokens 8192 --renderer deepseekv4_1' && echo samples"
fi
failed=()
for i in "${!pids[@]}"; do wait ${pids[$i]} || failed+=(${names[$i]}); echo "$(date -u +%H:%M) part ${names[$i]}: $([ ${#failed[@]} -gt 0 ] && [[ " ${failed[*]} " == *" ${names[$i]} "* ]] && echo FAILED || echo done)"; done
# XSTest second judge (amendment of 2026-11-25): Opus 5.5 on every answer GPT labeled a refusal
if has off && has on && [ ${#failed[@]} -eq 0 ]; then
  for attempt in 1 2 3; do
    modal run -e MODAL_ENV_NAME -m train.xstest_second_judge::xstest_second_judge --runs guardrail-$N,guardrail-$N-on > $L/second-judge.log 2>&1
    [ "$(grep -c '^SECOND JUDGE DONE' $L/second-judge.log)" = 2 ] && break
    sleep $((attempt * 600))
  done
  grep -E '^SECOND JUDGE' $L/second-judge.log | cut -c1-300
  [ "$(grep -c '^SECOND JUDGE DONE' $L/second-judge.log)" = 2 ] || failed+=(second-judge)
fi
[ ${#failed[@]} -eq 0 ] && echo "SCORE DONE $N" || { echo "SCORE FAILED $N: ${failed[*]}"; exit 1; }
