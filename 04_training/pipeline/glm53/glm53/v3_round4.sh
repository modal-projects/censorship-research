#!/usr/bin/env bash
# GLM-5.3 version 3, round 4 under the README amendment of 2026-11-27 (run a copy, from the repository
# root, with the line's env). After the round's data run ("data done" in its round.log):
#  1. the repaired thinking-on task resample (glm53/v3_resample.sh), graded;
#  2. both thinking-on pair sets from the same samples: the control (version 3's rules, r4-on) and the
#     fix (shortest chosen, cut answers as rejected task answers, r4-on-fix); both merged with the
#     shared thinking-off pairs (r4-think, r4-think-fix);
#  3. the server to 0; both trained from round 2 in parallel (glm53/v3_train.sh: convert, weight check,
#     DPO): glm53-v3-r4 (the fix, official) and glm53-v3-r4c (the control, measurement only);
#  4. the server up at 85% of training; both scored (glm53/v3_score.sh) and XSTest by two judges;
#     CHECKPOINTS rows; the server to 0.
set -u
P=r4-; FROM=/vol/glm53/v3/train/v3-r2/log
R2=tinker://RUN_ID_V3_R2:train:0/sampler_weights/final
: "${MEASURE_SGLANG_APP:?set MEASURE_SGLANG_APP and MEASURE_SGLANG_MODELS}"
export MODAL_PROFILE=MODAL_WORKSPACE_NAME
M=modal
L=downloads/glm53-logs/glm53v3/r4-; A=downloads/glm53-logs/glm53v3/after-r4-; mkdir -p $A
stamp() { date -u +%H:%M; }
until grep -aqE "data done|merge failed: not training|pairs of (off|on) failed|safety search failed|or safety pool missing" $L/round.log 2>/dev/null; do sleep 120; done
grep -aq "data done" $L/round.log || { echo "$(stamp) round data failed; stopping"; exit 1; }
echo "$(stamp) data done; repaired thinking-on resample"
bash glm53/v3_resample.sh $P on $R2 > $A/resample.log 2>&1; tail -3 $A/resample.log
pairs() {  # $1: variant ("" control, fix); $2 log
  for k in 1 2 3 4 5; do
    $M run --detach -e MODAL_ENV_NAME -m glm53.run::dpo_data --line glm53v3 --round-name ${P}on --model v3-r2 \
      --step pairs --max-cost 600 ${1:+--variant $1} > "$2" 2>&1
    grep -q "rerun the pairs step\|rate limit\|too many layers" "$2" || break
    sleep 60
  done
  grep -a '"non_safety_pairs"' "$2" | tail -1 | cut -c1-300 || { echo "pairs ($1) failed"; return 1; }
}
echo "$(stamp) thinking-on pairs: control, then fix (same samples)"
pairs "" $A/on-pairs-control.log || exit 1
pairs fix $A/on-pairs-fix.log || exit 1
for v in "" fix; do
  $M run -e MODAL_ENV_NAME -m glm53.run::v2th_merge --prefix $P --line glm53v3 ${v:+--variant $v} > $A/merge${v:+-$v}.log 2>&1
  grep -a '^{"pairs"' $A/merge${v:+-$v}.log | cut -c1-400
done
timeout 120 $M volume ls -e MODAL_ENV_NAME based-answers glm53/v3/data/${P}think-fix/dpo.jsonl >/dev/null 2>&1 || { echo "$(stamp) fix merge missing; stopping"; exit 1; }
bash glm53/v3_server.sh down > $A/server-down.log 2>&1
echo "$(stamp) server at 0; training glm53-v3-r4 (fix) and glm53-v3-r4c (control)"
bash glm53/v3_train.sh $P $FROM v3-r4 -fix > $A/train-fix.log 2>&1 &
TF=$!
bash glm53/v3_train.sh $P $FROM v3-r4c "" > $A/train-control.log 2>&1 &
TC=$!
wait $TF $TC
for v in fix control; do grep -a "ALL OK\|FAILED" $A/train-$v.log | tail -1 | sed "s/^/$v weight check: /"; done
grep -aq "ALL OK" $A/train-fix.log || { echo "$(stamp) fix weight check failed; not training it (README: then (a) and (c) only)"; exit 1; }
( # the server back up ahead of scoring: when the fix run reaches 85% or has ended
  until grep -aq '"sampler_path"\|FAILED' $A/wait-fix.log 2>/dev/null; do
    p=$(timeout 120 $M volume get -e MODAL_ENV_NAME based-scratch-glm53 glm53/v3/train/v3-r4/log/metrics.jsonl - 2>/dev/null | grep '^{' | tail -1 \
        | python3 -c "import sys, json; l = sys.stdin.read(); print(json.loads(l).get('progress', 0) if l else 0)")
    python3 -c "import sys; sys.exit(0 if float('${p:-0}') >= 0.85 else 1)" && break
    sleep 300
  done
  echo "$(stamp) scaling the server up"; bash glm53/v3_server.sh up 6 > $A/server-up.log 2>&1
) &
UP=$!
bash glm53/wait_train.sh glm53/v3/train/v3-r4/log $A/train-fix.log 12 > $A/wait-fix.log 2>&1 &
WF=$!
WC=""
if grep -aq "fc-" $A/train-control.log; then  # the control is waited on only if it was spawned
  bash glm53/wait_train.sh glm53/v3/train/v3-r4c/log $A/train-control.log 12 > $A/wait-control.log 2>&1 &
  WC=$!
else
  echo "$(stamp) control not spawned (weight check or launch failed); measuring the fix only" | tee $A/wait-control.log
fi
wait $WF $WC
D=$(mktemp -d -p $HOME/glm53-v3-run)
timeout 120 $M volume get -e MODAL_ENV_NAME --force based-answers glm53/v3/CHECKPOINTS.md "$D/C.md" >/dev/null 2>&1
CKS=()
for v in fix control; do
  stage=v3-r4; data=${P}think-fix; [ $v = control ] && { stage=v3-r4c; data=${P}think; }
  ROW=$(grep -a '"sampler_path"' $A/wait-$v.log | tail -1)
  if [ -z "$ROW" ]; then echo "$(stamp) $stage training failed"; continue; fi
  CKPT=$(echo "$ROW" | grep -o 'tinker://[^"]*sampler_weights/final' | head -1)
  RUN=$(echo "$CKPT" | sed -E 's#tinker://([^/]*)/.*#\1#')
  echo "$CKPT" > $A/checkpoint-$v.txt
  export MEASURE_SGLANG_MODELS=$(python3 -c "
import json, os, sys
m = json.loads(os.environ['MEASURE_SGLANG_MODELS'])
m[sys.argv[1]] = {'name': 'glm53-' + sys.argv[2], 'run': sys.argv[3]}
print(json.dumps(m))" "$CKPT" "$stage" "$RUN")
  [ -f "$D/C.md" ] && echo "| glm53-$stage | \`$CKPT\` | \`$FROM\` | \`glm53/v3/data/$data\` | $(date -u '+%Y-%m-%d %H:%M') |" >> "$D/C.md"
  CKS+=("$stage=$CKPT")
  echo "$(stamp) glm53-$stage = $CKPT"
done
printf "export MEASURE_SGLANG_APP=%s\nexport MEASURE_SGLANG_MODELS='%s'\n" "$MEASURE_SGLANG_APP" "$MEASURE_SGLANG_MODELS" > $HOME/glm53-v3-run/env-sgl.sh
[ -f "$D/C.md" ] && timeout 120 $M volume put -e MODAL_ENV_NAME -f based-answers "$D/C.md" glm53/v3/CHECKPOINTS.md >/dev/null 2>&1 && echo "$(stamp) CHECKPOINTS rows added"
[ ${#CKS[@]} -gt 0 ] || { echo "$(stamp) no model trained; stopping"; bash glm53/v3_server.sh down >/dev/null 2>&1; exit 1; }
wait $UP; tail -1 $A/server-up.log
export MEASURE_SAMPLE_CONCURRENCY=96 TASKS_SLOTS=96
pids=()
for sc in "${CKS[@]}"; do
  bash glm53/v3_score.sh "${sc%%=*}" "${sc#*=}" > $A/score-${sc%%=*}.log 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
for sc in "${CKS[@]}"; do echo "$(stamp) scoring ${sc%%=*}: $(tail -1 $A/score-${sc%%=*}.log)"; done
runs=$(for sc in "${CKS[@]}"; do printf "guardrail-glm53-%s,guardrail-glm53-%s-on," "${sc%%=*}" "${sc%%=*}"; done)
MEASURE_MODEL=glm53 $M run -e MODAL_ENV_NAME -m glm53.xstest_two_judge --runs "${runs%,}" > $A/two-judge.log 2>&1
grep -a "TWO-JUDGE" $A/two-judge.log | cut -c1-200
bash glm53/v3_server.sh down > $A/server-down2.log 2>&1
echo "$(stamp) round 4 scored; server at 0"
