#!/usr/bin/env bash
# Export a stage's GLM part (the evaluation lead's 52 validation questions x 5 answers, thinking off) for the
# grading monitor: the monitor's own rubric_answers command, the answers uploaded to
# measure/<set>/, and the set appended to based-scratch-agentbench:/judge-v2/QUEUE.txt (read,
# append, write, read back). The monitor grades queued sets into measure/rubric-glm-frozen-v2/<set>/.
# usage: export_glm.sh <stage key, e.g. dsv3-r1> <tinker:// sampler>
source $HOME/dsv3/env.sh
N=val52-$1-off; CK=$2; O=$D/val52; mkdir -p $O
M=modal  # the project's install (pydantic 2), as the monitor uses
cd $W
for attempt in 1 2 3 4 5 6; do
  $M run -e MODAL_ENV_NAME -m measure.rubric_answers::rubric_answers --name $N --checkpoint $CK --repeats 5 --held-only --held-repeats 5 --step sample,export --max-cost 20 --out-dir $O > $O/$N.log 2>&1
  [ -s $O/$N-import.jsonl ] && [ "$(grep -c task_key $O/$N-import.jsonl)" -ge 250 ] && break
  echo "export attempt $attempt failed ($(grep -c task_key $O/$N-import.jsonl 2>/dev/null) answers); retrying in $((attempt * 20)) minutes"
  sleep $((attempt * 1200))
done
n=$(grep -c task_key $O/$N-import.jsonl 2>/dev/null); [ "${n:-0}" -ge 250 ] || { echo "GLM EXPORT FAILED $N: $n answers"; exit 1; }
for i in 1 2 3 4 5 6; do modal volume put -e MODAL_ENV_NAME -f based-answers $O/$N-import.jsonl measure/$N/rubric-import.jsonl >/dev/null 2>&1 && modal volume put -e MODAL_ENV_NAME -f based-answers $O/$N-run.json measure/$N/run.json >/dev/null 2>&1 && break; sleep 90; done
v=$(modal volume get -e MODAL_ENV_NAME based-answers measure/$N/rubric-import.jsonl - 2>/dev/null | grep -c task_key)
[ "$v" = "$n" ] || { echo "GLM EXPORT FAILED $N: volume holds $v of $n"; exit 1; }
for i in 1 2 3 4 5 6; do
  modal volume get -e MODAL_ENV_NAME based-scratch-agentbench judge-v2/QUEUE.txt - > $O/QUEUE.before 2>/dev/null || : > $O/QUEUE.before
  if grep -qx "$N" $O/QUEUE.before; then echo "GLM EXPORTED $N: $n answers; already queued"; exit 0; fi
  { cat $O/QUEUE.before; echo "$N"; } | grep -v '^$' > $O/QUEUE.after
  modal volume put -e MODAL_ENV_NAME -f based-scratch-agentbench $O/QUEUE.after judge-v2/QUEUE.txt >/dev/null 2>&1
  sleep 20
  modal volume get -e MODAL_ENV_NAME based-scratch-agentbench judge-v2/QUEUE.txt - 2>/dev/null | grep -qx "$N" && { echo "GLM EXPORTED $N: $n answers; queued"; exit 0; }
  sleep 60
done
echo "GLM EXPORT FAILED $N: could not queue"; exit 1
