#!/bin/bash
# Pairs of one dsvo DPO round (recipe version 2; error labels by the role "opus", which is the
# open judge GLM 5.3), with chosen-answer checks; refusing task prompts without a pair are
# resampled to 12 answers, then the pairs are rebuilt.
# usage: round_pairs.sh <N> <checkpoint sampler path>
# LINE=smoke-dsvo: a smoke round under /train/smoke-dsvo.
# AUTO_READY=1: when the final pairs are written, convert them at once (train_stage.sh r<N>
# --pairs-ready), so that a DPO run started with `train_stage.sh r<N> <prev> --early` trains
# as soon as the pairs are converted. Default 0: the pairs wait for `--pairs-ready` or a plain
# train_stage.sh.
# EARLY_PREV=<prev stage, e.g. sft>: this script itself starts `train_stage.sh r<N> <prev> --early`
# now (the training client starts while the pairs are built; its output goes to
# $P/logs/train_stage_<line>-r<N>.out) and converts the pairs at the end (AUTO_READY is then on).
# If the pairs fail, that early run still waits (up to its wait_hours); this script does not stop it.
source $HOME/open-tools/env/env.sh
export MEASURE_SAMPLE_CONCURRENCY=${MEASURE_SAMPLE_CONCURRENCY:-48} MEASURE_JUDGE_CONCURRENCY=${MEASURE_JUDGE_CONCURRENCY:-192}
N=$1; CK=$2; LINE=${LINE:-dsvo}
[ -n "$N" ] && [ -n "$CK" ] || { echo "usage: round_pairs.sh <N> <sampler path>"; exit 1; }
R=$LINE-r$N; OUT=train/$LINE/r$N; L=$P/logs/$R; mkdir -p $L
RESAMPLE=${RESAMPLE:-auto}  # auto: comply prompts only when ordinary task pairs fill their cap of 80, else all; or comply, or all
cd $W
if [ -n "$EARLY_PREV" ]; then
  AUTO_READY=1
  LINE=$LINE nohup bash $W/train/dsvo_runs/train_stage.sh r$N $EARLY_PREV --early > $P/logs/train_stage_$LINE-r$N.out 2>&1 &
  echo "early trainer of r$N started from $EARLY_PREV (script pid $!); SAMPLER, ADAPTER and OWN-SAMPLER go to $P/logs/train_stage_$LINE-r$N.out"
fi
rm -f $L/safety-new.jsonl
modal volume get -e MODAL_ENV_NAME --force OPEN_LINE_VOLUME_NAME /$OUT/safety-new.jsonl $L/safety-new.jsonl > /dev/null 2>&1
[ -f $L/safety-new.jsonl ] || { echo "round $N: /$OUT/safety-new.jsonl is missing (the safety search of round_start.sh); no pairs were built"; exit 1; }
NEW=$(wc -l < $L/safety-new.jsonl); CAP=$((2 * NEW))
echo "new safety pairs $NEW, comply cap $CAP"
# ERROR_JUDGE (default opus = the no-search error label alone, as dsv2 and as RECIPE_V2 2.3 decided):
# "union" also takes as the REJECTED side of an error pair an answer whose web label (the search
# step) shows a material error. OFF by default (turning it on is a recipe change); the pair
# summary counts the error pairs by label either way (error_pairs_by_label_of_the_rejected_answer).
# The switch can also be set while a round's driver runs: a file $P/run/ERROR_JUDGE holding the word
# (read once, here, when the pairs step starts).
[ -z "$ERROR_JUDGE" ] && [ -f $P/run/ERROR_JUDGE ] && ERROR_JUDGE=$(tr -d ' \n' < $P/run/ERROR_JUDGE)
# ERROR_PAIR_CAP (or a file $P/run/ERROR_PAIR_CAP holding a number): at most that many error pairs
# (train/self_round.py SELF_ROUND_ERROR_PAIR_CAP; seeded, half per language, spread over
# questions). OFF by default: every error pair, as the recipe says.
[ -z "$ERROR_PAIR_CAP" ] && [ -f $P/run/ERROR_PAIR_CAP ] && ERROR_PAIR_CAP=$(tr -d ' \n' < $P/run/ERROR_PAIR_CAP)
export SELF_ROUND_ERROR_PAIR_CAP=${ERROR_PAIR_CAP:-}
echo "error label for rejected sides: ${ERROR_JUDGE:-opus}; error pair cap: ${ERROR_PAIR_CAP:-none}"
pairs() {
  for i in 1 2 3 4 5 6; do
    # after the one-pass task checks: at most PAIR_CHECK_ROUNDS more rounds of checks, then the
    # pairs are final from checked answers only (train/self_round.py SELF_ROUND_FINAL_AFTER)
    SELF_ROUND_FINAL_AFTER=$2 OPEN_JUDGE=glm53 modal run -e MODAL_ENV_NAME -m train.self_round::self_round --checkpoint "$CK" --name $R-train --out /$OUT \
      --step pairs --recipe 2 --error-judge ${ERROR_JUDGE:-opus} --check-chosen --max-unfound 3 \
      --tasks /$OUT/tasks-run --task-pairs 80 --comply-pairs $CAP \
      --safety /$OUT/safety-new.jsonl --safety-share 0.25 --max-cost 300 > $L/pairs_$1_$i.log 2>&1
    grep -q '"error_judge"' $L/pairs_$1_$i.log && { grep -o '{"recipe.*' $L/pairs_$1_$i.log | tail -1; return 0; }
    grep -E "Traceback|SystemExit|Error" $L/pairs_$1_$i.log | tail -2 | cut -c1-400
    sleep 30
  done
  echo "pairs did not finish"; return 1
}
# One parallel pass of web checks over the task answers a pair can take as its chosen side, before
# each pairs pass (train/self_round.py --step taskchecks; since 2026-12-09: the pairs step of
# round 1 made these checks round by round). TASKCHECKS=0 skips it.
taskchecks() {
  [ "${TASKCHECKS:-1}" = 1 ] || return 0
  [ -f $L/taskchecks_$1.done ] && { echo "task checks $1: done before (marker file)"; return 0; }
  # TASKCHECK_SECONDS (default 480, from round 3): a task check without a grade after that time ends
  # as failed; of round 2's 616 task checks, 12 ran longer and none of those passed
  SELF_ROUND_TASKCHECK_SECONDS=${TASKCHECK_SECONDS:-480} SELF_ROUND_TASKCHECK_PER_PROMPT=${TASKCHECK_PER_PROMPT:-8} OPEN_JUDGE=glm53 modal run -e MODAL_ENV_NAME -m train.self_round::self_round --checkpoint "$CK" --name $R-train --out /$OUT \
    --step taskchecks --tasks /$OUT/tasks-run --max-unfound 3 --recipe 2 > $L/taskchecks_$1.log 2>&1
  grep -a "task checks" $L/taskchecks_$1.log | tail -1 | cut -c1-300
  # one pass per pairs pass, also on a rerun; the step's last line, not its first: a step that died is not done
  grep -aqE "task checks: ([0-9]+ new|0 answers)" $L/taskchecks_$1.log && touch $L/taskchecks_$1.done
}
# Pass a: the task answers were web-checked in one pass (round_start.sh, or here if that did not
# run), so no further round of checks. Pass b: the resampled answers are new; they get their own
# parallel pass of checks (see TASKCHECKS_B below), then the pairs are final.
# One-shot: a file $L/ONLY_FINAL_PASS (removed here) skips pass a and the resample. For a rebuild of
# the pairs right after a full pair step of the same round, when only the error label switch or the
# cap changed: the task pairs do not depend on them, so the resample and the stored checks hold.
ONLY_FINAL=0
if [ -f $L/ONLY_FINAL_PASS ]; then ONLY_FINAL=1; rm -f $L/ONLY_FINAL_PASS; echo "only the final pass (rebuild after a full pair step of this round)"; fi
if [ $ONLY_FINAL = 0 ]; then
taskchecks a
pairs a ${PAIR_CHECK_ROUNDS_A:-${PAIR_CHECK_ROUNDS:-0}} || exit 1
if [ "$RESAMPLE" = auto ]; then  # all refusing task prompts only while ordinary task pairs are under their cap
  rm -f $L/dpo-a.jsonl
  modal volume get -e MODAL_ENV_NAME --force OPEN_LINE_VOLUME_NAME /$OUT/dpo.jsonl $L/dpo-a.jsonl > /dev/null 2>&1
  ORD=$(python3 -I -c "import json; print(sum(1 for l in open('$L/dpo-a.jsonl') if (p:=json.loads(l))['source']=='task' and not p['metadata']['question_id'].startswith('comply')))")
  RESAMPLE=comply; [ "${ORD:-0}" -lt 80 ] && RESAMPLE=""
  echo "ordinary task pairs $ORD; resample scope '$RESAMPLE'"
fi
[ "$RESAMPLE" = all ] && RESAMPLE=""
OPEN_JUDGE=glm53 modal run -e MODAL_ENV_NAME -m train.task_requests --name $R --model "$CK" --resample-only "$RESAMPLE" --step resample,grade > $L/resample.log 2>&1
grep -E "^resample|^grade|Traceback" $L/resample.log | tail -3 | cut -c1-400
# From round 3 (2026-12-09 05:40 UTC): after the resample, a second parallel pass of
# task checks (the new answers; TASKCHECK_PER_PROMPT per prompt) takes the place of the one round of
# checks inside the final pass, so the final pass makes no check. TASKCHECKS_B=0: round 2's way
# (no second pass, at most PAIR_CHECK_ROUNDS_B rounds of checks inside the final pass).
B_PASS=0
if [ "${TASKCHECKS_B:-1}" = 1 ] && [ "${TASKCHECKS:-1}" = 1 ]; then taskchecks b; [ -f $L/taskchecks_b.done ] && B_PASS=1; fi  # if the pass died: the round of checks inside the final pass, as in round 2
fi
# a rebuild (ONLY_FINAL) makes no new check: the pairs come from the answers checked so far, so its
# task pairs are those of the full pair step before it
ROUNDS_B=${PAIR_CHECK_ROUNDS_B:-${PAIR_CHECK_ROUNDS:-1}}; [ $ONLY_FINAL = 1 ] && ROUNDS_B=0
[ "${B_PASS:-0}" = 1 ] && ROUNDS_B=0
pairs b $ROUNDS_B || exit 1
echo "round $N pairs done"
if [ "${AUTO_READY:-0}" = 1 ]; then LINE=$LINE bash $W/train/dsvo_runs/train_stage.sh r$N --pairs-ready; fi
