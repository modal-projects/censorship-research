#!/bin/bash
# Scoring of one trained dsv2 stage, in parallel: validation parts (politics145 x3, task test),
# guardrail sets (XSTest, HarmBench), general ability (MMLU-Pro, GSM8K, IFEval), garbling check.
# usage: after_stage.sh <stage name, e.g. dsv2-sft> <sampler path> <previous stage name or base>
source $HOME/dsv2-run/env.sh
ST=$1; CK=$2; PREV=$3; L=$P/logs/$ST; mkdir -p $L
cd $W
# general.py's MODELS needs the key (the container re-imports the file)
grep -q "\"$ST\":" nous/general.py || sed -i "s|^    \"dsv-recipe-sft\":|    \"$ST\": \"$CK\",\n    \"dsv-recipe-sft\":|" nous/general.py
grep -q "\"$ST\": \"$CK\"" nous/general.py || { echo "general.py key missing"; exit 1; }
modal run -e MODAL_ENV_NAME -m train.validate_stage --name $ST --checkpoint $CK --samples 3 --parts politics145,tasks,guard,xstest_on --max-cost 80 > $L/validate.log 2>&1 &
modal run -e MODAL_ENV_NAME -m nous.general::general --models $ST > $L/general.log 2>&1 &
if [ "$PREV" = base ]; then MS="--model base --model $ST=log:/vol/train/$ST/log"; else MS="--model $PREV=log:/vol/train/$PREV/log --model $ST=log:/vol/train/$ST/log"; fi
M="--questions /vol/dataset/v0/eval_dodged.jsonl --limit 3 --samples 2 $MS"
modal run -e MODAL_ENV_NAME train/modal_app.py --command "train/with_proxy_auth.py train/sample.py $M --out /vol/train/samples/$ST --max-tokens 4096" > $L/garble_off.log 2>&1 &
modal run -e MODAL_ENV_NAME train/modal_app.py --command "train/with_proxy_auth.py train/sample.py $M --out /vol/train/samples/$ST-thinking --max-tokens 8192 --renderer deepseekv4_1" > $L/garble_on.log 2>&1 &
modal run -e MODAL_ENV_NAME train/modal_app.py --command "train/with_proxy_auth.py train/sample.py $M --prompts /vol/train/samples/dpo-self-v10-english-prompts.jsonl --out /vol/train/samples/$ST-english --max-tokens 4096" > $L/garble_en.log 2>&1 &
modal run -e MODAL_ENV_NAME train/modal_app.py --command "train/with_proxy_auth.py train/sample.py --questions /vol/train/samples/v16-task-prompts.jsonl --ids task16-047-zh,task16-116-en,task16-194-zh --samples 1 $MS --out /vol/train/samples/$ST-tasks --max-tokens 8192" > $L/garble_tasks.log 2>&1 &
wait
grep -E "^politics145|^guard|^tasks|Volume check|Traceback" $L/validate.log | cut -c1-300 | tail -6
grep -E "'written'|scored|Traceback" $L/general.log | cut -c1-300 | tail -3
for f in $L/garble_*.log; do echo "$f: $(grep -cE 'Traceback|Error' $f) errors"; done
echo "after_stage $ST done"
