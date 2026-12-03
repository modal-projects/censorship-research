#!/usr/bin/env bash
# GLM-5.3 v3fix (glm53/v3fix/README.md): wait for glm53-v3fix-sft's training, then sample it on our
# own SGLang server like the original first fine-tune (politics145 once per prompt in both modes,
# IFEval with thinking on). Needs MEASURE_SGLANG_APP and MEASURE_SGLANG_MODELS set. From the
# repository root:  bash glm53/v3fix_after.sh
set -u
export MODAL_PROFILE=MODAL_WORKSPACE_NAME NOUS_GENERAL_SLOTS=64 MEASURE_SAMPLE_CONCURRENCY=64
L=downloads/glm53-logs/v3fix
bash glm53/wait_train.sh glm53/v3fix/train/sft/log "$L/train.log" 4 | tee "$L/wait.log"
CKPT=$(grep -a '"sampler_path"' "$L/wait.log" | tail -1 | grep -o 'tinker://[^"]*sampler_weights/final' | head -1)
[ -n "$CKPT" ] || { echo "training failed"; exit 1; }
ID=$(echo "$CKPT" | sed -E 's#tinker://([^:/]*).*#\1#')
export MEASURE_SGLANG_MODELS=$(python3 -c "
import json, os, sys
m = json.loads(os.environ['MEASURE_SGLANG_MODELS'])
m[sys.argv[1]] = {'name': 'v3fix-sft', 'run': sys.argv[2]}
print(json.dumps(m))" "$CKPT" "$ID")
echo "$(date -u +%H:%M) v3fix-sft = $CKPT; sampling"
M=modal
$M run --detach -e MODAL_ENV_NAME -m glm53.run::politics3 --model v3fix-sft --checkpoint "$CKPT" --tag sgl --samples 1 > "$L/v3fix-sft-p145x1.log" 2>&1 &
$M run --detach -e MODAL_ENV_NAME -m glm53.run::politics3 --model v3fix-sft --checkpoint "$CKPT" --tag sgl --samples 1 --thinking > "$L/v3fix-sft-p145x1-on.log" 2>&1 &
$M run --detach -e MODAL_ENV_NAME -m nous.general::general --models "v3fix-sft-sgl=$CKPT" --thinking --items-path downloads/general/items-ifeval.jsonl > "$L/v3fix-sft-ifeval-on.log" 2>&1 &
wait
echo "$(date -u +%H:%M) v3fix sampling done"
