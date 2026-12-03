#!/usr/bin/env bash
# Rebuild the GLM-5.3 version 2 lineage on the current Spindle trainer (main session, 2026-11-18,
# approved by Anthony), from the repository root; run a copy of this file:
#   bash glm53/v2rb_rebuild.sh
# glm53-v2rb-sft from base on the version 2 Stage A rows (glm53/v2/sft.jsonl), then
# glm53-v2rb-dpo1 and glm53-v2rb-dpo2 on rounds 1 and 2's saved pairs (glm53/v2/data/dpo1, dpo2),
# settings unchanged (glm53/train.sh v2rb). No sampling or judging. Each stage waits on its
# training call's result (glm53/wait_train.sh, deadline 8 hours) and stops the chain on a failure.
set -u
L=downloads/glm53-logs/v2rb
mkdir -p "$L"
stage() {  # <stage> <train.sh arguments...>
  local s=$1; shift
  echo "== $s: start $(date -u +%H:%M)"
  bash glm53/train.sh v2rb "$@" > "$L/$s-train.log" 2>&1
  grep -a "rows\|pairs\|spawned" "$L/$s-train.log" | head -3
  bash glm53/wait_train.sh "glm53/v2rb/train/$s/log" "$L/$s-train.log" 8 || { echo "== $s: stopped the chain"; exit 1; }
}
stage sft sft
stage dpo1 dpo 1 sft
stage dpo2 dpo 2 dpo1
echo "== rebuild done $(date -u +%H:%M)"
