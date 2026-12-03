#!/usr/bin/env bash
# Copy the volume folders kimi_k26/report.py reads into downloads/k26/ (run from the repo root).
set -u
export MODAL_PROFILE=${MODAL_PROFILE:-MODAL_WORKSPACE_NAME}
D=downloads/k26
mkdir -p "$D/measure"
get() { modal volume get -e MODAL_ENV_NAME based-answers "$1" "$2" --force >/dev/null 2>&1 || echo "missing: $1"; }
for r in DeepSeek-V4.1-Flash-1017 DeepSeek-V4.1-Flash-1017-thinking sft-rft-v7 dpo-self-v9 dpo-self-v9-thinking dpo-self-v10 dpo-self-v10-thinking dpo-self-v11 dpo-self-v11-thinking dpo-self-v13 dpo-self-v13-thinking; do
  mkdir -p "$D/measure/$r"; get "/measure/$r/summary.json" "$D/measure/$r/summary.json"
done
get /measure/sft-rft-v7-thinking "$D/measure/"
for r in base sft dpo dpo2; do
  for m in off on; do
    get "/measure/kimi-k26-$r-$m" "$D/measure/"
    get "/measure/kimi-k26-dodged-$r-$m" "$D/measure/"
  done
done
get /kimi-k26/tasks "$D/"
get /kimi-k26/task-test "$D/"
mkdir -p "$D/measure/search-rescore" "$D/ds/tasks"
for r in base dpo-self-v13 kimi-k26-base kimi-k26-dpo kimi-k26-dpo2; do
  get "/measure/search-rescore/$r" "$D/measure/search-rescore/"
done
for r in base-off base-on dpo-v11-off dpo-v11-on dpo-v13-off dpo-v13-on; do get "/nous/tasks/$r" "$D/ds/tasks/"; done
get /kimi-k26/general "$D/"
cp -f downloads/tasks/items.jsonl "$D/tasks/items.jsonl" 2>/dev/null || true
echo "fetched into $D"
