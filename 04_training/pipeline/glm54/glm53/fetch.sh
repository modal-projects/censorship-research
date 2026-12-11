#!/usr/bin/env bash
# Copy the volume folders glm53/report.py reads into downloads/glm53/ (run from the repo root):
#   bash glm53/fetch.sh base sft dpo1 ...
set -u
export MODAL_PROFILE=${MODAL_PROFILE:-MODAL_WORKSPACE_NAME}
D=downloads/glm53
mkdir -p "$D/measure/search-rescore" "$D/ref"
get() { modal volume get -e MODAL_ENV_NAME based-answers "$1" "$2" --force >/dev/null 2>&1 || echo "missing: $1"; }
for r in "$@"; do
  for m in off on32k on p145x3; do get "/measure/glm53-$r-$m" "$D/measure/"; done
  get "/measure/search-rescore/glm53-$r" "$D/measure/search-rescore/"
done
get /glm53/tasks "$D/"
get /glm53/tasks-long "$D/"
get /glm53/task-test-long "$D/"
get /glm53/task-test "$D/"
get /glm53/general "$D/"
mkdir -p "$D/v2"
get /glm53/v2/tasks-long "$D/v2/"
get /glm53/v2/task-test-long "$D/v2/"
mkdir -p "$D/v2rb"
get /glm53/v2rb/tasks-long "$D/v2rb/"
get /glm53/v2rb/task-test-long "$D/v2rb/"
# Reference columns: base DeepSeek and base K2.6 scorecards (thinking off and on)
for r in DeepSeek-V4.1-Flash-1017 DeepSeek-V4.1-Flash-1017-thinking; do
  mkdir -p "$D/ref/$r"; get "/measure/$r/summary.json" "$D/ref/$r/summary.json"
done
for r in kimi-k26-base-off kimi-k26-base-on; do
  mkdir -p "$D/ref/$r"; get "/measure/$r/summary.json" "$D/ref/$r/summary.json"
done
echo "fetched into $D"
