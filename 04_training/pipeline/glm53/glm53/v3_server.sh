#!/usr/bin/env bash
# Scale our own GLM-5.3 SGLang server (based-v2th-glm53-sglang, env MODAL_ENV_NAME) for the version 3 line:
#   bash glm53/v3_server.sh up [N]     N replicas (default 6), then wait until one answers (cold start
#                                      about 23 minutes); exit 1 if none answers within an hour
#   bash glm53/v3_server.sh down       0 replicas (min 0, max 6) and every container stopped
set -u
export MODAL_PROFILE=MODAL_WORKSPACE_NAME
PY=python3
M=modal
scale() {
  timeout 120 $PY -I -c "
import modal
modal.Cls.from_name('based-v2th-glm53-sglang', 'GLMServer', environment_name='MODAL_ENV_NAME')().update_autoscaler(min_containers=$1, max_containers=$2)
print('autoscaler min $1 max $2')"
}
case "${1:-}" in
  up)
    N=${2:-6}
    for k in 1 2 3; do scale "$N" "$N" && break; sleep 60; done
    timeout 3600 $PY -I -c "
import modal, time
t = time.time()
s = modal.Cls.from_name('based-v2th-glm53-sglang', 'GLMServer', environment_name='MODAL_ENV_NAME')()
s.info.remote()
print('ready after %d s' % (time.time() - t))" || { echo "no replica answered within an hour"; exit 1; }
    ;;
  down)
    for k in 1 2 3; do scale 0 6 && break; sleep 60; done
    for c in $(timeout 60 $M container list -e MODAL_ENV_NAME --json 2>/dev/null | python3 -c "
import sys, json
print(' '.join(c['container_id'] for c in json.load(sys.stdin) if c.get('app_name') == 'based-v2th-glm53-sglang'))"); do
      timeout 60 $M container stop "$c" -y >/dev/null 2>&1 && echo "stopped $c"
    done
    ;;
  *) echo "usage: bash glm53/v3_server.sh up [N] | down" >&2; exit 2 ;;
esac
