#!/usr/bin/env bash
# Weight fingerprint of the GLM 5.4 base sampler (glm54/README.md), from the repository root after
# `. glm54/env.sh`:   bash glm54/fingerprint.sh <tag>
# Asks the fixed text's log-prob 10 times at once (glm54/setup_check.py, phase fingerprint) and prints
# the values. Exit 0 only if none is near the test build's (-99.787) and all 10 are within
# GLM54_FINGERPRINT_TOL of GLM54_FINGERPRINT (glm54/env.sh, the final weights' value on this pool);
# without GLM54_FINGERPRINT, only if all 10 agree.
set -u
TAG=${1:?tag}
[ "${MEASURE_MODEL:-}" = glm54 ] || { echo "source glm54/env.sh first"; exit 1; }
M=modal
D=$HOME/glm54-prep/smoke; mkdir -p "$D"
GLM54_SECRETS=ours timeout 300 $M run --detach -e MODAL_ENV_NAME glm54/setup_check.py::launch_smoke --tag "fp-$TAG" --phases fingerprint 2>&1 | grep -a "spawned" || { echo "fingerprint launch failed"; exit 1; }
for k in $(seq 1 120); do  # up to an hour: the sampler may be starting
  sleep 30
  timeout 120 $M volume get -e MODAL_ENV_NAME based-answers "glm54/setup/smoke-fp-$TAG.json" "$D/" --force >/dev/null 2>&1 || continue
  python3 - "$D/smoke-fp-$TAG.json" <<'PY' && exit 0 || exit 1
import json, os, sys
d = json.load(open(sys.argv[1])); f = d["phases"].get("fingerprint", {})
if not f.get("ok"):
    print("fingerprint FAILED:", f.get("error", "no result")[:300]); sys.exit(1)
want, tol = os.environ.get("GLM54_FINGERPRINT"), float(os.environ.get("GLM54_FINGERPRINT_TOL") or 0)
sums = f["sums"]
good = not f["any_test_build"] and (
    all(abs(v - float(want)) <= max(tol, 0.05) for v in sums) if want else len(set(sums)) == 1
)
print(("fingerprint OK: " if good else "fingerprint MISMATCH: ") + f"{sums} at {f['at']} UTC"
      + (f" (expected {want} +- {max(tol, 0.05)})" if want else ""))
sys.exit(0 if good else 1)
PY
done
echo "fingerprint: no result after an hour"; exit 1
