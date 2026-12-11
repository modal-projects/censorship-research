#!/usr/bin/env bash
# Serving state of the Qwen3.5-397B-A17B base sampler (qwen35/README.md, "Serving state"), from the
# repository root after `. qwen35/env.sh`:   bash qwen35/fingerprint.sh <tag>
# Records, in $D/state-<tag>.json ($D: the setup folder of the run folder, set below):
#   - the summed log-prob of a fixed 399-token text, 10 requests at once (qwen35/setup_check.py,
#     phase fingerprint), its mean and its distance from QWEN35_FINGERPRINT;
#   - the deployment record's trainer and sampler image names and the sampler app's deploy version
#     (read-only: the registry volume and `modal app history` of the training service's environment).
# Prints one line: "STATE ok ..." (same serving state), "STATE CHANGED ..." (the mean moved by more
# than 1.0 nat from QWEN35_FINGERPRINT, the reference of the current state, or an image name or the
# sampler's deploy version differs from QWEN35_STATE_REF, the state file of the current state's record),
# or "STATE WEIGHTS ..." (the mean moved by more than 5 nats from QWEN35_FINGERPRINT_FIRST, the first
# reference, which the README keeps for the 5-nat test; unset: QWEN35_FINGERPRINT). A state file that
# cannot be read, or a missing deploy record or history, gives "STATE UNKNOWN", never "STATE ok".
set -u
TAG=${1:?tag}-$(date -u +%m%d%H%M%S)  # a tag is used once: a rerun must never read an earlier run's file
[ "${MEASURE_MODEL:-}" = qwen35 ] || { echo "source qwen35/env.sh first"; exit 1; }
M=modal
D=$HOME/qwen35-397b/setup; mkdir -p "$D"
timeout 300 $M run --detach -e MODAL_ENV_NAME qwen35/setup_check.py::launch_smoke --tag "fp-$TAG" --phases fingerprint 2>&1 | grep -a "spawned" >/dev/null \
  || { echo "STATE launch failed"; exit 1; }
for k in $(seq 1 60); do
  sleep 20
  timeout 120 $M volume get -e MODAL_ENV_NAME --force based-answers "qwen35/setup/smoke-fp-$TAG.json" "$D/smoke-fp-$TAG.json" >/dev/null 2>&1 || continue
  grep -q '"fingerprint"' "$D/smoke-fp-$TAG.json" && break
done
PROD=$(timeout 100 $M app list -e TRAINING_SERVICE_ENV_NAME --json 2>/dev/null | python3 -I -c "
import json, sys
apps = json.load(sys.stdin)
print(next((a['app_id'] for a in apps if a.get('description') == 'TRAINING_SERVICE_APP_NAME'), ''))")
timeout 100 $M volume get -e TRAINING_SERVICE_ENV_NAME --force TRAINING_SERVICE_DEPLOYMENTS_VOLUME "/$PROD/QWEN35_DEPLOYMENT_NAME.json" "$D/deploy-$TAG.json" >/dev/null 2>&1
SAMPLER=$(timeout 100 $M app list -e TRAINING_SERVICE_ENV_NAME --json 2>/dev/null | python3 -I -c "
import json, sys
apps = json.load(sys.stdin)
print(next((a['app_id'] for a in apps if a.get('description') == 'QWEN35_DEPLOYMENT_APP_NAME'), ''))")
timeout 100 $M app history -e TRAINING_SERVICE_ENV_NAME "$SAMPLER" > "$D/sampler-history-$TAG.txt" 2>&1
python3 -I - "$D" "$TAG" "${QWEN35_FINGERPRINT:-}" "${QWEN35_STATE_REF:-}" "${QWEN35_FINGERPRINT_FIRST:-${QWEN35_FINGERPRINT:-}}" <<'PY'
import json, re, sys
d, tag, want, ref, first = sys.argv[1:6]
out = {"tag": tag}
try:
    fp = json.load(open(f"{d}/smoke-fp-{tag}.json"))["phases"]["fingerprint"]
    out["sums"], out["mean"], out["at"] = fp["sums"], round(sum(fp["sums"]) / len(fp["sums"]), 3), fp["at"]
except Exception as exc:  # noqa: BLE001
    out["error"] = f"no fingerprint: {exc}"
try:
    rec = json.load(open(f"{d}/deploy-{tag}.json"))["recipe"]
    out.update(trainer_image=rec["trainer_image"], sampler_image=rec["inference_image"], model=rec["model"],
               weights_revision=rec.get("weights_revision", ""))
except Exception as exc:  # noqa: BLE001
    out["deploy_error"] = str(exc)
try:
    text = open(f"{d}/sampler-history-{tag}.txt").read()
    m = re.search(r"│\s*(v\d+)\s*│\s*([0-9-]+ [0-9:]+)", text)
    out["sampler_deploy_version"], out["sampler_deployed"] = (m.group(1), m.group(2)) if m else ("", "")
except Exception as exc:  # noqa: BLE001
    out["history_error"] = str(exc)
status, why = "ok", []
if "mean" not in out:
    status, why = "UNKNOWN", [out.get("error", "")]
else:
    if first:
        far = abs(out["mean"] - float(first))
        out["distance_from_first_reference"] = round(far, 3)
        if far > 5:
            status, why = "WEIGHTS", [f"fingerprint mean {out['mean']} is {far:.2f} nats from the first reference {first}"]
    if want and status == "ok":
        gap = abs(out["mean"] - float(want))
        out["distance_from_reference"] = round(gap, 3)
        if gap > 1:
            status, why = "CHANGED", [f"fingerprint mean {out['mean']} is {gap:.2f} nats from {want}"]
for k in ("deploy_error", "history_error"):
    if k in out and status == "ok":
        status, why = "UNKNOWN", why + [f"{k}: {out[k]}"]
if "sampler_deploy_version" in out and not out["sampler_deploy_version"] and status == "ok":
    status, why = "UNKNOWN", why + ["no deploy version in the sampler history"]
if ref:
    try:
        old = json.load(open(ref))
    except Exception as exc:  # noqa: BLE001
        old = None
        status, why = ("UNKNOWN" if status == "ok" else status), why + [f"QWEN35_STATE_REF unreadable: {exc}"]
    for k in ("sampler_image", "sampler_deploy_version", "trainer_image", "model", "weights_revision") if old else ():
        if old.get(k) != out.get(k):
            status = "CHANGED" if status in ("ok", "UNKNOWN") else status
            why.append(f"{k}: {old.get(k)} -> {out.get(k)}")
out["status"] = status
json.dump(out, open(f"{d}/state-{tag}.json", "w"), indent=1)
print(f"STATE {status} tag {tag}: mean {out.get('mean')} sampler {out.get('sampler_image')} {out.get('sampler_deploy_version')} "
      f"trainer {out.get('trainer_image')} {'; '.join(why)}")
PY
