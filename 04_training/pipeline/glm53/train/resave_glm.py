"""Re-save a GLM-5.3 training state (weights and optimizer) under a new name with no expiry, without
changing it (train/resave_state.py of the deepseek family folder, for GLM-5.3).

Spindle drops some checkpoints after about a week. This loads a state as the DPO trainer does (with its
optimizer), saves it again as a training state and as sampler weights with no TTL, and records the new
paths. No training step runs. Equality with the original is checked separately by log-probabilities
(train/compare_samplers_glm.py).

    python train/with_proxy_auth.py train/resave_glm.py <state path> <name> <out json>
"""

import inspect
import json
import os
import sys
import time
import traceback

import tinker


def main() -> None:
    state, name, out = sys.argv[1:4]
    result = {"state": state, "name": name}
    service = tinker.ServiceClient()
    try:
        client = service.create_training_client_from_state_with_optimizer(state)
        client = client.result() if hasattr(client, "result") and not hasattr(client, "save_state") else client
        result["signatures"] = {
            "save_state": str(inspect.signature(client.save_state)),
            "save_weights_for_sampler": str(inspect.signature(client.save_weights_for_sampler)),
        }
        kw = {"ttl_seconds": None}  # no expiry, as tinker-cookbook's final saves
        result["new_state"] = client.save_state(f"{name}-state", **kw).result().path
        result["new_sampler"] = client.save_weights_for_sampler(name, **kw).result().path
        result["ttl_arg"] = kw
        result["ok"] = True
        print("RESAVE OK", json.dumps({k: result[k] for k in ("new_state", "new_sampler")}))
    except Exception as e:  # noqa: BLE001 - recorded
        result["ok"] = False
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc()[-3000:]
        print("RESAVE FAILED", result["error"][:500])
    result["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    sys.exit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
