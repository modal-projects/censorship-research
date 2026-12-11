"""Check that the trainer still accepts a saved training state, without training.

Creates a training client from the state exactly as the DPO trainer does (tinker-cookbook's
`train_dpo.create_dpo_clients` path for `load_checkpoint_path`), asks for its info, and stops.
No forward, backward or optimizer step runs and nothing is saved.

    python train/with_proxy_auth.py train/check_load_state.py <training-state path> [<out json>]
"""

import inspect
import json
import os
import sys
import time
import traceback

import tinker
from tinker_cookbook.preference import train_dpo

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"


def main() -> None:
    state, out = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
    force = sys.argv[3] if len(sys.argv) > 3 else ""  # "weights" or "lora_load": try that way only
    source = inspect.getsource(train_dpo)
    uses = [m for m in ("create_training_client_from_state_with_optimizer",
                        "create_training_client_from_state", "load_state_with_optimizer",
                        "load_state") if m in source]
    print("cookbook train_dpo loads with:", uses)
    result = {"state": state, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        service = tinker.ServiceClient()
        if force == "weights":  # weights only, no optimizer state
            client = service.create_training_client_from_state(state)
            result["method"] = "create_training_client_from_state (weights only)"
        elif force == "lora_load":  # a fresh LoRA client, then load the path
            client = service.create_lora_training_client(base_model=MODEL, rank=16)
            client.load_state(state).result()
            result["method"] = "create_lora_training_client + load_state"
        elif "create_training_client_from_state_with_optimizer" in uses:
            client = service.create_training_client_from_state_with_optimizer(state)
            result["method"] = "create_training_client_from_state_with_optimizer"
        elif "create_training_client_from_state" in uses:
            client = service.create_training_client_from_state(state)
            result["method"] = "create_training_client_from_state"
        else:
            client = service.create_lora_training_client(base_model=MODEL, rank=16)
            method = "load_state_with_optimizer" if "load_state_with_optimizer" in uses else "load_state"
            getattr(client, method)(state).result()
            result["method"] = f"create_lora_training_client + {method}"
        client = client.result() if hasattr(client, "result") and not hasattr(client, "get_info") else client
        info = client.get_info()
        result["ok"] = True
        result["info"] = str(info)[:2000]
        print("LOAD OK", result["method"], str(info)[:500])
    except Exception as e:  # report the exact refusal
        result["ok"] = False
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc()[-4000:]
        print("LOAD FAILED", result["error"])
    result["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if out:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as f:
            json.dump(result, f, indent=1)
    sys.exit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
