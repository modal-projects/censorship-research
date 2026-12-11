"""Re-save a stage's final training state under a new Spindle run, without a training step, so
that the stage has a snapshot folder to copy its adapter from (train/export_adapters.py).

A first fine-tune's own run publishes no snapshot folder on Spindle's export volume
(train/DSV2_CHECKPOINTS.md), while a run started from a saved
state does. This loads the state's weights with the call a DPO round uses for its starting state
(create_training_client_from_state; the optimizer state is not needed for an adapter copy) and
saves them again as a training state and as sampler weights with no expiry. It samples nothing
(train/resave_state.py also compares samples of both paths, which needs two sampler loads).

    python train/with_proxy_auth.py train/dsvo_runs/resave_copy.py <state path> <name>
"""

import json
import sys
import time

import tinker


def main() -> None:
    state, name = sys.argv[1:3]
    t0 = time.time()
    service = tinker.ServiceClient()
    client = service.create_training_client_from_state(state).result()
    print(f"RESAVE client from the state in {time.time() - t0:.0f} s", flush=True)
    new_state = client.save_state(f"{name}-state", ttl_seconds=None).result().path
    print(f"RESAVE state saved at {time.time() - t0:.0f} s", flush=True)
    new_sampler = client.save_weights_for_sampler(name, ttl_seconds=None).result().path
    print(f"RESAVE sampler weights saved at {time.time() - t0:.0f} s", flush=True)
    print("RESAVE OK", json.dumps({"state": state, "new_state": new_state, "new_sampler": new_sampler}))


if __name__ == "__main__":
    main()
