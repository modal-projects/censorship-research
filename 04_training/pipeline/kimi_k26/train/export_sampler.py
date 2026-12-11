"""Retry a run's final sampler export from its saved training state (train/dpo.py saves the state
first, as "final-state" in checkpoints.jsonl). Appends the "final" row with both paths, as the
cookbook writes it, so later rounds (load_from_log, reference_path=log:...) find it as usual.
Does nothing if the log already has a final sampler.

    modal run -e MODAL_ENV_NAME train/modal_app.py --command \\
        "train/with_proxy_auth.py train/export_sampler.py --log /vol/glm53/v2rb/train/<stage>/log"
"""

import argparse
import json
from pathlib import Path

import tinker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--log", type=Path, required=True, help="the run's cookbook log folder")
    args = parser.parse_args()
    path = args.log / "checkpoints.jsonl"
    rows = [json.loads(x) for x in path.read_text().split("\n") if x.strip()]
    finals = [r for r in rows if r.get("name") == "final" and r.get("sampler_path")]
    if finals:
        print(f"EXPORT not needed: {finals[-1]['sampler_path']}")
        return
    states = [r for r in rows if r.get("name") == "final-state" and r.get("state_path")]
    if not states:
        raise SystemExit(f"no final-state row in {path}: retrain instead")
    state = states[-1]
    client = tinker.ServiceClient().create_training_client_from_state(state["state_path"]).result()
    sampler = client.save_weights_for_sampler("final").result().path
    row = {**{k: v for k, v in state.items() if k != "name"}, "name": "final", "sampler_path": sampler}
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"EXPORT OK: {sampler} (from {state['state_path']})")


if __name__ == "__main__":
    main()
