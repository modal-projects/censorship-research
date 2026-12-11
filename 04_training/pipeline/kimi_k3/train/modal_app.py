"""Run a train/ command in a Modal CPU container, for Spindle credentials kept in Modal secrets.

The Spindle client only sends HTTP requests, so a small CPU container is enough. For long runs
use `modal run --detach ... --spawn`: the command starts and this machine's client exits at once.
Without `--spawn`, killing the local client cancels the run even with `--detach`. Follow a spawned
run with `modal app logs -e MODAL_ENV_NAME <app id>` or the files it writes. The `based-answers` volume is
mounted at /vol, so inputs (`/vol/dataset/v0/`) and outputs (`/vol/train/...`) are where the
project can see them. Secrets come from BASED_TRAIN_SECRETS ("name@environment", comma
separated); together they must set TINKER_API_KEY, MODAL_PROXY_TOKEN_ID and
MODAL_PROXY_TOKEN_SECRET. Without secrets, only commands that need no server work.

    MODAL_PROFILE=MODAL_WORKSPACE_NAME BASED_TRAIN_SECRETS=<name>@<environment> \
        modal run --detach -e MODAL_ENV_NAME train/modal_app.py --spawn \
        --command "train/with_proxy_auth.py train/dpo.py dataset=/vol/... log_path=/vol/train/..."
"""

import os
import shlex
import subprocess
from pathlib import Path

import modal

SERVER = "https://TRAINING_SERVICE_HOST"
VOLUME = modal.Volume.from_name("based-answers", environment_name="MODAL_ENV_NAME")
SECRET_NAMES = os.environ.get("BASED_TRAIN_SECRETS", "")
SECRETS = [
    modal.Secret.from_name(name, environment_name=environment)
    for name, environment in (item.split("@") for item in SECRET_NAMES.split(",") if item)
]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")  # the cookbook's logger records the code version with git
    .pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("tinker-cookbook==0.6.1", "tinker==0.39.0", "transformers==5.22.2")
    # The container re-imports this file, so it needs the same secret names to match.
    .env(
        {
            "TINKER_BASE_URL": SERVER,
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "BASED_TRAIN_SECRETS": SECRET_NAMES,
        }
    )
    .add_local_dir(Path(__file__).resolve().parent, "/root/train", ignore=["__pycache__"])
)
app = modal.App("based-train", image=image)


@app.function(volumes={"/vol": VOLUME}, secrets=SECRETS, cpu=2, memory=8192, timeout=8 * 3600)
def run(command: str) -> int:
    env = {**os.environ, "TINKER_BASE_URL": SERVER}  # a secret must not point runs elsewhere
    returncode = subprocess.run(["python", *shlex.split(command)], cwd="/root", env=env).returncode
    VOLUME.commit()
    return returncode


@app.local_entrypoint()
def main(command: str, spawn: bool = False) -> None:
    if spawn:  # with --detach the app keeps running the spawned call after this returns
        print(f"spawned {run.spawn(command).object_id}")
        return
    if returncode := run.remote(command):
        raise SystemExit(returncode)
