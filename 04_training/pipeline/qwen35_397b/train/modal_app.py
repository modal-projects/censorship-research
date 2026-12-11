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

import hashlib
import os
import shlex
import shutil
import subprocess
from pathlib import Path

import modal

# BASED_SPINDLE_URL picks another Spindle deployment (GLM 5.4: GLM54_DEPLOYMENT_NAME, glm54/env.sh);
# it is baked into the image environment, so the container uses the same server.
SERVER = os.environ.get("BASED_SPINDLE_URL") or "https://TRAINING_SERVICE_HOST"
VOLUME = modal.Volume.from_name("based-answers", environment_name="MODAL_ENV_NAME")
# training logs per step go to a scratch volume (BASED_SCRATCH_VOLUME; GLM-5.3 line by default)
SCRATCH_NAME = os.environ.get("BASED_SCRATCH_VOLUME", "based-scratch-glm53")
SCRATCH = modal.Volume.from_name(SCRATCH_NAME, environment_name="MODAL_ENV_NAME", create_if_missing=True)
SECRET_NAMES = os.environ.get("BASED_TRAIN_SECRETS", "")
# hours one command may run (default 8, as before); a line whose DPO run needs longer sets more
# (qwen35/env.sh), at most Modal's 24
TIMEOUT_HOURS = int(os.environ.get("BASED_TRAIN_TIMEOUT_HOURS") or 8)
SECRETS = [
    modal.Secret.from_name(name, environment_name=environment)
    for name, environment in (item.split("@") for item in SECRET_NAMES.split(",") if item)
]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")  # the cookbook's logger records the code version with git
    .pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("tinker-cookbook==0.6.1", "tinker==0.39.0", "transformers==5.22.2", "matplotlib")
    .pip_install("tiktoken==0.12.0", "blobfile==3.1.0")  # Kimi's tokenizer
    # The container re-imports this file, so it needs the same secret names to match.
    .env(
        {
            "TINKER_BASE_URL": SERVER,
            "BASED_SPINDLE_URL": SERVER,
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "BASED_TRAIN_SECRETS": SECRET_NAMES,
            "BASED_SCRATCH_VOLUME": SCRATCH_NAME,
            "BASED_TRAIN_TIMEOUT_HOURS": str(TIMEOUT_HOURS),
        }
    )
    .add_local_dir(Path(__file__).resolve().parent, "/root/train", ignore=["__pycache__"])
)
app = modal.App("based-train", image=image)


def same_files(a: Path, b: Path) -> list[str]:
    """Relative paths of files under `a` whose copy under `b` is missing or differs."""
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    return [
        str(f.relative_to(a))
        for f in a.rglob("*")
        if f.is_file()
        and not ((b / f.relative_to(a)).is_file() and digest(f) == digest(b / f.relative_to(a)))
    ]


@app.function(
    volumes={"/vol": VOLUME, "/scratch": SCRATCH},
    secrets=SECRETS,
    cpu=2,
    memory=8192,
    timeout=TIMEOUT_HOURS * 3600,
)
def run(command: str) -> int:
    """A log_path under /vol/ is written under /scratch/ (the run appends to its log every step,
    and every commit adds a layer to the v1 volume), then copied to /vol/ once at the end."""
    env = {**os.environ, "TINKER_BASE_URL": SERVER}  # a secret must not point runs elsewhere
    args, final = shlex.split(command), None
    for n, arg in enumerate(args):
        if arg.startswith("log_path=/vol/"):
            final = Path(arg.split("=", 1)[1])
            args[n] = f"log_path=/scratch/{final.relative_to('/vol')}"
    returncode = subprocess.run(["python", *args], cwd="/root", env=env).returncode
    SCRATCH.commit()
    if final:
        work = Path("/scratch") / final.relative_to("/vol")
        if "behavior_if_log_dir_exists=delete" in args and final.exists():
            shutil.rmtree(final)  # as the run did with its own log folder
        if work.exists():
            shutil.copytree(work, final, dirs_exist_ok=True)
            VOLUME.commit()
            VOLUME.reload()
            if bad := same_files(work, final):
                print(f"copy of the log to {final} differs: {bad}")
                return returncode or 1
            print(f"log copied to {final}; checksums match")
    else:
        VOLUME.commit()
    return returncode


@app.local_entrypoint()
def main(command: str, spawn: bool = False) -> None:
    if spawn:  # with --detach the app keeps running the spawned call after this returns
        print(f"spawned {run.spawn(command).object_id}")
        return
    if returncode := run.remote(command):
        raise SystemExit(returncode)
