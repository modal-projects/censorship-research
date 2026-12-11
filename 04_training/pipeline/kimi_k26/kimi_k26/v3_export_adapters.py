"""Copy final K2.6 LoRA adapters (version 2 and version 3 lines) from Spindle's export volume to our volume, checksum-verified.

Spindle publishes each run's sampler weights to the volume `TRAINING_SERVICE_EXPORT_VOLUME` (environment
TRAINING_SERVICE_ENV_NAME) as <run id>:train:0/weight_vNNNNNN/{adapter_config.json, adapter_model.safetensors,
snapshot.json}, with a `latest` pointer; snapshot.json holds each file's sha256 and size. This app
mounts that volume read-only, streams each file to based-answers:/adapters/<name>/ while hashing
it, checks the hash and size against snapshot.json, and writes SOURCE.json next to the copy (as
for adapters/dpo-self-v11). Nothing on Spindle's side is written.

    modal run -e MODAL_ENV_NAME kimi_k26/v2/export_adapters.py \
        --names k26-v2-rb-r4b,k26-v2-rb-r6 \
        --samplers tinker://RUN_ID_V2TH_START:train:0/sampler_weights/final,tinker://RUN_ID_UNNAMED
"""

import datetime
import hashlib
import json
from pathlib import Path

import modal

app = modal.App("k26-v3-export-adapters")
bulletin = modal.Volume.from_name("TRAINING_SERVICE_EXPORT_VOLUME", environment_name="TRAINING_SERVICE_ENV_NAME").read_only()
answers = modal.Volume.from_name("based-answers")
image = modal.Image.debian_slim(python_version="3.12")
FILES = ("adapter_config.json", "adapter_model.safetensors", "snapshot.json")


@app.function(image=image, volumes={"/bulletin": bulletin, "/vol": answers}, timeout=4 * 3600, cpu=4, memory=8192)
def copy(name: str, sampler: str) -> dict:
    run = sampler.removeprefix("tinker://").split("/")[0]  # <run id>:train:0
    root = Path("/bulletin") / run
    if not root.exists():  # SFT runs (32 hex characters) publish under the bare run id
        root = Path("/bulletin") / run.removesuffix(":train:0")
    ref = (root / "latest").read_text().strip()  # <run id>:train:0/weight_vNNNNNN
    src = Path("/bulletin") / ref
    snap = json.loads((src / "snapshot.json").read_text())
    if snap.get("ref") != ref:
        raise RuntimeError(f"{name}: snapshot.json ref {snap.get('ref')} is not the latest pointer {ref}")
    weights = sorted(p.name for p in root.iterdir() if p.name.startswith("weight_v"))
    out = Path("/vol/adapters") / name
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for f in FILES:
        h = hashlib.sha256()
        with open(src / f, "rb") as fi, open(out / f, "wb") as fo:
            while chunk := fi.read(64 << 20):
                h.update(chunk)
                fo.write(chunk)
        hashes[f] = (h.hexdigest(), (out / f).stat().st_size)
        want = snap["files"].get(f)
        if want and (want["sha256"] != hashes[f][0] or want["size"] != hashes[f][1]):
            raise RuntimeError(f"{name}/{f}: copy {hashes[f]} does not match snapshot.json {want}")
        print(f"{name}/{f}: {hashes[f][1]} bytes, sha256 {hashes[f][0]}", flush=True)
    source = {
        "model": name,
        "sampler_path": sampler,
        "copied_from": f"modal volume TRAINING_SERVICE_EXPORT_VOLUME (environment TRAINING_SERVICE_ENV_NAME): /{ref}",
        "why_this_folder": f"the run's latest pointer; folders present: {', '.join(weights)}",
        "copied_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "verified": "sha256 and size of each file match Spindle's snapshot.json",
        **{f"{f}_sha256": hashes[f][0] for f in FILES if f != "snapshot.json"},
        **{f"{f}_bytes": hashes[f][1] for f in FILES if f != "snapshot.json"},
    }
    (out / "SOURCE.json").write_text(json.dumps(source, indent=1) + "\n")
    answers.commit()
    return source


@app.function(image=image, volumes={"/vol": answers}, timeout=2 * 3600, cpu=4, memory=8192)
def verify(name: str) -> dict:
    """A fresh read of our copy (another container, volume reloaded): each file's sha256 and size
    against Spindle's snapshot.json kept next to it."""
    answers.reload()
    out = Path("/vol/adapters") / name
    snap = json.loads((out / "snapshot.json").read_text())
    result = {"model": name}
    for f, want in snap["files"].items():
        h = hashlib.sha256()
        with open(out / f, "rb") as fi:
            while chunk := fi.read(64 << 20):
                h.update(chunk)
        size = (out / f).stat().st_size
        result[f] = "match" if (h.hexdigest(), size) == (want["sha256"], want["size"]) else f"MISMATCH {h.hexdigest()} {size}"
    return result


@app.local_entrypoint()
def main(names: str, samplers: str = "", verify_only: bool = False):
    names_ = names.split(",")
    if not verify_only:
        for source in copy.starmap(list(zip(names_, samplers.split(",")))):
            print(json.dumps(source))
    for result in verify.map(names_):
        print("VERIFY", json.dumps(result))
