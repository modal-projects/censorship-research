"""Copy GLM-5.3 models' sampler exports (LoRA adapter files, as Spindle's sampler and our own SGLang
server load them) from Spindle's export volume to based-answers, so a copy survives Spindle's
checkpoint expiry. Each run's latest export (`TRAINING_SERVICE_EXPORT_VOLUME:/<run>/latest`) is copied
with its snapshot.json to based-answers:/adapters/<name>/ (the folder every line uses), every file's
SHA-256 and size are checked against snapshot.json, and SOURCE.json records where it came from.

    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME glm53/export_adapters.py --models name=run=sampler,...
"""

import json
import os

import modal

app = modal.App("based-glm53-export-adapters")
# BASED_BULLETIN_VOLUME: another deployment's export volume (GLM 5.4: GLM54_TRAINING_SERVICE_EXPORT_VOLUME)
BULLETIN = os.environ.get("BASED_BULLETIN_VOLUME") or "TRAINING_SERVICE_EXPORT_VOLUME"
bulletin = modal.Volume.from_name(BULLETIN, environment_name="TRAINING_SERVICE_ENV_NAME").read_only()
answers = modal.Volume.from_name("based-answers", environment_name="MODAL_ENV_NAME")
OUT = "adapters"


@app.function(
    image=modal.Image.debian_slim(python_version="3.12").env({"BASED_BULLETIN_VOLUME": BULLETIN}),
    volumes={"/bulletin": bulletin, "/vol": answers}, timeout=3 * 3600, cpu=4, memory=16384,
)
def export(name: str, run: str, sampler: str) -> dict:
    import hashlib
    import shutil
    import time
    from pathlib import Path

    ref = Path(f"/bulletin/{run}/latest").read_text().strip()
    source = Path("/bulletin") / ref
    snapshot = json.loads((source / "snapshot.json").read_text())
    target = Path("/vol") / OUT / name
    target.mkdir(parents=True, exist_ok=True)
    record = {
        "model": name,
        "sampler_path": sampler,
        "copied_from": f"modal volume {BULLETIN} (environment TRAINING_SERVICE_ENV_NAME): /{ref}",
        "why_this_folder": "the run's latest pointer",
        "copied_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "verified": "sha256 and size of each file match Spindle's snapshot.json",
    }
    for file, meta in snapshot["files"].items():
        shutil.copyfile(source / file, target / file)
        digest = hashlib.sha256()
        with open(target / file, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                digest.update(chunk)
        size = (target / file).stat().st_size
        if digest.hexdigest() != meta["sha256"] or ("size" in meta and size != meta["size"]):
            raise RuntimeError(f"{name}: {file} differs from {ref}/snapshot.json")
        record[f"{file}_sha256"], record[f"{file}_bytes"] = digest.hexdigest(), size
    shutil.copyfile(source / "snapshot.json", target / "snapshot.json")
    (target / "SOURCE.json").write_text(json.dumps(record, indent=1))
    answers.commit()
    return record


@app.local_entrypoint()
def main(models: str):
    pairs = [m.split("=", 2) for m in models.split(",")]
    for record in export.starmap(pairs, return_exceptions=True):
        print("EXPORT", json.dumps(record, default=str)[:600])
