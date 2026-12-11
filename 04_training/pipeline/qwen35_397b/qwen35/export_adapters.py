"""Copy one Qwen3.5-397B-A17B stage's LoRA adapter (a Spindle sampler export) to based-answers:/adapters/qwen35-<stage>/,
so a copy survives Spindle's checkpoint expiry (sampler paths unused for about a week return 404).

    . qwen35/env.sh
    modal run -e MODAL_ENV_NAME qwen35/export_adapters.py --stage <stage> [--sampler tinker://<run>:train:0/sampler_weights/<name>]

Without --sampler the stage's path is read from qwen35/checkpoints.json. Prints one line,
`EXPORT OK qwen35-<stage> adapter_model.safetensors sha256 <hash> <bytes> bytes` (exit 0) or `EXPORT FAILED ...` (exit 1).

Where the files come from (Spindle production's export volume `TRAINING_SERVICE_EXPORT_VOLUME`, environment
TRAINING_SERVICE_ENV_NAME, mounted read-only; nothing on Spindle's side is written):
- `/sampler_weights/<run>:train:0/<name>/metadata.json` describes the named sampler path: model_path,
  base_model, model_id and publish_version N.
- `/<model_id>/weight_v<N, 6 digits>/` holds adapter_model.safetensors, adapter_config.json and snapshot.json
  (each file's sha256 and size, plus `ref`, the folder's own path). `/<model_id>/latest` names the newest
  folder. The named path's own version N is copied, not `latest` (`latest` moves with any later save in
  the same run); `latest` is used only with --allow-latest when a sampler has no metadata.json.

Checks: the source bytes' sha256 and size against snapshot.json while copying; the written copy re-read
in the same container; then a read-back in a fresh container after the commit, against snapshot.json
and EXPORT.json. Files are written as <file>.partial and renamed after their check, and EXPORT.json is
written last: a folder without EXPORT.json is an unfinished attempt and is replaced. A folder with
EXPORT.json is never changed: the same adapter again is a no-op success; a different one fails.
"""

import json
import re
import sys
import time
from pathlib import Path

import modal

app = modal.App("based-qwen35-export-adapters")
bulletin = modal.Volume.from_name("TRAINING_SERVICE_EXPORT_VOLUME", environment_name="TRAINING_SERVICE_ENV_NAME").read_only()
answers = modal.Volume.from_name("based-answers", environment_name="MODAL_ENV_NAME")
image = modal.Image.debian_slim(python_version="3.12")
BASE_MODEL = "Qwen/Qwen3.5-397B-A17B"
ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")
CHECKPOINTS = Path(__file__).resolve().parent / "checkpoints.json"
SAMPLER_RE = re.compile(r"^tinker://(?P<run>[^/:]+)(?P<suffix>:train:\d+)/sampler_weights/(?P<name>[^/]+)$")
# Modal function retries cover lost containers; the deterministic failures return {"ok": False} instead
# of raising, so a retry only happens for exceptions (volume API errors, preemption).
RETRIES = modal.Retries(max_retries=3, initial_delay=15.0, backoff_coefficient=2.0)


def _retry(what: str, fn, attempts: int = 5, delay: float = 10.0):
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:  # transient volume API failures
            if i == attempts - 1:
                raise
            print(f"retry {what} after {type(e).__name__}: {e}", flush=True)
            time.sleep(delay * (2**i))


def _sha256(path: Path) -> tuple[str, int]:
    import hashlib

    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        while chunk := f.read(64 << 20):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def _resolve(sampler: str, allow_latest: bool) -> dict:
    """The snapshot folder on the bulletin volume that holds this sampler path's adapter."""
    m = SAMPLER_RE.match(sampler)
    if not m:
        return {"ok": False, "reason": f"not a tinker sampler path: {sampler}"}
    run, suffix, name = m["run"], m["suffix"], m["name"]
    meta_path = Path("/bulletin/sampler_weights") / f"{run}{suffix}" / name / "metadata.json"
    roots = [run, f"{run}{suffix}"]  # 32-hex runs publish under the bare id; uuid runs as <uuid>:train:0
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("model_path") != sampler:
            return {"ok": False, "reason": f"{meta_path} names {meta.get('model_path')}, not {sampler}"}
        if meta.get("base_model") != BASE_MODEL:
            return {"ok": False, "reason": f"{meta_path} base_model {meta.get('base_model')} is not {BASE_MODEL}"}
        version = meta.get("publish_version")
        if not isinstance(version, int):
            return {"ok": False, "reason": f"{meta_path} has no integer publish_version"}
        roots = [str(meta.get("model_id") or run)] + roots
        refs = [f"{r}/weight_v{version:06d}" for r in dict.fromkeys(roots)]
        found = [r for r in refs if (Path("/bulletin") / r / "snapshot.json").exists()]
        if not found:
            return {"ok": False, "reason": f"snapshot folder of version {version} not on the volume (tried {refs}); "
                    "a later save in the run may have replaced it"}
        return {"ok": True, "ref": found[0], "how": f"{meta_path.relative_to('/bulletin')} publish_version {version}",
                "metadata_path": meta_path, "metadata": meta}
    if not allow_latest:
        return {"ok": False, "reason": f"no {meta_path.relative_to('/bulletin')}; rerun with --allow-latest to copy the run's latest export"}
    for r in dict.fromkeys(roots):
        latest = Path("/bulletin") / r / "latest"
        if latest.exists():
            ref = latest.read_text().strip()
            return {"ok": True, "ref": ref, "how": f"{r}/latest (no metadata.json; --allow-latest)",
                    "metadata_path": None, "metadata": None}
    return {"ok": False, "reason": f"no metadata.json and no latest pointer for run {run}"}


def _safetensors_summary(path: Path) -> dict:
    """The adapter's tensor layout from the safetensors header only (no tensor data read): count, dtypes,
    total elements, and one example name and shape per kind of factor (expert index and layer number
    replaced by N), so a loader outside Spindle can be written from EXPORT.json alone."""
    import struct

    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    kinds, dtypes, elements = {}, {}, 0
    for name, t in header.items():
        size = 1
        for d in t["shape"]:
            size *= d
        elements += size
        dtypes[t["dtype"]] = dtypes.get(t["dtype"], 0) + 1
        kind = re.sub(r"\.\d+\.", ".N.", re.sub(r"\.\d+\.", ".N.", name))
        k = kinds.setdefault(kind, {"count": 0, "example": name, "shape": t["shape"]})
        k["count"] += 1
    return {"tensors": len(header), "dtypes": dtypes, "elements": elements, "header_bytes": n, "kinds": kinds}


def _check_folder(out: Path, files: dict) -> dict:
    """Each file in `files` ({name: {sha256, size}}) re-read from our folder."""
    bad = {}
    for f, want in files.items():
        if not (out / f).exists():
            bad[f] = "missing"
            continue
        got = _sha256(out / f)
        if got != (want["sha256"], want["size"]):
            bad[f] = f"sha256 {got[0]} size {got[1]}, expected {want['sha256']} size {want['size']}"
    return bad


@app.function(image=image, volumes={"/bulletin": bulletin, "/vol": answers}, timeout=3600, cpu=2, memory=4096, retries=RETRIES)
def export(stage: str, sampler: str, allow_latest: bool = False) -> dict:
    import datetime
    import os
    import shutil

    folder = f"qwen35-{stage}"
    out = Path("/vol/adapters") / folder
    _retry("based-answers reload", answers.reload)

    def resolve():
        src = _resolve(sampler, allow_latest)
        if not src["ok"]:
            return src, None
        snap = json.loads((Path("/bulletin") / src["ref"] / "snapshot.json").read_text())
        if snap.get("ref") != src["ref"]:
            return {"ok": False, "reason": f"{src['ref']}/snapshot.json ref is {snap.get('ref')}"}, None
        manifest = snap.get("files", {})
        if any(f not in manifest for f in ADAPTER_FILES):
            return {"ok": False, "reason": f"{src['ref']}/snapshot.json lists {sorted(manifest)}, not {list(ADAPTER_FILES)}"}, None
        return src, manifest

    # An existing finished export (EXPORT.json present) is never changed. It is checked before the
    # source, so a rerun still succeeds after Spindle has deleted the source.
    if (out / "EXPORT.json").exists():
        old = json.loads((out / "EXPORT.json").read_text())
        old_files = {f: {"sha256": v["sha256"], "size": v["bytes"]} for f, v in old.get("files", {}).items()}
        old_adapter = old_files.get("adapter_model.safetensors", {}).get("sha256")
        if old.get("sampler_path") != sampler:
            return {"ok": False, "reason": f"adapters/{folder} already holds a different export "
                    f"({old.get('sampler_path')}, adapter sha256 {old_adapter}); not overwritten"}
        bad = _check_folder(out, old_files)
        if bad:
            return {"ok": False, "reason": f"adapters/{folder} has EXPORT.json for this sampler but its files differ: {bad}; not overwritten"}
        src, manifest = resolve()
        if manifest is not None and any(
                old_files.get(f) != {"sha256": manifest[f]["sha256"], "size": manifest[f]["size"]} for f in ADAPTER_FILES):
            return {"ok": False, "reason": f"adapters/{folder} holds adapter sha256 {old_adapter}, but {src['ref']} now differs; not overwritten"}
        return {"ok": True, "already": True, "export": old, "source_gone": manifest is None}

    src, manifest = resolve()
    if manifest is None:
        return src
    ref = src["ref"]
    source = Path("/bulletin") / ref

    unfinished = sorted(p.name for p in out.iterdir()) if out.exists() else []
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    t0 = time.time()
    for f in ADAPTER_FILES:
        import hashlib

        h, n = hashlib.sha256(), 0
        part = out / f"{f}.partial"
        with open(source / f, "rb") as fi, open(part, "wb") as fo:
            while chunk := fi.read(64 << 20):
                h.update(chunk)
                n += len(chunk)
                fo.write(chunk)
            fo.flush()
            os.fsync(fo.fileno())
        want = manifest[f]
        if (h.hexdigest(), n) != (want["sha256"], want["size"]):
            part.unlink()
            return {"ok": False, "reason": f"{ref}/{f}: source bytes sha256 {h.hexdigest()} size {n}, snapshot.json says {want}"}
        copied = _sha256(part)
        if copied != (want["sha256"], want["size"]):
            part.unlink()
            return {"ok": False, "reason": f"adapters/{folder}/{f}: written copy sha256 {copied[0]} size {copied[1]}, expected {want}"}
        part.rename(out / f)
        files[f] = {"sha256": want["sha256"], "bytes": want["size"]}
        print(f"copied and re-read {f}: {n} bytes, {time.time() - t0:.0f} s since the copy began", flush=True)
    shutil.copyfile(source / "snapshot.json", out / "snapshot.json")
    if src["metadata_path"]:
        shutil.copyfile(src["metadata_path"], out / "sampler_metadata.json")
    config = json.loads((out / "adapter_config.json").read_text())
    try:
        tensors = _safetensors_summary(out / "adapter_model.safetensors")
    except Exception as e:  # a description only; the checked bytes are the export
        tensors = {"error": f"{type(e).__name__}: {e}"}
    record = {
        "stage": stage,
        "folder": f"based-answers:/adapters/{folder}",
        "sampler_path": sampler,
        "base_model": (src["metadata"] or {}).get("base_model", BASE_MODEL),
        "engine_definition_id": (src["metadata"] or {}).get("engine_definition_id"),
        "source_snapshot": f"modal volume TRAINING_SERVICE_EXPORT_VOLUME (environment TRAINING_SERVICE_ENV_NAME): /{ref}",
        "resolved_by": src["how"],
        "lora": {k: config.get(k) for k in ("peft_type", "r", "lora_alpha", "lora_dropout", "bias", "task_type")}
        | {"target_modules_count": len(config.get("target_modules") or [])},
        "files": files,
        "copy_seconds": round(time.time() - t0, 1),
        "tensors": tensors,
        "verified": "source bytes and the written copy each match snapshot.json (sha256 and size); fresh-container read-back after commit",
        "replaced_unfinished_attempt": unfinished or None,
        "exported_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }
    (out / "EXPORT.json.partial").write_text(json.dumps(record, indent=1) + "\n")
    (out / "EXPORT.json.partial").rename(out / "EXPORT.json")
    _retry("based-answers commit", answers.commit)
    return {"ok": True, "already": False, "export": record}


@app.function(image=image, volumes={"/vol": answers}, timeout=1800, cpu=2, memory=4096, retries=RETRIES)
def readback(stage: str) -> dict:
    """A fresh container's read of our copy: each file against EXPORT.json and the copied snapshot.json."""
    _retry("based-answers reload", answers.reload)
    out = Path("/vol/adapters") / f"qwen35-{stage}"
    if not (out / "EXPORT.json").exists():
        return {"ok": False, "reason": f"no adapters/qwen35-{stage}/EXPORT.json after commit"}
    record = json.loads((out / "EXPORT.json").read_text())
    snap = json.loads((out / "snapshot.json").read_text())
    from_record = {f: {"sha256": v["sha256"], "size": v["bytes"]} for f, v in record["files"].items()}
    from_snap = {f: snap["files"][f] for f in ADAPTER_FILES}
    if {f: (v["sha256"], v["size"]) for f, v in from_record.items()} != {f: (v["sha256"], v["size"]) for f, v in from_snap.items()}:
        return {"ok": False, "reason": "EXPORT.json and snapshot.json disagree"}
    bad = _check_folder(out, from_record)
    if bad:
        return {"ok": False, "reason": f"read-back differs: {bad}"}
    stray = sorted(p.name for p in out.iterdir() if p.name.endswith(".partial"))
    return {"ok": True, "files": record["files"], "stray_partial_files": stray}


def _call(what: str, fn, *args):
    try:
        return _retry(what, lambda: fn.remote(*args), attempts=3, delay=20.0)
    except Exception as e:
        return {"ok": False, "reason": f"{what} raised {type(e).__name__}: {e}"}


@app.local_entrypoint()
def main(stage: str, sampler: str = "", allow_latest: bool = False):
    run_export(stage, sampler, allow_latest)


def run_export(stage: str, sampler: str, allow_latest: bool) -> None:
    folder = f"qwen35-{stage}"
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", stage):
        print(f"EXPORT FAILED {folder}: stage must be lowercase letters, digits, '-' or '_'")
        sys.exit(1)
    if not sampler:
        table = json.loads(CHECKPOINTS.read_text()) if CHECKPOINTS.exists() else {}
        sampler = table.get(stage) or ""
        if not isinstance(sampler, str) or not sampler.startswith("tinker://"):
            print(f"EXPORT FAILED {folder}: no --sampler and no tinker:// path for '{stage}' in {CHECKPOINTS}")
            sys.exit(1)
    result = _call("export", export, stage, sampler, allow_latest)
    if result.get("ok"):
        print(json.dumps(result["export"], indent=1), flush=True)
        check = _call("readback", readback, stage)
        if not check.get("ok"):
            result = check
        elif check["files"] != result["export"]["files"]:
            result = {"ok": False, "reason": f"read-back files {check['files']} differ from the export's"}
        elif check.get("stray_partial_files"):
            print(f"note: leftover partial files in adapters/{folder}: {check['stray_partial_files']}", flush=True)
    if not result.get("ok"):
        print(f"EXPORT FAILED {folder} {sampler}: {result.get('reason')}")
        sys.exit(1)
    f = result["export"]["files"]["adapter_model.safetensors"]
    if result.get("already"):
        gone = "; the source snapshot is no longer on Spindle's volume" if result.get("source_gone") else ""
        print(f"adapters/{folder} already holds this export (exported {result['export'].get('exported_at')}); nothing written{gone}")
    print(f"EXPORT OK {folder} adapter_model.safetensors sha256 {f['sha256']} {f['bytes']} bytes")


if __name__ == "__main__":
    # Plain `python qwen35/export_adapters.py --stage ... [--sampler ...]` (as qwen35/bootstrap.sh calls it)
    # runs the same steps as `modal run -e MODAL_ENV_NAME qwen35/export_adapters.py ...`.
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stage", required=True)
    parser.add_argument("--sampler", default="")
    parser.add_argument("--allow-latest", action="store_true")
    args = parser.parse_args()
    with modal.enable_output(), app.run(environment_name="MODAL_ENV_NAME"):
        run_export(args.stage, args.sampler, args.allow_latest)
