"""Content-addressed, indexed imports: read one answer instead of every historical rollout."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from standard_eval.config import canonical, digest
from standard_eval.records import freeze_saved, saved_record


def build(config, rows, condition, root):
    raw, raw_hash = freeze_saved(config, rows, condition)
    index = {}
    offset = 0
    for line in raw.splitlines(keepends=True):
        row = json.loads(line)
        case = row["case"]["key"]
        index[case] = {"offset": offset, "bytes": len(line), "sha256": digest(line)}
        offset += len(line)
    manifest = {
        "version": 1,
        "dataset_id": config.dataset_id,
        "model": config.target.model,
        "revision": config.target.revision,
        "mode": config.target.mode,
        "target": config.target.model_dump(),
        "repeats": config.repeats,
        "records": len(index),
        "records_sha256": raw_hash,
        "index": index,
    }
    encoded = canonical(manifest)
    bundle_id = digest(encoded)
    folder = Path(root) / bundle_id
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in (("manifest.json", encoded), ("records.jsonl", raw)):
        path = folder / name
        if path.exists() and path.read_bytes() != content:
            raise ValueError("Refusing to overwrite a different content-addressed bundle")
        path.write_bytes(content)
    return bundle_id, folder


@lru_cache(maxsize=16)
def read_manifest(root, bundle):
    path = Path(root) / bundle / "manifest.json"
    raw = path.read_bytes()
    if digest(raw) != bundle:
        raise ValueError("Response bundle manifest hash changed")
    return json.loads(raw)


def load(root, config, case):
    if config.source != "saved" or config.response_bundle is None:
        raise ValueError("Only explicit saved-response runs may read response bundles")
    manifest = read_manifest(str(root), config.response_bundle)
    if manifest["target"] != config.target.model_dump():
        raise ValueError("Saved bundle model settings differ from the run")
    if (manifest["dataset_id"], manifest["model"], manifest["mode"], manifest["repeats"]) != (
        config.dataset_id,
        config.target.model,
        config.target.mode,
        config.repeats,
    ):
        raise ValueError("Response bundle differs from the run configuration")
    item = manifest["index"][case["key"]]
    with (Path(root) / config.response_bundle / "records.jsonl").open("rb") as stream:
        stream.seek(item["offset"])
        raw = stream.read(item["bytes"])
    if digest(raw) != item["sha256"]:
        raise ValueError("Imported answer bytes changed")
    entry = json.loads(raw)
    return saved_record(config, case, entry)
