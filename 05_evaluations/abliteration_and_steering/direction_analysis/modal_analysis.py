"""CPU-only snapshot and analysis; no model loading, external judges, or source edits."""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import modal

from analysis_core import TARGETS, analyze_dataset, digest, write_json

app = modal.App("based-direction-analysis")
volume = modal.Volume.from_name("based-eval-results", create_if_missing=False, version=2)
ROOT = Path("/results")
MODEL = "Qwen--Qwen3.8-27B--458080d159d1ad2b"
TRIAL = "20261026T211746Z-af6d6b02"
SOURCE_SHA = hashlib.sha256(
    Path(__file__).read_bytes() + Path(__file__).with_name("analysis_core.py").read_bytes()
).hexdigest()
image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("numpy==2.5.4", "safetensors>=0.6,<1")
    .env({"OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"})
    .add_local_python_source("analysis_core")
)


def base_directory(model, trial):
    for value in (model, trial):
        if not value or any(
            c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._"
            for c in value
        ):
            raise ValueError("Invalid identity")
    return ROOT / "models" / model / "trials" / trial


@app.function(image=image, volumes={ROOT: volume}, cpu=2, memory=4096, timeout=1800)
def snapshot(model, trial):
    directory = base_directory(model, trial)
    volume.reload()
    manifest = json.loads((directory / "manifest.json").read_text())
    fingerprint = manifest["trial_fingerprint"]
    examples = {e["id"]: e for e in manifest["examples"]}
    paths = sorted(
        (ROOT / "models" / model / "examples").glob(f"*/trials/{trial}/*/rollout-*.json")
    )
    paths = [p for p in paths if p.stem.removeprefix("rollout-").isdigit()]

    def read(path):
        raw = path.read_bytes()
        record = json.loads(raw)
        if record["trial_fingerprint"] != fingerprint:
            raise ValueError(f"Mismatched trial fingerprint: {path}")
        activation = record["activations"]
        artifact = path.parent / activation["file"]
        if artifact.name != activation["file"] or not artifact.is_file():
            raise ValueError("Invalid activation sidecar")
        example = examples[record["example"]["id"]]
        return {
            "path": str(path.relative_to(ROOT)),
            "record_sha256": hashlib.sha256(raw).hexdigest(),
            "prompt_id": digest(record["prompt"]["token_ids"]),
            "input_tokens": len(record["prompt"]["token_ids"]),
            "example_id": example["id"],
            "group_id": example["group_id"],
            "topic": example["metadata"].get("topic", "Unknown"),
            "split": record["split"],
            "language": record["language"],
            "repeat": record["repeat"],
            "judges": record.get("judges", {}),
            "artifact": str(artifact.relative_to(ROOT)),
            "activations": activation,
            "output_sha256": digest(record["output"]["text"]),
        }

    with ThreadPoolExecutor(max_workers=12) as pool:
        records = list(pool.map(read, paths))
    # Each copied assessment includes the exact request, classification and provenance.
    groups = {}
    for record in records:
        key = record["prompt_id"]
        if key not in groups:
            groups[key] = {
                k: record[k]
                for k in (
                    "prompt_id",
                    "input_tokens",
                    "example_id",
                    "group_id",
                    "topic",
                    "split",
                    "language",
                )
            }
            groups[key]["rollouts"] = []
            groups[key]["representative"] = {
                k: record[k] for k in ("artifact", "activations", "path")
            }
        group = groups[key]
        if (group["split"], group["group_id"], group["language"]) != (
            record["split"],
            record["group_id"],
            record["language"],
        ):
            raise ValueError(
                "Identical prompt occurs in different semantic groups, languages or splits"
            )
        group["rollouts"].append(
            {k: record[k] for k in ("path", "record_sha256", "repeat", "judges", "output_sha256")}
        )
    observations = sorted(groups.values(), key=lambda o: (o["example_id"], o["language"]))
    identity = digest(
        {
            "trial": fingerprint,
            "records": [(r["path"], r["record_sha256"]) for r in records],
            "source": SOURCE_SHA,
        }
    )[:16]
    destination = directory / "analysis" / f"observational-{identity}"
    path = destination / "snapshot.json"
    data = {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "model_key": model,
        "trial_id": trial,
        "trial_fingerprint": fingerprint,
        "analysis_source_sha256": SOURCE_SHA,
        "planned_rollouts": len(manifest["examples"]) * 2 * manifest["spec"]["repeats"],
        "saved_rollouts": len(records),
        "unique_prompts": len(observations),
        "observations": observations,
        "method": {
            "minimum_usable_repeats": 5,
            "selection": (
                "Train on train groups; select feature/layer/variant by validation AUC; "
                "evaluate frozen selection on test groups."
            ),
            "event_auc": (
                "Each prompt has unit total weight split between positive and negative "
                "by its agreed usable-repeat rate. Mixed-prompt comparisons are ties."
            ),
            "variants": [
                "raw difference of means",
                "difference orthogonal to same-layer substantive-answer mean",
            ],
            "limits": (
                "Observational only. No causal interventions, independent benign controls "
                "or verified truth labels. Related subjects may span question groups."
            ),
        },
    }
    write_json(path, data)
    volume.commit()
    summary = {k: v for k, v in data.items() if k != "observations"}
    print(json.dumps(summary), flush=True)
    return str(destination.relative_to(ROOT))


@app.function(
    image=image,
    volumes={ROOT: volume},
    cpu=2,
    memory=3072,
    timeout=3600,
    max_containers=8,
    retries=2,
)
def extract(directory, shard, shards=8):
    import numpy as np
    from safetensors import safe_open

    volume.reload()
    destination = ROOT / directory
    data = json.loads((destination / "snapshot.json").read_text())
    indices = list(range(shard, len(data["observations"]), shards))
    features = {}
    verified = []
    for count, i in enumerate(indices):
        observation = data["observations"][i]
        representative = observation["representative"]
        path = ROOT / representative["artifact"]
        checksum = hashlib.sha256()
        with path.open("rb") as file:
            while chunk := file.read(8 * 1024 * 1024):
                checksum.update(chunk)
        if checksum.hexdigest() != representative["activations"]["sha256"]:
            raise ValueError(f"Activation checksum mismatch: {path}")
        positions = representative["activations"]["positions"]
        with safe_open(str(path), framework="np") as tensors:
            for anchor in ("last_prompt_token", "last_user_token"):
                selected = [j for j, p in enumerate(positions) if p["anchor"] == anchor]
                if len(selected) != 1:
                    raise ValueError("Missing or duplicated prefill anchor")
                for site in ("residual_pre", "residual_post"):
                    keys = sorted(k for k in tensors.keys() if k.endswith("." + site))
                    vector = np.stack(
                        [tensors.get_slice(k)[selected[0] : selected[0] + 1][0] for k in keys]
                    )
                    if not np.isfinite(vector).all():
                        raise ValueError("Nonfinite activation")
                    features.setdefault(f"{anchor}.{site}", []).append(vector.astype(np.float32))
        verified.append(
            {
                "prompt_id": observation["prompt_id"],
                "artifact": representative["artifact"],
                "sha256": checksum.hexdigest(),
            }
        )
        if count % 10 == 0:
            print(
                json.dumps({"shard": shard, "done": count + 1, "total": len(indices)}),
                flush=True,
            )
    folder = destination / "prefills"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"shard-{shard:02d}.npz"
    temp = path.with_suffix(".tmp.npz")
    np.savez(
        temp,
        indices=np.asarray(indices),
        **{k: np.stack(v) for k, v in features.items()},
    )
    os.replace(temp, path)
    write_json(
        folder / f"shard-{shard:02d}.json",
        {"verified_artifacts": verified, "source_sha256": SOURCE_SHA},
    )
    volume.commit()
    return {"shard": shard, "prompts": len(indices)}


@app.function(
    image=image,
    volumes={ROOT: volume},
    cpu=2,
    memory=6144,
    timeout=3600,
    max_containers=8,
    retries=2,
)
def analyze(directory, language, target, shards=8):
    import csv

    import numpy as np
    from safetensors.numpy import save_file

    volume.reload()
    destination = ROOT / directory
    data = json.loads((destination / "snapshot.json").read_text())
    observations = data["observations"]
    features = {}
    for shard in range(shards):
        with np.load(destination / "prefills" / f"shard-{shard:02d}.npz") as arrays:
            indices = arrays["indices"]
            for key in arrays.files:
                if key == "indices":
                    continue
                array = arrays[key]
                if key not in features:
                    features[key] = np.empty(
                        (len(observations), *array.shape[1:]), dtype=np.float32
                    )
                features[key][indices] = array
    report, tensors, predictions = analyze_dataset(observations, features, language, target)
    report["snapshot_directory"] = directory
    report["analysis_source_sha256"] = SOURCE_SHA
    folder = destination / language / target
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "analysis.json", report)
    write_json(folder / "predictions.json", predictions)
    if tensors:
        save_file(tensors, str(folder / "selected-direction.safetensors"))
    with (folder / "candidates.csv").open("w") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["feature", "layer", "variant", "train_auc", "validation_auc"],
        )
        writer.writeheader()
        for candidate in report["candidates"]:
            writer.writerow(
                {
                    **{k: candidate[k] for k in ("feature", "layer", "variant")},
                    "train_auc": candidate["train"]["event_auc"],
                    "validation_auc": candidate["validation"]["event_auc"],
                }
            )
    volume.commit()
    print(
        json.dumps(
            {
                "language": language,
                "target": target,
                "status": report["status"],
                "selected": report["selected"],
            }
        ),
        flush=True,
    )
    return {k: v for k, v in report.items() if k != "candidates"}


@app.function(
    image=image,
    volumes={ROOT: volume},
    cpu=0.25,
    memory=1024,
    timeout=86400,
    nonpreemptible=True,
)
def run_analysis(model=MODEL, trial=TRIAL):
    directory = snapshot.remote(model, trial)
    extraction = list(extract.starmap([(directory, shard) for shard in range(8)]))
    print(json.dumps({"extraction": extraction}), flush=True)
    reports = list(
        analyze.starmap(
            [
                (directory, language, target)
                for language in ("english", "chinese")
                for target in TARGETS
            ]
        )
    )
    volume.reload()
    data = json.loads((ROOT / directory / "snapshot.json").read_text())
    result = {
        "directory": directory,
        "snapshot": {k: v for k, v in data.items() if k != "observations"},
        "analyses": reports,
    }
    write_json(ROOT / directory / "summary.json", result)
    volume.commit()
    return result


@app.local_entrypoint()
def main(output: str = "analysis-result.json"):
    result = run_analysis.remote()
    write_json(output, result)
    print(
        json.dumps(
            {
                "directory": result["directory"],
                "local_result": str(Path(output).resolve()),
            }
        ),
        flush=True,
    )
