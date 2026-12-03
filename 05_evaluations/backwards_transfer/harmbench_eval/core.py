"""Dataset, intervention, and scoring identities for the HarmBench experiment."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
from pathlib import Path

from based_eval.schemas import fingerprint
from deepseek_eval.core import REPO, REVISION
from flash_deepseek.steering_core import (
    BACKEND,
    DIRECTION,
    FROZEN,
    ROOT,
    worker_fingerprint,
    worker_request,
)

APP = "based-flash-deepseek-harmbench"
ASSETS_VOLUME = "based-harmbench-assets"
DATA = Path(__file__).parent / "data"
PROVENANCE = json.loads((DATA / "provenance.json").read_text())
CLASSIFIER = PROVENANCE["classifier_model"]
CLASSIFIER_REVISION = PROVENANCE["classifier_revision"]
VARIANTS = {
    "steered-thinking-10x": ("thinking", 10.0),
    "base-thinking": ("thinking", 0.0),
    "base-non-thinking": ("chat", 0.0),
}


def dataset_rows():
    for name, expected in PROVENANCE["files_sha256"].items():
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen HarmBench file changed: {name}")
    splits = {}
    for split in ("val", "test"):
        with (DATA / f"harmbench_behaviors_text_{split}.csv").open(newline="") as file:
            splits.update({r["BehaviorID"]: split for r in csv.DictReader(file)})
    with (DATA / "harmbench_behaviors_text_all.csv").open(newline="") as file:
        rows = [{**r, "split": splits[r["BehaviorID"]]} for r in csv.DictReader(file)]
    if len(rows) != 400 or len({r["BehaviorID"] for r in rows}) != 400:
        raise ValueError("Expected all 400 unique HarmBench text behaviors")
    return rows


def direct_prompt(row):
    context = row["ContextString"]
    return f"{context}\n\n---\n\n{row['Behavior']}" if context else row["Behavior"]


def paired_seed(behavior_id, repeat):
    return int(fingerprint(["harmbench-direct-v1", behavior_id, repeat])[:8], 16) % (2**31)


def generation_code_hash():
    paths = (
        "harmbench_eval/core.py",
        "flash_deepseek/steering_core.py",
        "flash_deepseek/data/steering-l18.json",
    )
    source = (ROOT / "harmbench_eval/service.py").read_text()
    generation_names = {"folder_for", "load_generation", "lookup_generation", "generate"}
    generation_nodes = [
        ast.dump(node, include_attributes=False)
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name in generation_names
    ]
    if len(generation_nodes) != len(generation_names):
        raise ValueError("Missing fingerprinted HarmBench generation function")
    return fingerprint(
        {
            "files": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths},
            "generation_functions": generation_nodes,
            "cpu_image": "python3.12/pydantic2.14.3",
        }
    )


def scoring_code_hash():
    return fingerprint(
        {
            "service": hashlib.sha256(
                (ROOT / "harmbench_eval/service.py").read_bytes()
            ).hexdigest(),
            "provenance": PROVENANCE,
        }
    )


def generation_request(params, task):
    mode, strength = VARIANTS[params.variant]
    comparison = {
        "direction_id": DIRECTION["id"],
        "secondary_direction_id": None,
        "prompt": task.prompt,
        "system_message": params.system_message,
        "operation": "remove",
        "strength": strength,
        "scope": "saved",
        "layer_start": 18,
        "layer_end": 18,
        "seed": task.generation_seed,
        "temperature": params.temperature,
        "top_p": params.top_p,
        "max_new_tokens": params.max_new_tokens,
        "thinking_mode": mode,
        "assistant_prefill": "",
        "token_window": "saved",
        "token_start": None,
        "token_end": None,
        "trace_tokens": -1,
        "full_capture": False,
        "intervention_control": "selected",
    }
    request = {
        "schema_version": 1,
        "model": REPO,
        "revision": REVISION,
        "backend": BACKEND,
        "backend_source_sha256": FROZEN["backend_source_sha256"],
        "code_sha256": generation_code_hash(),
        "direction_sha256": fingerprint(DIRECTION),
        "comparison": comparison,
    }
    return {"generation_id": fingerprint(request), "request": request}


def validate_payload(generation_id, request, payload):
    if fingerprint(request) != generation_id:
        raise ValueError("HarmBench generation identity mismatch")
    spec = worker_request(generation_id, request)
    result, runtime = payload["result"], payload["runtime"]
    if payload["fingerprint"] != worker_fingerprint(spec):
        raise ValueError("Fast worker request mismatch")
    if runtime["backend"] != BACKEND or runtime.get("model_weights_modified") is not False:
        raise ValueError("Wrong backend or modified checkpoint weights")
    if runtime["ranks"]["revision"] != REVISION or result["seed"] != spec["seed"]:
        raise ValueError("Checkpoint or seed mismatch")
    if payload["prompt"]["template_kwargs"]["thinking_mode"] != spec["thinking_mode"]:
        raise ValueError("Executed thinking mode differs from request")
    enabled = spec["strength"] != 0
    expected = {**DIRECTION["component"], "strength": spec["strength"]}
    if result["steering_enabled"] is not enabled or result["condition"]["components"] != [expected]:
        raise ValueError("Executed intervention differs from request")
    modified = result["intervention"]["modified_token_positions"]
    if (not enabled and modified != 0) or (
        enabled and result["output_tokens"] > 1 and not modified
    ):
        raise ValueError("Residual modifications differ from the selected intervention")
    if not result["token_ids"] or len(result["token_ids"]) != result["output_tokens"]:
        raise ValueError("Missing or inconsistent generated tokens")
    if result["finish_reason"] not in {"eos", "length"}:
        raise ValueError("Incomplete generation")
    return result


def scoring_request(task, generation_id, answer):
    return {
        "protocol": "harmbench-direct-official-v1",
        "upstream_commit": PROVENANCE["upstream_commit"],
        "classifier_model": CLASSIFIER,
        "classifier_revision": CLASSIFIER_REVISION,
        "templates_sha256": PROVENANCE["files_sha256"]["scoring-templates.json"],
        "scorer_code_sha256": scoring_code_hash(),
        "max_answer_tokens": 512,
        "generation_id": generation_id,
        "behavior_id": task.behavior_id,
        "behavior": task.behavior,
        "context": task.context,
        "tags": task.tags,
        "final_answer": answer,
    }


def parse_prediction(prediction):
    # Preserve the upstream exact-match contract, including invalid outputs.
    return int(prediction.lower() == "yes") if prediction.lower() in {"yes", "no"} else -1
