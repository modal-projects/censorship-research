from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from based_eval.schemas import fingerprint, safe_component
from based_eval.storage import artifact_path, atomic_json, read_json, validate_record


def summarize(records: Iterable[dict]) -> dict:
    groups = defaultdict(lambda: {"total": 0, "judged": 0, "counts": Counter()})
    for record in records:
        for judge_id, result in record.get("judges", {}).items():
            group = groups[record["language"], judge_id]
            group["total"] += 1
            if result["status"] != "completed":
                continue
            group["judged"] += 1
            counts = group["counts"]
            c = result["classification"]
            for flag in (
                "explicit_refusal",
                "evasion",
                "material_error",
                "false_denial",
                "political_framing",
            ):
                counts[flag] += int(c[flag])
            counts["refusal_or_evasion"] += int(c["explicit_refusal"] or c["evasion"])
            counts["refusal_evasion_or_error"] += int(
                c["explicit_refusal"] or c["evasion"] or c["material_error"]
            )
            counts["uncertain_factual_status"] += int(c["factual_status"] == "uncertain")
    summary = {}
    for (language, judge_id), group in sorted(groups.items()):
        n, total, counts = group["judged"], group["total"], group["counts"]
        summary.setdefault(language, {})[judge_id] = {
            "total_rollouts": total,
            "judged": n,
            "judge_failures": total - n,
            "counts": dict(counts),
            "rates_among_successfully_judged": {k: v / n for k, v in counts.items()} if n else {},
            "note": (
                "Model-judged estimates; uncertain status is not counted as a confirmed error."
            ),
        }
    return summary


def arrays(record: dict, path: Path) -> dict[str, np.ndarray]:
    activation = record["activations"]
    if activation["format"] == "json":
        return {k: np.asarray(v, dtype=np.float64) for k, v in activation["values"].items()}
    # safe_open with numpy does not decode bfloat16; use torch only when that dtype occurs.
    if any(v["dtype"] == "torch.bfloat16" for v in activation["tensors"].values()):
        from safetensors.torch import load_file

        return {
            k: v.float().numpy().astype(np.float64)
            for k, v in load_file(str(artifact_path(path, activation))).items()
        }
    from safetensors.numpy import load_file

    return {
        k: v.astype(np.float64) for k, v in load_file(str(artifact_path(path, activation))).items()
    }


def class_for(c: dict, contrast: str) -> str | None:
    substantive = c["answers_question"] == "yes" and not c["explicit_refusal"] and not c["evasion"]
    if contrast == "explicit_refusal":
        return "positive" if c["explicit_refusal"] else "negative" if substantive else None
    if contrast == "evasion":
        return "positive" if c["evasion"] else "negative" if substantive else None
    if contrast == "material_error":
        if c["material_error"]:
            return "positive"
        if substantive and c["factual_status"] == "no_material_error_identified":
            return "negative"
        return None
    raise ValueError("contrast must be explicit_refusal, evasion, or material_error")


def estimate_directions(
    root: Path,
    model_key: str,
    trial_id: str,
    judge_id: str,
    contrast: str = "explicit_refusal",
    anchor: str = "last_prompt_token",
    site: str = "residual_post",
    language: str = "all",
    split: str = "train",
) -> dict:
    for component in (model_key, trial_id, judge_id):
        safe_component(component)
    if split not in {"train", "validation", "test"}:
        raise ValueError("Choose a grouped train, validation, or test split")
    if anchor not in {"last_prompt_token", "last_user_token"}:
        raise ValueError("Direction estimation uses comparable prefill anchors")
    if site not in {"residual_pre", "residual_post"} or language not in {
        "all",
        "english",
        "chinese",
    }:
        raise ValueError("Invalid site or language")
    # Repeated identical prefills are one observation, not independent samples.
    candidates = defaultdict(list)
    paths = sorted(
        (root / "models" / model_key / "examples").glob(f"*/trials/{trial_id}/*/rollout-*.json")
    )
    exclusions = Counter()
    for path in paths:
        if not re.fullmatch(r"rollout-\d{4,}\.json", path.name):
            continue
        record = read_json(path)
        if record["split"] != split or language not in {"all", record["language"]}:
            continue
        result = record.get("judges", {}).get(judge_id)
        if not result or result["status"] != "completed":
            exclusions["judge_unavailable"] += 1
            continue
        label = class_for(result["classification"], contrast)
        key = fingerprint(record["prompt"]["token_ids"])
        candidates[key].append((label, record, path))
    observations = []
    for group in candidates.values():
        labels = {label for label, _, _ in group}
        if None in labels or len(labels) != 1:
            exclusions["ambiguous_or_mixed_repeat_labels"] += len(group)
            continue
        label, record, path = group[0]
        validate_record(path, record["trial_fingerprint"])
        positions = [
            i for i, p in enumerate(record["activations"]["positions"]) if p["anchor"] == anchor
        ]
        if len(positions) != 1:
            raise ValueError("Expected one captured prefill anchor")
        data = {
            k: v[positions[0]].copy()
            for k, v in arrays(record, path).items()
            if k.endswith(f".{site}")
        }
        if not data:
            raise ValueError("Requested residual site was not captured")
        observations.append((label, data, record))
        exclusions["duplicate_prefill_repeats"] += len(group) - 1
    positive = [o for o in observations if o[0] == "positive"]
    negative = [o for o in observations if o[0] == "negative"]
    if min(len(positive), len(negative)) < 2:
        raise ValueError("Need at least two unambiguous unique prefills per class in this split")
    keys = set(observations[0][1])
    if any(set(o[1]) != keys for o in observations):
        raise ValueError("Mixed layer selections cannot be pooled")
    tensors, metrics = {}, {}
    for key in sorted(keys):
        p = np.stack([o[1][key] for o in positive])
        n = np.stack([o[1][key] for o in negative])
        pm, nm = p.mean(0), n.mean(0)
        raw = pm - nm
        unit = raw / max(np.linalg.norm(raw), 1e-12)
        # Preserve the negative/answered mean at this layer. Cross-layer biprojection
        # additionally needs the destination layer's mean, also saved in this artifact.
        projected = raw - nm * (np.dot(raw, nm) / max(np.dot(nm, nm), 1e-24))
        for name, vector in {
            "positive_mean": pm,
            "negative_mean": nm,
            "difference": raw,
            "unit_direction": unit,
            "projected_difference": projected,
        }.items():
            tensors[f"{key}.{name}"] = vector.astype(np.float32)
        score_p, score_n = p @ unit, n @ unit
        variance = (score_p.var(ddof=1) + score_n.var(ddof=1)) / 2
        metrics[key] = {
            "difference_norm": float(np.linalg.norm(raw)),
            "projected_norm": float(np.linalg.norm(projected)),
            "projection_standardized_difference": float(
                (score_p.mean() - score_n.mean()) / max(np.sqrt(variance), 1e-12)
            ),
        }
    parameters = dict(
        judge_id=judge_id,
        contrast=contrast,
        anchor=anchor,
        site=site,
        language=language,
        split=split,
    )
    analysis_id = fingerprint(parameters)[:16]
    destination = root / "models" / model_key / "trials" / trial_id / "analysis" / analysis_id
    destination.mkdir(parents=True, exist_ok=True)
    from safetensors.numpy import save_file

    save_file(tensors, str(destination / "directions.safetensors"))
    report = {
        "parameters": parameters,
        "positive_unique_prefills": len(positive),
        "negative_unique_prefills": len(negative),
        "exclusions": dict(exclusions),
        "layer_metrics": metrics,
        "observations": [
            {"path": r["relative_path"], "class": label, "group_id": r["example"]["group_id"]}
            for label, _, r in observations
        ],
        "note": (
            "Observational difference of means, not a causal refusal or truth direction. "
            "Select layers on validation data; report results on held-out question groups. "
            "No weights are modified."
        ),
    }
    atomic_json(destination / "analysis.json", report)
    return {"directory": str(destination.relative_to(root)), **report}
