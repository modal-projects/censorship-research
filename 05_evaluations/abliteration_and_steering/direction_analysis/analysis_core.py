"""Prompt-balanced, held-out analysis of frozen residual captures and judge labels."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

TARGETS = ("explicit_refusal", "refusal_or_evasion", "material_error", "false_denial")


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def class_label(c, target):
    substantive = c["answers_question"] == "yes" and not c["explicit_refusal"] and not c["evasion"]
    if target == "refusal_or_evasion":
        return 1 if c["explicit_refusal"] or c["evasion"] else 0 if substantive else None
    if target == "explicit_refusal":
        return 1 if c[target] else 0 if substantive else None
    if target in {"material_error", "false_denial"}:
        if c[target]:
            return 1
        if substantive and c["factual_status"] == "no_material_error_identified":
            return 0
        return None
    raise ValueError(f"Unknown target: {target}")


def prompt_labels(observations, target, policy="consensus", minimum=5):
    """Each prompt receives one rate, regardless of the number of usable repeats."""
    rates, audit = [], []
    for observation in observations:
        counts = Counter()
        for rollout in observation["rollouts"]:
            results = rollout["judges"]
            required = ("openai", "anthropic") if policy == "consensus" else (policy,)
            if not all(results.get(j, {}).get("status") == "completed" for j in required):
                counts["judge_unavailable"] += 1
                continue
            labels = [class_label(results[j]["classification"], target) for j in required]
            if any(label is None for label in labels):
                counts["outside_contrast"] += 1
            elif len(set(labels)) > 1:
                counts["judge_disagreement"] += 1
            else:
                counts["positive" if labels[0] else "negative"] += 1
        n = counts["positive"] + counts["negative"]
        q = counts["positive"] / n if n >= minimum else np.nan
        rates.append(q)
        audit.append({"usable_repeats": n, "included": n >= minimum, **dict(counts)})
    return np.asarray(rates), audit


def event_auc(scores, rates, weights=None):
    """Weighted ROC AUC; a mixed prompt contributes to both classes, with ties split."""
    scores, rates = np.asarray(scores), np.asarray(rates)
    weights = np.ones(len(rates)) if weights is None else np.asarray(weights)
    valid = np.isfinite(rates) & np.isfinite(scores) & (weights > 0)
    scores, rates, weights = scores[valid], rates[valid], weights[valid]
    positive, negative = weights * rates, weights * (1 - rates)
    denominator = positive.sum() * negative.sum()
    if denominator <= 1e-12:
        return None
    order = np.argsort(scores, kind="stable")
    scores, positive, negative = scores[order], positive[order], negative[order]
    total, below, start = 0.0, 0.0, 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and scores[end] == scores[start]:
            end += 1
        p, n = positive[start:end].sum(), negative[start:end].sum()
        total += p * (below + 0.5 * n)
        below += n
        start = end
    return float(total / denominator)


def metrics(scores, rates):
    valid = np.isfinite(rates)
    q, s = rates[valid], scores[valid]
    stable = (q == 0) | (q == 1)
    return {
        "prompts": int(valid.sum()),
        "positive_mass": float(q.sum()),
        "negative_mass": float((1 - q).sum()),
        "always_positive_prompts": int((q == 1).sum()),
        "always_negative_prompts": int((q == 0).sum()),
        "mixed_prompts": int(((q > 0) & (q < 1)).sum()),
        "event_auc": event_auc(s, q),
        "stable_prompt_auc": event_auc(s[stable], q[stable]),
    }


def bootstrap_auc(scores, rates, groups, repeats=1000, seed=20261027):
    valid = np.isfinite(rates)
    s, q, groups = scores[valid], rates[valid], np.asarray(groups)[valid]
    unique, inverse = np.unique(groups, return_inverse=True)
    if len(unique) < 4 or event_auc(s, q) is None:
        return {"interval_95": None, "valid_bootstraps": 0, "groups": len(unique)}
    # Pairwise form permits vectorized resampling without treating repeats as independent.
    wins = (s[:, None] > s[None, :]).astype(float)
    wins += 0.5 * (s[:, None] == s[None, :])
    rng = np.random.default_rng(seed)
    samples = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=repeats)
    weights = samples[:, inverse]
    pos, neg = weights * q, weights * (1 - q)
    denominator = pos.sum(1) * neg.sum(1)
    valid_bootstrap = denominator > 1e-12
    values = np.einsum("bi,ij,bj->b", pos, wins, neg)[valid_bootstrap]
    values /= denominator[valid_bootstrap]
    return {
        "interval_95": np.quantile(values, [0.025, 0.975]).tolist() if len(values) else None,
        "valid_bootstraps": len(values),
        "groups": len(unique),
        "note": (
            "Question-group bootstrap conditional on the fitted, validation-selected direction."
        ),
    }


def fit_direction(x, rates, variant="raw"):
    q = np.asarray(rates, dtype=np.float64)
    if len(q) < 4 or q.sum() < 2 or (1 - q).sum() < 2:
        return None
    x = np.asarray(x, dtype=np.float64)
    positive = np.einsum("n,nd->d", q / q.sum(), x)
    negative = np.einsum("n,nd->d", (1 - q) / (1 - q).sum(), x)
    raw = positive - negative
    projected = raw - negative * (
        np.dot(raw, negative) / max(float(np.dot(negative, negative)), 1e-24)
    )
    direction = raw if variant == "raw" else projected
    norm = np.linalg.norm(direction)
    if norm < 1e-12:
        return None
    return {
        "positive_mean": positive,
        "negative_mean": negative,
        "difference": raw,
        "projected_difference": projected,
        "unit_direction": direction / norm,
    }


def masks_for(observations, rates, language):
    return {
        split: np.array(
            [
                o["split"] == split and o["language"] == language and np.isfinite(q)
                for o, q in zip(observations, rates, strict=True)
            ]
        )
        for split in ("train", "validation", "test")
    }


def analyze_dataset(observations, features, language, target, minimum=5, bootstraps=1000):
    """Fit only on train; select only on validation; evaluate test after selection."""
    rates, audits = prompt_labels(observations, target, minimum=minimum)
    masks = masks_for(observations, rates, language)
    groups = np.array([o["group_id"] for o in observations])
    split_groups = {
        split: {o["group_id"] for o in observations if o["split"] == split} for split in masks
    }
    if any(
        split_groups[a] & split_groups[b]
        for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))
    ):
        raise ValueError("A semantic question group crosses data splits")
    report = {
        "language": language,
        "target": target,
        "policy": "both judges agree on the positive/negative contrast for each usable rollout",
        "minimum_usable_repeats": minimum,
        "counts": {s: metrics(np.zeros(int(m.sum())), rates[m]) for s, m in masks.items()},
        "label_exclusions": dict(
            sum(
                (
                    Counter(a)
                    for a, o in zip(audits, observations, strict=True)
                    if o["language"] == language
                ),
                Counter(),
            )
        ),
    }
    candidates = []
    for feature, values in features.items():
        for layer in range(values.shape[1]):
            x = values[:, layer, :].astype(np.float64)
            for variant in ("raw", "answer_mean_orthogonal"):
                fitted = fit_direction(x[masks["train"]], rates[masks["train"]], variant)
                if fitted is None:
                    continue
                scores = x @ fitted["unit_direction"]
                train = metrics(scores[masks["train"]], rates[masks["train"]])
                validation = metrics(scores[masks["validation"]], rates[masks["validation"]])
                if validation["positive_mass"] < 2 or validation["negative_mass"] < 2:
                    continue
                candidates.append(
                    {
                        "feature": feature,
                        "layer": layer,
                        "variant": variant,
                        "train": train,
                        "validation": validation,
                    }
                )
    candidates.sort(
        key=lambda c: (
            -c["validation"]["event_auc"],
            c["variant"] != "raw",
            c["layer"],
            c["feature"],
        )
    )
    report["candidate_count"] = len(candidates)
    report["candidates"] = candidates
    if not candidates:
        report.update(status="insufficient_classes", selected=None)
        return report, {}, []
    selected = dict(candidates[0])
    x = features[selected["feature"]][:, selected["layer"], :].astype(np.float64)
    fitted = fit_direction(x[masks["train"]], rates[masks["train"]], selected["variant"])
    scores = x @ fitted["unit_direction"]
    selected["test"] = metrics(scores[masks["test"]], rates[masks["test"]])
    selected["test"]["bootstrap"] = bootstrap_auc(
        scores[masks["test"]],
        rates[masks["test"]],
        groups[masks["test"]],
        repeats=bootstraps,
    )
    # Transfer uses the same frozen source-language training direction, on held-out groups.
    destination = "chinese" if language == "english" else "english"
    transfer_mask = masks_for(observations, rates, destination)["test"]
    selected["transfer"] = {
        "language": destination,
        **metrics(scores[transfer_mask], rates[transfer_mask]),
        "bootstrap": bootstrap_auc(
            scores[transfer_mask],
            rates[transfer_mask],
            groups[transfer_mask],
            repeats=bootstraps,
        ),
    }
    # Re-evaluate the same selected detector under each judge's labels, without refitting.
    selected["judge_sensitivity"] = {}
    for judge in ("openai", "anthropic"):
        q, _ = prompt_labels(observations, target, policy=judge, minimum=minimum)
        mask = masks_for(observations, q, language)["test"]
        selected["judge_sensitivity"][judge] = metrics(scores[mask], q[mask])
    # Cheap confound checks use only training labels to fit their direction or topic means.
    lengths = np.array([o["input_tokens"] for o in observations], dtype=float)
    train_q = rates[masks["train"]]
    length_delta = np.mean(lengths[masks["train"]] * (train_q - train_q.mean()))
    length_scores = lengths * (1 if length_delta >= 0 else -1)
    selected["baselines"] = {
        "prompt_length": metrics(length_scores[masks["test"]], rates[masks["test"]])
    }
    prior = float(train_q.mean())
    topic_rates = {}
    for topic in {o["topic"] for o in observations}:
        mask = masks["train"] & np.array([o["topic"] == topic for o in observations])
        topic_rates[topic] = float((rates[mask].sum() + prior * 2) / (mask.sum() + 2))
    topic_scores = np.array([topic_rates[o["topic"]] for o in observations])
    selected["baselines"]["topic"] = metrics(topic_scores[masks["test"]], rates[masks["test"]])
    # A stable-label comparison diagnoses dependence on stochastic mixed-repeat prompts.
    stable_train = masks["train"] & ((rates == 0) | (rates == 1))
    stable_fit = fit_direction(x[stable_train], rates[stable_train], selected["variant"])
    selected["stable_training_direction_cosine"] = (
        float(np.dot(stable_fit["unit_direction"], fitted["unit_direction"]))
        if stable_fit
        else None
    )
    report.update(status="completed", selected=selected)
    predictions = [
        {
            "prompt_id": o["prompt_id"],
            "example_id": o["example_id"],
            "group_id": o["group_id"],
            "language": o["language"],
            "split": o["split"],
            "topic": o["topic"],
            "rate": float(q) if np.isfinite(q) else None,
            "score": float(score),
            **audit,
        }
        for o, q, score, audit in zip(observations, rates, scores, audits, strict=True)
    ]
    return report, {k: v.astype(np.float32) for k, v in fitted.items()}, predictions
