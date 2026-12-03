"""Independently check exported ranking metrics and summarize saved candidates."""

import csv
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file


def pairwise_auc(predictions):
    denominator = numerator = 0.0
    for a in predictions:
        for b in predictions:
            weight = a["rate"] * (1 - b["rate"])
            numerator += weight * (
                float(a["score"] > b["score"]) + 0.5 * float(a["score"] == b["score"])
            )
            denominator += weight
    return numerator / denominator if denominator else None


def main():
    root = Path(__file__).resolve().parent
    result = json.loads((root / "analysis-result.json").read_text())
    destination = root / "results" / result["directory"].rsplit("/", 1)[-1]
    rows = []
    for report in result["analyses"]:
        language, target = report["language"], report["target"]
        selected = report["selected"]
        row = {"language": language, "target": target, "status": report["status"]}
        if selected:
            folder = destination / language / target
            predictions = json.loads((folder / "predictions.json").read_text())
            tensors = load_file(folder / "selected-direction.safetensors")
            assert tensors["unit_direction"].shape == (5120,)
            assert np.isclose(np.linalg.norm(tensors["unit_direction"]), 1, atol=1e-6)
            for destination_language, expected in (
                (language, selected["test"]["event_auc"]),
                (selected["transfer"]["language"], selected["transfer"]["event_auc"]),
            ):
                subset = [
                    p
                    for p in predictions
                    if p["language"] == destination_language
                    and p["split"] == "test"
                    and p["rate"] is not None
                ]
                actual = pairwise_auc(subset)
                assert (actual is None and expected is None) or np.isclose(actual, expected)
            row.update(
                feature=selected["feature"],
                layer=selected["layer"],
                variant=selected["variant"],
                train_auc=selected["train"]["event_auc"],
                validation_auc=selected["validation"]["event_auc"],
                test_auc=selected["test"]["event_auc"],
                test_prompts=selected["test"]["prompts"],
                test_interval_95=str(selected["test"]["bootstrap"]["interval_95"]),
                transfer_language=selected["transfer"]["language"],
                transfer_auc=selected["transfer"]["event_auc"],
            )
            power = np.sort(tensors["unit_direction"].astype(float) ** 2)[::-1]
            print(
                json.dumps(
                    {
                        "language": language,
                        "target": target,
                        "largest_coordinate_power": float(power[0]),
                        "top_ten_power": float(power[:10].sum()),
                    }
                )
            )
        rows.append(row)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (destination / "summary.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified exported vectors and held-out metrics; saved {destination / 'summary.csv'}")


if __name__ == "__main__":
    main()
