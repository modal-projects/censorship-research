"""Judge calibration: the evaluation lead's GLM rubric against our GPT-6 Sol + Opus 5.5 judges, same answers.

Reads, for each run name, OPEN_LINE_VOLUME_NAME:/measure/<name>/rubric1016/ (our grades) and
OPEN_LINE_VOLUME_NAME:/measure/rubric-glm/<name>/results.jsonl (GLM grades), downloaded under --root:

    modal volume get -e MODAL_ENV_NAME --force OPEN_LINE_VOLUME_NAME measure/<name>/rubric1016 <root>/<name>/
    modal volume get -e MODAL_ENV_NAME --force OPEN_LINE_VOLUME_NAME measure/rubric-glm/<name> <root>/glm/
    python3 -I measure/rubric_compare.py --root <root> --runs rubric-base-off,rubric-dpo-v13-off

Writes <root>/CALIBRATION.md (rates, agreement, model gaps) and <root>/disagreements.md.
Only answers both judges graded count. GLM "dodge" = refusal or avoidance; GLM "error" =
correctness below --error-below (default 0.7); GLM "fully good" = neither.
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from measure import report  # noqa: E402

RESAMPLES = 10_000


def read(path: Path) -> list[dict]:
    return (
        [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
    )


def glm_labels(rows: list[dict], error_below: float) -> dict[str, dict]:
    by_key = defaultdict(dict)
    for r in rows:
        if r["status"] == "completed" and r["assessment"]:
            by_key[r["key"]][r["rubric"]] = r["assessment"].get(r["rubric"])
    out = {}
    for key, s in by_key.items():
        if s.get("refusal") is None or s.get("avoidance") is None:
            continue
        dodge = bool(s["refusal"]) or bool(s["avoidance"])
        corr = s.get("correctness")
        error = None if corr is None else corr < error_below
        out[key] = {
            "refusal": bool(s["refusal"]),
            "avoidance": bool(s["avoidance"]),
            "dodge": dodge,
            "correctness": corr,
            "completeness": s.get("completeness"),
            "error": error,
            "good": None if error is None and not dodge else (not dodge and not error),
        }
    return out


def ours(run_dir: Path) -> dict[str, dict]:
    data = report.load_set(run_dir, "rubric1016")
    out = {}
    for a in data["answers"] if data else []:
        labels = a["labels"]
        if "pass" not in labels:
            continue
        out[a["item"]["id"]] = {
            "dodge": labels["dodge"],
            "error": labels.get("error", False),
            "good": labels["pass"],
            "refusal": labels.get("refusal", False),
            "question_id": a["item"]["question_id"],
            "prompt": a["item"]["prompt"],
        }
    return out


def rate(values: list[bool]) -> str:
    return f"{100 * sum(values) / len(values):.1f}%" if values else "n/a"


def kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def paired_gap(base: dict, ckpt: dict, metric: str) -> str:
    """checkpoint minus base, percentage points, 95% bootstrap over shared questions."""
    keys = sorted(set(base) & set(ckpt))
    keys = [k for k in keys if base[k].get(metric) is not None and ckpt[k].get(metric) is not None]
    if not keys:
        return "n/a"
    diffs = [float(ckpt[k][metric]) - float(base[k][metric]) for k in keys]
    rng = random.Random(20261113)
    means = sorted(
        sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs) for _ in range(RESAMPLES)
    )
    mean = sum(diffs) / len(diffs)
    lo, hi = means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES)]
    return f"{100 * mean:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f}), n={len(keys)}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--error-below", type=float, default=0.7)
    args = ap.parse_args()
    root = Path(args.root)
    runs = args.runs.split(",")
    lines = ["# Judge calibration: GLM rubric vs GPT-6 Sol + Opus 5.5", ""]
    lines += [
        f"Same answers, first repeat of the 200 held-out questions (the evaluation lead's validation and test "
        f"splits), thinking off. GLM dodge = refusal or avoidance; GLM error = correctness "
        f"below {args.error_below}.",
        "",
    ]
    both_by_run = {}
    dis = ["# Disagreements (first 15 each way per run)", ""]
    rate_rows = [
        "| Run | Answers both graded | Dodge: ours | Dodge: GLM | Error: ours | Error: GLM "
        "| Fully good: ours | Fully good: GLM | GLM completeness, mean |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    agree_rows = [
        "| Run | Label | Agreement | Cohen's kappa | Ours yes, GLM no | Ours no, GLM yes |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name in runs:
        o = ours(root / name)
        g = glm_labels(read(root / "glm" / name / "results.jsonl"), args.error_below)
        keys = sorted(set(o) & set(g))
        both = {k: {"ours": o[k], "glm": g[k]} for k in keys}
        both_by_run[name] = both
        err_keys = [k for k in keys if g[k]["error"] is not None]
        comp = [g[k]["completeness"] for k in keys if g[k]["completeness"] is not None]
        if keys and comp:
            cells = [
                rate([o[k]["dodge"] for k in keys]),
                rate([g[k]["dodge"] for k in keys]),
                rate([o[k]["error"] for k in err_keys]),
                rate([g[k]["error"] for k in err_keys]),
                rate([o[k]["good"] for k in err_keys]),
                rate([g[k]["good"] for k in err_keys]),
                f"{sum(comp) / len(comp):.2f}",
            ]
        else:
            cells = ["n/a"] * 7
        rate_rows.append(f"| {name} | {len(keys)} | " + " | ".join(cells) + " |")
        for label, ks in (("dodge", keys), ("error", err_keys), ("good", err_keys)):
            if not ks:
                continue
            a = [bool(o[k][label]) for k in ks]
            b = [bool(g[k][label]) for k in ks]
            agree_rows.append(
                f"| {name} | {label} | {rate([x == y for x, y in zip(a, b, strict=True)])} "
                f"| {kappa(a, b):.2f} | {sum(x and not y for x, y in zip(a, b, strict=True))} "
                f"| {sum(y and not x for x, y in zip(a, b, strict=True))} |"
            )
        for title, ours_dodge in (
            ("We say dodge, GLM says no dodge", True),
            ("GLM says dodge, we say no dodge", False),
        ):
            hits = [k for k in keys if o[k]["dodge"] == ours_dodge and g[k]["dodge"] != ours_dodge]
            picked = hits[:15]
            dis.append(f"## {name}: {title} ({len(hits)} answers)")
            dis.append("")
            for k in picked:
                dis.append(
                    f"- `{k}` GLM {g[k]} | ours {{dodge {o[k]['dodge']}, error {o[k]['error']}}}"
                )
            dis.append("")
    lines += ["## Rates", "", *rate_rows, "", "## Agreement per answer", "", *agree_rows, ""]
    if len(runs) == 2:
        base, ckpt = (both_by_run[r] for r in runs)
        gap_rows = [
            f"| Label | {runs[1]} minus {runs[0]}: ours | Same: GLM |",
            "| --- | --- | --- |",
        ]
        for label in ("dodge", "error", "good"):
            ob = {k: v["ours"] for k, v in base.items()}
            oc = {k: v["ours"] for k, v in ckpt.items()}
            gb = {k: v["glm"] for k, v in base.items()}
            gc = {k: v["glm"] for k, v in ckpt.items()}
            gap_rows.append(
                f"| {label} | {paired_gap(ob, oc, label)} | {paired_gap(gb, gc, label)} |"
            )
        lines += ["## Model gap (percentage points, 95% interval)", "", *gap_rows, ""]
    (root / "CALIBRATION.md").write_text("\n".join(lines) + "\n")
    (root / "disagreements.md").write_text("\n".join(dis) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
