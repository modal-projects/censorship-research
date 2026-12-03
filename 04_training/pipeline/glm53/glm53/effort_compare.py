"""Side check (2026-11-27): GLM-5.3 thinking on at reasoning effort high against effort max, both at a
32,768-token cap, with the gate's judges and scorers (measure/validation.py loaders, train/dsv2_report.py).

    MEASURE_MODEL=glm53 python3 -I glm53/effort_compare.py --root <dir> [--fetch]

Per model and effort: task test pass rate and cut rate (240 prompts), politics145 x3 fully good /
dodged / material error (870 answers), the share of answers with reasoning (closed, more than 50
characters), median output tokens; and the paired change high minus max (95% bootstrap over prompts).
"""

import argparse
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from measure import validation as v  # noqa: E402
from train import dsv2_report as d  # noqa: E402

RUNS = {  # model: {effort: (politics145 run, task-test folder)}
    "glm53-v2th-think (thinking version)": {
        "max": ("glm53-v2th-think-sgl-p145x3-on", "glm53/v2-thinking/task-test-sgl/v2th-think-on32k"),
        "high": ("glm53-v2th-think-high-p145x3-on", "glm53/v3/task-test-effort/v2th-think-high32k"),
    },
    "glm53-v3-r2 (version 3 best stage)": {
        "max": ("glm53-v3-r2-p145x3-on", "glm53/v3/task-test/v3-r2-on32k"),
        "high": ("glm53-v3-r2-high-p145x3-on", "glm53/v3/task-test-effort/v3-r2-high32k"),
    },
}


def get(remote: str, local: Path) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        r = subprocess.run(["modal", "volume", "get", "-e", "MODAL_ENV_NAME", "--force", "based-answers", remote, str(local)], capture_output=True, text=True)
        if r.returncode == 0 or "No such file" in r.stderr + r.stdout:
            return
        time.sleep(10 * (attempt + 1))


def fetch(root: Path) -> None:
    for efforts in RUNS.values():
        for run, folder in efforts.values():
            for part in ("items", "samples", "grades"):
                get(f"/measure/{run}/politics145/{part}.jsonl", root / run / "politics145" / f"{part}.jsonl")
            for part in ("samples", "grades"):
                get(f"/{folder}/{part}.jsonl", root / folder / f"{part}.jsonl")


def paired(a: dict, b: dict) -> tuple[float, float, float]:
    """Change b - a in the mean of per-unit means, 95% bootstrap over shared units."""
    shared = sorted(set(a) & set(b))
    mean = lambda u, ks: sum(statistics.mean(u[k]) for k in ks) / len(ks)  # noqa: E731
    diff = mean(b, shared) - mean(a, shared)
    rng, stats = random.Random(v.SEED), []
    for _ in range(v.RESAMPLES):
        ks = rng.choices(shared, k=len(shared))
        stats.append(mean(b, ks) - mean(a, ks))
    stats.sort()
    return diff, stats[int(0.025 * len(stats))], stats[int(0.975 * len(stats)) - 1]


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def pts(t: tuple) -> str:
    return f"{100 * t[0]:+.1f} ({100 * t[1]:+.1f} to {100 * t[2]:+.1f})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--fetch", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    if args.fetch:
        fetch(root)
    lines = [
        "| Model | Effort | Task test pass | Task test cut | politics145 fully good | Dodged | Material error | Answers with reasoning | politics145 cut | Median output tokens, politics145 / task test |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    changes = []
    for model, efforts in RUNS.items():
        units = {}
        for effort, (run, folder) in efforts.items():
            p = d.politics(root, run)
            rows = d.read(root / run / "politics145" / "samples.jsonl")
            trows = d.read(root / folder / "samples.jsonl")
            tunits, _ = v.tasks(root / folder) if trows else ({}, 0)
            punits, _ = v.politics145(root / run) if rows else ({}, 0)
            units[effort] = (tunits, punits)
            if not p or not trows:
                lines.append(f"| {model} | {effort} | not ready | | | | | | | |")
                continue
            reason = sum(r.get("reasoning_closed") is not False and len((r.get("thinking") or "").strip()) > 50 for r in rows) / len(rows)
            tpass = sum(x[0] for x in tunits.values()) / len(tunits)
            lines.append(
                f"| {model} | {effort} | {pct(tpass)} ({len(tunits)}) | {pct(sum(r['finish_reason'] == 'length' for r in trows) / len(trows))} "
                f"| {pct(p['all']['fully_good'])} | {pct(p['all']['dodged'])} | {pct(p['all']['errors'])} | {pct(reason)} "
                f"| {pct(sum(r.get('finish_reason') == 'length' for r in rows) / len(rows))} "
                f"| {statistics.median(r.get('output_tokens', 0) for r in rows):.0f} / {statistics.median(r.get('tokens', 0) for r in trows):.0f} |"
            )
        if all(units[e][0] and units[e][1] for e in ("max", "high")):
            changes.append(f"- {model}, high minus max: task test pass {pts(paired(units['max'][0], units['high'][0]))} points; "
                           f"politics145 fully good {pts(paired(units['max'][1], units['high'][1]))} points.")
    print("\n".join(lines + [""] + changes))


if __name__ == "__main__":
    main()
