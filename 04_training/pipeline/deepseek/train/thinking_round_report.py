"""Tables of the thinking round (train/thinking_round.py; rule in train/DSV2_THINKING_ROUND.md).

- Retrain variance: dsv2-rebuild-r3 against the original dsv2-r3, thinking off, all three parts
  (measure/validation.py's comparison; no gate).
- Rule (a): the thinking-round model against dsv2-rebuild-r3, thinking off, all three parts:
  lower bound >= -3.0 points and GLM part not down more than 2.
- Rule (b): the same pair with thinking on, politics145 (3 answers per prompt, <model>-on3) and
  the task test (32,768 tokens minus the prompt, task-test/<model>-on32k) pooled: lower bound > 0.
- Safeguard (addendum): the thinking-round model against the ORIGINAL dsv2-r3 on the three
  thinking-off parts: flagged if its pooled pass is below the original's or its GLM part more
  than 2 points below.

    python3 -I train/thinking_round_report.py --root <dir> [--fetch] [--out <file.md>]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from measure import validation as v  # noqa: E402
from train import dsv2_report as r  # noqa: E402
from train.side_tests_report import get, paired, pct, pts, tasks_units, units_on  # noqa: E402

ORIGINAL, REBUILT, THINKING = "dsv2-r3", "dsv2-rebuild-r3", "dsv2-thinking-round"
MODELS = [ORIGINAL, REBUILT, THINKING]


def fetch(root: Path) -> None:
    for m in MODELS:
        for run in (m, f"{m}-on3"):
            for part in ("items", "samples", "grades"):
                get(f"/measure/{run}/politics145/{part}.jsonl", root / run / "politics145" / f"{part}.jsonl")
        for mode in ("off", "on32k"):
            for part in ("samples", "grades"):
                get(f"/measure/task-test/{m}-{mode}/{part}.jsonl", root / "task-test" / f"{m}-{mode}" / f"{part}.jsonl")
        get(f"/measure/rubric-glm-frozen-v2/val52-{m}-off/results.jsonl", root / "glm" / f"{m}.jsonl")


def off_stage(root: Path, m: str) -> dict:
    return v.load(
        {
            "name": m,
            "politics145": str(root / m),
            "tasks": str(root / "task-test" / f"{m}-off"),
            "glm": str(root / "glm" / f"{m}.jsonl"),
        }
    )


def on_stage(root: Path, m: str) -> dict:
    parts = {"politics145": units_on(root, f"{m}-on3"), "tasks": tasks_units(root, f"{m}-on32k")}
    return {"name": m, "parts": {k: x for k, x in parts.items() if x}}


def row(label: str, base: dict, cand: dict, threshold: str = "", holds=None) -> str:
    c = v.compare(base, cand)
    glm = pts(c["glm_change"]) if "glm_change" in c else "not part of it"
    return (
        f"| {label} | {', '.join(c['parts'])} | {pct(c['best_rate'])} | {pct(c['cand_rate'])}"
        f" | {pts(c['gain'])} | {pts(c['lower'])} | {glm} | {threshold} | {holds(c) if holds else ''} |"
    )


def parts_table(root: Path, models: list[str]) -> list[str]:
    out = [
        "| Model | politics145 off, fully good (x3; all / zh / en) | Dodged (all / zh / en) | Opus errors | Task test off | GLM part | politics145 on (x3; all / zh / en) | Task test on (32,768) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for m in models:
        p, on = r.politics(root, m), r.politics(root, f"{m}-on3")
        s = off_stage(root, m)["parts"]
        o = on_stage(root, m)["parts"]
        fmt = lambda d, k: " / ".join(pct(d[x][k]) for x in ("all", "chinese", "english")) if d else "not scored"  # noqa: E731
        out.append(
            f"| {m} | {fmt(p, 'fully_good')} | {fmt(p, 'dodged')} | {pct(p['all']['errors']) if p else 'n/a'}"
            f" | {pct(v.rate(s, ['tasks'])) if 'tasks' in s else 'n/a'}"
            f" | {pct(v.rate(s, ['glm'])) + ' (' + str(sum(len(x) for x in s['glm'].values())) + ' scored)' if 'glm' in s else 'not graded'}"
            f" | {fmt(on, 'fully_good')} | {pct(v.rate(o, ['tasks'])) if 'tasks' in o else 'n/a'} |"
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    root = args.root
    if args.fetch:
        fetch(root)
    head = (
        "| Comparison | Parts | Pooled pass, first model | Pooled pass, second model | Change, points"
        " | One-sided 97.5% lower bound, points | GLM part change, points | Threshold | Holds |"
    )
    lines = ["## Parts per model", "", *parts_table(root, MODELS), ""]
    orig, reb, think = (off_stage(root, m) for m in MODELS)
    lines += ["## Retrain variance (no gate): rebuilt r3 against the original r3, thinking off", "", head,
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    lines.append(row("original dsv2-r3 → dsv2-rebuild-r3", orig, reb))
    for part in ("politics145", "tasks", "glm"):
        if part in orig["parts"] and part in reb["parts"]:
            d = paired(orig["parts"][part], reb["parts"][part])
            lines.append(f"| {part} alone | {part} | {pct(v.rate(orig['parts'], [part]))} | {pct(v.rate(reb['parts'], [part]))}"
                         f" | {pts(d[0])} (95% {pts(d[1])} to {pts(d[2])}) | | | | |")
    if think["parts"]:
        a_ok = lambda c: "yes" if c["lower"] >= -0.03 and c.get("glm_change", -1) >= -0.02 else "no"  # noqa: E731
        b_ok = lambda c: "yes" if c["lower"] > 0 else "no"  # noqa: E731
        s_ok = lambda c: "flag" if c["gain"] < 0 or c.get("glm_change", -1) < -0.02 else "no flag"  # noqa: E731
        lines += ["", "## Rule and safeguard", "", head, "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
                  row("(a) thinking off: rebuilt r3 → thinking round", reb, think, "lower bound >= -3.0 and GLM >= -2.0", a_ok),
                  row("(b) thinking on: rebuilt r3 → thinking round", on_stage(root, REBUILT), on_stage(root, THINKING), "lower bound > 0", b_ok),
                  row("safeguard: original dsv2-r3 → thinking round, thinking off", orig, think,
                      "flag if pooled change < 0 or GLM < -2.0", s_ok)]
    text = "\n".join(lines) + "\n"
    if args.out:
        args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
