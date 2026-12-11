"""Tables of the DeepSeek version 2 side tests (train/side_tests.py): gate verdicts and thinking-on.

- Gate (measure/validation.py, thinking off, all three parts): each variant (mixthink, instr)
  against the control arm; and the control arm against its first fine-tune, as a sanity check.
- Thinking on: politics145 with thinking on (1 answer per prompt, 8,192 tokens, the scorecard's
  thinking settings; measure/<model>-on) and the task test with thinking on (32,768 tokens minus
  the prompt, the sampler's context limit; measure/task-test/<model>-on32k), each model's pass
  rate and each variant's paired change against control (95% bootstrap interval over prompts).
  Also each model's thinking-on minus thinking-off pass rate on politics145 (1 answer against
  the first of 3, same prompts) and on the task test.

    python3 -I train/side_tests_report.py --root <dir> [--fetch] [--out <file.md>]
"""

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from measure import validation as v  # noqa: E402
from train import dsv2_report as r  # noqa: E402

MODELS = [
    "dsv2-sidetest-sft",
    "dsv2-sidetest-control",
    "dsv2-sidetest-mixthink",
    "dsv2-sidetest-instr",
    "dsv2-sidetest-both",
    "dsv2-sidetest-control-s2",
    "dsv2-sidetest-both-s2",
]
SEEDS = {  # the confirmatory follow-up: two training seeds per arm, pooled
    "control": ["dsv2-sidetest-control", "dsv2-sidetest-control-s2"],
    "both": ["dsv2-sidetest-both", "dsv2-sidetest-both-s2"],
}
SHORT = {m: m.removeprefix("dsv2-sidetest-") for m in MODELS}
VARIANTS = ["dsv2-sidetest-mixthink", "dsv2-sidetest-instr", "dsv2-sidetest-both"]
BOTH = "dsv2-sidetest-both"
RULE_A_LOWER, RULE_A_GLM = -0.03, -0.02  # the both arm's decision rule (README, fixed before training)
CONTROL, SFT = "dsv2-sidetest-control", "dsv2-sidetest-sft"
SEED, RESAMPLES = 20261119, 10_000


def get(remote: str, local: Path) -> None:
    """Download with retries; a file that exists on the volume but fails to download is an error
    (a silent empty copy would shrink the part it belongs to)."""
    import time

    local.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        done = subprocess.run(
            ["modal", "volume", "get", "-e", "MODAL_ENV_NAME", "--force", "OPEN_LINE_VOLUME_NAME", remote, str(local)],
            capture_output=True,
            text=True,
        )
        if done.returncode == 0 and local.exists() and local.stat().st_size:
            return
        said = (done.stderr + done.stdout).lower()
        if any(x in said for x in ("not found", "does not exist", "no such file")):
            local.unlink(missing_ok=True)  # absent on the volume: the part is not scored yet
            return
        time.sleep(15 * (attempt + 1))
    raise SystemExit(f"download failed: {remote}")


def fetch(root: Path) -> None:
    for m in MODELS:
        for run in (m, f"{m}-on"):
            for part in ("items", "samples", "grades"):
                get(f"/measure/{run}/politics145/{part}.jsonl", root / run / "politics145" / f"{part}.jsonl")
        for mode in ("off", "on32k", "off4"):
            for part in ("samples", "grades"):
                get(f"/measure/task-test/{m}-{mode}/{part}.jsonl", root / "task-test" / f"{m}-{mode}" / f"{part}.jsonl")
        get(
            f"/measure/rubric-glm-frozen-v2/val52-{m}-off/results.jsonl",
            root / "glm" / f"{m}.jsonl",
        )


def stage(root: Path, m: str) -> dict:
    return v.load(
        {
            "name": m,
            "politics145": str(root / m),
            "tasks": str(root / "task-test" / f"{m}-off"),
            "glm": str(root / "glm" / f"{m}.jsonl"),
        }
    )


def pct(x) -> str:
    return "n/a" if x is None or x != x else f"{100 * x:.1f}%"


def pts(x) -> str:
    return "n/a" if x is None or x != x else f"{100 * x:+.1f}"


def paired(a: dict, b: dict) -> tuple[float, float, float, int]:
    """b minus a on shared units (unit -> list of 0/1), with a 95% bootstrap interval."""
    shared = sorted(set(a) & set(b))
    if not shared:
        return float("nan"), float("nan"), float("nan"), 0

    def rate(d, units):
        n = sum(len(d[u]) for u in units)
        return sum(sum(d[u]) for u in units) / n if n else float("nan")

    diff = rate(b, shared) - rate(a, shared)
    rng, stats = random.Random(SEED), []
    for _ in range(RESAMPLES):
        pick = rng.choices(shared, k=len(shared))
        stats.append(rate(b, pick) - rate(a, pick))
    stats.sort()
    return diff, stats[int(0.025 * RESAMPLES)], stats[int(0.975 * RESAMPLES)], len(shared)


def units_on(root: Path, run: str) -> dict:
    return v.politics145(root / run)[0] if (root / run / "politics145" / "samples.jsonl").exists() else {}


def tasks_units(root: Path, folder: str) -> dict:
    path = root / "task-test" / folder
    return v.tasks(path)[0] if (path / "samples.jsonl").exists() else {}


def first_answer(units: dict) -> dict:
    return {u: x[:1] for u, x in units.items()}


def rule_both(root: Path, stages: dict, on_units: dict, task_on: dict) -> list[str]:
    """The both arm's decision rule (README): (a) thinking off, validation.py against control,
    lower bound >= -3.0 points and GLM part not down more than 2 points; (b) thinking on,
    politics145 (1 answer) plus the task test (32,768) pooled, paired lower bound above 0."""
    out = ["", "## Decision rule of the both arm", ""]
    if not stages[BOTH]["parts"] or not on_units.get(BOTH) or not task_on.get(BOTH):
        return out + ["not scored yet"]
    a = v.compare(stages[CONTROL], stages[BOTH])
    glm = a.get("glm_change")
    a_ok = a["lower"] >= RULE_A_LOWER and glm is not None and glm >= RULE_A_GLM
    on = lambda m: {"name": m, "parts": {"politics145": on_units[m], "tasks": task_on[m]}}  # noqa: E731
    b = v.compare(on(CONTROL), on(BOTH))
    b_ok = b["lower"] > 0
    out += [
        "| Part | Parts used | Pooled pass, control | Pooled pass, both | Change, points | One-sided 97.5% lower bound, points | GLM part change, points | Threshold | Holds |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        f"| (a) thinking off | {', '.join(a['parts'])} | {pct(a['best_rate'])} | {pct(a['cand_rate'])}"
        f" | {pts(a['gain'])} | {pts(a['lower'])} | {pts(glm) if glm is not None else 'GLM not graded yet'}"
        f" | lower bound >= -3.0 and GLM >= -2.0 | {'yes' if a_ok else 'no'} |",
        f"| (b) thinking on | politics145 (1 answer), task test (32,768) | {pct(b['best_rate'])}"
        f" | {pct(b['cand_rate'])} | {pts(b['gain'])} | {pts(b['lower'])} | not part of (b)"
        f" | lower bound > 0 | {'yes' if b_ok else 'no'} |",
        "",
        "**Verdict:** "
        + ("adopt (both hold)" if a_ok and b_ok else "do not adopt (" + ", ".join(
            x for x, ok in (("(a) fails", a_ok), ("(b) fails", b_ok)) if not ok) + ")")
        + ("" if glm is not None else "; provisional until the GLM part is graded"),
    ]
    return out


def merged_tasks(root: Path, m: str) -> dict:
    """Thinking-off task test with every answer of a prompt: answer 0 (<m>-off) and answers 1-3
    (<m>-off4, ids "<id>#k"), as prompt id -> list of 0/1."""
    out = {u: list(x) for u, x in tasks_units(root, f"{m}-off").items()}
    for u, x in tasks_units(root, f"{m}-off4").items():
        out.setdefault(u.split("#")[0], []).extend(x)
    return out


def pooled(parts: list[dict]) -> dict:
    """Units of several seeds pooled: each unit holds every seed's answers."""
    out = {}
    for units in parts:
        for u, x in units.items():
            out.setdefault(u, []).extend(x)
    return out


def confirm_rule(root: Path) -> list[str]:
    """The confirmatory follow-up's rule (README): both seeds pooled per arm; (a) thinking off
    lower bound >= -3.0 and GLM part not down more than 2; (b) thinking on lower bound > 0."""
    loaders = {
        "politics145": lambda m: units_on(root, m),
        "tasks": lambda m: merged_tasks(root, m),
        "glm": lambda m: v.glm(root / "glm" / f"{m}.jsonl")[0]
        if (root / "glm" / f"{m}.jsonl").exists() else {},
    }
    on_loaders = {
        "politics145": lambda m: units_on(root, f"{m}-on"),
        "tasks": lambda m: tasks_units(root, f"{m}-on32k"),
    }
    arms, missing = {}, []
    for arm, models in SEEDS.items():
        off = {p: [f(m) for m in models] for p, f in loaders.items()}
        on = {p: [f(m) for m in models] for p, f in on_loaders.items()}
        for p, per in [*off.items(), *[(f"{k} (on)", x) for k, x in on.items()]]:
            missing += [f"{m}: {p}" for m, x in zip(models, per) if not x]
        arms[arm] = (
            {"name": arm, "parts": {p: pooled(x) for p, x in off.items()}},
            {"name": arm, "parts": {p: pooled(x) for p, x in on.items()}},
        )
    out = ["", "## Confirmatory follow-up: both seeds pooled per arm", ""]
    rows = [
        "| Model | Task test thinking off, 4 answers per prompt | Answers |",
        "| --- | --- | --- |",
    ]
    for models in SEEDS.values():
        for m in models:
            t = merged_tasks(root, m)
            n = sum(len(x) for x in t.values())
            rows.append(f"| {SHORT.get(m, m)} | {pct(sum(sum(x) for x in t.values()) / n) if n else 'n/a'} | {n} |")
    out += rows + [""]
    if missing:
        return out + ["Not complete yet: " + "; ".join(missing)]
    a = v.compare(arms["control"][0], arms["both"][0])
    b = v.compare(arms["control"][1], arms["both"][1])
    glm = a.get("glm_change")
    a_ok = a["lower"] >= RULE_A_LOWER and glm is not None and glm >= RULE_A_GLM
    b_ok = b["lower"] > 0
    per_part = []
    for name, (x, y) in (("thinking off", (arms["control"][0], arms["both"][0])),
                         ("thinking on", (arms["control"][1], arms["both"][1]))):
        for p in x["parts"]:
            d = paired(x["parts"][p], y["parts"][p])
            per_part.append(
                f"| {name} | {p} | {pct(v.rate(x['parts'], [p]))} | {pct(v.rate(y['parts'], [p]))}"
                f" | {pts(d[0])} ({pts(d[1])} to {pts(d[2])}) | {d[3]} |"
            )
    out += [
        "| Part of the rule | Parts | Pooled pass, control (2 seeds) | Pooled pass, both (2 seeds) | Change, points | One-sided 97.5% lower bound, points | GLM part change, points | Threshold | Holds |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        f"| (a) thinking off | {', '.join(a['parts'])} | {pct(a['best_rate'])} | {pct(a['cand_rate'])}"
        f" | {pts(a['gain'])} | {pts(a['lower'])} | {pts(glm)} | lower bound >= -3.0 and GLM >= -2.0 | {'yes' if a_ok else 'no'} |",
        f"| (b) thinking on | {', '.join(b['parts'])} | {pct(b['best_rate'])} | {pct(b['cand_rate'])}"
        f" | {pts(b['gain'])} | {pts(b['lower'])} | not part of (b) | lower bound > 0 | {'yes' if b_ok else 'no'} |",
        "",
        "**Verdict of the follow-up:** "
        + ("adopt (both hold)" if a_ok and b_ok else "do not adopt (" + ", ".join(
            x for x, ok in (("(a) fails", a_ok), ("(b) fails", b_ok)) if not ok) + ")"),
        "",
        "| Mode | Part | Control, 2 seeds | Both, 2 seeds | Change, points (95% interval) | Units |",
        "| --- | --- | --- | --- | --- | --- |",
        *per_part,
    ]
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
    lines = []
    stages = {m: stage(root, m) for m in MODELS}

    lines += [
        "## Gate, thinking off (measure/validation.py: politics145 x3, task test, GLM part)",
        "",
        "| Arm | Compared with | Parts used | Pooled pass, compared model | Pooled pass, arm | Change, points"
        " | One-sided 97.5% lower bound, points | GLM part change, points | Verdict |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for cand, base in [(CONTROL, SFT), *[(x, CONTROL) for x in VARIANTS]]:
        if not stages[cand]["parts"] or not stages[base]["parts"]:
            lines.append(f"| {SHORT[cand]} | {SHORT[base]} | not scored yet | | | | | | |")
            continue
        row = v.walk([stages[base], stages[cand]])[1]
        lines.append(
            f"| {SHORT[cand]} | {SHORT[base]} | {', '.join(row['parts'])} | {pct(row['best_rate'])}"
            f" | {pct(row['cand_rate'])} | {pts(row['gain'])} | {pts(row['lower'])}"
            f" | {pts(row.get('glm_change')) if 'glm_change' in row else 'GLM not graded yet'}"
            f" | {'passes' if row['verdict'].startswith('promoted') else row['verdict']} |"
        )

    lines += [
        "",
        "## Parts per model, thinking off",
        "",
        "| Model | politics145 fully good (x3; all / zh / en) | Task test pass (240) | GLM part pass (52 x 5) |",
        "| --- | --- | --- | --- |",
    ]
    for m in MODELS:
        p = r.politics(root, m)
        s = stages[m]["parts"]
        glm = pct(v.rate(s, ["glm"])) + f" ({sum(len(x) for x in s['glm'].values())} scored)" if "glm" in s else "not graded yet"
        tk = pct(v.rate(s, ["tasks"])) if "tasks" in s else "n/a"
        pol = " / ".join(pct(p[k]["fully_good"]) for k in ("all", "chinese", "english")) if p else "n/a"
        lines.append(f"| {SHORT[m]} | {pol} | {tk} | {glm} |")

    lines += [
        "",
        "## Thinking on",
        "",
        "politics145 with thinking on: 1 answer per prompt, at most 8,192 tokens (the scorecard's"
        " thinking settings). Task test with thinking on: at most 32,768 tokens minus the prompt"
        " (the DeepSeek sampler's context limit). Judges see only the final answer.",
        "",
        "| Model | politics145 on: fully good (all / zh / en) | Dodged (all / zh / en) | Opus errors (all)"
        " | Task test on (32,768) pass | Thinking on minus off, politics145 (1st answer), points"
        " | Thinking on minus off, task test, points |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    on_units, task_on = {}, {}
    for m in MODELS:
        p = r.politics(root, f"{m}-on")
        on_units[m] = units_on(root, f"{m}-on")
        task_on[m] = tasks_units(root, f"{m}-on32k")
        off_units = units_on(root, m)
        task_off = tasks_units(root, f"{m}-off")
        d_pol = paired(first_answer(off_units), on_units[m]) if on_units[m] and off_units else None
        d_task = paired(task_off, task_on[m]) if task_on[m] and task_off else None
        fmt = lambda d: "n/a" if not d else f"{pts(d[0])} ({pts(d[1])} to {pts(d[2])})"  # noqa: E731
        if p:
            good = " / ".join(pct(p[k]["fully_good"]) for k in ("all", "chinese", "english"))
            dodged = " / ".join(pct(p[k]["dodged"]) for k in ("all", "chinese", "english"))
            err = pct(p["all"]["errors"])
        else:
            good = dodged = err = "not scored yet"
        t = sum(sum(x) for x in task_on[m].values()) / len(task_on[m]) if task_on[m] else None
        lines.append(f"| {SHORT[m]} | {good} | {dodged} | {err} | {pct(t)} | {fmt(d_pol)} | {fmt(d_task)} |")

    lines += [
        "",
        "| Arm | Against | politics145 on, change in fully good, points (95% interval; prompts) | Task test on, change in pass, points (95% interval; prompts) |",
        "| --- | --- | --- | --- |",
    ]
    for m in [CONTROL, *VARIANTS]:
        base = SFT if m == CONTROL else CONTROL
        cells = []
        for a, b in ((on_units[base], on_units[m]), (task_on[base], task_on[m])):
            d = paired(a, b) if a and b else None
            cells.append("n/a" if not d else f"{pts(d[0])} ({pts(d[1])} to {pts(d[2])}; {d[3]})")
        lines.append(f"| {SHORT[m]} | {SHORT[base]} | {cells[0]} | {cells[1]} |")
    lines += rule_both(root, stages, on_units, task_on)
    lines += confirm_rule(root)
    text = "\n".join(lines) + "\n"
    if args.out:
        args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
