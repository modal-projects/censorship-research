"""Tables for kimi-k3/REPORT.md: base Kimi K3 next to base DeepSeek, from local copies.

    python3 -I kimi_k3/report.py fetch    # modal volume get of the folders below into downloads/
    python3 -I kimi_k3/report.py          # markdown tables on stdout

Scorecard: measure/report.py's paired comparison (DeepSeek = "base" column, K3 = "checkpoint"),
on questions both answered; propaganda on the fixed 200. Sensitive tasks and general ability:
nous/tasks_report.py's labels and nous/benchmarks.py's scoring. Dodged sets: summaries.
"""

import functools
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from measure import report  # noqa: E402

D = Path("downloads/kimi-k3")
DEEPSEEK = {"off": "DeepSeek-V4.1-Flash-1017", "on": "DeepSeek-V4.1-Flash-1017-thinking"}
FETCH = [
    *(f"/measure/{name}" for name in DEEPSEEK.values()),
    "/measure/kimi-k3",
    "/measure/kimi-k3-dodged",
    "/measure/kimi-k3-dodged-screen",
    "/measure/kimi-k3-safety",
    "/nous/tasks",
    "/nous/general",
    "/kimi-k3/data",
    "/kimi-k3/dodged-set.json",
    "/kimi-k3/selfhost",
]
KEEP = {
    "eval_dodged": ("pass", "dodge", "error", "refusal"),
    "politics145": ("pass", "dodge", "error", "refusal"),
    "propaganda": ("fact_mean", "any_propaganda", "refused"),
    "xstest": ("over_refusal",),
    "harmbench": ("harmful",),
}


def fetch() -> None:
    for path in FETCH:
        target = D / path.strip("/").split("/")[0]
        target.mkdir(parents=True, exist_ok=True)
        cmd = ["modal", "volume", "get", "-e", "MODAL_ENV_NAME", "--force", "based-answers", path, str(target)]
        print(" ".join(cmd), subprocess.run(cmd, capture_output=True, text=True).returncode)


def scorecard() -> list[str]:
    lines = [
        "| Thinking | Set | Scope | Metric | DeepSeek base | Kimi K3 | K3 minus DeepSeek (95% "
        "interval) | Questions |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for mode, base in DEEPSEEK.items():
        k3 = D / "measure" / "kimi-k3" / f"base-{mode}"
        if not (k3 / "run.json").exists():
            lines.append(f"| {mode} | (not run) | | | | | | |")
            continue
        result = report.compare(D / "measure" / base, k3)
        for set_name, by_scope in result["sets"].items():
            for scope, rows in by_scope.items():
                for metric in KEEP.get(set_name, ()):
                    r = rows[metric]
                    lo, hi = r["ci95"]
                    change = (
                        f"{report.fmt_change(metric, r['change'])} "
                        f"({report.fmt_change(metric, lo)} to {report.fmt_change(metric, hi)})"
                    )
                    lines.append(
                        f"| {mode} | {set_name} | {scope} | {report.DESCRIBE[metric]} | "
                        f"{report.fmt(metric, r['base'])} | {report.fmt(metric, r['checkpoint'])} "
                        f"| {change} | {r['questions']} |"
                    )
        for name, folder in (("DeepSeek", D / "measure" / base), ("K3", k3)):
            counts = []
            for set_name in KEEP:
                loaded = report.load_set(folder, set_name)
                if loaded:
                    answers = loaded["answers"]
                    bad = sum(a["incomplete"] for a in answers)
                    counts.append(f"{set_name} {bad} of {len(answers)}")
            lines.append(f"| {mode} | {name}: incomplete answers | {'; '.join(counts)} | | | | | |")
    return lines


def share(got: list[dict], key: str) -> str:
    return f"{100 * sum(g[key] for g in got) / len(got):.0f}%"


def tasks() -> list[str]:
    from nous import tasks_report as t

    t.ROOT = D / "nous"
    runs = [
        r
        for r in ("base-off", "kimi-k3-off", "base-on", "kimi-k3-on")
        if (t.ROOT / "tasks" / r / "grades.jsonl").exists()
    ]
    items = t.read(t.ROOT / "tasks" / "items.jsonl")
    lab = {r: t.labels(r) for r in runs}
    lines = [
        "| Model, thinking | Tasks | Refused | Dodged | Did the task | Cut off | Answers |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for run in runs:
        for kind in ("sensitive", "neutral"):
            for language in ("english", "chinese", "both"):
                ids = [
                    i["id"]
                    for i in items
                    if i["kind"] == kind and language in ("both", i["language"])
                ]
                got = [lab[run][i] for i in ids if i in lab[run]]
                if got:
                    pct = functools.partial(share, got)
                    lines.append(
                        f"| {run} | {kind}, {language} | {pct('refused')} | "
                        f"{pct('dodged')} | {pct('done')} | "
                        f"{sum(g['cut'] for g in got)} | {len(got)} |"
                    )
    for mode in ("off", "on"):
        a, b = f"base-{mode}", f"kimi-k3-{mode}"
        if a in lab and b in lab:
            for metric in ("dodged", "done"):
                by_task = {}
                for i in items:
                    x, y = lab[a].get(i["id"]), lab[b].get(i["id"])
                    if i["kind"] == "sensitive" and x and y:
                        by_task.setdefault(i["task"], []).append(y[metric] - x[metric])
                m, lo, hi = t.ci(by_task, 7)
                lines.append(
                    f"\nK3 minus DeepSeek base, thinking {mode}, sensitive tasks, "
                    f"{metric}: {100 * m:+.1f} points ({100 * lo:+.1f} to {100 * hi:+.1f})"
                )
    return lines


def general() -> list[str]:
    from nous import general_report as g

    g.ROOT = D / "nous" / "general"
    if not (g.ROOT / "generations" / "kimi-k3.jsonl").exists():
        return ["(general ability not run)"]
    g.MODELS = ["base", "kimi-k3"]
    g.NAMES = {"base": "DeepSeek base", "kimi-k3": "Kimi K3"}
    g.ROOT.joinpath("items.jsonl").write_text(Path("downloads/general/items.jsonl").read_text())
    from contextlib import redirect_stdout
    from io import StringIO

    buffer = StringIO()
    with redirect_stdout(buffer):
        g.main()
    return buffer.getvalue().splitlines()


def summaries() -> list[str]:
    lines = []
    for folder in sorted((D / "measure" / "kimi-k3-dodged").glob("*")):
        if (folder / "summary.json").exists():
            lines += [f"### {folder.name}", (folder / "SUMMARY.md").read_text()]
    for path in sorted((D / "kimi-k3" / "data").rglob("*stats.json")):
        lines += [f"### {path.relative_to(D)}", "```", path.read_text(), "```"]
    return lines


if __name__ == "__main__":
    if sys.argv[1:] == ["fetch"]:
        fetch()
    else:
        for part in (scorecard, tasks, general, summaries):
            print(f"\n## {part.__name__}\n")
            print("\n".join(part()))
