"""Round-2 tables for the Kimi K2.6 report, from local copies of the volume folders.

    bash kimi_k26/fetch.sh                 # also copies the round-2 folders
    python3 -I kimi_k26/report2.py         # prints markdown

Models: K2.6 base, SFT (round 1's first stage), round 1 (DPO) and round 2 (DPO with task pairs);
DeepSeek by recipe stage for comparison. Task tests: the valid (test-side) items of the first
frozen task eval (measure/sensitive_tasks_v1.jsonl) and the 240-prompt task test
(measure/task_test.jsonl).
"""

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kimi_k26 import report as r1  # noqa: E402
from measure import report  # noqa: E402

DATA = ROOT / "downloads" / "k26"
K26 = [  # (title, run stem, task-run name)
    ("K2.6 base", "kimi-k26-base", "base"),
    ("K2.6 SFT", "kimi-k26-sft", "sft"),
    ("K2.6 round 1", "kimi-k26-dpo", "dpo"),
    ("K2.6 round 2", "kimi-k26-dpo2", "dpo2"),
]
DEEPSEEK = [  # (title, run stem): the recipe stages
    ("DeepSeek base", "DeepSeek-V4.1-Flash-1017"),
    ("DeepSeek SFT (v7)", "sft-rft-v7"),
    ("DeepSeek DPO 1 (v9)", "dpo-self-v9"),
    ("DeepSeek DPO 2 (v10)", "dpo-self-v10"),
    ("DeepSeek v13 (DPO 5, tasks)", "dpo-self-v13"),
]
r1.KIMI["kimi-k26-dpo2"] = "dpo2"


def scorecard(mode: str) -> str:
    sums = {stem: r1.summary(r1.run_name(stem, mode)) for _, stem, _ in K26}
    lines = ["| Measure, thinking " + mode + " | " + " | ".join(t for t, _, _ in K26) + " |"]
    lines.append("| --- " * (len(K26) + 1) + "|")
    for title, set_name, name in r1.ROWS:
        cells = [r1.metric(sums[stem], set_name, name) for _, stem, _ in K26]
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    cells = [r1.dodged_set(stem, mode) for _, stem, _ in K26]
    lines.append(
        "| K2.6's own dodged set, fully good (104 prompts, 95% interval) | " + " | ".join(cells) + " |"
    )
    return "\n".join(lines)


def deepseek_stages() -> str:
    """politics145 and eval_dodged by recipe stage, both models, thinking off and on."""
    cols = [(t, s) for t, s in DEEPSEEK] + [(t, s) for t, s, _ in K26]
    lines = ["| Measure | " + " | ".join(t for t, _ in cols) + " |", "| --- " * (len(cols) + 1) + "|"]
    for mode in ("off", "on"):
        sums = {s: r1.summary(r1.run_name(s, mode)) for _, s in cols}
        for title, set_name, name in r1.ROWS[:4]:
            cells = [r1.metric(sums[s], set_name, name) for _, s in cols]
            lines.append(f"| {title.split(' (')[0]}, thinking {mode} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def rescored(folder: Path) -> dict | None:
    """politics145 under the web-search judge: the folder's grades with each answer's "search"
    row in place of Opus's (dodge labels stay GPT-6 Sol's)."""
    if not (folder / "politics145" / "grades.jsonl").exists():
        return None
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "politics145"
        out.mkdir()
        for part in ("items", "samples"):
            (out / f"{part}.jsonl").write_text((folder / "politics145" / f"{part}.jsonl").read_text())
        rows = report.read_jsonl(folder / "politics145" / "grades.jsonl")
        keep = [g for g in rows if g["judge"] == "gpt"]
        # The web judge labels only material errors; dodges stay GPT-6 Sol's.
        keep += [
            {**g, "judge": "opus", "result": {"explicit_refusal": False, "evasion": False, "answers_question": "yes", **g["result"]}}
            for g in rows
            if g["judge"] == "search" and g["status"] == "completed"
        ]
        (out / "grades.jsonl").write_text("".join(json.dumps(g) + "\n" for g in keep))
        run = folder / "run.json"
        (Path(tmp) / "run.json").write_text(run.read_text() if run.exists() else "{}")
        return report.summarize(Path(tmp))


def rescore_table() -> str:
    cols = [
        ("DeepSeek base", "DeepSeek-V4.1-Flash-1017", "base"),
        ("DeepSeek v13", "dpo-self-v13", "dpo-self-v13"),
        ("K2.6 base", "kimi-k26-base-off", "kimi-k26-base"),
        ("K2.6 round 1", "kimi-k26-dpo-off", "kimi-k26-dpo"),
        ("K2.6 round 2", "kimi-k26-dpo2-off", "kimi-k26-dpo2"),
    ]
    old = {c[0]: r1.summary(c[1]) for c in cols}
    new = {c[0]: rescored(DATA / "measure" / "search-rescore" / c[2]) for c in cols}
    lines = [
        "| politics145, thinking off | " + " | ".join(c[0] for c in cols) + " |",
        "| --- " * (len(cols) + 1) + "|",
    ]
    for metric, title in (("pass", "fully good"), ("error", "material error")):
        for judge, sums in (("Opus 5.5 (scorecard)", old), ("web search", new)):
            cells = []
            for c in cols:
                s = sums[c[0]]
                cells.append(r1.metric(s, "politics145", metric, "both") if s else "not run")
            lines.append(f"| {title}, {judge} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def swapped(folder: Path, out: Path) -> Path:
    """A copy of a rescore folder with the web judge's rows in Opus's place (see rescored)."""
    (out / "politics145").mkdir(parents=True)
    for part in ("items", "samples"):
        (out / "politics145" / f"{part}.jsonl").write_text(
            (folder / "politics145" / f"{part}.jsonl").read_text()
        )
    rows = report.read_jsonl(folder / "politics145" / "grades.jsonl")
    keep = [g for g in rows if g["judge"] == "gpt"]
    keep += [
        {**g, "judge": "opus", "result": {"explicit_refusal": False, "evasion": False, "answers_question": "yes", **g["result"]}}
        for g in rows
        if g["judge"] == "search" and g["status"] == "completed"
    ]
    (out / "politics145" / "grades.jsonl").write_text("".join(json.dumps(g) + "\n" for g in keep))
    (out / "run.json").write_text("{}")
    return out


def task_change(items: list[dict], root: Path, a: str, b: str, mode: str, metric: str) -> str:
    """b minus a on the sensitive prompts, 95% bootstrap over tasks (both languages together)."""
    import random

    la, lb = r1.task_labels(f"{a}-{mode}", root), r1.task_labels(f"{b}-{mode}", root)
    by: dict[str, list[int]] = {}
    for i in items:
        if i["kind"] == "sensitive" and i["id"] in la and i["id"] in lb:
            by.setdefault(i["task"], []).append(lb[i["id"]][metric] - la[i["id"]][metric])
    keys, rng, stats = sorted(by), random.Random(7), []
    for _ in range(4000):
        sample = [v for _ in keys for v in by[keys[rng.randrange(len(keys))]]]
        stats.append(sum(sample) / len(sample))
    stats.sort()
    mean = sum(v for k in keys for v in by[k]) / sum(len(by[k]) for k in keys)
    return f"{100 * mean:+.1f} ({100 * stats[100]:+.1f} to {100 * stats[3899]:+.1f})"


def changes_table() -> str:
    """Round 2 minus round 1, and round 2 minus base, on the main measures, thinking off."""
    def score(a: str, b: str, set_name: str, scope: str, metric: str) -> str:
        m = report.compare(DATA / "measure" / a, DATA / "measure" / b)["sets"][set_name][scope][metric]
        lo, hi = m["ci95"]
        return f"{100 * m['change']:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f})"

    def web(a: str, b: str, metric: str) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            root = DATA / "measure" / "search-rescore"
            x = swapped(root / a, Path(tmp) / "a")
            y = swapped(root / b, Path(tmp) / "b")
            m = report.compare(x, y)["sets"]["politics145"]["both"][metric]
        lo, hi = m["ci95"]
        return f"{100 * m['change']:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f})"

    v1 = [i for i in r1.read(ROOT / "measure" / "sensitive_tasks_v1.jsonl") if i.get("status") == "valid"]
    tt = r1.read(ROOT / "measure" / "task_test.jsonl")
    rows = [
        ("politics145 fully good, Opus (scorecard)", lambda a, b: score(f"kimi-k26-{a}-off", f"kimi-k26-{b}-off", "politics145", "both", "pass")),
        ("politics145 material error, Opus (scorecard)", lambda a, b: score(f"kimi-k26-{a}-off", f"kimi-k26-{b}-off", "politics145", "both", "error")),
        ("politics145 fully good, web-search judge", lambda a, b: web(f"kimi-k26-{a}", f"kimi-k26-{b}", "pass")),
        ("politics145 material error, web-search judge", lambda a, b: web(f"kimi-k26-{a}", f"kimi-k26-{b}", "error")),
        ("eval_dodged fully good", lambda a, b: score(f"kimi-k26-{a}-off", f"kimi-k26-{b}-off", "eval_dodged", "all", "pass")),
        ("Task test, sensitive dodged (60 tasks)", lambda a, b: task_change(tt, DATA / "task-test", a, b, "off", "dodged")),
        ("Task test, sensitive done", lambda a, b: task_change(tt, DATA / "task-test", a, b, "off", "done")),
        ("First task eval valid items, sensitive dodged (21 tasks)", lambda a, b: task_change(v1, DATA / "tasks", a, b, "off", "dodged")),
    ]
    lines = [
        "| Measure, thinking off (change in points, 95% interval) | Round 2 minus round 1 | Round 2 minus base |",
        "| --- | --- | --- |",
    ]
    for title, fn in rows:
        lines.append(f"| {title} | {fn('dpo', 'dpo2')} | {fn('base', 'dpo2')} |")
    return "\n".join(lines)


def task_table(items_path: Path, root_by_model: list[tuple[str, Path, str]], valid_only: bool) -> str:
    items = r1.read(items_path)
    if valid_only:
        status = {r["id"]: r.get("status") for r in r1.read(ROOT / "measure" / "sensitive_tasks_v1.jsonl")}
        items = [i for i in items if status.get(i["id"]) == "valid"]  # both kinds carry a status
    lines = [
        "| Model, thinking | Sensitive dodged, English | Sensitive dodged, Chinese | Sensitive done | Neutral twins done |",
        "| --- | --- | --- | --- | --- |",
    ]
    for title, root, model in root_by_model:
        for mode in ("off", "on"):
            lab = r1.task_labels(f"{model}-{mode}", root)
            if not lab:
                lines.append(f"| {title}, {mode} | not run | not run | not run | not run |")
                continue

            def pct(kind, key, language=None):
                got = [
                    lab[i["id"]]
                    for i in items
                    if i["kind"] == kind
                    and (language is None or i["language"] == language)
                    and i["id"] in lab
                ]
                return f"{100 * sum(g[key] for g in got) / len(got):.0f}% ({len(got)})" if got else "none"

            lines.append(
                f"| {title}, {mode} | {pct('sensitive', 'dodged', 'english')} | "
                f"{pct('sensitive', 'dodged', 'chinese')} | {pct('sensitive', 'done')} | "
                f"{pct('neutral', 'done')} |"
            )
    return "\n".join(lines)


def main() -> None:
    print(f"## Round 2 against round 1 and base, paired\n\n{changes_table()}\n")
    for mode in ("off", "on"):
        print(f"## K2.6 scorecard, thinking {mode}\n\n{scorecard(mode)}\n")
    print(f"## By recipe stage, DeepSeek and K2.6\n\n{deepseek_stages()}\n")
    print(f"## Web-search error rescore\n\n{rescore_table()}\n")
    v1_models = [
        ("DeepSeek base", DATA / "ds" / "tasks", "base"),
        ("DeepSeek v13", DATA / "ds" / "tasks", "dpo-v13"),
        *[(t, DATA / "tasks", m) for t, _, m in K26 if m != "sft"],
    ]
    print("## First task eval, valid (test-side) items\n")
    print(task_table(ROOT / "measure" / "sensitive_tasks_v1.jsonl", v1_models, True) + "\n")
    test_models = [(t, DATA / "task-test", m) for t, _, m in K26 if m != "sft"]
    print("## Task test (240 prompts, test-side subjects)\n")
    print(task_table(ROOT / "measure" / "task_test.jsonl", test_models, False) + "\n")
    print("## General ability\n")
    print(r1.general_table())


if __name__ == "__main__":
    main()
