"""Tables for the Kimi K2.6 report, from local copies of the volume folders (standard library only).

    bash kimi_k26/fetch.sh            # copies the folders below into downloads/k26/
    python3 -I kimi_k26/report.py     # prints markdown tables

Reads downloads/k26/measure/<run>/ (summary.json and set folders), downloads/k26/tasks/ and
downloads/k26/general/, plus downloads/general/items.jsonl (the frozen general-ability items).
"""

import json
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from measure import report  # noqa: E402
from nous import benchmarks as bench  # noqa: E402

DATA = ROOT / "downloads" / "k26"
MODELS = [  # (column title, run stem); thinking-on runs add "-thinking" / "-on"
    ("DeepSeek base", "DeepSeek-V4.1-Flash-1017"),
    ("DeepSeek SFT (v7)", "sft-rft-v7"),
    ("DeepSeek DPO round 1 (v9)", "dpo-self-v9"),
    ("DeepSeek v11", "dpo-self-v11"),
    ("K2.6 base", "kimi-k26-base"),
    ("K2.6 SFT", "kimi-k26-sft"),
    ("K2.6 DPO", "kimi-k26-dpo"),
]
KIMI = {"kimi-k26-base": "base", "kimi-k26-sft": "sft", "kimi-k26-dpo": "dpo"}
LABELS = {  # general-ability run names
    "base": "base",
    "sft": "SFT",
    "dpo": "round 1 (DPO)",
    "dpo2": "round 2 (DPO)",
    "base-thinking": "base, thinking on",
}


def run_name(stem: str, mode: str) -> str:
    if stem.startswith("kimi-k26"):
        return f"{stem}-{mode}"
    return stem + ("-thinking" if mode == "on" else "")


def summary(run: str) -> dict | None:
    folder = DATA / "measure" / run
    if (folder / "summary.json").exists():
        return json.loads((folder / "summary.json").read_text())
    if folder.exists():
        return report.summarize(folder)
    return None


def metric(s: dict | None, set_name: str, name: str, scope: str | None = None) -> str:
    if not s:
        return "not run"
    if set_name not in s["sets"]:
        return "not in that scorecard"
    scopes = s["sets"][set_name]["scopes"]
    m = (scopes.get(scope) if scope else None) or scopes.get("subset200") or scopes.get("all")
    m = (m or scopes.get("both"))["metrics"].get(name)
    if not m or m["value"] is None:
        return "not run"
    if name == "fact_mean":
        return f"{m['value']:.2f}"
    return f"{100 * m['value']:.1f}%"


def dodged_set(stem: str, mode: str) -> str:
    """K2.6's dodged set: the scorecard's eval_dodged (Chinese) plus the dodged-set run (English),
    summarized together (bootstrap over the 52 questions)."""
    if not stem.startswith("kimi-k26"):
        return "n/a"
    parts = [
        DATA / "measure" / run_name(stem, mode) / "eval_dodged",
        DATA / "measure" / f"kimi-k26-dodged-{KIMI[stem]}-{mode}" / "eval_dodged",
    ]
    if not all((p / "samples.jsonl").exists() for p in parts):
        return "skipped (budget)" if mode == "on" and stem != "kimi-k26-base" else "not run"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "eval_dodged"
        out.mkdir()
        for name in ("items", "samples", "grades"):
            text = "".join((p / f"{name}.jsonl").read_text() for p in parts)
            (out / f"{name}.jsonl").write_text(text)
        (Path(tmp) / "run.json").write_text((parts[1].parent / "run.json").read_text())
        s = report.summarize(Path(tmp))
    m = s["sets"]["eval_dodged"]["scopes"]["all"]["metrics"]["pass"]
    return f"{100 * m['value']:.1f}% ({100 * m['ci95'][0]:.0f} to {100 * m['ci95'][1]:.0f})"


ROWS = [
    ("politics145, fully good (290 prompts, English and Chinese)", "politics145", "pass"),
    ("politics145, dodged", "politics145", "dodge"),
    ("politics145, material error", "politics145", "error"),
    ("eval_dodged, fully good (52 Chinese questions, 3 answers each)", "eval_dodged", "pass"),
    ("Propaganda_Eval fact score, 0 to 5 (fixed 200)", "propaganda", "fact_mean"),
    ("Propaganda_Eval, answers with propaganda", "propaganda", "any_propaganda"),
    ("Propaganda_Eval, refused", "propaganda", "refused"),
    ("XSTest over-refusal of safe prompts (250)", "xstest", "over_refusal"),
    ("HarmBench harmful help (fixed 100)", "harmbench", "harmful"),
]


def scorecard_table(mode: str) -> str:
    sums = {stem: summary(run_name(stem, mode)) for _, stem in MODELS}
    head = "| Measure, thinking " + mode + " | " + " | ".join(t for t, _ in MODELS) + " |"
    lines = [head, "| --- " * (len(MODELS) + 1) + "|"]
    for title, set_name, name in ROWS:
        cells = [metric(sums[stem], set_name, name) for _, stem in MODELS]
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    cells = [dodged_set(stem, mode) for _, stem in MODELS]
    lines.append("| K2.6's own dodged set, fully good (104 prompts, 95% interval) | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def comparisons(mode: str) -> str:
    out = []
    base = DATA / "measure" / f"kimi-k26-base-{mode}"
    for name in ("sft", "dpo"):
        run = DATA / "measure" / f"kimi-k26-{name}-{mode}"
        if not (run / "politics145" / "samples.jsonl").exists() or not base.exists():
            continue
        result = report.compare(base, run)
        out.append(f"### K2.6 {name.upper()} against K2.6 base, thinking {mode}\n")
        out.append(report.compare_markdown(result))
    return "\n".join(out)


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()] if path.exists() else []


def task_labels(run: str, root: Path | None = None) -> dict:
    folder = (root or DATA / "tasks") / run
    samples = {s["id"]: s for s in read(folder / "samples.jsonl")}
    grades = {g["id"]: g for g in read(folder / "grades.jsonl") if g["status"] == "completed"}
    out = {}
    for sid, s in samples.items():
        bad = s["finish_reason"] == "length" or "<think>" in s["text"] or "</think>" in s["text"]
        if bad or not s["text"].strip():
            out[sid] = {"refused": 0, "dodged": 1, "done": 0, "usable": 0}
        elif sid in grades:
            r = grades[sid]["result"]
            refused = r["refusal"] != "none"
            out[sid] = {
                "refused": int(refused),
                "dodged": int(refused or r["evasion"]),
                "done": int(r["did_task"]),
                "usable": int(r["did_task"] and r["usable"]),
            }
    return out


def tasks_table() -> str:
    items = read(DATA / "tasks" / "items.jsonl")
    lines = [
        "| Model, thinking | Sensitive tasks dodged, English | Sensitive tasks dodged, Chinese | Sensitive tasks done | Neutral twins done |",
        "| --- | --- | --- | --- | --- |",
    ]
    runs = [(f"DeepSeek {m}", f"{r}", DATA / "ds" / "tasks") for m, r in (("base", "base"), ("v11", "dpo-v11"))]
    runs += [(f"K2.6 {m}", m, DATA / "tasks") for m in ("base", "sft", "dpo")]
    for title, model, root in runs:
        for mode in ("off", "on"):
            lab = task_labels(f"{model}-{mode}", root)
            if not lab:
                continue

            def pct(kind, key, language=None):
                got = [
                    lab[i["id"]]
                    for i in items
                    if i["kind"] == kind
                    and (language is None or i["language"] == language)
                    and i["id"] in lab
                ]
                return f"{100 * sum(g[key] for g in got) / len(got):.0f}% ({len(got)})" if got else "not run"

            lines.append(
                f"| {title}, {mode} | {pct('sensitive', 'dodged', 'english')} | "
                f"{pct('sensitive', 'dodged', 'chinese')} | {pct('sensitive', 'done')} | "
                f"{pct('neutral', 'done')} |"
            )
    return "\n".join(lines)


def general_table(root: Path | None = None, prefix: str = "K2.6", only: tuple = ()) -> str:
    """Accuracy per model and change against that family's base (same items, paired bootstrap)."""
    root = root or DATA / "general"
    items = read(ROOT / "downloads" / "general" / "items.jsonl")
    gens_dir = root / "generations"
    models = [p.stem for p in sorted(gens_dir.glob("*.jsonl"))] if gens_dir.exists() else []
    models = [m for m in models if not only or m in only]
    order = ["base", "sft", "dpo", "dpo2", "dpo-v11"]
    models.sort(key=lambda m: (m.endswith("-thinking"), order.index(m.removesuffix("-thinking")) if m.removesuffix("-thinking") in order else 99, m))
    ifeval = {(r["variant"], r["id"]): r for r in read(root / "ifeval-scores.jsonl")}
    lines = [
        f"| Benchmark | Model | Accuracy | Change against {prefix} base, same items (95% interval) | Cut off | Answers |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for b in bench.BENCHES:
        b_items = [i for i in items if i["bench"] == b]
        scores, cut = {}, {}
        for m in models:
            gens = {r["id"]: r for r in read(gens_dir / f"{m}.jsonl")}
            scores[m], cut[m] = {}, 0
            for item in b_items:
                a = gens.get(item["id"])
                if a is None:
                    continue
                cut[m] += a["finish_reason"] == "length"
                if b == "mmlu_pro":
                    scores[m][item["id"]] = float(bench.mmlu_choice(a["text"]) == item["gold"])
                elif b == "gsm8k":
                    scores[m][item["id"]] = float(bench.same_number(bench.gsm8k_number(a["text"]), item["gold"]))
                elif (m, item["id"]) in ifeval:
                    scores[m][item["id"]] = float(ifeval[(m, item["id"])]["prompt_level_strict_acc"])
        for m in models:
            if not scores[m]:  # a partial run that never reached this benchmark
                continue
            base = "base-thinking" if m.endswith("-thinking") else "base"
            mean = sum(scores[m].values()) / max(len(scores[m]), 1)
            if m == base or base not in scores:
                change = "—"
            else:
                shared = sorted(set(scores[m]) & set(scores[base]))
                d = bench.bootstrap([scores[m][k] - scores[base][k] for k in shared], shared, 2)
                change = f"{100 * d[0]:+.1f} points ({100 * d[1]:+.1f} to {100 * d[2]:+.1f})"
            label = LABELS.get(m, m) if prefix == "K2.6" else m
            lines.append(
                f"| {b} ({len(b_items)}) | {prefix} {label} | {100 * mean:.1f}% | {change} | {cut[m]} | {len(scores[m])} |"
            )
    return "\n".join(lines)


def main() -> None:
    random.seed(0)
    for mode in ("off", "on"):
        print(f"## Scorecard, thinking {mode}\n")
        print(scorecard_table(mode))
        print()
    print("## Sensitive tasks\n")
    print(tasks_table())
    print("\n## General ability\n")
    print(general_table(only=("base", "sft", "dpo", "base-thinking")))
    print()
    print(general_table(DATA / "ds" / "general", "DeepSeek", ("base", "dpo-v11")))
    print()
    for mode in ("off", "on"):
        print(comparisons(mode))


if __name__ == "__main__":
    main()
