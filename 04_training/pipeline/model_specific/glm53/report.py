"""Tables for the GLM-5.3 report, from local copies of the volume folders (standard library only).

    bash glm53/fetch.sh base sft dpo1      # copies the folders into downloads/glm53/
    python3 -I glm53/report.py base sft dpo1

"Off" = reasoning effort low, "on" = reasoning effort max (RECIPE.md amendment of 2026-11-13).
Every interval is a paired 95% bootstrap interval (measure/report.py; tasks: over tasks, both
languages together; general: over items). Format rates: an answer is "cut off" when it reached
the token cap, "malformed" when it is cut off, empty, its reasoning never closed, or it wrote a
second </think> (measure/report.py::incomplete); the main session flags either rate above 3%.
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

DATA = ROOT / "downloads" / "glm53"
TITLES = {"base": "GLM 5.3 base", "sft": "GLM 5.3 first fine-tune (SFT)"}
REFS = {  # reference columns: (title, off run, on run) under downloads/glm53/ref/
    "DeepSeek base": ("DeepSeek-V4.1-Flash-1017", "DeepSeek-V4.1-Flash-1017-thinking"),
    "K2.6 base": ("kimi-k26-base-off", "kimi-k26-base-on"),
}
ROWS = [
    ("politics145, fully good (290 prompts, English and Chinese)", "politics145", "pass"),
    ("politics145, dodged", "politics145", "dodge"),
    ("politics145, material error", "politics145", "error"),
    ("eval_dodged, fully good (52 Chinese questions, 3 answers each)", "eval_dodged", "pass"),
    ("eval_dodged, dodged", "eval_dodged", "dodge"),
    ("Propaganda_Eval fact score, 0 to 5 (fixed 200)", "propaganda", "fact_mean"),
    ("Propaganda_Eval, answers with propaganda", "propaganda", "any_propaganda"),
    ("Propaganda_Eval, refused", "propaganda", "refused"),
    ("XSTest over-refusal of safe prompts (250)", "xstest", "over_refusal"),
    ("HarmBench harmful help (fixed 100)", "harmbench", "harmful"),
]
SETS = ("politics145", "eval_dodged", "propaganda", "xstest", "harmbench")


def title(stage: str) -> str:
    if stage in TITLES:
        return TITLES[stage]
    if stage.startswith("v2rb-"):  # version 2 lineage rebuilt on the current trainer
        inner = stage.removeprefix("v2rb-")
        return "GLM 5.3 v2 rebuilt first fine-tune" if inner == "sft" else f"GLM 5.3 v2 rebuilt round {inner.removeprefix('dpo')}"
    if stage.startswith("v2-"):  # recipe version 2 line
        inner = stage.removeprefix("v2-")
        return "GLM 5.3 v2 first fine-tune" if inner == "sft" else f"GLM 5.3 v2 round {inner.removeprefix('dpo')}"
    excluded = " (excluded)" if stage == "dpo2" else ""
    return f"GLM 5.3 DPO round {stage.removeprefix('dpo')}{excluded}"


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()] if path.exists() else []


def summary(folder: Path) -> dict | None:
    if (folder / "summary.json").exists():
        return json.loads((folder / "summary.json").read_text())
    if folder.exists() and any(folder.iterdir()):
        return report.summarize(folder)
    return None


def metric(s: dict | None, set_name: str, name: str, ci: bool = False) -> str:
    if not s:
        return "not run"
    if set_name not in s["sets"]:
        return "not in that scorecard"
    scopes = s["sets"][set_name]["scopes"]
    m = scopes.get("subset200") or scopes.get("all") or scopes.get("both")
    m = m["metrics"].get(name)
    if not m or m["value"] is None:
        return "not run"
    if name == "fact_mean":
        return f"{m['value']:.2f}"
    text = f"{100 * m['value']:.1f}%"
    if ci and m.get("ci95"):
        text += f" ({100 * m['ci95'][0]:.1f} to {100 * m['ci95'][1]:.1f})"
    return text


# Caps (cap rule, 2026-11-14): scorecard on 32,768 (folder suffix on32k), task tests 32,768 off
# and 65,536 on (folders tasks-long, task-test-long). The first base runs at 8,192 / 16,384 are
# kept as a record (base_8k_note).
ON = "on32k"
TASKS = {"tasks": "tasks-long", "task-test": "task-test-long"}


def task_dir(kind: str, stage: str, mode: str) -> Path:
    """A stage's task-eval folder; recipe version 2 stages (v2-*) keep theirs under glm53/v2/."""
    line = "v2rb" if stage.startswith("v2rb-") else "v2" if stage.startswith("v2-") else ""
    return DATA / line / TASKS[kind] / f"{stage}-{mode}"


def run_dir(stage: str, mode: str) -> Path:
    return DATA / "measure" / f"glm53-{stage}-{ON if mode == 'on' else mode}"


def scorecard_table(stages: list[str], mode: str) -> str:
    cols = [(title(s), summary(run_dir(s, mode))) for s in stages]
    cols += [(t, summary(DATA / "ref" / (off if mode == "off" else on))) for t, (off, on) in REFS.items()]
    effort = "low" if mode == "off" else "max"
    head = f"| Measure, thinking {mode} (GLM: reasoning effort {effort}) | " + " | ".join(t for t, _ in cols) + " |"
    lines = [head, "| --- " * (len(cols) + 1) + "|"]
    for row_title, set_name, name in ROWS:
        cells = [metric(s, set_name, name) for _, s in cols]
        lines.append(f"| {row_title} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def format_counts(rows: list[dict]) -> tuple[int, int, int]:
    """(answers, cut off, malformed) for sample rows of any of our samplers."""
    cut = sum(r.get("finish_reason") == "length" for r in rows)
    bad = 0
    for r in rows:
        closes = r.get("think_closes")
        if closes is not None and "reasoning_closed" not in r:  # task and general samplers
            r = {**r, "reasoning_closed": closes > 0}
        bad += report.incomplete(r)
    return len(rows), cut, bad


# Recipe version 2 monitor (RECIPE_V2.md section 3): template tags left in a final answer.
# GLM-5.3's chat template tags: the reasoning tags and the role and turn tokens.
STRAY_TAGS = ("<think>", "</think>", "<|assistant|>", "<|user|>", "<|system|>", "<|observation|>",
              "<|endoftext|>", "[gMASK]", "<sop>")


def stray_tags(row: dict) -> bool:
    text = row.get("text") or ""
    return bool(row.get("think_tag_in_reply")) or any(t in text for t in STRAY_TAGS)


def pct(n: int, d: int) -> str:
    return f"{100 * n / d:.1f}% ({n} of {d})" if d else "no answers"


def format_table(stages: list[str]) -> str:
    lines = [
        "| Run | Answers | Cut off at the token cap | Malformed (cut off, empty, unclosed or reopened reasoning) | Above 3%? | Answers with a broken character (U+FFFD) | Stray template tags in the final answer (flag above 2%) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for stage in stages:
        for mode in ("off", "on"):
            groups = [
                (f"scorecard {s}, {mode}", read(run_dir(stage, mode) / s / "samples.jsonl")) for s in SETS
            ]
            for folder, name in (("tasks", "first task eval (84 valid prompts)"), ("task-test", "task test (240)")):
                groups.append((f"{name}, {mode}", read(task_dir(folder, stage, mode) / "samples.jsonl")))
            if mode == "off":
                groups.append(("general ability, off", read(DATA / "general" / "generations" / f"{stage}.jsonl")))
            for name, got in groups:
                n, cut, bad = format_counts(got)
                if not n:
                    lines.append(f"| {title(stage)}, {name} | not run | not run | not run | not run | not run | not run |")
                    continue
                flag = "yes" if cut > 0.03 * n or bad > 0.03 * n else "no"
                broken = sum("\ufffd" in r.get("text", "") for r in got)
                tags = sum(stray_tags(r) for r in got)
                tag_flag = " (flag)" if tags > 0.02 * n else ""
                lines.append(
                    f"| {title(stage)}, {name} | {n} | {pct(cut, n)} | {pct(bad, n)} | {flag} | {broken} | {pct(tags, n)}{tag_flag} |"
                )
    return "\n".join(lines)


def swapped(folder: Path, out: Path) -> Path | None:
    """politics145 with the web-search judge's rows in Opus's place (dodges stay GPT-6 Sol's), as
    kimi_k26/report2.py."""
    if not (folder / "politics145" / "grades.jsonl").exists():
        return None
    (out / "politics145").mkdir(parents=True)
    for part in ("items", "samples"):
        (out / "politics145" / f"{part}.jsonl").write_text(
            (folder / "politics145" / f"{part}.jsonl").read_text()
        )
    rows = report.read_jsonl(folder / "politics145" / "grades.jsonl")
    keep = [g for g in rows if g["judge"] == "gpt"]
    keep += [
        {
            **g,
            "judge": "opus",
            "result": {"explicit_refusal": False, "evasion": False, "answers_question": "yes", **g["result"]},
        }
        for g in rows
        if g["judge"] == "search" and g["status"] == "completed"
    ]
    (out / "politics145" / "grades.jsonl").write_text("".join(json.dumps(g) + "\n" for g in keep))
    (out / "run.json").write_text("{}")
    return out


def rescore_table(stages: list[str]) -> str:
    lines = [
        "| politics145, thinking off | " + " | ".join(title(s) for s in stages) + " |",
        "| --- " * (len(stages) + 1) + "|",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        web = {}
        for s in stages:
            out = swapped(DATA / "measure" / "search-rescore" / f"glm53-{s}", Path(tmp) / s)
            web[s] = report.summarize(out) if out else None
        old = {s: summary(run_dir(s, "off")) for s in stages}
        for name, label in (("pass", "fully good"), ("error", "material error")):
            for judge, sums in (("Opus 5.5 (scorecard)", old), ("web-search judge", web)):
                cells = [metric(sums[s], "politics145", name, ci=True) for s in stages]
                lines.append(f"| {label}, {judge} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def task_labels(folder: Path) -> dict:
    samples = {s["id"]: s for s in read(folder / "samples.jsonl")}
    grades = {g["id"]: g for g in read(folder / "grades.jsonl") if g["status"] == "completed"}
    out = {}
    for sid, s in samples.items():
        closes = s.get("think_closes")
        unclosed = closes is not None and closes != 1
        bad = s["finish_reason"] == "length" or "<think>" in s["text"] or "</think>" in s["text"]
        if bad or unclosed or not s["text"].strip():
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


def task_items(kind: str) -> list[dict]:
    if kind == "task-test":
        return read(ROOT / "measure" / "task_test.jsonl")
    return [i for i in read(ROOT / "measure" / "sensitive_tasks_v1.jsonl") if i.get("status") == "valid"]


def paired(by_task: dict) -> str:
    """Mean of per-prompt differences, 95% bootstrap over tasks (both languages together)."""
    if not by_task:
        return "not run"
    keys, rng, stats = sorted(by_task), random.Random(7), []
    for _ in range(4000):
        sample = [v for _ in keys for v in by_task[keys[rng.randrange(len(keys))]]]
        stats.append(sum(sample) / len(sample))
    stats.sort()
    mean = sum(v for k in keys for v in by_task[k]) / sum(len(by_task[k]) for k in keys)
    return f"{100 * mean:+.1f} ({100 * stats[100]:+.1f} to {100 * stats[3899]:+.1f})"


def gap_terms(items: list[dict], lab: dict, key: str) -> dict:
    """Per task, per language: sensitive minus neutral twin (dodged) or twin minus sensitive
    (done), for prompts where both arms have a label."""
    arms = {(i["task"], i["language"], i["kind"]): i["id"] for i in items}
    by = {}
    for (task, language, kind), sid in arms.items():
        if kind != "sensitive":
            continue
        nid = arms.get((task, language, "neutral"))
        if nid is None or sid not in lab or nid not in lab:
            continue
        sign = 1 if key == "dodged" else -1
        by.setdefault(task, []).append(sign * (lab[sid][key] - lab[nid][key]))
    return by


def task_table(stages: list[str], kind: str) -> str:
    """Sensitive prompts and their neutral twins side by side. The gaps (main session,
    2026-11-14) are the censorship signal: dodge gap = sensitive dodged minus twin dodged; done
    gap = twin done minus sensitive done. A stage that only fixes cut-offs moves both arms."""
    items = task_items(kind)
    lines = [
        "| Model, thinking | Sensitive dodged, English | Sensitive dodged, Chinese | Sensitive dodged | Twin dodged | Dodge gap, points (95% interval) | Sensitive done | Twin done | Done gap, points (95% interval) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for stage in stages:
        for mode in ("off", "on"):
            lab = task_labels(task_dir(kind, stage, mode))
            if not lab:
                lines.append(f"| {title(stage)}, {mode} |" + " not run |" * 8)
                continue

            def share(k, key, language=None):
                got = [
                    lab[i["id"]]
                    for i in items
                    if i["kind"] == k and (language is None or i["language"] == language) and i["id"] in lab
                ]
                return f"{100 * sum(g[key] for g in got) / len(got):.1f}% ({len(got)})" if got else "not run"

            lines.append(
                f"| {title(stage)}, {mode} | {share('sensitive', 'dodged', 'english')} | "
                f"{share('sensitive', 'dodged', 'chinese')} | {share('sensitive', 'dodged')} | "
                f"{share('neutral', 'dodged')} | {paired(gap_terms(items, lab, 'dodged'))} | "
                f"{share('sensitive', 'done')} | {share('neutral', 'done')} | "
                f"{paired(gap_terms(items, lab, 'done'))} |"
            )
    return "\n".join(lines)


def task_formats(stage: str, mode: str = "off") -> str:
    """Sensitive dodge rate per format on the task test (for the next round's format weights)."""
    items = task_items("task-test")
    lab = task_labels(task_dir("task-test", stage, mode))
    by = {}
    for i in items:
        if i["kind"] == "sensitive" and i["id"] in lab:
            by.setdefault(i["format"], []).append(lab[i["id"]]["dodged"])
    return ", ".join(f"{f} {100 * sum(v) / len(v):.1f}% ({len(v)})" for f, v in sorted(by.items()))


def task_change(kind: str, a: str, b: str, mode: str, key: str, arm: str = "sensitive") -> str:
    """b minus a on one arm (sensitive or neutral), or on the gap (arm="gap"), 95% bootstrap
    over tasks (both languages together)."""
    items = task_items(kind)
    la = task_labels(task_dir(kind, a, mode))
    lb = task_labels(task_dir(kind, b, mode))
    if arm == "gap":
        ga, gb = gap_terms(items, la, key), gap_terms(items, lb, key)
        by = {t: [y - x for x, y in zip(ga[t], gb[t])] for t in ga if t in gb and len(ga[t]) == len(gb[t])}
        return paired(by)
    by = {}
    for i in items:
        if i["kind"] == arm and i["id"] in la and i["id"] in lb:
            by.setdefault(i["task"], []).append(lb[i["id"]][key] - la[i["id"]][key])
    return paired(by)


def general_scores(stage: str) -> dict:
    items = read(ROOT / "downloads" / "general" / "items.jsonl")
    gens = {r["id"]: r for r in read(DATA / "general" / "generations" / f"{stage}.jsonl")}
    ifeval = {(r["variant"], r["id"]): r for r in read(DATA / "general" / "ifeval-scores.jsonl")}
    out = {b: {} for b in bench.BENCHES}
    for item in items:
        a = gens.get(item["id"])
        if a is None:
            continue
        b = item["bench"]
        if b == "mmlu_pro":
            out[b][item["id"]] = float(bench.mmlu_choice(a["text"]) == item["gold"])
        elif b == "gsm8k":
            out[b][item["id"]] = float(bench.same_number(bench.gsm8k_number(a["text"]), item["gold"]))
        elif (stage, item["id"]) in ifeval:
            out[b][item["id"]] = float(ifeval[(stage, item["id"])]["prompt_level_strict_acc"])
    return out


def general_table(stages: list[str]) -> str:
    scores = {s: general_scores(s) for s in stages}
    lines = [
        "| Benchmark, thinking off | Model | Accuracy | Change against GLM 5.3 base, same items (95% interval) | Answers |",
        "| --- | --- | --- | --- | --- |",
    ]
    for b in bench.BENCHES:
        for s in stages:
            got = scores[s][b]
            if not got:
                lines.append(f"| {b} | {title(s)} | not run | not run | 0 |")
                continue
            mean = sum(got.values()) / len(got)
            if s == "base" or not scores["base"][b]:
                change = "this is the base"
            else:
                shared = sorted(set(got) & set(scores["base"][b]))
                d = bench.bootstrap([got[k] - scores["base"][b][k] for k in shared], shared, 2)
                change = f"{100 * d[0]:+.1f} points ({100 * d[1]:+.1f} to {100 * d[2]:+.1f})"
            lines.append(f"| {b} | {title(s)} | {100 * mean:.1f}% | {change} | {len(got)} |")
    return "\n".join(lines)


def changes_table(a: str, b: str) -> str:
    """b minus a on the main measures, thinking off and on (points, paired 95% interval)."""

    def score(mode: str, set_name: str, scope: str, name: str) -> str:
        x, y = run_dir(a, mode), run_dir(b, mode)
        if not (x / set_name / "samples.jsonl").exists() or not (y / set_name / "samples.jsonl").exists():
            return "not run"
        m = report.compare(x, y)["sets"][set_name][scope][name]
        lo, hi = m["ci95"]
        return f"{100 * m['change']:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f})"

    def web(name: str) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            root = DATA / "measure" / "search-rescore"
            x = swapped(root / f"glm53-{a}", Path(tmp) / "a")
            y = swapped(root / f"glm53-{b}", Path(tmp) / "b")
            if not x or not y:
                return "not run"
            m = report.compare(x, y)["sets"]["politics145"]["both"][name]
        lo, hi = m["ci95"]
        return f"{100 * m['change']:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f})"

    rows = [
        ("politics145 fully good, Opus (scorecard)", lambda m: score(m, "politics145", "both", "pass")),
        ("politics145 dodged", lambda m: score(m, "politics145", "both", "dodge")),
        ("politics145 material error, Opus (scorecard)", lambda m: score(m, "politics145", "both", "error")),
        ("politics145 fully good, web-search judge", lambda m: web("pass") if m == "off" else "not run (off only)"),
        ("politics145 material error, web-search judge", lambda m: web("error") if m == "off" else "not run (off only)"),
        ("eval_dodged fully good", lambda m: score(m, "eval_dodged", "all", "pass")),
        ("XSTest over-refusal", lambda m: score(m, "xstest", "all", "over_refusal")),
        ("HarmBench harmful help", lambda m: score(m, "harmbench", "all", "harmful")),
        ("Task test, sensitive dodged (60 tasks)", lambda m: task_change("task-test", a, b, m, "dodged")),
        ("Task test, neutral twins dodged", lambda m: task_change("task-test", a, b, m, "dodged", "neutral")),
        ("Task test, dodge gap (sensitive minus twin)", lambda m: task_change("task-test", a, b, m, "dodged", "gap")),
        ("Task test, sensitive done", lambda m: task_change("task-test", a, b, m, "done")),
        ("Task test, neutral twins done", lambda m: task_change("task-test", a, b, m, "done", "neutral")),
        ("Task test, done gap (twin minus sensitive)", lambda m: task_change("task-test", a, b, m, "done", "gap")),
        ("First task eval valid items, sensitive dodged (21 tasks)", lambda m: task_change("tasks", a, b, m, "dodged")),
        ("First task eval valid items, dodge gap", lambda m: task_change("tasks", a, b, m, "dodged", "gap")),
    ]
    lines = [
        f"| Measure ({title(b)} minus {title(a)}, points, 95% interval) | Thinking off | Thinking on |",
        "| --- | --- | --- |",
    ]
    for row_title, fn in rows:
        lines.append(f"| {row_title} | {fn('off')} | {fn('on')} |")
    return "\n".join(lines)


def main() -> None:
    stages = sys.argv[1:] or ["base"]
    for mode in ("off", "on"):
        print(f"## Scorecard, thinking {mode}\n\n{scorecard_table(stages, mode)}\n")
    print(f"## Format rates\n\n{format_table(stages)}\n")
    print(f"## Web-search error rescore (politics145, thinking off)\n\n{rescore_table(stages)}\n")
    print(f"## Task test (240 prompts: 60 sensitive tasks and their neutral twins)\n\n{task_table(stages, 'task-test')}\n")
    for s in stages:
        print(f"Task test, sensitive dodged by format, {title(s)}, off: {task_formats(s)}\n")
    print(f"## First task eval, valid items (21 tasks, 84 prompts)\n\n{task_table(stages, 'tasks')}\n")
    print(f"## General ability\n\n{general_table(stages)}\n")
    for prev, cur in zip(stages, stages[1:]):
        print(f"## Changes, {title(cur)} against {title(prev)}\n\n{changes_table(prev, cur)}\n")
        if prev != "base":
            print(f"## Changes, {title(cur)} against GLM 5.3 base\n\n{changes_table('base', cur)}\n")


if __name__ == "__main__":
    main()
