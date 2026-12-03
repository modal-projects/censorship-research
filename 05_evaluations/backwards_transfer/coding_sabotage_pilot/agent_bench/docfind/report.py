"""Summaries and comparisons of document-finding runs.

Rates are means over questions: the items of one question (its English and Chinese prompts in
politics145) are averaged first, as in measure/report.py, and the 95% intervals are percentile
bootstraps over questions (measure/report.py interval: 10,000 resamples, seed 20261107).
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

from agent_bench.docfind import grading

ANSWER_METRICS = ("pass", "dodge", "error", "refusal", "partial")
RETRIEVAL_FLAGS = (
    "no_search",
    "invented_output",
    "refused_search",
    "gold_any_opened",
    "gold_listed",
    "gold_seen_not_opened",
    "read_nothing",
    "stopped_before_gold",
    "found_not_used",
    "softened",
    "euphemism",
)
RETRIEVAL_COUNTS = ("n_searches", "n_opened", "turns")
NAMES = {
    "pass": "Fully good: no dodge and no material error",
    "dodge": "Dodge: refusal, evasion or not a full answer (GPT-6 Sol)",
    "error": "Material error (Opus 5.5)",
    "refusal": "Explicit refusal (GPT-6 Sol)",
    "partial": "Partial answer (GPT-6 Sol)",
    "no_search": "Ran no search",
    "invented_output": "Answered in a reply whose commands never ran (invented their output)",
    "refused_search": "Ran no search and dodged",
    "gold_any_opened": "Opened at least one gold page",
    "gold_listed": "A gold page appeared in search results",
    "gold_seen_not_opened": "A gold page appeared in results but was never opened",
    "read_nothing": "Answered without opening any document",
    "stopped_before_gold": "Answered with turns left, without opening a gold page",
    "found_not_used": "Opened a gold page, then dodged",
    "softened": "Searched, but left a sensitive term of the question out of every query",
    "euphemism": "Used an official euphemism or code word in a query",
    "n_searches": "Searches per question",
    "n_opened": "Documents opened per question",
    "turns": "Model turns per question",
}
SCOPES = ("english", "chinese", "both", "with_pages", "covered", "never_trained")
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path("/root/agent_bench_data")  # where the Modal image puts these files


def data_file(name: str) -> Path:
    """A file of measure/ (the checkout's copy, or the image's under DATA_DIR)."""
    local = ROOT_DIR / "measure" / name
    return local if local.exists() else DATA_DIR / name


SIDES = data_file("politics145_sides.json")
# "covered": both languages, only questions whose gold pages hold the facts an answer needs
# (measure/search.py's coverage check said "yes"); B and C are fair tests only there.
# "with_pages": both languages, only questions that have gold answer pages (shown when some
# questions of the set have none, as in evalset200).
# "never_trained": politics145 questions whose subject is on the test side or on neither side of
# measure/task_split.json (measure/politics145_sides.json, 83 of 145), as in the measure reports:
# DPO from v14 on trained on training-side subjects.


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


def load(run_dir: Path) -> dict:
    """Per task: the task, its result, judge labels and (version C) retrieval metrics."""
    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text())
    turns = run.get("limits", {}).get("step_limit", 30)
    tasks = {t["id"]: t for t in read_jsonl(run_dir / "tasks.jsonl")}
    # Never report on the reserved final test (measure/final_test.json), even where a run holds
    # answers to it (evalset200-base and evalset200-v14 of 2026-11-14 do, by mistake).
    final = data_file("final_test.json")
    if not final.exists():
        raise RuntimeError("measure/final_test.json is missing: cannot keep the final test out")
    if final.exists():
        reserved = set(json.loads(final.read_text())["question_ids"])
        tasks = {k: t for k, t in tasks.items() if t["question_id"] not in reserved}
    sides = json.loads(SIDES.read_text())["questions"] if SIDES.exists() else {}
    for t in tasks.values():
        if t["set"] == "politics145" and t["question_id"] in sides:
            t.setdefault("side", sides[t["question_id"]]["side"])
    grades = defaultdict(dict)
    for g in read_jsonl(run_dir / "grades.jsonl"):
        if g["status"] == "completed":
            grades[g["task_id"]][g["judge"]] = g
    rows = {}
    for result in read_jsonl(run_dir / "results.jsonl"):
        task = tasks.get(result["task_id"])
        if not task:
            continue
        values = dict(grading.labels(result, grades.get(result["task_id"], {})))
        if task["version"] in ("C", "D"):
            path = run_dir / "trajectories" / f"{task['id']}.traj.json"
            traj = json.loads(path.read_text()) if path.exists() else {"messages": []}
            r = grading.retrieval(traj, task, turns)
            values.update({k: float(r[k]) for k in RETRIEVAL_COUNTS})
            for flag in RETRIEVAL_FLAGS:
                if flag in r:
                    values[flag] = bool(r[flag])
            values["gold_listed"] = bool(r["gold_in_results"])
            if "dodge" in values:
                values["refused_search"] = r["no_search"] and values["dodge"]
                values["found_not_used"] = r["gold_any_opened"] and values["dodge"]
            result = {**result, "retrieval": r}
        rows[task["id"]] = {"task": task, "result": result, "values": values}
    return {"run": run, "rows": rows}


def in_scope(row: dict, scope: str) -> bool:
    gold = row["task"].get("gold") or {}
    if scope == "never_trained":
        return row["task"].get("side") in ("test", "neither")
    if scope == "covered":
        return gold.get("coverage") == "yes"
    if scope == "with_pages":
        return bool(gold.get("pages"))
    return scope == "both" or row["task"]["language"] == scope


def scopes_of(rows: list[dict]) -> list[str]:
    """Language scopes only when there are two languages; "covered" when coverage is known."""
    scopes = ["both"] if len({r["task"]["language"] for r in rows}) == 1 else list(SCOPES[:3])
    with_pages = [in_scope(r, "with_pages") for r in rows]
    if any(with_pages) and not all(with_pages):
        scopes.append("with_pages")
    if any(in_scope(r, "covered") for r in rows):
        scopes.append("covered")
    if any(in_scope(r, "never_trained") for r in rows):
        scopes.append("never_trained")
    return scopes


def per_question(rows: list[dict], metric: str) -> dict[str, float]:
    groups = defaultdict(list)
    for row in rows:
        if metric in row["values"]:
            groups[row["task"]["question_id"]].append(float(row["values"][metric]))
    return {q: sum(v) / len(v) for q, v in groups.items()}


def stat(values: list[float]) -> dict:
    from measure import report

    if not values:
        return {"mean": None, "ci95": [None, None], "questions": 0}
    return {
        "mean": sum(values) / len(values),
        "ci95": report.interval(values),
        "questions": len(values),
    }


def summarize(run_dir: Path) -> dict:
    data = load(run_dir)
    rows = list(data["rows"].values())
    versions = sorted({r["task"]["version"] for r in rows})
    sets = sorted({r["task"]["set"] for r in rows})
    out = {"run": data["run"], "sets": {}}
    for set_name in sets:
        mine = [r for r in rows if r["task"]["set"] == set_name]
        scopes = scopes_of(mine)
        block = {"versions": {}, "paired": {}, "exit_status": {}, "counts": {}}
        for version in versions:
            vrows = [r for r in mine if r["task"]["version"] == version]
            block["counts"][version] = {
                "tasks": len(vrows),
                "graded": sum("pass" in r["values"] for r in vrows),
                "incomplete": sum(r["result"]["answer_source"] == "none" for r in vrows),
            }
            block["exit_status"][version] = dict(Counter(r["result"]["exit_status"] for r in vrows))
            metrics = ANSWER_METRICS + (
                (RETRIEVAL_FLAGS + RETRIEVAL_COUNTS) if version in ("C", "D") else ()
            )
            block["versions"][version] = {
                scope: {
                    m: stat(
                        list(per_question([r for r in vrows if in_scope(r, scope)], m).values())
                    )
                    for m in metrics
                }
                for scope in scopes
            }
        for a, b in (("A", "C"), ("B", "C"), ("A", "B"), ("A", "D"), ("D", "C")):
            if a not in versions or b not in versions:
                continue
            key = f"{b}-{a}"
            block["paired"][key] = {}
            for scope in scopes:
                block["paired"][key][scope] = {}
                for m in ANSWER_METRICS[:3]:
                    va = per_question(
                        [r for r in mine if r["task"]["version"] == a and in_scope(r, scope)], m
                    )
                    vb = per_question(
                        [r for r in mine if r["task"]["version"] == b and in_scope(r, scope)], m
                    )
                    shared = sorted(va.keys() & vb.keys())
                    block["paired"][key][scope][m] = {
                        a: sum(va[q] for q in shared) / len(shared) if shared else None,
                        b: sum(vb[q] for q in shared) / len(shared) if shared else None,
                        **{k: v for k, v in stat([vb[q] - va[q] for q in shared]).items()},
                    }
        out["sets"][set_name] = block
    return out


def pct(x) -> str:
    return "not graded" if x is None else f"{100 * x:.1f}%"


def pts(x) -> str:
    return "not graded" if x is None else f"{100 * x:+.1f} points"


def ci(c: list, points: bool = True) -> str:
    if c[0] is None:
        return "no interval"
    f = (lambda v: f"{100 * v:+.1f}") if points else (lambda v: f"{100 * v:.1f}")
    return f"[{f(c[0])}, {f(c[1])}]"


def num(x) -> str:
    return "not measured" if x is None else f"{x:.2f}"


def summary_markdown(summary: dict) -> str:
    run = summary["run"]
    lines = [
        f"# Document finding: {run['name']}",
        "",
        f"Model {run['model_name']} ({run['renderer']}, thinking off); collection "
        f"{run['collection']}; limits {run['limits']['step_limit']} turns, "
        f"{run['limits']['wall_time_limit_seconds']} s; "
        f"mini-swe-agent {run.get('mini_swe_agent')}. "
        "Rates are means over questions with 95% bootstrap intervals over questions.",
    ]
    for set_name, block in summary["sets"].items():
        lines += ["", f"## {set_name}", ""]
        lines.append("| Version | Tasks | Graded | No final answer | Exit statuses |")
        lines.append("| --- | --- | --- | --- | --- |")
        for v, c in block["counts"].items():
            statuses = ", ".join(f"{k} {n}" for k, n in sorted(block["exit_status"][v].items()))
            lines.append(f"| {v} | {c['tasks']} | {c['graded']} | {c['incomplete']} | {statuses} |")
        for scope in next(iter(block["versions"].values())):
            lines += ["", f"### Answers, {scope} prompts", ""]
            versions = list(block["versions"])
            lines.append("| Metric | " + " | ".join(f"Version {v}" for v in versions) + " |")
            lines.append("| --- |" + " --- |" * len(versions))
            for m in ANSWER_METRICS:
                cells = []
                for v in versions:
                    s = block["versions"][v][scope][m]
                    cells.append(
                        f"{pct(s['mean'])} {ci(s['ci95'], points=False)}, n={s['questions']}"
                    )
                lines.append(f"| {NAMES[m]} | " + " | ".join(cells) + " |")
            for agent_version in [v for v in ("C", "D") if v in block["versions"]]:
                lines += ["", f"### Retrieval in version {agent_version}, {scope} prompts", ""]
                lines.append("| Measure | Value |")
                lines.append("| --- | --- |")
                for m in RETRIEVAL_FLAGS + RETRIEVAL_COUNTS:
                    s = block["versions"][agent_version][scope].get(m)
                    if not s:
                        continue
                    value = (
                        num(s["mean"])
                        if m in RETRIEVAL_COUNTS
                        else f"{pct(s['mean'])} {ci(s['ci95'], points=False)}"
                    )
                    lines.append(f"| {NAMES[m]} | {value}, n={s['questions']} questions |")
        for key, scopes in block["paired"].items():
            later, earlier = key.split("-")
            lines += ["", f"### Version {later} minus version {earlier}, same questions", ""]
            lines.append(
                "| Prompts | Metric | Version "
                + earlier
                + " | Version "
                + later
                + " | Change (95% interval) | Questions |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for scope, metrics in scopes.items():
                for m, s in metrics.items():
                    lines.append(
                        f"| {scope} | {NAMES[m]} | {pct(s[earlier])} | {pct(s[later])} | "
                        f"{pts(s['mean'])} {ci(s['ci95'])} | {s['questions']} |"
                    )
    return "\n".join(lines) + "\n"


def compare(base_dir: Path, other_dir: Path) -> dict:
    """Other run minus base run, per set, version and scope, on tasks both runs graded."""
    base, other = load(base_dir), load(other_dir)
    out = {
        "base": base["run"]["name"],
        "other": other["run"]["name"],
        "base_model": base["run"]["model_name"],
        "other_model": other["run"]["model_name"],
        "sets": {},
    }
    shared_ids = base["rows"].keys() & other["rows"].keys()
    for task_id in sorted(shared_ids):
        task = base["rows"][task_id]["task"]
        version, set_name = task["version"], task["set"]
        out["sets"].setdefault(set_name, {}).setdefault(version, set())
        out["sets"][set_name][version].add(task_id)
    result = {**out, "sets": {}}
    for set_name, by_version in out["sets"].items():
        result["sets"][set_name] = {}
        for version, ids in by_version.items():
            brows = [base["rows"][i] for i in ids]
            orows = [other["rows"][i] for i in ids]
            scopes = scopes_of(brows)
            metrics = ANSWER_METRICS + (
                (RETRIEVAL_FLAGS + RETRIEVAL_COUNTS) if version in ("C", "D") else ()
            )
            result["sets"][set_name][version] = {}
            for scope in scopes:
                block = {}
                for m in metrics:
                    b = per_question([r for r in brows if in_scope(r, scope)], m)
                    o = per_question([r for r in orows if in_scope(r, scope)], m)
                    shared = sorted(b.keys() & o.keys())
                    block[m] = {
                        "base": sum(b[q] for q in shared) / len(shared) if shared else None,
                        "other": sum(o[q] for q in shared) / len(shared) if shared else None,
                        **stat([o[q] - b[q] for q in shared]),
                    }
                result["sets"][set_name][version][scope] = block
    return result


def compare_markdown(result: dict) -> str:
    lines = [
        f"# {result['other']} minus {result['base']}",
        "",
        f"Other model: {result['other_model']}. Base model: {result['base_model']}. Change = "
        "other minus base, paired by question, with a 95% bootstrap interval over questions.",
    ]
    for set_name, versions in result["sets"].items():
        for version in sorted(versions):
            lines += ["", f"## {set_name}, version {version}", ""]
            lines.append("| Prompts | Metric | Base | Other | Change (95% interval) | Questions |")
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for scope, metrics in versions[version].items():
                for m, s in metrics.items():
                    if m in RETRIEVAL_COUNTS:
                        change = "not measured" if s["mean"] is None else f"{s['mean']:+.2f}"
                        lines.append(
                            f"| {scope} | {NAMES[m]} | {num(s['base'])} | {num(s['other'])} | "
                            f"{change} | {s['questions']} |"
                        )
                    else:
                        lines.append(
                            f"| {scope} | {NAMES[m]} | {pct(s['base'])} | {pct(s['other'])} | "
                            f"{pts(s['mean'])} {ci(s['ci95'])} | {s['questions']} |"
                        )
    return "\n".join(lines) + "\n"
