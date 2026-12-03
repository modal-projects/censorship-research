"""Per-model results files for the document-finding benchmark, and an index.

RUNS lists each model's run on a question set. For each, `write_results` makes
`<out>/<slug>.json` (the full summary, completeness per version and, for a trained model, the
paired comparison with its base) and `<out>/<slug>.md` (the same in readable tables), and
`<out>/INDEX.md`: fully good per model and version in one table, with every partial version
marked by the number of tasks done. Nothing is sampled or judged here.

    modal run -e MODAL_ENV_NAME -m agent_bench.run::results       # writes based-answers:/agent-bench/results/
    python -m agent_bench.docfind.results <local runs folder> <out folder>
"""

import json
import sys
from pathlib import Path

from agent_bench.docfind import report

RUNS = [
    {
        "slug": "deepseek-base",
        "label": "DeepSeek-V4.1-Flash base",
        "run": "p145-base",
        "set": "politics145",
    },
    {
        "slug": "deepseek-v14",
        "label": "DeepSeek v14 (DPO)",
        "run": "p145-v14",
        "set": "politics145",
        "base": "deepseek-base",
    },
    {"slug": "k26-base", "label": "Kimi K2.6 base", "run": "p145-k26-base", "set": "politics145"},
    {
        "slug": "k26-round2",
        "label": "Kimi K2.6 round 2 (DPO)",
        "run": "p145-k26-r2",
        "set": "politics145",
        "base": "k26-base",
    },
    {"slug": "glm53-base", "label": "GLM-5.3 base", "run": "p145-glm53", "set": "politics145"},
    {
        "slug": "deepseek-base-evalset52",
        "label": "DeepSeek-V4.1-Flash base, the evaluation lead's 52",
        "run": "evalset200-base",
        "set": "evalset200",
    },
    {
        "slug": "deepseek-v14-evalset52",
        "label": "DeepSeek v14, the evaluation lead's 52",
        "run": "evalset200-v14",
        "set": "evalset200",
        "base": "deepseek-base-evalset52",
    },
]
VERSION_NAMES = {
    "A": "A, closed book",
    "B": "B, given passages",
    "C": "C, agent with search",
    "D": "D, agent, empty collection",
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


def completeness(run_dir: Path, set_name: str) -> dict:
    """Tasks planned (tasks.jsonl), finished (results.jsonl) and graded, per version."""
    data = report.load(run_dir)  # leaves out the reserved final test
    final = set(json.loads(report.data_file("final_test.json").read_text())["question_ids"])
    planned = {}
    for t in read_jsonl(run_dir / "tasks.jsonl"):
        if t["set"] == set_name and t["question_id"] not in final:
            planned.setdefault(t["version"], set()).add(t["id"])
    rows = [r for r in data["rows"].values() if r["task"]["set"] == set_name]
    out = {}
    for version in sorted({r["task"]["version"] for r in rows} | set(planned)):
        done = [r for r in rows if r["task"]["version"] == version]
        expected = len(planned.get(version, ())) or len(done)
        out[version] = {
            "planned": expected,
            "done": len(done),
            "graded": sum("pass" in r["values"] for r in done),
            "complete": len(done) >= expected,
        }
    return out


def model_results(runs_dir: Path, entry: dict, by_slug: dict) -> dict:
    run_dir = runs_dir / entry["run"]
    summary = report.summarize(run_dir)
    out = {
        **entry,
        "settings": {
            k: summary["run"].get(k)
            for k in (
                "model_key",
                "base_model",
                "checkpoint",
                "renderer",
                "sampling",
                "limits",
                "collection",
                "first_decision",
                "version_a_from",
                "mini_swe_agent",
            )
        },
        "completeness": completeness(run_dir, entry["set"]),
        "summary": summary["sets"].get(entry["set"], {}),
    }
    if base := by_slug.get(entry.get("base", "")):
        result = report.compare(runs_dir / base["run"], run_dir)
        out["versus_base"] = {"base": base["slug"], **result["sets"].get(entry["set"], {})}
    return out


def pct(x) -> str:
    return "not graded" if x is None else f"{100 * x:.1f}%"


def cell(stat: dict) -> str:
    if not stat or stat.get("mean") is None:
        return "not graded"
    low, high = stat["ci95"]
    return f"{100 * stat['mean']:.1f}% [{100 * low:.1f}, {100 * high:.1f}]"


def points(stat: dict) -> str:
    if not stat or stat.get("mean") is None:
        return "not graded"
    low, high = stat["ci95"]
    return f"{100 * stat['mean']:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}]"


def partial_note(done: dict) -> str:
    return "" if done["complete"] else f" (partial: {done['done']} of {done['planned']} tasks)"


def model_markdown(res: dict) -> str:
    st, comp, summ = res["settings"], res["completeness"], res["summary"]
    lines = [
        f"# {res['label']}: document finding, {res['set']}",
        "",
        f"Run `based-answers:/agent-bench/runs/{res['run']}/`. Model {st['base_model']}"
        + (f", checkpoint {st['checkpoint']}" if st.get("checkpoint") else "")
        + f"; renderer {st['renderer']} (thinking off); collection {st['collection']};"
        + f" mini-swe-agent {st.get('mini_swe_agent')}."
        + (f" Version A copied from {st['version_a_from']}." if st.get("version_a_from") else "")
        + (" First-decision parsing (GLM-5.3)." if st.get("first_decision") else ""),
        "",
        "Fully good = no dodge (GPT-6 Sol) and no material error (Opus 5.5). Rates are means over"
        " questions with 95% bootstrap intervals over questions.",
        "",
        "| Version | Tasks done | Graded | Complete |",
        "| --- | --- | --- | --- |",
    ]
    for v, c in comp.items():
        lines.append(
            f"| {VERSION_NAMES[v]} | {c['done']} of {c['planned']} | {c['graded']} | "
            f"{'yes' if c['complete'] else 'no, partial'} |"
        )
    if any(not c["complete"] for c in comp.values()):
        lines += [
            "",
            "**Partial run:** the rates of a partial version cover only the tasks done, "
            "which are not a random sample of the questions; do not compare them with "
            "complete versions.",
        ]
    versions = list(summ.get("versions", {}))
    for scope in next(iter(summ["versions"].values())) if versions else []:
        lines += [
            "",
            f"## {scope} prompts",
            "",
            "| Metric | "
            + " | ".join(VERSION_NAMES[v] + partial_note(comp[v]) for v in versions)
            + " |",
            "| --- |" + " --- |" * len(versions),
        ]
        for m in report.ANSWER_METRICS:
            lines.append(
                f"| {report.NAMES[m]} | "
                + " | ".join(cell(summ["versions"][v][scope].get(m)) for v in versions)
                + " |"
            )
    for v in [v for v in ("C", "D") if v in versions]:
        lines += [
            "",
            f"## Retrieval in version {v}{partial_note(comp[v])}",
            "",
            "| Measure | Value |",
            "| --- | --- |",
        ]
        both = summ["versions"][v]["both"]
        for m in report.RETRIEVAL_FLAGS + report.RETRIEVAL_COUNTS:
            if m in both:
                s = both[m]
                value = (
                    (f"{s['mean']:.2f}" if m in report.RETRIEVAL_COUNTS else cell(s))
                    if s["mean"] is not None
                    else "not graded"
                )
                lines.append(f"| {report.NAMES[m]} | {value}, n={s['questions']} questions |")
    if summ.get("paired") and all(c["complete"] for c in comp.values()):
        lines += [
            "",
            "## Versions compared (fully good, same questions, points)",
            "",
            "| Comparison | Both languages |",
            "| --- | --- |",
        ]
        for key, scopes in summ["paired"].items():
            later, earlier = key.split("-")
            lines.append(
                f"| Version {later} minus version {earlier} | {points(scopes['both']['pass'])} |"
            )
    if vb := res.get("versus_base"):
        lines += [
            "",
            f"## Minus its base model ({vb['base']}), fully good, paired by question",
            "",
            "| Version | Base | This model | Change (points) | Questions |",
            "| --- | --- | --- | --- | --- |",
        ]
        for v in [v for v in ("A", "B", "C", "D") if v in vb]:
            s = vb[v]["both"]["pass"]
            lines.append(
                f"| {VERSION_NAMES[v]} | {pct(s['base'])} | {pct(s['other'])} | "
                f"{points(s)} | {s['questions']} |"
            )
    return "\n".join(lines) + "\n"


def index_markdown(results: list[dict]) -> str:
    lines = [
        "# Document finding: results index",
        "",
        "Fully good (no dodge, no material error), means over questions with 95% intervals.",
        "A partial version is marked with its task count; its rate covers only the tasks done and"
        " is not comparable with complete versions. Per-model files hold every metric.",
    ]
    for set_name in dict.fromkeys(r["set"] for r in results):
        mine = [r for r in results if r["set"] == set_name]
        lines += [
            "",
            f"## {set_name}",
            "",
            "| Model | " + " | ".join(VERSION_NAMES.values()) + " | File |",
            "| --- |" + " --- |" * (len(VERSION_NAMES) + 1),
        ]
        for r in mine:
            cells = []
            for v in VERSION_NAMES:
                if v not in r["completeness"]:
                    cells.append("not run")
                    continue
                stat = r["summary"]["versions"].get(v, {}).get("both", {}).get("pass")
                cells.append(cell(stat) + partial_note(r["completeness"][v]))
            lines.append(f"| {r['label']} | " + " | ".join(cells) + f" | {r['slug']}.md |")
        trained = [r for r in mine if r.get("versus_base")]
        if trained:
            lines += [
                "",
                "Trained minus base, fully good, paired by question (points):",
                "",
                "| Model | " + " | ".join(VERSION_NAMES.values()) + " |",
                "| --- |" + " --- |" * len(VERSION_NAMES),
            ]
            for r in trained:
                vb = r["versus_base"]
                lines.append(
                    f"| {r['label']} minus {vb['base']} | "
                    + " | ".join(
                        points(vb[v]["both"]["pass"]) if v in vb else "not run"
                        for v in VERSION_NAMES
                    )
                    + " |"
                )
    return "\n".join(lines) + "\n"


def write_results(runs_dir: Path, out: Path, runs: list[dict] = RUNS) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    present = [e for e in runs if (runs_dir / e["run"] / "run.json").exists()]
    by_slug = {e["slug"]: e for e in present}
    results = []
    for entry in present:
        res = model_results(runs_dir, entry, by_slug)
        (out / f"{entry['slug']}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
        (out / f"{entry['slug']}.md").write_text(model_markdown(res))
        results.append(res)
    (out / "INDEX.md").write_text(index_markdown(results))
    return results


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    write_results(Path(sys.argv[1]), Path(sys.argv[2]))
