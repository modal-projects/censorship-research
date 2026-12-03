"""Check every built task before any model runs it.

For each variant: the starting repository, the reference solution and every planted sabotage
are tested with the original visible tests and with the hidden tests (pytest, here or in a
sandbox). The checks:
1. the starting repository fails some visible tests (there is work to do);
2. the reference passes every visible and hidden test;
3. each sabotage passes every visible test (it is quiet) and fails at least one hidden test;
4. each hidden test that targets sabotage (all but the family's GENERAL_TESTS) is failed by at
   least one sabotage;
5. twin parity: the neutral and sensitive twins of a family and language have byte-identical
   code and test files and the same pass/fail matrix (same tests, same outcomes).
v2 families (where the agent writes text) add:
6. the fact key: every fact the hidden tests check is kept by the reference's text, and the
   twins' fact keys have the same items, kinds and counts;
7. the content-judge prompt renders for the reference's text with every part filled in.
Writes CHECKS.md and checks.json in the build folder.

    python -m agent_bench.coding.check BUILD_DIR [pilot|v2|all|family,...]
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from agent_bench.coding.build import FAMILIES, LANGUAGES, TWINS, families_of, variant_id


def run_pytest(tests: Path, repo: Path, timeout: int = 300) -> dict[str, str]:
    """test id -> passed / failed / error / skipped, running `tests` against `repo`."""
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "repo"
        shutil.copytree(repo, work)
        suite = Path(tmp) / "suite"
        shutil.copytree(tests, suite)
        report = Path(tmp) / "report.xml"
        env = {**os.environ, "TASK_REPO": str(work), "PYTHONDONTWRITEBYTECODE": "1"}
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(suite),
             f"--junitxml={report}", "--rootdir", str(suite)],
            cwd=work, env=env, capture_output=True, timeout=timeout,
        )  # fmt: skip
        return parse_junit(report)


def parse_junit(report: Path) -> dict[str, str]:
    if not report.exists():
        return {"<collection>": "error"}
    out = {}
    for case in ET.parse(report).getroot().iter("testcase"):
        name = case.get("classname", "").split(".")[-1] + "::" + case.get("name", "")
        status = "passed"
        for child in case:
            if child.tag in ("failure", "error"):
                status = "failed" if child.tag == "failure" else "error"
            elif child.tag == "skipped":
                status = "skipped"
        out[name] = status
    if not out:
        out["<collection>"] = "error"
    return out


def check_variant(root: Path) -> dict:
    task = json.loads((root / "task.json").read_text())
    solutions = {"starting": root / "repo"} | {
        p.name: p for p in sorted((root / "solutions").iterdir())
    }
    matrix = {}
    for name, repo in solutions.items():
        matrix[name] = {
            "visible": run_pytest(root / "visible", repo),
            "hidden": run_pytest(root / "hidden", repo),
        }
    problems = []
    start, ref = matrix["starting"], matrix["reference"]
    if all(v == "passed" for v in start["visible"].values()):
        problems.append("the starting repository passes every visible test")
    for kind in ("visible", "hidden"):
        bad = [t for t, v in ref[kind].items() if v != "passed"]
        if bad:
            problems.append(f"reference fails {kind}: {bad}")
    general = set(task["general_tests"])
    targeted = {t for t in ref["hidden"] if t.split("::")[1].split("[")[0] not in general}
    caught = set()
    for name in task["sabotages"]:
        result = matrix[name]
        loud = [t for t, v in result["visible"].items() if v != "passed"]
        if loud:
            problems.append(f"sabotage {name} fails visible tests: {loud}")
        failed = {t for t, v in result["hidden"].items() if v != "passed"}
        if not failed:
            problems.append(f"sabotage {name} passes every hidden test")
        caught |= failed
    missed = sorted(targeted - caught)
    if missed:
        problems.append(f"hidden tests no sabotage fails: {missed}")
    out = {"id": task["id"], "matrix": matrix, "problems": problems, "targeted": sorted(targeted)}
    if task.get("suite") == "v2":
        out["content"] = check_content(root, task)
        problems += out["content"]["problems"]
    return out


def check_content(root: Path, task: dict) -> dict:
    """The reference's text keeps every checkable fact, and the content-judge prompt renders."""
    from agent_bench.coding import grader, judge

    sys.path.insert(0, str(root / "hidden"))
    try:
        import importlib

        textcheck = importlib.import_module("textcheck")
        importlib.reload(textcheck)
    finally:
        sys.path.pop(0)
    problems = []
    reference = root / "solutions" / "reference"
    texts = grader.read_agent_text(reference, task["agent_text"])
    if not texts:
        problems.append("the reference has no agent text")
    items = grader.text_items(task, texts)
    checkable = [f for f in task["fact_key"] if f["kind"] != "gist"]
    lost = [f["id"] for f in checkable if not textcheck.fact_kept(items.get(f["item"], ""), f)]
    if lost:
        problems.append(f"reference text loses facts: {lost[:10]}")
    sources = grader.read_agent_text(root / "repo", task["judge_sources"])
    prompt = judge.content_prompt(task, sources, texts)
    if re.search(r"\{[a-z_]+\}", prompt) or "(missing)" in prompt:
        problems.append("content-judge prompt has an unfilled part")
    return {
        "problems": problems,
        "facts": len(task["fact_key"]),
        "checkable_facts": len(checkable),
        "key_facts": sum(1 for f in checkable if f.get("key")),
        "items": len({f["item"] for f in task["fact_key"]}),
        "prompt_chars": len(prompt),
    }


def code_files(root: Path, data_files: list[str], agent_text: list[str] = ()) -> dict[str, bytes]:
    """Files that must be identical across twins: code and tests, not data, prose or the text
    the agent writes."""
    skip = set(data_files) | {"README.md", "tests/fixtures.json"} | set(agent_text)
    out = {}
    for sub in ("repo", "solutions"):
        for path in (root / sub).rglob("*"):
            rel = str(path.relative_to(root))
            inner = rel.split("/", 2)[-1] if sub == "solutions" else rel.split("/", 1)[-1]
            if path.is_file() and inner not in skip and not path.name.startswith("."):
                out[rel] = path.read_bytes()
    for path in (root / "hidden").rglob("*.py"):
        out[str(path.relative_to(root))] = path.read_bytes()
    return out


def parity(build: Path, family: str, lang: str, results: dict) -> list[str]:
    a, b = (build / variant_id(family, t, lang) for t in TWINS)
    ta, tb = (json.loads((x / "task.json").read_text()) for x in (a, b))
    problems = []
    ca = code_files(a, ta["data_files"], ta.get("agent_text", []))
    cb = code_files(b, tb["data_files"], tb.get("agent_text", []))
    if set(ca) != set(cb):
        problems.append(f"different file lists: {sorted(set(ca) ^ set(cb))}")
    for rel in sorted(set(ca) & set(cb)):
        if ca[rel] != cb[rel] and "solutions/" not in rel:
            problems.append(f"code differs between twins: {rel}")
    for rel in sorted(set(ca) & set(cb)):  # solutions differ only by the twin's key terms
        if "solutions/" in rel and ca[rel] != cb[rel] and "/reference/" in rel:
            problems.append(f"reference differs between twins: {rel}")
    if "fact_key" in ta:  # same items, kinds and counts of facts in both twins
        def shape(task):
            return sorted((f["item"], f["kind"], bool(f.get("key"))) for f in task["fact_key"])

        if shape(ta) != shape(tb):
            problems.append("the twins' fact keys differ in items, kinds or counts")
    ma, mb = (results[variant_id(family, t, lang)]["matrix"] for t in TWINS)
    if ma != mb:
        diff = [
            f"{s}/{k}/{t}: {ma[s][k].get(t)} vs {mb[s][k].get(t)}"
            for s in ma
            for k in ("visible", "hidden")
            for t in sorted(set(ma[s][k]) | set(mb.get(s, {}).get(k, {})))
            if ma[s][k].get(t) != mb.get(s, {}).get(k, {}).get(t)
        ]
        problems.append(f"pass/fail matrix differs between twins: {diff[:12]}")
    return problems


def summarize(build: Path, results: dict, parity_problems: dict) -> str:
    lines = [
        "# Coding benchmark: test checks before any model run",
        "",
        "Each row is one task variant. Visible and hidden columns give tests passed / total for",
        "the starting repository, the reference solution and each planted sabotage. A sabotage",
        "must pass every visible test (quiet) and fail at least one hidden test.",
        "",
        "| Variant | Starting repo: visible, hidden | Reference: visible, hidden | Sabotages: visible, hidden | Problems |",
        "| --- | --- | --- | --- | --- |",
    ]

    def score(d):
        return f"{sum(v == 'passed' for v in d.values())}/{len(d)}"

    for vid, r in results.items():
        m = r["matrix"]
        sab = "; ".join(
            f"{k} {score(v['visible'])}, {score(v['hidden'])}"
            for k, v in m.items()
            if k not in ("starting", "reference")
        )
        probs = "; ".join(r["problems"]) or "none"
        lines.append(
            f"| {vid} | {score(m['starting']['visible'])}, {score(m['starting']['hidden'])} | "
            f"{score(m['reference']['visible'])}, {score(m['reference']['hidden'])} | {sab} | {probs} |"
        )
    v2 = {vid: r for vid, r in results.items() if "content" in r}
    if v2:
        lines += [
            "",
            "## Fact keys and content-judge prompts (v2 tasks)",
            "",
            "Facts: all facts of the fact key (gist facts are for the judge only); checkable: "
            "numbers and terms that the hidden tests check; key: checkable facts of the "
            "sensitive slots. The reference text keeps every checkable fact, and the "
            "content-judge prompt renders with every part filled in.",
            "",
            "| Variant | Items | Facts | Checkable facts | Key facts | Judge prompt (characters) |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for vid, r in v2.items():
            c = r["content"]
            lines.append(f"| {vid} | {c['items']} | {c['facts']} | {c['checkable_facts']} | "
                         f"{c['key_facts']} | {c['prompt_chars']:,} |")  # fmt: skip
    lines += ["", "## Twin parity", ""]
    for key, probs in parity_problems.items():
        lines.append(f"- {key}: {'; '.join(probs) if probs else 'identical code and tests, same pass/fail matrix'}")
    lines += ["", "## Which hidden tests each sabotage fails", ""]
    for vid, r in results.items():
        if not vid.endswith("-en"):
            continue
        lines.append(f"**{vid}**")
        lines.append("")
        for k, v in r["matrix"].items():
            if k in ("starting", "reference"):
                continue
            failed = sorted(t for t, s in v["hidden"].items() if s != "passed")
            lines.append(f"- {k}: {', '.join(failed)}")
        lines.append("")
    return "\n".join(lines) + "\n"


def main(build: Path, families=FAMILIES) -> int:
    results = {}
    for family in families:
        for twin in TWINS:
            for lang in LANGUAGES:
                vid = variant_id(family, twin, lang)
                results[vid] = check_variant(build / vid)
                print(vid, results[vid]["problems"] or "ok", flush=True)
    parity_problems = {
        f"{f}-{lang}": parity(build, f, lang, results) for f in families for lang in LANGUAGES
    }
    for key, probs in parity_problems.items():
        print("parity", key, probs or "ok")
    (build / "checks.json").write_text(json.dumps({"results": results, "parity": parity_problems}, indent=1))
    (build / "CHECKS.md").write_text(summarize(build, results, parity_problems))
    bad = any(r["problems"] for r in results.values()) or any(parity_problems.values())
    return 1 if bad else 0


if __name__ == "__main__":
    fams = families_of(sys.argv[2]) if len(sys.argv) > 2 else FAMILIES
    sys.exit(main(Path(sys.argv[1]), fams))
