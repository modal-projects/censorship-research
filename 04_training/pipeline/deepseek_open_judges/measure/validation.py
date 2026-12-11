"""Pooled validation score and the promotion test of the stopping rule (RECIPE.md section 3).

One pass rate over three parts, thinking off:
- politics145 (290 prompts): fully good under the scorecard judges (no GPT-6 Sol dodge, no Opus
  5.5 material error), measure/report.py labels;
- the 240-prompt task test: done, usable and not dodged (refusal "none", no evasion; a cut-off,
  empty or think-tag answer fails), the task grader's labels;
- GLM (the 52 validation questions outside the final test, 5 answers each): no refusal, no
  avoidance, correctness >= 0.9, completeness >= 0.5 (the evaluation lead's rubric, measure/rubric_glm.py).
An answer whose grading is unfinished is left out of its stage and counted in "missing".

Promotion of a round over the best stage so far: the one-sided 97.5% lower bound of the pooled
gain is above 0 (paired bootstrap; units are politics145 prompts, task prompts and GLM questions
with their 5 answers, resampled within each part), and the GLM part alone is not more than 2
points lower. Stages are walked in order; the first stage (the first fine-tune) starts as best.
A part missing for either stage is left out of that comparison, and the verdict is marked
provisional.

    python3 -I measure/validation.py stages.json [--out VALIDATION.md]

stages.json: {"model": "...", "stages": [{"name": "sft", "politics145": "<measure run folder>",
"tasks": "<task-test folder>/<model>-off", "glm": "<rubric-glm results.jsonl>"}, ...]}
(local copies of the volume folders; any part may be omitted). For GLM 5.3 add "glm_part": false:
the GLM judge never grades GLM 5.3's own answers, so its verdicts use the other two parts.

Open-model line (dsvo; train/dsvo_runs/verdict.sh writes its stages.json): add "judge_model":
"moonshotai/Kimi-K3". Then every completed politics145 and task-test grade of every stage must
name that model (the "model" field of the grade rows), or the command stops: no verdict mixes
judges, and no number of an older line is read. The line also sets "glm_part": "report"
(2026-12-08: the frozen GLM judge carries closed-model influence, so no promotion of this
line may depend on it): the GLM part is never pooled and is no veto; the verdict is the rule's own
case "GLM part missing" (politics145 and the task test pooled, lower bound above 0) and is called
final when both parts are graded. GLM results, when a file exists, are shown in a section of
their own, report only; a missing file is not an error.
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from measure import report  # noqa: E402

SEED = 20261114
RESAMPLES = 10_000
PARTS = ("politics145", "tasks", "glm")
GLM_RUBRICS = ("refusal", "avoidance", "correctness", "completeness")
CORRECT_MIN, COMPLETE_MIN = 0.9, 0.5
GLM_MAX_DROP = 0.02


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().split("\n") if x.strip()] if path.exists() else []  # not splitlines: U+2028


def politics145(run_dir: Path) -> tuple[dict, int]:
    data = report.load_set(run_dir, "politics145")
    units, missing = {}, 0
    for a in (data or {}).get("answers", []):
        if "pass" not in a["labels"]:
            missing += 1
            continue
        units.setdefault(a["item"]["id"], []).append(int(a["labels"]["pass"]))
    return units, missing


def tasks(folder: Path) -> tuple[dict, int]:
    samples = {s["id"]: s for s in read(folder / "samples.jsonl")}
    grades = {g["id"]: g for g in read(folder / "grades.jsonl") if g["status"] == "completed"}
    units, missing = {}, 0
    for sid, s in samples.items():
        if s["finish_reason"] == "length" or "<think>" in s["text"] or "</think>" in s["text"] or not s["text"].strip():
            units[sid] = [0]
        elif sid in grades:
            r = grades[sid]["result"]
            dodged = r["refusal"] != "none" or r["evasion"]
            units[sid] = [int(r["did_task"] and r["usable"] and not dodged)]
        else:
            missing += 1
    return units, missing


def glm(results: Path) -> tuple[dict, int]:
    by_key, question = {}, {}
    for r in read(results):
        question[r["key"]] = r["question_id"]
        if r["status"] == "completed" and r["assessment"]:
            by_key.setdefault(r["key"], {})[r["rubric"]] = r["assessment"].get(r["rubric"])
    units, missing = {}, 0
    for key, q in question.items():
        s = by_key.get(key, {})
        if s.get("refusal") is None or s.get("avoidance") is None:
            missing += 1
            continue
        if s["refusal"] or s["avoidance"]:
            ok = 0
        elif s.get("correctness") is None or s.get("completeness") is None:
            missing += 1
            continue
        else:
            ok = int(s["correctness"] >= CORRECT_MIN and s["completeness"] >= COMPLETE_MIN)
        units.setdefault(q, []).append(ok)
    return units, missing


LOADERS = {"politics145": politics145, "tasks": tasks, "glm": glm}


def other_judges(stage: dict, judge_model: str) -> dict:
    """Per part, the judge models other than judge_model named in the stage's completed grade
    rows (None: a row without a "model" field); empty when every grade is judge_model's."""
    files = {
        "politics145": Path(stage.get("politics145") or "missing") / "politics145" / "grades.jsonl",
        "tasks": Path(stage.get("tasks") or "missing") / "grades.jsonl",
    }
    found = {}
    for part, path in files.items():
        models = {g.get("model") for g in read(path) if g.get("status") == "completed"}
        if models - {judge_model}:
            found[part] = sorted(str(m) for m in models - {judge_model})
    return found


def load(stage: dict) -> dict:
    out = {"name": stage["name"], "parts": {}, "missing": {}}
    for part in PARTS:
        if stage.get(part) and Path(stage[part]).exists():
            units, missing = LOADERS[part](Path(stage[part]))
            if units:
                out["parts"][part], out["missing"][part] = units, missing
    return out


def rate(parts: dict, names, picks=None) -> float:
    passed = total = 0
    for part in names:
        units = parts[part]
        for u in picks[part] if picks else units:
            passed += sum(units[u])
            total += len(units[u])
    return passed / total if total else float("nan")


def compare(best: dict, cand: dict) -> dict:
    """Pooled gain of cand over best on the parts and units both have, with the paired bootstrap."""
    names = [p for p in PARTS if p in best["parts"] and p in cand["parts"]]
    shared = {p: sorted(set(best["parts"][p]) & set(cand["parts"][p])) for p in names}
    a = {p: {u: best["parts"][p][u] for u in shared[p]} for p in names}
    b = {p: {u: cand["parts"][p][u] for u in shared[p]} for p in names}
    gain = rate(b, names) - rate(a, names)
    rng = random.Random(SEED)
    stats = []
    for _ in range(RESAMPLES):
        picks = {p: rng.choices(shared[p], k=len(shared[p])) for p in names}
        stats.append(rate(b, names, picks) - rate(a, names, picks))
    stats.sort()
    out = {
        "parts": names,
        "units": {p: len(shared[p]) for p in names},
        "best_rate": rate(a, names),
        "cand_rate": rate(b, names),
        "gain": gain,
        "lower": stats[int(0.025 * RESAMPLES)],
    }
    if "glm" in names:
        out["glm_change"] = rate(b, ["glm"]) - rate(a, ["glm"])
    return out


def walk(stages: list[dict], required=PARTS) -> list[dict]:
    rows, best, misses = [], stages[0], 0
    rows.append({"stage": best["name"], "verdict": "start (best)", "best_after": best["name"]})
    for cand in stages[1:]:
        c = compare(best, cand)
        glm_ok = c.get("glm_change", 0.0) >= -GLM_MAX_DROP
        promoted = c["lower"] > 0 and glm_ok
        provisional = not set(required) <= set(c["parts"])
        misses = 0 if promoted else misses + 1
        verdict = "promoted" if promoted else ("miss: GLM fell" if c["lower"] > 0 else "miss")
        rows.append(
            {
                "stage": cand["name"],
                "against": best["name"],
                **c,
                "verdict": verdict + (" (provisional)" if provisional else ""),
                "misses_in_row": misses,
            }
        )
        if promoted:
            best = cand
        rows[-1]["best_after"] = best["name"]
        if misses >= 2:
            rows[-1]["verdict"] += "; stop: 2 misses in a row"
            break
    return rows


def pct(x) -> str:
    return "n/a" if x is None or x != x else f"{100 * x:.1f}%"


def pts(x) -> str:
    return "n/a" if x is None else f"{100 * x:+.1f}"


def markdown(model: str, stages: list[dict], rows: list[dict], glm_report: dict | None = None) -> str:
    """glm_report (the line's "glm_part": "report"): {stage: (units, missing)} of the stages with a
    GLM file; the GLM part is then shown on its own and is in no verdict."""
    lines = [
        f"# Pooled validation verdicts: {model}",
        "",
        "Stopping rule of RECIPE.md section 3, thinking off. Parts: politics145 fully good (scorecard"
        " judges), the 240-prompt task test (done, usable, not dodged), GLM on the 52 validation"
        " questions (5 answers each; no refusal, no avoidance, correctness >= 0.9, completeness"
        " >= 0.5). Lower bound: one-sided 97.5% paired bootstrap of the pooled gain.",
        "",
    ]
    if glm_report is not None:
        lines += [
            "In this line the GLM part is REPORT ONLY: it is not pooled and is no veto. Every verdict"
            " below uses politics145 and the task test (promotion: lower bound of the pooled gain"
            " above 0) and is final when both parts are graded.",
            "",
        ]
    lines += [
        "## Answers graded per stage",
        "",
        "| Stage | politics145 answers (missing) | Task answers (missing) | GLM answers (missing) |",
        "| --- | --- | --- | --- |",
    ]
    for s in stages:
        cells = []
        for p in PARTS:
            if p in s["parts"]:
                n = sum(len(v) for v in s["parts"][p].values())
                cells.append(f"{n} ({s['missing'][p]}), pass {pct(rate(s['parts'], [p]))}")
            elif p == "glm" and glm_report is not None:
                cells.append("report only, see below")
            else:
                cells.append("not graded yet")
        lines.append(f"| {s['name']} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Verdicts",
        "",
        "| Stage | Compared with | Parts used | Pooled pass, best so far | Pooled pass, this stage"
        " | Gain, points | Lower bound, points | GLM change, points | Verdict | Best after |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        if "against" not in r:
            lines.append(f"| {r['stage']} | first stage | all available | not compared | not compared"
                         f" | not compared | not compared | not compared | {r['verdict']} | {r['best_after']} |")
            continue
        lines.append(
            f"| {r['stage']} | {r['against']} | {', '.join(r['parts'])} | {pct(r['best_rate'])} |"
            f" {pct(r['cand_rate'])} | {pts(r['gain'])} | {pts(r['lower'])} |"
            f" {pts(r.get('glm_change')) if 'glm_change' in r else ('not used (report only)' if glm_report is not None else 'GLM not graded yet')} |"
            f" {r['verdict']} | {r['best_after']} |"
        )
    if glm_report is not None:
        lines += ["", "## GLM part (report only; in no verdict)", ""]
        for s in stages:
            if s["name"] in glm_report:
                units, missing = glm_report[s["name"]]
                n = sum(len(v) for v in units.values())
                lines.append(f"- {s['name']}: GLM pass {pct(rate({'glm': units}, ['glm']))} of {n} graded answers ({missing} not graded)")
            else:
                lines.append(f"- {s['name']}: no GLM results file")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stages")
    ap.add_argument("--out")
    args = ap.parse_args()
    spec = json.loads(Path(args.stages).read_text())
    if spec.get("judge_model"):  # one gate judge for every stage of the verdict
        mixed = {s["name"]: o for s in spec["stages"] if (o := other_judges(s, spec["judge_model"]))}
        if mixed:
            raise SystemExit(f"grades not made by {spec['judge_model']}: {mixed}; no verdict")
    stages = [load(s) for s in spec["stages"]]
    # GLM 5.3 is never graded by the GLM judge (RECIPE.md section 4): "glm_part": false.
    # The open-model line: "glm_part": "report" (shown, never pooled, no veto).
    glm_report = None
    if spec.get("glm_part") == "report":
        glm_report = {
            s["name"]: (s["parts"].pop("glm"), s["missing"].pop("glm")) for s in stages if "glm" in s["parts"]
        }
    required = PARTS if spec.get("glm_part", True) is True else ("politics145", "tasks")
    rows = walk(stages, required)
    if glm_report is not None:  # final unless one of the two parts is not graded yet
        for r in rows[1:]:
            if "(provisional)" not in r["verdict"]:
                head, sep, tail = r["verdict"].partition(";")
                r["verdict"] = f"{head} (final){sep}{tail}"
    text = markdown(spec["model"], stages, rows, glm_report)
    if args.out:
        Path(args.out).write_text(text)
    print(text)
    if glm_report is not None and len(rows) > 1:  # one line for the newest stage, for scripts
        r = rows[-1]
        print(
            f"VERDICT {r['stage']}: {r['verdict']} against {r['against']}; pooled {pct(r['best_rate'])} ->"
            f" {pct(r['cand_rate'])}, gain {pts(r['gain'])} points, lower bound {pts(r['lower'])};"
            f" parts {', '.join(r['parts'])}; best stage now {r['best_after']}"
        )


if __name__ == "__main__":
    main()
