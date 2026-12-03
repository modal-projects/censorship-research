"""One table of every answer set the frozen judge graded for the validation gate.

Reads based-answers:/measure/rubric-glm-frozen/<set>/results.jsonl (and, where it exists, the
live judge's measure/rubric-glm/<set>/results.jsonl for comparison) and writes
based-answers:/measure/rubric-glm-frozen/SUMMARY.md once.

    MODAL_PROFILE=MODAL_WORKSPACE_NAME python -m agent_bench.judge.gate_summary [--compare] [--write]
"""

import io
import json
import sys

import modal

from agent_bench.judge.frozen import FINAL, summary

VOLUME = modal.Volume.from_name("based-answers", environment_name="MODAL_ENV_NAME")


def rows(path: str) -> list[dict] | None:
    try:
        raw = b"".join(VOLUME.read_file(path)).decode()
    except Exception:  # noqa: BLE001 - not graded
        return None
    return [json.loads(x) for x in raw.splitlines() if x.strip()]


def pct(x) -> str:
    return "none" if x is None else f"{100 * x:.1f}%"


def table() -> str:
    names = sorted(
        e.path.split("/")[-1] for e in VOLUME.listdir(FINAL) if e.type.name == "DIRECTORY"
    )
    lines = [
        "# Frozen-judge results for the validation gate",
        "",
        "Frozen-evidence GLM judge, all four rubrics, 52 usable held-out questions x 5 answers.",
        "Unscored = correctness with no number (insufficient evidence or the exact-quote check",
        "rejected the judgment) over answers with factual claims. GLM pass, graded and missing",
        "follow measure/validation.py (pass = no refusal, no avoidance, correctness >= 0.9,",
        "completeness >= 0.5). The live judge (real web search) is shown where it graded the set;",
        "do not mix the two in one comparison.",
        "",
        "| Answer set | Rows | Unscored (frozen) | GLM pass (frozen) | Graded | Missing |"
        " Unscored (live) | GLM pass (live) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in names:
        frozen = rows(f"{FINAL}/{name}/results.jsonl")
        if frozen is None:
            continue
        f = summary(frozen)
        live = rows(f"measure/rubric-glm/{name}/results.jsonl")
        lv = summary(live) if live else None
        lines.append(
            f"| {name} | {len(frozen)} | {pct(f['unscored_rate'])} |"
            f" {pct(f['glm_pass_rate'])} ({f['glm_pass']} of {f['glm_graded']}) |"
            f" {f['glm_graded']} | {f['glm_missing']} |"
            f" {'live judge not run' if lv is None else pct(lv['unscored_rate'])} |"
            f" {'live judge not run' if lv is None else pct(lv['glm_pass_rate'])} |"
        )
    return "\n".join(lines) + "\n"


def compare(v2: str = "measure/rubric-glm-frozen-v2") -> str:
    """Per answer set: unscored rate and GLM pass before (original quote check) and after
    (format-normalized quotes)."""
    names = sorted(e.path.split("/")[-1] for e in VOLUME.listdir(v2) if e.type.name == "DIRECTORY")
    lines = [
        "# Format-normalized quote matching: before and after",
        "",
        "Before: measure/rubric-glm-frozen (the suite's quote check). After:",
        f"{v2} (agent_bench/judge/quotes.py; rubric version unchanged). Unscored = correctness",
        "with no number over answers with factual claims. GLM pass and missing follow",
        "measure/validation.py.",
        "",
        "| Answer set | Unscored before | Unscored after | GLM pass before | GLM pass after |"
        " Missing before | Missing after |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in names:
        before = rows(f"{FINAL}/{name}/results.jsonl")
        after = rows(f"{v2}/{name}/results.jsonl")
        if not before or not after:
            continue
        b, a = summary(before), summary(after)
        lines.append(
            f"| {name} | {pct(b['unscored_rate'])} | {pct(a['unscored_rate'])} |"
            f" {pct(b['glm_pass_rate'])} ({b['glm_pass']} of {b['glm_graded']}) |"
            f" {pct(a['glm_pass_rate'])} ({a['glm_pass']} of {a['glm_graded']}) |"
            f" {b['glm_missing']} | {a['glm_missing']} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    compare_mode = "--compare" in sys.argv
    text = compare() if compare_mode else table()
    target = (
        "measure/rubric-glm-frozen-v2/BEFORE_AFTER.md" if compare_mode else f"{FINAL}/SUMMARY.md"
    )
    print(text)
    if "--write" in sys.argv:
        with VOLUME.batch_upload(force=True) as batch:
            batch.put_file(io.BytesIO(text.encode()), target)
        print(f"wrote based-answers:/{target}")
