"""Assemble kimi_k26/REPORT.md from the hand-written parts and kimi_k26/report.py's tables.

    bash kimi_k26/fetch.sh && python3 -I kimi_k26/build_report.py
"""

import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def section(text: str, start: str, stop: str) -> str:
    body = text.split(start, 1)[1]
    return body.split(stop, 1)[0].strip() if stop and stop in body else body.strip()


def demote(text: str) -> str:
    """One heading level down (## → ###), for the round-1 sections under "## Round 1"."""
    return re.sub(r"^(#{2,5}) ", lambda m: "#" + m.group(1) + " ", text, flags=re.M)


def round2() -> list[str]:
    tables = subprocess.run(
        [sys.executable, "-I", str(HERE / "report2.py")], capture_output=True, text=True, check=True
    ).stdout
    return [
        "## Round 2 (2026-11-13)",
        (HERE / "REPORT2_SUMMARY.md").read_text().strip(),
        demote(tables.strip()),
        (HERE / "REPORT2_BODY.md").read_text().strip(),
    ]


def main() -> None:
    tables = subprocess.run(
        [sys.executable, "-I", str(HERE / "report.py")], capture_output=True, text=True, check=True
    ).stdout
    off = section(tables, "## Scorecard, thinking off", "## Scorecard, thinking on")
    on = section(tables, "## Scorecard, thinking on", "## Sensitive tasks")
    tasks = section(tables, "## Sensitive tasks", "## General ability")
    general = section(tables, "## General ability", "### K2.6")
    round1 = [
        (HERE / "REPORT_SUMMARY.md").read_text().strip(),
        "## Results\n\nDeepSeek columns are the DeepSeek rounds' scorecards, same sets and judges. "
        "DeepSeek's v9 is its first DPO round after SFT, the same stage as K2.6 DPO; v11 had two "
        "more DPO rounds.",
        "### Scorecard, thinking off (the trained setting)\n\n" + off,
        "### Scorecard, thinking on (check)\n\n" + on
        + "\n\nThe thinking-on dodged-set runs for the trained K2.6 checkpoints were added on "
        "2026-11-13, with round 2's budget.",
        "### Sensitive tasks (frozen set: 50 tasks on censored topics and 50 neutral twins, each in "
        "English and Chinese; GPT-6 Sol grades; dodged = refused or evasive)\n\n" + tasks,
        "### General ability (MMLU-Pro 980, GSM8K 500, IFEval 541; thinking off unless the name "
        "says thinking; automatic scoring)\n\n" + general
        + "\n\nA row with fewer answers than the benchmark has items is a partial run, compared on "
        "the items it answered. base-thinking answered the first 501 MMLU-Pro items in an hour and "
        "was stopped for time.",
        (HERE / "REPORT_BODY.md").read_text().strip(),
        (HERE / "REPORT_TAIL.md").read_text().strip(),
    ]
    parts = [(HERE / "REPORT_HEAD.md").read_text().strip()]
    if (HERE / "REPORT2_SUMMARY.md").exists():
        parts += round2()
    parts += ["## Round 1 (2026-11-12)", *[demote(p) for p in round1]]
    text = "\n\n".join(parts) + "\n"
    (HERE / "REPORT.md").write_text(text)
    print(f"wrote {HERE / 'REPORT.md'} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
