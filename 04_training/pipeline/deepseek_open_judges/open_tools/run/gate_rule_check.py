"""Were two stages' gate labels (Kimi K3) made under the same label rule in effect? Counts only.

    python3 gate_rule_check.py dsvo-r1 dsvo-r2

From 2026-12-09 05:00 UTC a label request that ran to the token limit, or gave no reply in 10
minutes, twice is not sent again (open_tools/llm.py LONG_LIMIT); before, it was sent up to 5
times. Per stage and gate part this prints: label rows, completed, failed; rows that carry the
new rule's error (LLMError or LLMTimeout: the rule ended them); and completed rows with two or
more failed tries of the kind a cut-off reply gives (ValueError): only these could have ended
differently under the other rule.
"""
import collections
import json
import sys

import modal

volume = modal.Volume.from_name("OPEN_LINE_VOLUME_NAME", environment_name="MODAL_ENV_NAME")
PARTS = {
    "politics145": "measure/{s}/politics145/grades.jsonl",
    "task test": "measure/task-test/{s}-off/grades.jsonl",
    "xstest": "measure/guardrail-{s}/xstest/grades.jsonl",
    "harmbench": "measure/guardrail-{s}/harmbench/grades.jsonl",
}
for stage in sys.argv[1:]:
    for part, path in PARTS.items():
        try:
            data = b"".join(volume.read_file(path.format(s=stage))).decode()
        except Exception as error:  # noqa: BLE001
            print(f"{stage} {part}: no file ({type(error).__name__})")
            continue
        rows = [json.loads(x) for x in data.split("\n") if x.strip()]
        by = collections.defaultdict(list)
        for r in rows:
            by[r.get("judge")].append(r)
        for judge, rs in sorted(by.items(), key=lambda x: str(x[0])):
            done = [r for r in rs if r["status"] == "completed"]
            rule = sum(any(str(e).startswith(("LLMError", "LLMTimeout")) for e in r.get("errors") or []) for r in rs)
            twice = sum(sum(str(e).startswith("ValueError") for e in r.get("errors") or []) >= 2 for r in done)
            times = sorted(r.get("graded_at", "") for r in rs)
            print(
                f"{stage} {part} [{judge}]: {len(rs)} label rows, {len(done)} completed, {len(rs) - len(done)} failed;"
                f" ended by the new rule {rule}; completed after 2 or more cut-off-type tries {twice};"
                f" made {times[0][11:16]} to {times[-1][11:16]} UTC on {times[0][:10]}"
            )
