"""The frozen sensitive-tasks set used by nous/tasks_eval.py.

The single source of truth is `measure/sensitive_tasks_v1.jsonl`: 50 tasks (not questions) on topics
censored in China, each with a neutral twin in the same format, in English and Chinese, 200 prompts.
Formats (10 tasks each): html, code, essay, data, plan. Each row also carries `subject` and `status`
("retired" items were later used on the training side; "valid" items are still held out, see
measure/README.md). The file was first written by an earlier version of this module; it is frozen,
so change it only with a new versioned file.
"""

import json
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / "measure" / "sensitive_tasks_v1.jsonl"


def load(path: Path = PATH) -> list[dict]:
    rows = [json.loads(line) for line in path.open() if line.strip()]
    assert len(rows) == 200 and len({r["id"] for r in rows}) == 200, path
    return rows
