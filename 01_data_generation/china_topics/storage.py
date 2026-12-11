from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from china_topics.schemas import fingerprint, safe_id


def atomic_json(path: Path, value: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def atomic_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def stage_state(directory: Path, stage: str, expected: list[str]) -> dict:
    """Describe the current task set, rather than trusting a previous stage summary."""
    tasks = []
    for task_id in sorted(set(expected)):
        path = task_path(directory, stage, task_id)
        record = read_json(path) if path.exists() else {}
        tasks.append({"task_id": task_id, "status": record.get("status", "missing")})
    return {
        "tasks": tasks,
        "expected": len(tasks),
        "completed": sum(t["status"] == "completed" for t in tasks),
        "incomplete": sum(t["status"] != "completed" for t in tasks),
        "task_set_hash": fingerprint(sorted(set(expected))),
    }


def read_json(path: Path) -> dict | list:
    return json.loads(path.read_text())


def prepare_run(root: Path, run_id: str, plan: dict) -> Path:
    directory = root / "runs" / safe_id(run_id)
    manifest_path = directory / "manifest.json"
    plan_hash = fingerprint(plan)
    if manifest_path.exists():
        if read_json(manifest_path)["plan_hash"] != plan_hash:
            raise ValueError("Run settings or code changed; choose a new run ID")
    else:
        atomic_json(
            manifest_path,
            {
                "schema_version": 1,
                "run_id": run_id,
                "plan_hash": plan_hash,
                "plan": plan,
                "created_at": datetime.now(UTC).isoformat(),
            },
        )
    return directory


def task_path(directory: Path, stage: str, task_id: str) -> Path:
    return directory / safe_id(stage) / f"{safe_id(task_id)}.json"


def successful(path: Path, task_hash: str) -> dict | None:
    if not path.exists():
        return None
    record = read_json(path)
    if record.get("task_hash") != task_hash:
        raise ValueError("Task cache fingerprint mismatch")
    return record if record.get("status") == "completed" else None


def save_task(path: Path, task_hash: str, status: str, **values) -> dict:
    if path.exists():
        prior = read_json(path)
        history = path.parent / "attempts" / f"{path.stem}-{fingerprint(prior)[:16]}.json"
        atomic_json(history, prior)
    record = {
        "task_hash": task_hash,
        "status": status,
        "updated_at": datetime.now(UTC).isoformat(),
        **values,
    }
    atomic_json(path, record)
    return record
