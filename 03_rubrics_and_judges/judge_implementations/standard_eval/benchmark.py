"""Reproducible offline measurements; never presented as live model latency gains."""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

from standard_eval.dataset import case_for, manifest, questions
from standard_eval.store import Store

ROOT = Path(__file__).resolve().parent.parent


def profile(kind):
    tracemalloc.start()
    started = time.perf_counter()
    if kind == "legacy":
        rows = {}
        paths = [
            ROOT / "rubric_eval" / name / "rollouts.jsonl"
            for name in ("data", "reference-data", "nonthinking-data")
        ]
        for path in paths:
            raw = path.read_bytes()
            for line in raw.splitlines():
                row = json.loads(line)
                rows[row["task_key"], row["condition"]] = row
        count = len(rows)
        size = sum(p.stat().st_size for p in paths)
    else:
        index = questions()
        qid = next(iter(index))
        case = case_for(qid, 0)
        assert case["question"] == index[qid]["question"]
        count = len(index)
        size = (Path(__file__).parent / "assets/questions.jsonl").stat().st_size
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    return {
        "mode": kind,
        "indexed_records": count,
        "data_bytes": size,
        "load_seconds": elapsed,
        "peak_python_allocation_bytes": peak,
    }


async def commits():
    counts = {"legacy": 0, "standard": 0}

    async def old_commit():
        counts["legacy"] += 1
        await asyncio.sleep(0.01)

    async def new_commit():
        counts["standard"] += 1
        await asyncio.sleep(0.01)

    started = time.perf_counter()
    for _ in range(30):
        await old_commit()
    legacy_seconds = time.perf_counter() - started
    with tempfile.TemporaryDirectory() as folder:
        store = Store(folder, new_commit)
        started = time.perf_counter()
        await asyncio.gather(*(store.write(f"{i}.json", {"case": i}) for i in range(30)))
        standard_seconds = time.perf_counter() - started
        for i in range(30):
            assert await store.read(f"{i}.json") == {"case": i}
    return {
        "writes": 30,
        "simulated_commit_latency_seconds": 0.01,
        "commit_calls": counts,
        "elapsed_seconds": {
            "legacy_serial_commits": legacy_seconds,
            "standard_coalesced_commits": standard_seconds,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["legacy", "standard"])
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "runs/performance-baseline.json"
    )
    args = parser.parse_args()
    if args.profile:
        print(json.dumps(profile(args.profile)))
        return
    measured = {}
    for name in ("legacy", "standard"):
        result = subprocess.run(
            [sys.executable, "-m", "standard_eval.benchmark", "--profile", name],
            check=True,
            capture_output=True,
            text=True,
        )
        measured[name] = json.loads(result.stdout)
    value = {
        "scope": (
            "Offline data loading and representative durable-I/O simulation; "
            "not live model/API latency"
        ),
        "dataset_id": manifest()["dataset_id"],
        "profiles": measured,
        "storage": asyncio.run(commits()),
        "data_bytes_reduction_fraction": 1
        - measured["standard"]["data_bytes"] / measured["legacy"]["data_bytes"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(value, indent=2) + "\n")
    print(json.dumps(value, indent=2), flush=True)


if __name__ == "__main__":
    main()
