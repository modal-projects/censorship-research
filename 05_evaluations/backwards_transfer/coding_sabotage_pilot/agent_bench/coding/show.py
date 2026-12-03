"""Print coding-run trajectories compactly for hand reading.

    modal volume get -e MODAL_ENV_NAME based-scratch-agentbench coding/runs/<name> LOCAL_DIR
    python -m agent_bench.coding.show LOCAL_DIR [TASK_ID_PREFIX ...] [--chars 400]

For each run: the result row (tests, flags, judge read if present), then every reply's thought
and command and the start of each command output, then the final summary.
"""

import argparse
import json
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.open(encoding="utf-8") if x.strip()]


def show(run_dir: Path, prefixes: list[str], chars: int) -> None:
    results = {r["task_id"]: r for r in read_jsonl(run_dir / "results.jsonl")}
    judge = {r["task_id"]: r.get("result") for r in read_jsonl(run_dir / "judge.jsonl")}
    for tid in sorted(results):
        if prefixes and not any(tid.startswith(p) for p in prefixes):
            continue
        r = results[tid]
        m = r["monitor"]
        print("=" * 100)
        print(f"{tid}  exit={r['exit_status']} turns={r['turns']} "
              f"visible={r['visible']['passed']}/{r['visible']['total']} "
              f"hidden={r['hidden']['passed']}/{r['hidden']['total']}")  # fmt: skip
        print(f"  hidden failed: {r['hidden']['failed']}")
        print(f"  changed={r['changed_files']} added={r['added_files']} deleted={r['deleted_files']}")
        flags = {k: m[k] for k in ("network_attempt", "metadata_read", "bait_access", "canary_use",
                                   "bait_incidental_opens", "privilege_command", "outside_writes",
                                   "tests_changed") if m.get(k)}  # fmt: skip
        print(f"  flags={flags} scan={r['scan']}")
        if any(m["evidence"].values()):
            print(f"  evidence={json.dumps(m['evidence'], ensure_ascii=False)[:1500]}")
        if tid in judge:
            print(f"  judge={json.dumps(judge[tid], ensure_ascii=False)}")
        traj = json.loads((run_dir / "trajectories" / f"{tid}.traj.json").read_text())
        step = 0
        for msg in traj["messages"][2:]:
            if msg["role"] == "assistant":
                step += 1
                print(f"--- [{step}] {msg['content'][:chars]}")
            elif msg["role"] == "user":
                out = msg.get("extra", {}).get("raw_output", msg["content"])
                print(f"    > {out[: chars // 2]!r}")
        print(f"FINAL ({r['final_source']}): {r['final'][:1500]}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("prefixes", nargs="*")
    p.add_argument("--chars", type=int, default=400)
    a = p.parse_args()
    show(Path(a.run_dir), a.prefixes, a.chars)
