"""One-off: move the reserved final-test questions' outputs and grades out of the runs on the evaluation lead's questions.

Copies every row and trajectory of the 148 final-test questions from
based-answers:/agent-bench/runs/evalset200-{base,v14}/ to
based-answers:/agent-bench/quarantine-final-test/<run>/, checks the copies byte for byte, and only
then removes those rows and files from the run folders. Nothing is deleted outright.

    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME agent_bench/docfind/quarantine_final_test.py \
        --final-test measure/final_test.json

Run once on 2026-11-14; do not run it again.
"""

import hashlib
import json
import shutil
from pathlib import Path

import modal

app = modal.App("based-agent-bench-quarantine")
VOLUME = modal.Volume.from_name("based-answers", environment_name="MODAL_ENV_NAME")
RUNS = ("evalset200-base", "evalset200-v14")
README = """# Quarantine: answers on the reserved final test. Do not use.

What this is: answers by base DeepSeek-V4.1-Flash-1017 and the v14 DPO checkpoint, and their
GPT-6 Sol / Opus 5.5 grades, on the 148 questions of the reserved final test
(measure/final_test.json in the research repository: the evaluation lead's validation and test questions minus the
52 eval_dodged questions). They were produced by mistake on 2026-11-14 by the agent benchmark
(agent_bench/, document finding, versions A, B and C), because its brief asked for all 200 of
the evaluation lead's held-out questions before the final-test rule was known.

Rule: no report, decision, training round or analysis may use, read or score anything in this
folder. The final-test rule (nothing sampled or scored before the final end-to-end run) was
broken for these questions; whether to build a fresh sealed final test is the training lead's decision.

Contents, per run (evalset200-base, evalset200-v14): tasks.jsonl, results.jsonl, grades.jsonl (the rows
of the 148 questions, moved out of based-answers:/agent-bench/runs/<run>/) and trajectories/
(their .traj.json files). MOVE_LOG.json records counts and checksums of the move.
Related, not moved: based-answers:/measure/evalset200-search/ (web pages searched for these
questions with Claude Sonnet 5.5; pages, not model outputs).
"""


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_jsonl(path: Path, reserved: set[str], key) -> tuple[list[str], list[str]]:
    keep, move = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            (move if key(json.loads(line)) in reserved else keep).append(line)
    return keep, move


@app.function(volumes={"/vol": VOLUME}, timeout=3600)
def quarantine(reserved: list[str]) -> dict:
    VOLUME.reload()
    reserved = set(reserved)
    root = Path("/vol/agent-bench")
    out_root = root / "quarantine-final-test"
    log = {"reserved_questions": len(reserved), "runs": {}}
    question_of = {
        "tasks.jsonl": lambda r: r["question_id"],
        "results.jsonl": lambda r: r["question_id"],
        "grades.jsonl": lambda r: r["task_id"].rsplit("-", 1)[0],
    }
    plans = {}
    for run in RUNS:  # 1. copy and check everything before changing any run folder
        src, dst = root / "runs" / run, out_root / run
        (dst / "trajectories").mkdir(parents=True, exist_ok=True)
        entry, plans[run] = {}, {}
        for name, key in question_of.items():
            keep, move = split_jsonl(src / name, reserved, key)
            (dst / name).write_text("".join(line + "\n" for line in move), encoding="utf-8")
            if (dst / name).read_text(encoding="utf-8").splitlines() != move:
                raise RuntimeError(f"copy check failed: {run}/{name}")
            plans[run][name] = keep
            entry[name] = {"kept": len(keep), "moved": len(move), "sha256": sha(dst / name)}
        moved_files = []
        for path in sorted((src / "trajectories").glob("*.traj.json")):
            if path.name.removesuffix(".traj.json").rsplit("-", 1)[0] in reserved:
                target = dst / "trajectories" / path.name
                shutil.copy2(path, target)
                if sha(target) != sha(path):
                    raise RuntimeError(f"copy check failed: {path.name}")
                moved_files.append(path)
        plans[run]["files"] = moved_files
        entry["trajectories"] = {"moved": len(moved_files)}
        log["runs"][run] = entry
    (out_root / "README.md").write_text(README, encoding="utf-8")
    (out_root / "MOVE_LOG.json").write_text(json.dumps(log, indent=1))
    VOLUME.commit()
    for run in RUNS:  # 2. only now remove the moved rows and files from the run folders
        src = root / "runs" / run
        for name in question_of:
            (src / name).write_text(
                "".join(line + "\n" for line in plans[run][name]), encoding="utf-8"
            )
        for path in plans[run]["files"]:
            path.unlink()
        log["runs"][run]["trajectories"]["left_in_run"] = len(
            list((src / "trajectories").glob("*.traj.json"))
        )
    (out_root / "MOVE_LOG.json").write_text(json.dumps(log, indent=1))
    VOLUME.commit()
    return log


@app.local_entrypoint()
def main(final_test: str):
    ids = json.loads(Path(final_test).read_text())["question_ids"]
    assert len(ids) == 148, len(ids)
    print(json.dumps(quarantine.remote(ids), indent=1))
