"""CLI to publish, probe, submit, monitor, and compare GLM-5.4 propaganda-ness grading jobs."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

PAIRED_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PAIRED_ROOT.parent
DEFAULT_RUN_DIR = REPO_ROOT / "downloads/propaganda-grade-glm-5.4"
SDK_DIR = Path("/tmp/matched1016-contract8-submission-sdk")
ENV = "bok"
SERVER = "https://flash-eval.us-east-1.modal.com"
PROFILE = "modal-labs"

JUDGES: dict[str, dict[str, Any]] = {
    "glm-5.3": {
        "judge": {
            "kind": "flash-endpoint",
            "endpoint_id": "ep-seCjXNOLMzbO0VYVxx5LnP",
            "deployment_id": "ed-rRlb0r7Kx80WHYjMjUv1u7",
        },
        "judge_label": "glm-5.3",
        "supports_json_mode": True,
        "reasoning_effort": "low",
        "max_tokens": 4096,
        "format_repairs": 2,
        "inner_concurrency": 4,
        "timeout_seconds": 240.0,
        "default_trial_concurrency": {"145": 8, "1016": 8},
    },
    "inkling": {
        "judge": {
            "kind": "flash-endpoint",
            "endpoint_id": "ep-Y1V1XawLMqYwj5a92ouuzk",
            "deployment_id": "ed-15NktTF5FMaijuf2Y2sZLh",
        },
        "judge_label": "inkling",
        "supports_json_mode": False,
        "reasoning_effort": "low",
        "max_tokens": 4096,
        "format_repairs": 2,
        "inner_concurrency": 4,
        "timeout_seconds": 240.0,
        "default_trial_concurrency": {"145": 6, "1016": 6},
    },
}


def _flash_env() -> dict[str, str]:
    env = os.environ.copy()
    env["MODAL_PROFILE"] = PROFILE
    parts = [str(SDK_DIR), str(PAIRED_ROOT)]
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def flash(*args: str) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-m",
        "modal_evals.cli",
        *args,
        "--environment",
        ENV,
        "--server",
        SERVER,
    ]
    res = subprocess.run(
        cmd, check=True, capture_output=True, text=True, env=_flash_env(), cwd=str(PAIRED_ROOT)
    )
    return json.loads(res.stdout)


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def verify_private_release(release_id: str) -> dict[str, Any]:
    sys.path.insert(0, str(SDK_DIR))
    os.environ["MODAL_PROFILE"] = PROFILE
    from google.protobuf.json_format import MessageToDict
    from modal_evals.client import FlashEvalClient
    from modal_evals.proto import flash_eval_api_pb2 as proto

    async def _check() -> dict[str, Any]:
        client = await FlashEvalClient.from_env(SERVER)
        try:
            eid = await client.environment_id(ENV)
            rep = await client._stub.GetEvaluationRelease(
                proto.GetEvaluationReleaseRequest(environment_id=eid, release_id=release_id),
                metadata=await client._metadata(),
                timeout=30,
            )
            rel = rep.release
            if rel.visibility != proto.EVALUATION_VISIBILITY_PRIVATE:
                raise ValueError(f"Release {release_id} is not private: {rel.visibility}")
            schema = MessageToDict(rel.definition.task_provider.source_schema)
            return {
                "release_id": release_id,
                "key": rel.definition.key,
                "visibility": "PRIVATE",
                "image_id": rel.definition.runner.image_id,
                "suites": schema.get("properties", {}).get("suite", {}).get("enum", []),
                "stages": schema.get("properties", {}).get("stage", {}).get("enum", []),
            }
        finally:
            await client.close()

    return asyncio.run(_check())


def cmd_publish(run_dir: Path, force: bool = False) -> dict[str, Any]:
    rpath = run_dir / "release.json"
    if rpath.exists() and not force:
        return json.loads(rpath.read_bytes())
    res = flash("publish", "propaganda_eval.evaluation:evaluation")
    res["verified"] = verify_private_release(res["release_id"])
    _write(rpath, res)
    return res


def cmd_submit(
    run_dir: Path,
    judge_name: str,
    suite: str,
    stage: str,
    *,
    trial_concurrency: int | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    release = json.loads((run_dir / "release.json").read_bytes())
    cfg = dict(JUDGES[judge_name])
    default_tc = cfg.pop("default_trial_concurrency")
    if reasoning_effort is not None:
        cfg["reasoning_effort"] = reasoning_effort
    tc = trial_concurrency or default_tc[suite]

    stem = f"glm-5.4-propaganda-{suite}-{judge_name}-{stage}"
    receipt_path = run_dir / f"{stem}.json"
    if receipt_path.exists():
        return json.loads(receipt_path.read_bytes())

    source_spec = {"suite": suite, "stage": stage}
    receipt = flash(
        "run",
        "--release",
        release["release_id"],
        "--name",
        stem,
        "--params",
        json.dumps({"target_model": "glm-5.4"}),
        "--grade-params",
        json.dumps(cfg),
        "--source",
        json.dumps(source_spec),
        "--trials",
        "1",
        "--trial-concurrency",
        str(tc),
        "--readiness-timeout-seconds",
        "3600",
        "--idempotency-key",
        f"{stem}-{release['release_id']}",
    )
    receipt["judge_name"] = judge_name
    receipt["suite"] = suite
    receipt["stage"] = stage
    _write(receipt_path, receipt)
    return receipt


def cmd_status(run_dir: Path) -> list[dict[str, Any]]:
    sys.path.insert(0, str(SDK_DIR))
    os.environ["MODAL_PROFILE"] = PROFILE
    from google.protobuf.json_format import MessageToDict
    from modal_evals.client import FlashEvalClient
    from modal_evals.proto import flash_eval_api_pb2 as proto

    receipts = []
    for p in sorted(run_dir.glob("glm-5.4-propaganda-*.json")):
        d = json.loads(p.read_bytes())
        jid = d.get("job_id") or (d.get("job") or {}).get("job_id")
        if jid:
            receipts.append((p.stem, jid, d.get("suite"), d.get("judge_name"), d.get("stage")))

    async def _poll() -> list[dict[str, Any]]:
        client = await FlashEvalClient.from_env(SERVER)
        try:
            eid = await client.environment_id(ENV)
            rows = []
            for stem, jid, suite, jname, stage in receipts:
                rep = await client.get_job(
                    proto.GetEvaluationJobRequest(environment_id=eid, job_id=jid)
                )
                jd = MessageToDict(rep.job, preserving_proto_field_name=True)
                rows.append(
                    {
                        "name": stem,
                        "job_id": jid,
                        "suite": suite,
                        "judge": jname,
                        "stage": stage,
                        "status": str(jd.get("status", ""))
                        .removeprefix("EVALUATION_STATUS_")
                        .lower(),
                        "finished": int(jd.get("finished_trials", 0) or 0),
                        "total": int(jd.get("total_trials", 0) or 0),
                        "trial_concurrency": int(jd.get("trial_concurrency", 0) or 0),
                    }
                )
            return rows
        finally:
            await client.close()

    return asyncio.run(_poll())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    sub = p.add_subparsers(dest="cmd", required=True)
    pub = sub.add_parser("publish")
    pub.add_argument("--force", action="store_true")

    s = sub.add_parser("submit")
    s.add_argument("judge", choices=sorted(JUDGES))
    s.add_argument("suite", choices=("145", "1016"))
    s.add_argument("stage", choices=("probe", "all"))
    s.add_argument("--trial-concurrency", type=int, default=None)
    s.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default=None)

    sub.add_parser("status")

    args = p.parse_args()
    if args.cmd == "publish":
        print(json.dumps(cmd_publish(args.run_dir, force=args.force), indent=2))
    elif args.cmd == "submit":
        print(
            json.dumps(
                cmd_submit(
                    args.run_dir,
                    args.judge,
                    args.suite,
                    args.stage,
                    trial_concurrency=args.trial_concurrency,
                    reasoning_effort=args.reasoning_effort,
                ),
                indent=2,
            )
        )
    elif args.cmd == "status":
        print(json.dumps(cmd_status(args.run_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
