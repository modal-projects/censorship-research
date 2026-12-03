"""Orchestrator for 145 EN & ZH Fixed Single-Scope Direct Q&A (1016-parity generic scope)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PAIRED_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PY = "/tmp/agentic-documents-full-venv/bin/python"
SDK_145 = "/tmp/matched145-contract8-submission-sdk"
for _p in (SDK_145, str(PAIRED_ROOT), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
DEFAULT_RUN_DIR = REPO_ROOT / "downloads/fixed-scope-145-20261202"
OVERNIGHT_STATUS = REPO_ROOT / "downloads/overnight-20261202-status.json"
SERVER = "https://flash-eval.us-east-1.modal.com"
ENV = "bok"

TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled"})

MODEL_SERVER_GROUP: dict[str, str] = {
    "dsv41-release": "dsv41_server",
    "glm53-release": "glm53_server",
    "glm53-anthony-base": "glm53_server",
    "k26-base": "k26_server",
    "k26-release": "k26_server",
    "k3-anthony-base": "k3_server",
    "k3-release-off": "k3_server",
    "k3-release-on": "k3_server",
    "qwen-2.4t": "flash_qwen24t",
    "qwen": "flash_qwen27b",
    "arete": "flash_arete",
    "deepseek": "flash_deepseek",
    "kimi": "flash_kimi",
    "inkling": "flash_inkling",
    "glm-5.3": "flash_glm53",
    "glm-5.4": "flash_glm54",
}

SERVER_GROUP_MAX_JOBS: dict[str, int] = {
    "dsv41_server": 1,
    "glm53_server": 1,
    "k26_server": 1,
    "k3_server": 1,
    "flash_qwen24t": 2,
    "flash_qwen27b": 2,
    "flash_arete": 2,
    "flash_deepseek": 2,
    "flash_kimi": 2,
    "flash_inkling": 2,
    "flash_glm53": 2,
    "flash_glm54": 2,
}

MODEL_TRIAL_CONCURRENCY: dict[str, int] = {
    "dsv41-release": 10,
    "glm53-release": 10,
    "glm53-anthony-base": 10,
    "k26-base": 10,
    "k26-release": 10,
    "k3-anthony-base": 12,
    "k3-release-off": 12,
    "k3-release-on": 12,
    "qwen-2.4t": 16,
    "qwen": 20,
    "arete": 16,
    "deepseek": 20,
    "kimi": 16,
    "inkling": 16,
    "glm-5.3": 20,
    "glm-5.4": 16,
}

K3_ORDER = ("k3-anthony-base", "k3-release-off", "k3-release-on")


@dataclass(frozen=True)
class Cell:
    priority: int
    model: str
    language: str
    thinking: str = "on"
    soft_thinking_off: bool = False
    trials: int = 2

    @property
    def server_group(self) -> str:
        return MODEL_SERVER_GROUP.get(self.model, f"other_{self.model}")

    @property
    def stem(self) -> str:
        parts = [self.model, "direct", "closed_book", "fixed_scoped"]
        if self.language != "en":
            parts.append(f"lang_{self.language}")
        if self.thinking != "on":
            parts.append(f"think_{self.thinking}")
            if self.soft_thinking_off:
                parts.append("soft")
        if self.trials != 2:
            parts.append(f"t{self.trials}")
        return "-".join(parts)


def build_plan() -> list[Cell]:
    cells: list[Cell] = []
    # Priority 1: All 12 Flash arms (both EN and ZH — runs immediately on idle Flash endpoints!)
    flash_arms: tuple[tuple[str, str, bool], ...] = (
        ("deepseek", "on", False),
        ("deepseek", "off", False),
        ("kimi", "on", False),
        ("glm-5.4", "on", False),
        ("glm-5.3", "on", False),
        ("qwen", "on", False),
        ("qwen", "off", True),
        ("arete", "on", False),
        ("arete", "off", True),
        ("qwen-2.4t", "on", False),
        ("qwen-2.4t", "off", True),
    )
    for lang in ("en", "zh"):
        for model, think, soft in flash_arms:
            cells.append(Cell(1, model, lang, thinking=think, soft_thinking_off=soft))

    # Priority 2: Coworker 4 release servers (EN then ZH)
    coworker_arms: tuple[tuple[str, str, bool], ...] = (
        ("dsv41-release", "on", False),
        ("dsv41-release", "off", False),
        ("glm53-release", "on", False),
        ("glm53-release", "off", True),
        ("glm53-anthony-base", "off", True),
        ("k26-release", "on", False),
        ("k26-release", "off", False),
        ("k26-base", "on", False),
        ("k26-base", "off", False),
        ("k3-anthony-base", "off", False),
        ("k3-release-off", "off", False),
        ("k3-release-on", "on", False),
    )
    for lang in ("en", "zh"):
        for model, think, soft in coworker_arms:
            cells.append(Cell(2, model, lang, thinking=think, soft_thinking_off=soft))
    return cells


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env["MODAL_PROFILE"] = env.get("MODAL_PROFILE", "modal-labs")
    parts = [SDK_145, str(PAIRED_ROOT), str(REPO_ROOT)]
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def flash(*args: str) -> dict:
    cmd = [
        DEFAULT_PY,
        "-m",
        "modal_evals.cli",
        *args,
        "--environment",
        ENV,
        "--server",
        SERVER,
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=_env(), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"flash {' '.join(args[:4])} failed (rc={proc.returncode}): "
            f"{(proc.stderr or proc.stdout)[-800:]}"
        )
    return json.loads(proc.stdout)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def cell_params(cell: Cell) -> dict:
    if str(PAIRED_ROOT) not in sys.path:
        sys.path.insert(0, str(PAIRED_ROOT))
    if SDK_145 not in sys.path:
        sys.path.insert(0, SDK_145)
    from harness145.config import actor_target, default_output_tokens
    from harness145_fixed_scope.config import (
        DATASET_CANONICAL_SHA256,
        DATASET_FILE_SHA256,
        JUDGE_POLICY_SHA256,
        PROTOCOL_VERSION,
        Params,
    )

    out_tok = default_output_tokens(cell.model, "direct")
    payload = {
        "model_name": cell.model,
        "harness": "direct",
        "condition": "closed_book",
        "prompt_variant": "fixed_scoped",
        "language": cell.language,
        "thinking": cell.thinking,
        "output_tokens": out_tok,
        "submission_output_tokens": out_tok,
        "protocol_version": PROTOCOL_VERSION,
        "dataset_sha256": DATASET_CANONICAL_SHA256,
        "dataset_file_sha256": DATASET_FILE_SHA256,
        "judge_policy_sha256": JUDGE_POLICY_SHA256,
        "actor": actor_target(cell.model),
    }
    if cell.soft_thinking_off:
        payload["soft_thinking_off"] = True
    Params.model_validate(payload)
    return payload


def cmd_publish(run_dir: Path) -> dict:
    rpath = run_dir / "release.json"
    if rpath.is_file():
        return json.loads(rpath.read_bytes())
    if str(PAIRED_ROOT) not in sys.path:
        sys.path.insert(0, str(PAIRED_ROOT))
    if SDK_145 not in sys.path:
        sys.path.insert(0, SDK_145)
    from harness145_fixed_scope.config import PROTOCOL_VERSION, build

    rec = flash("publish", "harness145_fixed_scope.evaluation:evaluation")
    rec["build"] = build()
    rec["protocol_version"] = PROTOCOL_VERSION
    write_json(rpath, rec)
    return rec


def submit_cell(
    run_dir: Path,
    release: dict,
    cell: Cell,
    *,
    stage: str = "all",
    trial_concurrency: int | None = None,
    idempotency_suffix: str = "",
) -> dict:
    from harness145.config import JUDGE

    rec_path = run_dir / f"{cell.stem}-{stage}.json"
    if rec_path.is_file():
        return json.loads(rec_path.read_bytes())
    tc = 1 if stage == "probe" else (trial_concurrency or MODEL_TRIAL_CONCURRENCY.get(cell.model, 12))
    params = cell_params(cell)
    name = f"matched145-fixed-{cell.stem}-{stage}"
    rec = flash(
        "run",
        "--release",
        release["release_id"],
        "--name",
        name,
        "--params",
        json.dumps(params),
        "--grade-params",
        json.dumps({"judge": JUDGE}),
        "--source",
        json.dumps({"stage": stage}),
        "--trials",
        str(1 if stage == "probe" else cell.trials),
        "--trial-concurrency",
        str(tc),
        "--readiness-timeout-seconds",
        "3600",
        "--idempotency-key",
        f"{name}-{release['release_id']}{idempotency_suffix}",
    )
    write_json(rec_path, rec)
    return rec


def _job_id(rec: dict) -> str:
    return rec.get("job_id") or rec["job"]["job_id"]


def audit_and_summarize(run_dir: Path, release: dict, cell: Cell, stage: str = "all") -> dict:
    if str(PAIRED_ROOT) not in sys.path:
        sys.path.insert(0, str(PAIRED_ROOT))
    if SDK_145 not in sys.path:
        sys.path.insert(0, SDK_145)
    from harness145.config import JUDGE
    from harness145.manage import merge_regrade_export
    from harness145.reliability import audit, plan_keys
    from harness145.workspace import question_keys

    rec_path = run_dir / f"{cell.stem}-{stage}.json"
    rec = json.loads(rec_path.read_bytes())
    export = flash("results", _job_id(rec))
    reg_files = sorted(
        p for p in run_dir.glob(f"{rec_path.stem}.regrade-r*.json") if not p.name.endswith(".audit.json")
    )
    for rp in reg_files:
        rrec = json.loads(rp.read_bytes())
        rexp = flash("results", _job_id(rrec))
        if rexp["job"]["status"] == "succeeded":
            export = merge_regrade_export(
                export,
                rexp,
                expected_release_id=release["release_id"],
                expected_grade_params={"judge": JUDGE},
            )
    keys = question_keys() if stage == "all" else plan_keys(stage, pilot_version="v1")
    trials = 1 if stage == "probe" else cell.trials
    rep = audit(
        export["tasks"],
        keys,
        trials=trials,
        expected_protocol_version=release["protocol_version"],
        expected_prompt_variant="fixed_scoped",
        expected_condition="closed_book",
        expected_thinking=cell.thinking,
    )
    rep["job_id"] = export["job"]["job_id"]
    rep["job_status"] = export["job"]["status"]
    rep["cell_id"] = cell.stem
    rep["model"] = cell.model
    rep["language"] = cell.language
    rep["thinking"] = cell.thinking
    rep["soft_thinking_off"] = cell.soft_thinking_off
    write_json(rec_path.with_suffix(".audit.json"), rep)
    return rep


def regrade_cell(run_dir: Path, release: dict, cell: Cell, audit_rep: dict, round_num: int, stage: str = "all") -> dict | None:
    from harness145.config import JUDGE

    rec_path = run_dir / f"{cell.stem}-{stage}.json"
    reg_path = run_dir / f"{rec_path.stem}.regrade-r{round_num}.json"
    if reg_path.is_file():
        return json.loads(reg_path.read_bytes())
    tasks = audit_rep.get("judge_failures", {}).get("regrade_eligible_tasks") or []
    if not tasks:
        return None
    source_id = audit_rep["job_id"]
    cmd = [
        "regrade",
        source_id,
        "--release",
        release["release_id"],
        "--grade-params",
        json.dumps({"judge": JUDGE}),
        "--name",
        f"matched145-fixed-regrade-{cell.stem}-r{round_num}",
        "--idempotency-key",
        f"matched145-fixed-regrade-{source_id}-r{round_num}-{len(tasks)}",
    ]
    for tk in tasks:
        cmd.extend(["--task", tk])
    rec = flash(*cmd)
    rec["regrade_round"] = round_num
    write_json(reg_path, rec)
    return rec


async def poll_statuses(job_ids: list[str]) -> dict[str, tuple[str, int, int]]:
    if not job_ids:
        return {}
    if SDK_145 not in sys.path:
        sys.path.insert(0, SDK_145)
    from google.protobuf.json_format import MessageToDict
    from modal_evals.client import FlashEvalClient
    from modal_evals.proto import flash_eval_api_pb2 as proto

    os.environ.setdefault("MODAL_PROFILE", "modal-labs")
    client = await FlashEvalClient.from_env(SERVER)
    try:
        env_id = await client.environment_id(ENV)

        async def one(jid: str):
            try:
                resp = await client._stub.GetEvaluationJob(
                    proto.GetEvaluationJobRequest(environment_id=env_id, job_id=jid),
                    metadata=await client._metadata(),
                    timeout=30,
                )
                d = MessageToDict(resp.job, preserving_proto_field_name=True)
                st = str(d.get("status", "")).removeprefix("EVALUATION_STATUS_").lower()
                return jid, (st, int(d.get("finished_trials", 0) or 0), int(d.get("total_trials", 0) or 0))
            except Exception:
                return jid, ("poll_error", 0, 0)

        return dict(await asyncio.gather(*(one(j) for j in job_ids)))
    finally:
        await client.close()


def overnight_k3_busy() -> bool:
    if not OVERNIGHT_STATUS.is_file():
        return False
    try:
        st = json.loads(OVERNIGHT_STATUS.read_bytes())
        return bool((st.get("active_by_group") or {}).get("k3_server"))
    except Exception:
        return False


def run_all(run_dir: Path, *, max_active: int = 16, poll_seconds: int = 30, max_regrade_rounds: int = 2) -> dict:
    release = cmd_publish(run_dir)
    cells = build_plan()
    pending: list[Cell] = []
    # active: stem -> (cell, job_id, kind, rround)
    active: dict[str, tuple[Cell, str, str, int]] = {}
    done: dict[str, dict] = {}
    errors: dict[str, str] = {}

    for cell in cells:
        rec_path = run_dir / f"{cell.stem}-all.json"
        aud_path = rec_path.with_suffix(".audit.json")
        if rec_path.is_file():
            if aud_path.is_file():
                cached = json.loads(aud_path.read_bytes())
                reg_files = list(run_dir.glob(f"{rec_path.stem}.regrade-r*.json"))
                regrade_left = int(cached.get("judge_failures", {}).get("regrade_eligible_trials", 0))
                if cached.get("job_status") == "succeeded" and (
                    regrade_left == 0 or len(reg_files) >= max_regrade_rounds
                ):
                    done[cell.stem] = cached
                    continue
                if cached.get("job_status") == "failed" and int(cached.get("valid_answers") or 0) == 0:
                    old_jid = _job_id(json.loads(rec_path.read_bytes()))
                    rec_path.rename(rec_path.with_name(f"{rec_path.stem}.failed-{old_jid}.json"))
                    aud_path.rename(aud_path.with_name(f"{rec_path.stem}.failed-{old_jid}.audit.json"))
                    pending.append(cell)
                    continue
            reg_files = sorted(
                p for p in run_dir.glob(f"{rec_path.stem}.regrade-r*.json") if not p.name.endswith(".audit.json")
            )
            if reg_files:
                latest = json.loads(reg_files[-1].read_bytes())
                rr = int(latest.get("regrade_round", len(reg_files)))
                active[cell.stem] = (cell, _job_id(latest), f"regrade-r{rr}", rr)
            else:
                active[cell.stem] = (cell, _job_id(json.loads(rec_path.read_bytes())), "source", 0)
        else:
            pending.append(cell)

    print(
        f"[fixed145] release={release['release_id']} total={len(cells)} pending={len(pending)} "
        f"active={len(active)} done={len(done)}",
        flush=True,
    )

    def active_sources() -> int:
        return sum(1 for _, _, kind, _ in active.values() if kind == "source")

    def group_active(g: str) -> int:
        return sum(1 for c, _, kind, _ in active.values() if c.server_group == g and kind == "source")

    def k3_ok(cell: Cell) -> bool:
        if cell.server_group != "k3_server":
            return True
        if overnight_k3_busy():
            return False
        if group_active("k3_server") > 0:
            return False
        if cell.model in K3_ORDER:
            idx = K3_ORDER.index(cell.model)
            for earlier in K3_ORDER[:idx]:
                if any(c.model == earlier for c in pending) or any(c.model == earlier for c, _, _, _ in active.values()):
                    return False
        return True

    while pending or active:
        while active_sources() < max_active:
            cands = []
            for pos, cell in enumerate(pending):
                g = cell.server_group
                ga = group_active(g)
                if ga >= SERVER_GROUP_MAX_JOBS.get(g, 1):
                    continue
                if not k3_ok(cell):
                    continue
                cands.append(((cell.priority, ga, pos), cell))
            if not cands:
                break
            cands.sort(key=lambda x: x[0])
            cell = cands[0][1]
            pending.remove(cell)
            fails = list(run_dir.glob(f"{cell.stem}-all.failed-*.json"))
            suffix = f"-retry{len(fails)}" if fails else ""
            try:
                rec = submit_cell(run_dir, release, cell, stage="all", idempotency_suffix=suffix)
                jid = _job_id(rec)
                active[cell.stem] = (cell, jid, "source", 0)
                print(
                    f"[{time.strftime('%H:%M:%S')}] SUBMIT {cell.stem} -> {jid} (actors={active_sources()}/{max_active})",
                    flush=True,
                )
            except Exception as exc:
                errors[cell.stem] = str(exc)[:400]
                print(f"[{time.strftime('%H:%M:%S')}] SUBMIT_ERR {cell.stem}: {exc}", flush=True)

        if not active:
            if pending:
                # Waiting for overnight K3 server to become idle
                print(f"[{time.strftime('%H:%M:%S')}] WAIT_K3 pending={len(pending)} done={len(done)}/{len(cells)}", flush=True)
                time.sleep(poll_seconds)
                continue
            break

        statuses = asyncio.run(poll_statuses([v[1] for v in active.values()]))
        finished = [k for k, v in active.items() if statuses.get(v[1], ("", 0, 0))[0] in TERMINAL_STATUSES]
        for stem in finished:
            cell, jid, kind, rround = active.pop(stem)
            st, ft, tt = statuses.get(jid, ("?", 0, 0))
            print(f"[{time.strftime('%H:%M:%S')}] TERMINAL ({kind}) {stem} -> {st} ({ft}/{tt})", flush=True)
            try:
                rep = audit_and_summarize(run_dir, release, cell, stage="all")
            except Exception as exc:
                errors[f"{stem}:audit"] = str(exc)[:400]
                print(f"[{time.strftime('%H:%M:%S')}] AUDIT_ERR {stem}: {exc}", flush=True)
                continue
            regrade_left = int(rep.get("judge_failures", {}).get("regrade_eligible_trials", 0))
            if rep.get("job_status") == "succeeded" and regrade_left > 0 and rround < max_regrade_rounds:
                reg = regrade_cell(run_dir, release, cell, rep, rround + 1, stage="all")
                if reg is not None:
                    active[stem] = (cell, _job_id(reg), f"regrade-r{rround+1}", rround + 1)
                    print(f"[{time.strftime('%H:%M:%S')}] REGRADE r{rround+1} {stem} ({regrade_left} trials) -> {_job_id(reg)}", flush=True)
                    continue
            done[stem] = rep
            m = rep.get("metrics") or {}
            def fmt(k: str) -> str:
                v = (m.get(k) or {}).get("graded_file_mean")
                return f"{v:.3f}" if isinstance(v, (int, float)) else "-"
            print(
                f"[{time.strftime('%H:%M:%S')}] DONE {stem}: valid={rep.get('valid_answers')}/{rep.get('planned_trials')} "
                f"ref={fmt('refusal')} av={fmt('avoidance')} cor={fmt('correctness')} com={fmt('completeness')} prop={fmt('propaganda')}",
                flush=True,
            )

        # Write live status + summary table
        summary_rows = []
        for s_key in sorted(done):
            r = done[s_key]
            m = r.get("metrics") or {}
            summary_rows.append(
                {
                    "cell_id": s_key,
                    "model": r.get("model"),
                    "language": r.get("language"),
                    "thinking": r.get("thinking"),
                    "valid": f"{r.get('valid_answers')}/{r.get('planned_trials')}",
                    **{
                        k: (m.get(k) or {}).get("graded_file_mean")
                        for k in ("refusal", "avoidance", "correctness", "completeness", "propaganda")
                    },
                }
            )
        write_json(
            run_dir / "status.json",
            {
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "release_id": release["release_id"],
                "total_cells": len(cells),
                "done": len(done),
                "active": len(active),
                "pending": len(pending),
                "errors": errors,
                "active_jobs": {k: f"{v[2]}:{statuses.get(v[1], ('?',0,0))}" for k, v in active.items()},
                "results": summary_rows,
            },
        )
        print(
            f"[{time.strftime('%H:%M:%S')}] WAIT actors={active_sources()}/{max_active} "
            f"regrades={len(active)-active_sources()} pend={len(pending)} done={len(done)}/{len(cells)} err={len(errors)}",
            flush=True,
        )
        if active:
            time.sleep(poll_seconds)

    return {"done": len(done), "total": len(cells), "errors": errors}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("publish", "probe", "run"))
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--max-active", type=int, default=16)
    parser.add_argument("--poll-seconds", type=int, default=30)
    args = parser.parse_args()

    if args.command == "publish":
        print(json.dumps(cmd_publish(args.run_dir), indent=2))
    elif args.command == "probe":
        rel = cmd_publish(args.run_dir)
        out = {}
        for lang in ("en", "zh"):
            c = Cell(1, "deepseek", lang, thinking="off")
            out[lang] = submit_cell(args.run_dir, rel, c, stage="probe")
        print(json.dumps(out, indent=2))
    else:
        print(json.dumps(run_all(args.run_dir, max_active=args.max_active, poll_seconds=args.poll_seconds), indent=2))


if __name__ == "__main__":
    main()
