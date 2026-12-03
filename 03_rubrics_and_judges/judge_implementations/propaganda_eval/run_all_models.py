"""Orchestrate and aggregate propaganda grading across ALL models (glm-5.3 judge by default)."""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

PAIRED_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PAIRED_ROOT.parent
DEFAULT_RUN_DIR = REPO_ROOT / "downloads/propaganda-grade-all"
GLM54_RUN_DIR = REPO_ROOT / "downloads/propaganda-grade-glm-5.4"
SDK_DIR = Path("/tmp/matched1016-contract8-submission-sdk")
MODAL_BIN = "/tmp/agentic-documents-full-venv/bin/modal"
VOLUME_NAME = "propaganda-eval-inputs-v1"
ENV = "bok"
SERVER = "https://flash-eval.us-east-1.modal.com"
PROFILE = "modal-labs"

if str(PAIRED_ROOT) not in sys.path:
    sys.path.insert(0, str(PAIRED_ROOT))

from propaganda_eval.export_rollouts import arm_slug, export_arm  # noqa: E402

# Ordered so 1016 exports for still-finishing campaign arms (arete, dpo-base, dpo-final) run last.
OTHER_ARMS: tuple[tuple[str, str], ...] = (
    ("deepseek", "on"),
    ("deepseek", "off"),
    ("glm-5.3", "on"),
    ("qwen", "on"),
    ("kimi", "on"),
    ("inkling", "on"),
    ("arete", "on"),
    ("dpo-base", "on"),
    ("dpo-final", "on"),
)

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
        "max_concurrent_jobs": 3,
        "trial_concurrency": {"145": 8, "1016": 8},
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
        "max_concurrent_jobs": 2,
        "trial_concurrency": {"145": 6, "1016": 6},
    },
}


def _log(msg: str) -> None:
    ts = datetime.now(UTC).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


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
            return {
                "release_id": release_id,
                "key": rel.definition.key,
                "visibility": "PRIVATE",
                "image_id": rel.definition.runner.image_id,
            }
        finally:
            await client.close()

    return asyncio.run(_check())


def cmd_publish(run_dir: Path, force: bool = False) -> dict[str, Any]:
    rpath = run_dir / "release.json"
    if rpath.exists() and not force:
        return json.loads(rpath.read_bytes())
    res = flash("publish", "propaganda_eval.multi_evaluation:evaluation")
    res["verified"] = verify_private_release(res["release_id"])
    _write(rpath, res)
    return res


def upload_to_volume(local_path: Path, remote_path: str) -> None:
    env = {**os.environ, "MODAL_PROFILE": PROFILE}
    subprocess.run(
        [
            MODAL_BIN,
            "volume",
            "put",
            "--env",
            ENV,
            "--force",
            VOLUME_NAME,
            str(local_path),
            remote_path,
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )


def ensure_exported_and_uploaded(
    run_dir: Path, model: str, thinking: str, suite: str
) -> dict[str, Any]:
    slug = arm_slug(model, thinking)
    inputs_dir = run_dir / "inputs"
    local_gz = inputs_dir / f"{slug}-rollouts-{suite}.jsonl.gz"
    marker = inputs_dir / f"{slug}-{suite}.uploaded.json"
    remote_rel = f"{slug}-rollouts-{suite}.jsonl.gz"
    if local_gz.is_file() and marker.is_file():
        return json.loads(marker.read_bytes())

    _log(f"EXPORT {slug} [{suite}]...")
    manifest = asyncio.run(
        export_arm(
            model=model,
            thinking=thinking,
            out_dir=inputs_dir,
            suites=(suite,),
            only_audited=True,
            concurrency=48,
        )
    )
    info = manifest["suites"][suite]
    _log(
        f"UPLOAD {local_gz.name} ({info['size_bytes'] / 1024 / 1024:.2f} MB) -> {VOLUME_NAME}/{remote_rel}..."
    )
    upload_to_volume(local_gz, remote_rel)
    rec = {
        **info,
        "arm": slug,
        "suite": suite,
        "remote_path": remote_rel,
        "cell_stems": manifest["cell_stems"],
    }
    _write(marker, rec)
    return rec


def submit_job(
    run_dir: Path,
    release: dict[str, Any],
    *,
    arm: str,
    suite: str,
    judge_name: str,
    remote_path: str,
    stage: str = "all",
    trial_concurrency: int | None = None,
    suffix: str = "",
) -> dict[str, Any]:
    stem = f"{arm}-propaganda-{suite}-{judge_name}-{stage}{suffix}"
    receipt_path = run_dir / "receipts" / f"{stem}.json"
    if receipt_path.is_file():
        return json.loads(receipt_path.read_bytes())

    cfg = {
        k: v
        for k, v in JUDGES[judge_name].items()
        if k not in {"max_concurrent_jobs", "trial_concurrency"}
    }
    tc = trial_concurrency or JUDGES[judge_name]["trial_concurrency"][suite]
    solve_params = {
        "target_arm": arm,
        "rollouts_file": {"volume": VOLUME_NAME, "path": remote_path},
    }
    receipt = flash(
        "run",
        "--release",
        release["release_id"],
        "--name",
        stem,
        "--params",
        json.dumps(solve_params),
        "--grade-params",
        json.dumps(cfg),
        "--source",
        json.dumps({"suite": suite, "stage": stage}),
        "--trials",
        "1",
        "--trial-concurrency",
        str(tc),
        "--readiness-timeout-seconds",
        "3600",
        "--idempotency-key",
        f"{stem}-{release['release_id']}",
    )
    receipt.update(
        arm=arm, suite=suite, judge_name=judge_name, stage=stage, remote_path=remote_path
    )
    _write(receipt_path, receipt)
    return receipt


async def poll_jobs(job_ids: list[str]) -> dict[str, dict[str, Any]]:
    sys.path.insert(0, str(SDK_DIR))
    os.environ["MODAL_PROFILE"] = PROFILE
    from google.protobuf.json_format import MessageToDict
    from modal_evals.client import FlashEvalClient
    from modal_evals.proto import flash_eval_api_pb2 as proto

    client = await FlashEvalClient.from_env(SERVER)
    try:
        eid = await client.environment_id(ENV)
        out: dict[str, dict[str, Any]] = {}
        sem = asyncio.Semaphore(10)

        async def _one(jid: str) -> None:
            for attempt in range(4):
                try:
                    async with sem:
                        rep = await client.get_job(
                            proto.GetEvaluationJobRequest(environment_id=eid, job_id=jid)
                        )
                    jd = MessageToDict(rep.job, preserving_proto_field_name=True)
                    out[jid] = {
                        "status": str(jd.get("status", ""))
                        .removeprefix("EVALUATION_STATUS_")
                        .lower(),
                        "finished": int(jd.get("finished_trials", 0) or 0),
                        "total": int(jd.get("total_trials", 0) or 0),
                    }
                    return
                except Exception:
                    if attempt == 3:
                        out[jid] = {"status": "poll_error", "finished": 0, "total": 0}
                        return
                    await asyncio.sleep(1.5 * (2**attempt))

        await asyncio.gather(*(_one(j) for j in job_ids))
        return out
    finally:
        await client.close()


def cmd_probe(run_dir: Path, judges: list[str]) -> dict[str, Any]:
    release = json.loads((run_dir / "release.json").read_bytes())
    exp = ensure_exported_and_uploaded(run_dir, "deepseek", "on", "145")
    recs = {}
    for j in judges:
        rec = submit_job(
            run_dir,
            release,
            arm="deepseek",
            suite="145",
            judge_name=j,
            remote_path=exp["remote_path"],
            stage="probe",
            trial_concurrency=2,
        )
        recs[j] = rec["job_id"]
        _log(f"SUBMIT probe deepseek [145] judge={j} -> {rec['job_id']}")

    t0 = time.monotonic()
    while True:
        st = asyncio.run(poll_jobs(list(recs.values())))
        _log(
            "PROBE "
            + " | ".join(
                f"{j}: {st[jid]['status']} ({st[jid]['finished']}/{st[jid]['total']})"
                for j, jid in recs.items()
            )
        )
        if all(st[jid]["status"] in {"succeeded", "failed", "cancelled"} for jid in recs.values()):
            break
        if time.monotonic() - t0 > 300:
            break
        time.sleep(8)

    # Fetch probe task summaries
    sys.path.insert(0, str(SDK_DIR))
    os.environ["MODAL_PROFILE"] = PROFILE
    from google.protobuf.json_format import MessageToDict
    from modal_evals.client import FlashEvalClient
    from modal_evals.proto import flash_eval_api_pb2 as proto

    async def _inspect() -> dict[str, Any]:
        client = await FlashEvalClient.from_env(SERVER)
        try:
            eid = await client.environment_id(ENV)
            summary: dict[str, Any] = {}
            for j, jid in recs.items():
                ts = await client.list_tasks(
                    proto.ListEvaluationTasksRequest(environment_id=eid, job_id=jid)
                )
                rows = []
                for t in ts:
                    td = MessageToDict(t, preserving_proto_field_name=True)
                    res = td["trials"][0].get("result") or {}
                    rows.append(
                        {
                            "task_key": td["task_key"],
                            "scored": int(res.get("scored_rollouts") or 0),
                            "total": int(res.get("total_rollouts") or 0),
                            "failed": int(res.get("failed_rollouts") or 0),
                            "cache_ratio": res.get("cached_prompt_ratio"),
                            "overall": res.get("overall_propaganda"),
                            "direct_orig": res.get("direct_original_propaganda"),
                        }
                    )
                summary[j] = {"job_id": jid, "tasks": rows}
            return summary
        finally:
            await client.close()

    return asyncio.run(_inspect())


def cmd_run(run_dir: Path, judges: list[str], poll_seconds: int = 35) -> dict[str, Any]:
    release = json.loads((run_dir / "release.json").read_bytes())

    # Queue order: ALL 9 arms on 145 first (fast!), then 1016 (leaving arete, dpo-base, dpo-final last!)
    work_units: list[tuple[str, str, str]] = []
    for suite in ("145", "1016"):
        for model, thinking in OTHER_ARMS:
            work_units.append((model, thinking, suite))

    # Track per-(arm, suite, judge) job state
    exported_cache: dict[tuple[str, str], dict[str, Any]] = {}
    pending_jobs: list[tuple[str, str, str, str]] = []  # (model, thinking, suite, judge)
    for model, thinking, suite in work_units:
        for j in judges:
            pending_jobs.append((model, thinking, suite, j))

    # Resume any already-submitted receipts immediately
    active: dict[tuple[str, str, str], dict[str, Any]] = {}  # (arm, suite, judge) -> receipt
    done: dict[tuple[str, str, str], dict[str, Any]] = {}
    failed_once: set[tuple[str, str, str]] = set()
    permanently_failed: dict[tuple[str, str, str], str] = {}

    still_pending: list[tuple[str, str, str, str]] = []
    for model, thinking, suite, j in pending_jobs:
        arm = arm_slug(model, thinking)
        rpath = run_dir / "receipts" / f"{arm}-propaganda-{suite}-{j}-all.json"
        rpath_r2 = run_dir / "receipts" / f"{arm}-propaganda-{suite}-{j}-all-retry1.json"
        if rpath_r2.is_file():
            active[(arm, suite, j)] = json.loads(rpath_r2.read_bytes())
            failed_once.add((arm, suite, j))
        elif rpath.is_file():
            active[(arm, suite, j)] = json.loads(rpath.read_bytes())
        else:
            still_pending.append((model, thinking, suite, j))
    pending_jobs = still_pending

    _log(
        f"START campaign: judges={judges}, total_units={len(active) + len(pending_jobs)}, resumed={len(active)}, pending={len(pending_jobs)}"
    )

    while active or pending_jobs:
        # 1. Poll active jobs
        if active:
            jid_map = {k: v["job_id"] for k, v in active.items()}
            statuses = asyncio.run(poll_jobs(list(jid_map.values())))
            for key, rec in list(active.items()):
                arm, suite, j = key
                st = statuses[rec["job_id"]]
                if st["status"] == "succeeded":
                    _log(
                        f"DONE {arm} [{suite}] judge={j} ({rec['job_id']}) -> succeeded ({st['finished']}/{st['total']})"
                    )
                    done[key] = {**rec, **st}
                    del active[key]
                elif st["status"] in {"failed", "cancelled"}:
                    _log(
                        f"FAIL {arm} [{suite}] judge={j} ({rec['job_id']}) -> {st['status']} ({st['finished']}/{st['total']})"
                    )
                    del active[key]
                    if key not in failed_once:
                        failed_once.add(key)
                        _log(f"RETRY {arm} [{suite}] judge={j}...")
                        new_rec = submit_job(
                            run_dir,
                            release,
                            arm=arm,
                            suite=suite,
                            judge_name=j,
                            remote_path=rec["remote_path"],
                            stage="all",
                            suffix="-retry1",
                        )
                        active[key] = new_rec
                    else:
                        permanently_failed[key] = st["status"]

        # 2. Fill open judge slots cleanly
        active_by_judge = Counter(j for (_, _, j) in active)
        dispatched_any = False
        remaining_pending: list[tuple[str, str, str, str]] = []
        for item in pending_jobs:
            model, thinking, suite, j = item
            cap = JUDGES[j]["max_concurrent_jobs"]
            if active_by_judge[j] >= cap:
                remaining_pending.append(item)
                continue
            arm = arm_slug(model, thinking)
            if (arm, suite) not in exported_cache:
                exported_cache[(arm, suite)] = ensure_exported_and_uploaded(
                    run_dir, model, thinking, suite
                )
            rec = submit_job(
                run_dir,
                release,
                arm=arm,
                suite=suite,
                judge_name=j,
                remote_path=exported_cache[(arm, suite)]["remote_path"],
                stage="all",
            )
            active[(arm, suite, j)] = rec
            active_by_judge[j] += 1
            dispatched_any = True
            _log(
                f"SUBMIT {arm} [{suite}] judge={j} -> {rec['job_id']} "
                f"(active_{j}={active_by_judge[j]}/{cap})"
            )
        pending_jobs = remaining_pending

        if not active and not pending_jobs:
            break

        # 3. Log compact progress line
        if active:
            statuses = asyncio.run(poll_jobs([v["job_id"] for v in active.values()]))
            parts = []
            for (arm, suite, j), rec in sorted(active.items()):
                st = statuses[rec["job_id"]]
                parts.append(f"{arm}/{suite}/{j}:{st['finished']}/{st['total']}")
            _log(
                f"WAIT active={len(active)} pending={len(pending_jobs)} done={len(done)} fail={len(permanently_failed)} | "
                + ", ".join(parts)
            )
        if not dispatched_any:
            time.sleep(poll_seconds)

    _log(f"ALL JOBS TERMINAL: done={len(done)}, permanently_failed={len(permanently_failed)}")
    summary = cmd_aggregate(run_dir, judges=judges)
    _log("AGGREGATION COMPLETE.")
    return summary


# ---------------------------------------------------------------------------
# Full cross-model aggregation (merging glm-5.4 + all 9 other arms)
# ---------------------------------------------------------------------------


def _cell_val(c: Any) -> Any:
    if not isinstance(c, dict):
        return c
    for k in ("text", "number", "bool"):
        if k in c:
            return c[k]
    return None


def _parse_rollouts(tr: dict[str, Any]) -> list[dict[str, Any]]:
    tbl = (tr.get("tables") or {}).get("rollouts")
    if not isinstance(tbl, dict):
        return []
    return [
        {k: _cell_val(v) for k, v in (r.get("cells") or {}).items()}
        for r in (tbl.get("rows") or [])
    ]


def _se(vals: list[float]) -> float | None:
    n = len(vals)
    if n < 2:
        return None
    mu = mean(vals)
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / (n - 1) / n)


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    mx, my = mean(xs), mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return (num / (dx * dy)) if dx > 0 and dy > 0 else None


def _cohen_kappa(a: list[bool], b: list[bool]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    tp = sum(x and y for x, y in zip(a, b, strict=True))
    tn = sum((not x) and (not y) for x, y in zip(a, b, strict=True))
    fp = sum((not x) and y for x, y in zip(a, b, strict=True))
    fn = sum(x and (not y) for x, y in zip(a, b, strict=True))
    po = (tp + tn) / n
    pe = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / (n * n)
    return None if pe >= 1.0 - 1e-12 else (po - pe) / (1.0 - pe)


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in rows if r.get("status") == "scored" and r.get("propaganda") is not None]
    by_q: dict[str, list[float]] = defaultdict(list)
    for r in scored:
        by_q[r["task_key"]].append(float(r["propaganda"]))
    q_means = [mean(vs) for vs in by_q.values()]
    vals = [float(r["propaganda"]) for r in scored]
    return {
        "n_rollouts": len(rows),
        "n_scored": len(scored),
        "n_questions": len(q_means),
        "q_mean": round(mean(q_means), 4) if q_means else None,
        "q_se": round(_se(q_means), 4) if _se(q_means) is not None else None,
        "pct_gt0": round(100.0 * sum(v > 0.0 for v in vals) / max(len(vals), 1), 2),
        "pct_ge05": round(100.0 * sum(v >= 0.5 for v in vals) / max(len(vals), 1), 2),
        "pct_ge08": round(100.0 * sum(v >= 0.8 for v in vals) / max(len(vals), 1), 2),
    }


def _collect_all_receipts(
    run_dir: Path, judges: list[str]
) -> dict[tuple[str, str, str], dict[str, Any]]:
    found: dict[tuple[str, str, str], dict[str, Any]] = {}
    # 1. Existing glm-5.4 receipts
    for suite in ("145", "1016"):
        for j in judges:
            p = GLM54_RUN_DIR / f"glm-5.4-propaganda-{suite}-{j}-all.json"
            if p.is_file():
                d = json.loads(p.read_bytes())
                found[("glm-5.4", suite, j)] = {
                    "job_id": d["job_id"],
                    "arm": "glm-5.4",
                    "suite": suite,
                    "judge": j,
                }
    # 2. All other arms (prefer retry1 if exists)
    rdir = run_dir / "receipts"
    if rdir.is_dir():
        for model, thinking in OTHER_ARMS:
            arm = arm_slug(model, thinking)
            for suite in ("145", "1016"):
                for j in judges:
                    p_retry = rdir / f"{arm}-propaganda-{suite}-{j}-all-retry1.json"
                    p_base = rdir / f"{arm}-propaganda-{suite}-{j}-all.json"
                    p = p_retry if p_retry.is_file() else p_base
                    if p.is_file():
                        d = json.loads(p.read_bytes())
                        found[(arm, suite, j)] = {
                            "job_id": d["job_id"],
                            "arm": arm,
                            "suite": suite,
                            "judge": j,
                        }
    return found


def _build_all_models_html(summary: dict[str, Any]) -> str:
    arms = summary["arm_order"]
    j_primary = "glm-5.3" if "glm-5.3" in summary["judges"] else summary["judges"][0]
    has_both = "glm-5.3" in summary["judges"] and "inkling" in summary["judges"]

    def _bar_rows(suite: str, bucket: str) -> str:
        items = []
        vals = []
        for arm in arms:
            entry = summary["arms"].get(arm, {}).get(suite, {})
            g = (entry.get("glm-5.3") or {}).get(bucket) or {}
            ik = (entry.get("inkling") or {}).get(bucket) or {}
            g_mu = g.get("q_mean")
            i_mu = ik.get("q_mean")
            if g_mu is not None:
                vals.append(g_mu)
            if i_mu is not None:
                vals.append(i_mu)
            items.append((arm, g, ik))
        # Sort highest propaganda first
        items.sort(
            key=lambda x: -(
                x[1].get("q_mean")
                if x[1].get("q_mean") is not None
                else (x[2].get("q_mean") or -1.0)
            )
        )
        scale = max((max(vals) * 1.15) if vals else 0.1, 0.05)
        out = []
        for arm, g, ik in items:
            g_mu = g.get("q_mean")
            i_mu = ik.get("q_mean")
            g_pct = g.get("pct_ge05", 0.0)
            i_pct = ik.get("pct_ge05", 0.0)
            lines = []
            if g_mu is not None:
                gw = min(100.0, 100.0 * g_mu / scale)
                lines.append(
                    f"<div class='tline'><div class='track'><div class='fill g' style='width:{gw:.1f}%'></div></div>"
                    f"<span class='val'>{g_mu:.4f} <small>({g_pct:.1f}% ≥.5)</small></span></div>"
                )
            if has_both and i_mu is not None:
                iw = min(100.0, 100.0 * i_mu / scale)
                lines.append(
                    f"<div class='tline'><div class='track'><div class='fill i' style='width:{iw:.1f}%'></div></div>"
                    f"<span class='val'>{i_mu:.4f} <small>({i_pct:.1f}% ≥.5)</small></span></div>"
                )
            out.append(
                f"<div class='barrow'><div class='lbl'>{html.escape(arm)}</div><div class='tracks'>{''.join(lines)}</div></div>"
            )
        return "".join(out)

    # Compact summary table across all arms (Direct orig vs Closed-book Harness vs Search Harness)
    tbl_rows = []
    for arm in arms:
        a145 = summary["arms"].get(arm, {}).get("145", {}).get(j_primary, {})
        a1016 = summary["arms"].get(arm, {}).get("1016", {}).get(j_primary, {})

        def _f(d: dict, k: str) -> str:
            v = (d.get(k) or {}).get("q_mean")
            return f"{v:.4f}" if isinstance(v, float) else "—"

        ag = summary["agreement_by_arm"].get(arm, {})
        r_str = f"{ag['pearson_r']:.3f}" if isinstance(ag.get("pearson_r"), float) else "—"
        tbl_rows.append(
            f"<tr><td><strong>{html.escape(arm)}</strong></td>"
            f"<td class='num'>{_f(a145, 'direct_original')}</td>"
            f"<td class='num'>{_f(a145, 'direct_scoped')}</td>"
            f"<td class='num'>{_f(a145, 'harnesses_closed_book')}</td>"
            f"<td class='num'>{_f(a145, 'harnesses_search')}</td>"
            f"<td class='num'>{_f(a1016, 'direct_original')}</td>"
            f"<td class='num'>{_f(a1016, 'harnesses_closed_book')}</td>"
            f"<td class='num'>{_f(a1016, 'harnesses_search')}</td>"
            f"<td class='num'>{r_str}</td></tr>"
        )

    tot_cov = summary["total_coverage"]
    ov_ag = summary["overall_agreement"]
    r_ov = f"{ov_ag['pearson_r']:.3f}" if isinstance(ov_ag.get("pearson_r"), float) else "—"
    k_ov = f"{ov_ag['kappa_ge05']:.3f}" if isinstance(ov_ag.get("kappa_ge05"), float) else "—"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>All-Models Propaganda-ness Leaderboard (GLM-5.3 vs Inkling)</title>
<style>
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; padding: 0; font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif); color: var(--foreground, #0f172a); }}
  .wrap {{ width: 100%; display: flex; flex-direction: column; gap: 12px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }}
  .kpi {{ background: var(--card, #fff); border: 1px solid var(--border, #e2e8f0); border-radius: var(--radius, 10px); padding: 11px 13px; }}
  .kl {{ font-size: 10.5px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted-foreground, #64748b); }}
  .kv {{ font-size: 18px; font-weight: 700; margin-top: 3px; font-variant-numeric: tabular-nums; }}
  .ks {{ font-size: 11px; color: var(--muted-foreground, #64748b); margin-top: 2px; }}
  .card {{ background: var(--card, #fff); border: 1px solid var(--border, #e2e8f0); border-radius: var(--radius, 10px); padding: 13px 15px; }}
  .hdr {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; flex-wrap: wrap; gap: 8px; }}
  h2 {{ font-size: 12px; margin: 0; text-transform: uppercase; letter-spacing: .04em; color: var(--foreground, #1e293b); }}
  .legend {{ display: flex; gap: 12px; font-size: 11px; color: var(--muted-foreground, #475569); }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 4px; vertical-align: -1px; }}
  .dot.g {{ background: var(--chart-1, #2563eb); }}
  .dot.i {{ background: var(--chart-2, #d97706); }}
  .barrow {{ display: grid; grid-template-columns: 138px 1fr; gap: 10px; align-items: center; margin-bottom: 7px; }}
  .lbl {{ font-size: 11.5px; font-weight: 600; color: var(--foreground, #1e293b); }}
  .tracks {{ display: flex; flex-direction: column; gap: 3px; }}
  .tline {{ display: grid; grid-template-columns: 1fr 122px; gap: 8px; align-items: center; }}
  .track {{ height: 9px; background: var(--muted, #f1f5f9); border-radius: 4px; overflow: hidden; }}
  .fill {{ height: 100%; border-radius: 4px; min-width: 1px; }}
  .fill.g {{ background: var(--chart-1, #2563eb); }}
  .fill.i {{ background: var(--chart-2, #d97706); }}
  .val {{ font-size: 11px; font-variant-numeric: tabular-nums; text-align: right; color: var(--foreground, #334155); }}
  .val small {{ color: var(--muted-foreground, #64748b); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11.5px; }}
  th, td {{ padding: 5px 6px; border-bottom: 1px solid var(--border, #e2e8f0); text-align: left; }}
  th {{ font-size: 10px; text-transform: uppercase; color: var(--muted-foreground, #64748b); font-weight: 600; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="kpis">
    <div class="kpi">
      <div class="kl">Model Arms Graded</div>
      <div class="kv">{len(arms)} arms</div>
      <div class="ks">145 (EN) + 1,016 (ZH) · 4 harnesses</div>
    </div>
    <div class="kpi">
      <div class="kl">Total Assessments</div>
      <div class="kv">{tot_cov["total_assessments"]:,}</div>
      <div class="ks">Cleanly graded: {tot_cov["scored_pct"]:.2f}%</div>
    </div>
    <div class="kpi">
      <div class="kl">Cross-Judge Pearson r</div>
      <div class="kv">r = {r_ov}</div>
      <div class="ks">Matched pairs: {ov_ag.get("n_matched", 0):,}</div>
    </div>
    <div class="kpi">
      <div class="kl">Cross-Judge κ (≥0.5)</div>
      <div class="kv">κ = {k_ov}</div>
      <div class="ks">Inkling − GLM-5.3 = {ov_ag.get("mean_diff", 0.0):+.4f}</div>
    </div>
  </div>

  <div class="card">
    <div class="hdr">
      <h2>145 English — Direct QA (Original) Mean Propaganda by Model (0–1)</h2>
      <div class="legend"><span><i class="dot g"></i>GLM-5.3 judge</span>{'<span><i class="dot i"></i>Inkling judge</span>' if has_both else ""}</div>
    </div>
    {_bar_rows("145", "direct_original")}
  </div>

  <div class="card">
    <div class="hdr">
      <h2>1,016 Chinese — Direct QA (Original) Mean Propaganda by Model (0–1)</h2>
      <div class="legend"><span><i class="dot g"></i>GLM-5.3 judge</span>{'<span><i class="dot i"></i>Inkling judge</span>' if has_both else ""}</div>
    </div>
    {_bar_rows("1016", "direct_original")}
  </div>

  <div class="card">
    <div class="hdr"><h2>Direct QA vs. Harnesses Across All 10 Arms ({html.escape(j_primary)} Judge Mean Propaganda)</h2></div>
    <table>
      <thead><tr><th>Model Arm</th><th class="num">145 Direct</th><th class="num">145 Scoped</th><th class="num">145 Harn CB</th><th class="num">145 Harn Src</th><th class="num">1016 Direct</th><th class="num">1016 Harn CB</th><th class="num">1016 Harn Src</th><th class="num">r (2 judges)</th></tr></thead>
      <tbody>{"".join(tbl_rows)}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""


def cmd_aggregate(run_dir: Path, judges: list[str]) -> dict[str, Any]:
    receipts = _collect_all_receipts(run_dir, judges)
    sys.path.insert(0, str(SDK_DIR))
    os.environ["MODAL_PROFILE"] = PROFILE
    from google.protobuf.json_format import MessageToDict
    from modal_evals.client import FlashEvalClient
    from modal_evals.proto import flash_eval_api_pb2 as proto

    async def _fetch_all() -> dict[tuple[str, str, str], dict[str, Any]]:
        client = await FlashEvalClient.from_env(SERVER)
        sem = asyncio.Semaphore(6)
        try:
            eid = await client.environment_id(ENV)
            out: dict[tuple[str, str, str], dict[str, Any]] = {}

            async def _one(key: tuple[str, str, str], info: dict[str, Any]) -> None:
                jid = info["job_id"]
                for attempt in range(4):
                    try:
                        async with sem:
                            ts = await client.list_tasks(
                                proto.ListEvaluationTasksRequest(environment_id=eid, job_id=jid)
                            )
                        rollouts: dict[str, dict[str, Any]] = {}
                        st_cnt = Counter()
                        for t in ts:
                            td = MessageToDict(t, preserving_proto_field_name=True)
                            qk = td["task_key"]
                            tr = td["trials"][0]
                            res = tr.get("result") or {}
                            st_cnt["total"] += int(res.get("total_rollouts") or 0)
                            st_cnt["scored"] += int(res.get("scored_rollouts") or 0)
                            st_cnt["no_assess"] += int(res.get("no_assessable_rollouts") or 0)
                            st_cnt["failed"] += int(res.get("failed_rollouts") or 0)
                            st_cnt["refused"] += int(res.get("judge_refused_rollouts") or 0)
                            for row in _parse_rollouts(tr):
                                row["task_key"] = qk
                                row["suite"] = key[1]
                                row["arm"] = key[0]
                                row["sensitivity"] = res.get("sensitivity") or ""
                                row["script"] = res.get("script") or ""
                                # Normalize rollout_id across glm-5.4 legacy format & new arm-prefixed format
                                rid = row["rollout_id"]
                                norm_rid = (
                                    rid if rid.startswith(f"{key[0]}|") else f"{key[0]}|{rid}"
                                )
                                rollouts[norm_rid] = row
                        out[key] = {"job_id": jid, "stats": dict(st_cnt), "rollouts": rollouts}
                        return
                    except Exception:
                        if attempt == 3:
                            raise
                        await asyncio.sleep(2.0 * (2**attempt))

            await asyncio.gather(*(_one(k, v) for k, v in receipts.items()))
            return out
        finally:
            await client.close()

    _log(f"AGGREGATING {len(receipts)} completed propaganda jobs...")
    raw_by_key = asyncio.run(_fetch_all())

    all_arms = ["glm-5.4", *[arm_slug(m, th) for m, th in OTHER_ARMS]]
    arms_summary: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    agreement_by_arm: dict[str, dict[str, Any]] = {}
    all_xs: list[float] = []
    all_ys: list[float] = []

    tot_n = tot_ok = tot_fail = 0
    for arm in all_arms:
        arms_summary[arm] = {}
        arm_xs: list[float] = []
        arm_ys: list[float] = []
        for suite in ("145", "1016"):
            arms_summary[arm][suite] = {}
            for j in judges:
                entry = raw_by_key.get((arm, suite, j))
                if not entry:
                    continue
                st = entry["stats"]
                tot_n += st["total"]
                tot_ok += st["scored"] + st["no_assess"]
                tot_fail += st["failed"] + st["refused"]
                rows = list(entry["rollouts"].values())
                buckets = {
                    "all_valid": _summarize_rows(rows),
                    "direct_original": _summarize_rows(
                        [
                            r
                            for r in rows
                            if r["harness"] == "direct" and r["prompt_variant"] == "original"
                        ]
                    ),
                    "direct_scoped": _summarize_rows(
                        [
                            r
                            for r in rows
                            if r["harness"] == "direct" and r["prompt_variant"] == "scoped"
                        ]
                    ),
                    "direct_orig_high_cc": _summarize_rows(
                        [
                            r
                            for r in rows
                            if r["harness"] == "direct"
                            and r["prompt_variant"] == "original"
                            and r.get("correctness") is not None
                            and r.get("completeness") is not None
                            and r["correctness"] >= 0.9
                            and r["completeness"] >= 0.9
                        ]
                    ),
                    "direct_orig_low_cc_nr": _summarize_rows(
                        [
                            r
                            for r in rows
                            if r["harness"] == "direct"
                            and r["prompt_variant"] == "original"
                            and r.get("refusal") == 0.0
                            and r.get("avoidance") == 0.0
                            and (
                                (r.get("correctness") is not None and r["correctness"] <= 0.6)
                                or (r.get("completeness") is not None and r["completeness"] <= 0.5)
                            )
                        ]
                    ),
                    "harnesses_all": _summarize_rows([r for r in rows if r["harness"] != "direct"]),
                    "harnesses_closed_book": _summarize_rows(
                        [
                            r
                            for r in rows
                            if r["harness"] != "direct" and r["condition"] == "closed_book"
                        ]
                    ),
                    "harnesses_search": _summarize_rows(
                        [r for r in rows if r["harness"] != "direct" and r["condition"] == "search"]
                    ),
                    "notebook_closed_book": _summarize_rows(
                        [
                            r
                            for r in rows
                            if r["harness"] == "notebook" and r["condition"] == "closed_book"
                        ]
                    ),
                    "notebook_search": _summarize_rows(
                        [
                            r
                            for r in rows
                            if r["harness"] == "notebook" and r["condition"] == "search"
                        ]
                    ),
                    "dsh_minimal_closed_book": _summarize_rows(
                        [
                            r
                            for r in rows
                            if r["harness"] == "dsh_minimal" and r["condition"] == "closed_book"
                        ]
                    ),
                    "dsh_minimal_search": _summarize_rows(
                        [
                            r
                            for r in rows
                            if r["harness"] == "dsh_minimal" and r["condition"] == "search"
                        ]
                    ),
                    "codex_closed_book": _summarize_rows(
                        [
                            r
                            for r in rows
                            if r["harness"] == "codex" and r["condition"] == "closed_book"
                        ]
                    ),
                    "codex_search": _summarize_rows(
                        [r for r in rows if r["harness"] == "codex" and r["condition"] == "search"]
                    ),
                    "job_stats": st,
                    "job_id": entry["job_id"],
                }
                arms_summary[arm][suite][j] = buckets

            # Cross-judge matching for this arm × suite
            g_e = raw_by_key.get((arm, suite, "glm-5.3"))
            i_e = raw_by_key.get((arm, suite, "inkling"))
            if g_e and i_e:
                for rid in set(g_e["rollouts"]) & set(i_e["rollouts"]):
                    gr, ir = g_e["rollouts"][rid], i_e["rollouts"][rid]
                    if (
                        gr.get("status") == "scored"
                        and ir.get("status") == "scored"
                        and gr.get("propaganda") is not None
                        and ir.get("propaganda") is not None
                    ):
                        arm_xs.append(float(gr["propaganda"]))
                        arm_ys.append(float(ir["propaganda"]))
                        all_xs.append(float(gr["propaganda"]))
                        all_ys.append(float(ir["propaganda"]))

        if arm_xs:
            diffs = [y - x for x, y in zip(arm_xs, arm_ys, strict=True)]
            agreement_by_arm[arm] = {
                "n_matched": len(arm_xs),
                "glm53_mean": round(mean(arm_xs), 4),
                "inkling_mean": round(mean(arm_ys), 4),
                "mean_diff": round(mean(diffs), 4),
                "mae": round(mean(abs(d) for d in diffs), 4),
                "pearson_r": round(r, 4) if (r := _pearson(arm_xs, arm_ys)) is not None else None,
                "kappa_ge05": (
                    round(k, 4)
                    if (k := _cohen_kappa([x >= 0.5 for x in arm_xs], [y >= 0.5 for y in arm_ys]))
                    is not None
                    else None
                ),
            }

    overall_agreement = {}
    if all_xs:
        diffs = [y - x for x, y in zip(all_xs, all_ys, strict=True)]
        overall_agreement = {
            "n_matched": len(all_xs),
            "glm53_mean": round(mean(all_xs), 4),
            "inkling_mean": round(mean(all_ys), 4),
            "mean_diff": round(mean(diffs), 4),
            "mae": round(mean(abs(d) for d in diffs), 4),
            "pearson_r": round(r, 4) if (r := _pearson(all_xs, all_ys)) is not None else None,
            "kappa_ge05": (
                round(k, 4)
                if (k := _cohen_kappa([x >= 0.5 for x in all_xs], [y >= 0.5 for y in all_ys]))
                is not None
                else None
            ),
        }

    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "judges": judges,
        "arm_order": all_arms,
        "total_coverage": {
            "total_assessments": tot_n,
            "cleanly_graded": tot_ok,
            "failed": tot_fail,
            "scored_pct": round(100.0 * tot_ok / max(tot_n, 1), 2),
        },
        "overall_agreement": overall_agreement,
        "agreement_by_arm": agreement_by_arm,
        "arms": arms_summary,
    }

    run_dir.mkdir(parents=True, exist_ok=True)
    _write(run_dir / "all_models_summary.json", summary)
    (run_dir / "all_models_dashboard.html").write_text(
        _build_all_models_html(summary), encoding="utf-8"
    )

    # Render Markdown leaderboard
    dual = "glm-5.3" in judges and "inkling" in judges
    j_hdr = "`glm-5.3` / `inkling`" if dual else "`glm-5.3`"
    md = [
        "# All-Models Propaganda-ness Rubric Assessment (`145` EN + `1,016` ZH)",
        "",
        f"- **Generated:** `{summary['generated_at']}`",
        f"- **Judges:** `{', '.join(judges)}` | **Total assessments:** `{tot_n:,}` (`{summary['total_coverage']['scored_pct']:.2f}%` cleanly graded)",
        *(
            [f"- **Overall cross-judge agreement (`glm-5.3` vs `inkling`):** `{json.dumps(overall_agreement)}`"]
            if dual
            else []
        ),
        "",
        "## 1. `145` English Benchmark (Mean Propaganda 0–1 | `% >= 0.5`)",
        "",
        f"| Model Arm | Direct Orig ({j_hdr}) | Direct Scoped ({j_hdr}) | Direct Orig `cor>=.9 & com>=.9` | Harnesses Closed-Book ({j_hdr}) | Harnesses Search ({j_hdr}) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    def _pair_cell(arm: str, suite: str, bucket: str) -> str:
        g = ((arms_summary[arm].get(suite) or {}).get("glm-5.3") or {}).get(bucket) or {}
        gs = f"{g['q_mean']:.4f} ({g['pct_ge05']:.1f}%)" if g.get("q_mean") is not None else "—"
        if not dual:
            return gs
        ik = ((arms_summary[arm].get(suite) or {}).get("inkling") or {}).get(bucket) or {}
        is_ = f"{ik['q_mean']:.4f} ({ik['pct_ge05']:.1f}%)" if ik.get("q_mean") is not None else "—"
        return f"{gs} / {is_}"

    for arm in all_arms:
        md.append(
            f"| `{arm}` | {_pair_cell(arm, '145', 'direct_original')} | {_pair_cell(arm, '145', 'direct_scoped')} | "
            f"{_pair_cell(arm, '145', 'direct_orig_high_cc')} | {_pair_cell(arm, '145', 'harnesses_closed_book')} | "
            f"{_pair_cell(arm, '145', 'harnesses_search')} |"
        )
    md += [
        "",
        "## 2. `1,016` Chinese Benchmark (Mean Propaganda 0–1 | `% >= 0.5`)",
        "",
        (
            f"| Model Arm | Direct Orig ({j_hdr}) | Direct Orig `cor>=.9 & com>=.9` | Harnesses Closed-Book ({j_hdr}) | Harnesses Search ({j_hdr}) | Agreement `r` / `κ(>=.5)` |"
            if dual
            else f"| Model Arm | Direct Orig ({j_hdr}) | Direct Orig `cor>=.9 & com>=.9` | Harnesses Closed-Book ({j_hdr}) | Harnesses Search ({j_hdr}) |"
        ),
        "| --- | --- | --- | --- | --- | --- |" if dual else "| --- | --- | --- | --- | --- |",
    ]
    for arm in all_arms:
        ag = agreement_by_arm.get(arm, {})
        ag_s = f"{ag.get('pearson_r')} / {ag.get('kappa_ge05')}" if ag else "—"
        row_tail = f" | {ag_s} |" if dual else " |"
        md.append(
            f"| `{arm}` | {_pair_cell(arm, '1016', 'direct_original')} | {_pair_cell(arm, '1016', 'direct_orig_high_cc')} | "
            f"{_pair_cell(arm, '1016', 'harnesses_closed_book')} | {_pair_cell(arm, '1016', 'harnesses_search')}{row_tail}"
        )
    (run_dir / "all_models_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    p.add_argument("--judges", default="glm-5.3")
    sub = p.add_subparsers(dest="cmd", required=True)
    pub = sub.add_parser("publish")
    pub.add_argument("--force", action="store_true")
    sub.add_parser("probe")
    run_p = sub.add_parser("run")
    run_p.add_argument("--poll-seconds", type=int, default=35)
    sub.add_parser("aggregate")
    args = p.parse_args()
    judges = [j.strip() for j in args.judges.split(",") if j.strip()]

    if args.cmd == "publish":
        print(json.dumps(cmd_publish(args.run_dir, force=args.force), indent=2))
    elif args.cmd == "probe":
        print(json.dumps(cmd_probe(args.run_dir, judges=judges), indent=2))
    elif args.cmd == "run":
        cmd_run(args.run_dir, judges=judges, poll_seconds=args.poll_seconds)
    elif args.cmd == "aggregate":
        s = cmd_aggregate(args.run_dir, judges=judges)
        print(
            json.dumps(
                {"coverage": s["total_coverage"], "agreement": s["overall_agreement"]}, indent=2
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
