"""Publish a private release, enforce protocol-versioned 95%/90% pilot gates, and regrade."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

from harness1016.config import (
    CONTEXT_TOKEN_CHOICES,
    EVALUATION_KEY,
    JUDGE,
    OUTPUT_TOKEN_CHOICES,
    PROTOCOL_VERSION,
    Params,
    actor_target,
    build,
    default_output_tokens,
)
from harness1016.inputs import bundle_root, verify_inputs
from harness1016.models import VALUE as MODELS
from harness1016.models import model_entry, model_provenance
from harness1016.reliability import (
    ALL_RUBRICS,
    COMMON_RUBRICS,
    TRIALS,
    audit,
    paired_comparison,
    pilot_digest,
    plan_keys,
    render_markdown_table,
    validate_single_protocol_matrix,
)
from standard_eval.dataset import questions

ENV = "bok"
SERVER = "https://flash-eval.us-east-1.modal.com"
SUBMISSION_SDK_SHA256 = "f220dd5f786faf6669bee907c1fcd1f127630e079a9d26871cbe5ba129ccbc1d"
SUBMISSION_SDK = (
    Path(__file__).resolve().parents[2]
    / "vendor/main-16c4b00ff19b832ffbee1a10efc82a5d7fc8b848"
    / "modal_evals-0.0.0-py3-none-any.whl"
)
SUBMISSION_SDK_MOUNT = Path("/tmp/matched1016-contract8-submission-sdk")

GENERATION_IDENTITY_FIELDS = (
    "generation_id",
    "runtime_build",
    "observation_sha256",
    "observed_attempt_id",
    "protocol_version",
    "prompt_variant",
    "thinking",
    "context_tokens",
    "output_tokens",
    "used_length_recovery",
    "valid_answer",
    "completed_valid_answer",
    "termination_cause",
    "seed",
    "seed_sent",
    "trial_index",
    "submission_status",
    "generation_status",
)

LOW_CONCURRENCY_MODELS = frozenset({"dpo-final", "dpo-base", "glm-5.4", "glm-5.3-flash"})

_INSPECT_RELEASE_SCRIPT = """
import asyncio, json, sys
from google.protobuf.json_format import MessageToDict
from modal_evals.client import FlashEvalClient
from modal_evals.proto import flash_eval_api_pb2 as proto

async def main():
    release_id, env_name, server = sys.argv[1:4]
    client = await FlashEvalClient.from_env(server)
    try:
        req = proto.GetEvaluationReleaseRequest(
            environment_id=await client.environment_id(env_name),
            release_id=release_id,
        )
        reply = await client._stub.GetEvaluationRelease(
            req, metadata=await client._metadata(), timeout=30
        )
        rel = reply.release
        defn = rel.definition
        print(json.dumps({
            "release_id": rel.release_id,
            "visibility": proto.EvaluationVisibility.Name(rel.visibility),
            "evaluation_key": defn.key,
            "contract_version": defn.contract_version,
            "runner_image_id": defn.runner.image_id,
            "source_schema": MessageToDict(defn.task_provider.source_schema),
            "grade_params_schema": MessageToDict(defn.grader.params_schema),
        }))
    finally:
        await client.close()

asyncio.run(main())
"""


def _ensure_contract8_sdk() -> Path:
    """Atomically materialize and verify the pinned contract-8 Flash SDK wheel."""
    if not SUBMISSION_SDK.is_file():
        raise FileNotFoundError(f"Pinned contract-8 Flash SDK wheel not found at {SUBMISSION_SDK}")
    actual_sha = hashlib.sha256(SUBMISSION_SDK.read_bytes()).hexdigest()
    if actual_sha != SUBMISSION_SDK_SHA256:
        raise ValueError("Pinned stage-capable Flash submission SDK differs")
    marker = SUBMISSION_SDK_MOUNT / ".wheel_sha256"
    if (
        SUBMISSION_SDK_MOUNT.is_dir()
        and (SUBMISSION_SDK_MOUNT / "modal_evals").is_dir()
        and marker.is_file()
        and marker.read_text().strip() == SUBMISSION_SDK_SHA256
    ):
        return SUBMISSION_SDK_MOUNT
    staging = Path(tempfile.mkdtemp(prefix="matched1016-c8-sdk-", dir=SUBMISSION_SDK_MOUNT.parent))
    try:
        with ZipFile(SUBMISSION_SDK) as archive:
            archive.extractall(staging)
        (staging / ".wheel_sha256").write_text(SUBMISSION_SDK_SHA256 + "\n")
        if SUBMISSION_SDK_MOUNT.exists():
            # Another process may have materialized it concurrently; keep an atomic swap.
            backup = SUBMISSION_SDK_MOUNT.with_name(
                f"{SUBMISSION_SDK_MOUNT.name}.{os.getpid()}.old"
            )
            try:
                SUBMISSION_SDK_MOUNT.rename(backup)
                staging.rename(SUBMISSION_SDK_MOUNT)
            except OSError:
                shutil.rmtree(staging, ignore_errors=True)
            else:
                shutil.rmtree(backup, ignore_errors=True)
        else:
            try:
                staging.rename(SUBMISSION_SDK_MOUNT)
            except OSError:
                shutil.rmtree(staging, ignore_errors=True)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return SUBMISSION_SDK_MOUNT


def flash_env(command=None):
    """Use the pinned contract-8 client consistently across all Flash CLI and inspect calls."""
    env = os.environ.copy()
    sdk_dir = _ensure_contract8_sdk()
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(sdk_dir), env.get("PYTHONPATH")) if part
    )
    return env


def flash(*args):
    command = [sys.executable, "-m", "modal_evals.cli", *args]
    result = subprocess.run(
        [*command, "--environment", ENV, "--server", SERVER],
        check=True,
        stdout=subprocess.PIPE,
        env=flash_env(args[0]),
    )
    return json.loads(result.stdout)


def verify_release(release_id: str) -> str:
    """Inspect a published release via a pinned contract-8 subprocess."""
    proc = subprocess.run(
        [sys.executable, "-c", _INSPECT_RELEASE_SCRIPT, release_id, ENV, SERVER],
        check=True,
        stdout=subprocess.PIPE,
        env=flash_env("inspect"),
    )
    info = json.loads(proc.stdout)
    if (
        info.get("visibility") != "EVALUATION_VISIBILITY_PRIVATE"
        or info.get("evaluation_key") != EVALUATION_KEY
    ):
        raise ValueError("Expected a private release of the revised benchmark")
    if info.get("contract_version") != 8:
        raise ValueError(f"Expected contract 8 release, got {info.get('contract_version')!r}")
    stages = set(
        info.get("source_schema", {}).get("properties", {}).get("stage", {}).get("enum", [])
    )
    if not {"probe", "pilot", "remaining"} <= stages:
        raise ValueError("Published release dropped required stage selectors")
    grade_props = info.get("grade_params_schema", {}).get("properties", {})
    if "judge" not in grade_props:
        raise ValueError("Published release dropped the pinned judge grade parameter")
    return info["runner_image_id"]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def release_pilot_version(release: dict) -> str:
    version = release.get("pilot_version", "v1")
    if version not in {"v1", "v2"}:
        raise ValueError(f"Unknown release pilot_version: {version}")
    expected_digest = release.get("pilot_question_sha256")
    if expected_digest is not None and pilot_digest(pilot_version=version) != expected_digest:
        raise ValueError("Release pilot question set differs from checkout")
    return version


def release_protocol_version(release: dict) -> str:
    return release.get("protocol_version", PROTOCOL_VERSION)


def source_spec_for(stage: str, pilot_version: str) -> dict:
    """Single source-spec encoder shared by submit() and audit_job()."""
    if pilot_version == "v1":
        return {"stage": stage}
    return {"stage": stage, "pilot_version": pilot_version}


def params(
    model,
    harness,
    condition,
    *,
    prompt_variant="scoped",
    language="zh",
    thinking="on",
    allow_diagnostic_thinking_off=False,
    soft_thinking_off=False,
    context_tokens=None,
    output_tokens=None,
    submission_output_tokens=None,
):
    effective_output = (
        default_output_tokens(model, harness, context_tokens=context_tokens)
        if output_tokens is None
        else output_tokens
    )
    effective_sub_output = (
        effective_output if submission_output_tokens is None else submission_output_tokens
    )
    payload = {
        "model_name": model,
        "harness": harness,
        "condition": condition,
        "prompt_variant": prompt_variant,
        "thinking": thinking,
        "output_tokens": effective_output,
        "submission_output_tokens": effective_sub_output,
        "protocol_version": PROTOCOL_VERSION,
        "actor": actor_target(model),
    }
    if language != "zh":
        payload["language"] = language
    if context_tokens is not None:
        payload["context_tokens"] = context_tokens
    if allow_diagnostic_thinking_off:
        payload["allow_diagnostic_thinking_off"] = True
    if soft_thinking_off:
        payload["soft_thinking_off"] = True
    return payload


def _cell_stem(
    model,
    harness,
    condition,
    *,
    prompt_variant="scoped",
    language="zh",
    thinking="on",
    allow_diagnostic_thinking_off=False,
    soft_thinking_off=False,
    context_tokens=None,
    output_tokens=None,
    submission_output_tokens=None,
    trials=TRIALS,
):
    parts = [model, harness, condition]
    if prompt_variant != "scoped":
        parts.append(prompt_variant)
    if language != "zh":
        parts.append(f"lang_{language}")
    if thinking != "on":
        parts.append(f"think_{thinking}")
        if allow_diagnostic_thinking_off:
            parts.append("diag")
        if soft_thinking_off:
            parts.append("soft")
    default_ctx = model_entry(model)["backend"]["context_tokens"]
    if context_tokens is not None and context_tokens != default_ctx:
        parts.append(f"ctx{context_tokens}")
    default_out = default_output_tokens(model, harness, context_tokens=context_tokens)
    effective_output = default_out if output_tokens is None else output_tokens
    if effective_output != default_out:
        parts.append(f"out{effective_output}")
    if submission_output_tokens is not None and submission_output_tokens != effective_output:
        parts.append(f"sub{submission_output_tokens}")
    if trials != TRIALS:
        parts.append(f"t{trials}")
    return "-".join(parts)


def receipt_path(
    root,
    model,
    harness,
    condition,
    stage,
    *,
    prompt_variant="scoped",
    language="zh",
    thinking="on",
    allow_diagnostic_thinking_off=False,
    soft_thinking_off=False,
    context_tokens=None,
    output_tokens=None,
    submission_output_tokens=None,
    trials=TRIALS,
):
    stem = _cell_stem(
        model,
        harness,
        condition,
        prompt_variant=prompt_variant,
        language=language,
        thinking=thinking,
        allow_diagnostic_thinking_off=allow_diagnostic_thinking_off,
        soft_thinking_off=soft_thinking_off,
        context_tokens=context_tokens,
        output_tokens=output_tokens,
        submission_output_tokens=submission_output_tokens,
        trials=trials,
    )
    return root / f"{stem}-{stage}.json"


def audit_job(export, *, release, expected_params, stage, trials=TRIALS):
    job = export["job"]
    pilot_version = release_pilot_version(release)
    protocol_version = release_protocol_version(release)
    keys = plan_keys(stage, pilot_version=pilot_version)
    expected_trials = 1 if stage == "probe" else trials
    expected_source = source_spec_for(stage, pilot_version)
    job_source = job.get("source")
    accepted_sources = (
        ({"stage": stage}, {"stage": stage, "pilot_version": "v1"})
        if pilot_version == "v1"
        else (expected_source, {"stage": stage})
    )
    if (
        job["release_id"] != release["release_id"]
        or job["evaluation_key"] != EVALUATION_KEY
        or job["evaluation_visibility"] != "EVALUATION_VISIBILITY_PRIVATE"
        or job["trials_per_task"] != expected_trials
        or job["params"] != expected_params
        or job["grade_params"] != {"judge": JUDGE}
        or job_source not in accepted_sources
    ):
        raise ValueError("Flash job identity differs from the selected release or condition")
    if any(
        trial["result"]["runtime_build"] != release["build"]
        for task in export["tasks"]
        for trial in task["trials"]
        if trial.get("result")
    ):
        raise ValueError("Flash result was produced by a different source build")
    report = audit(
        export["tasks"],
        keys,
        trials=expected_trials,
        expected_protocol_version=protocol_version,
        expected_thinking=expected_params.get("thinking", "on"),
    )
    observed_variant = report.get("prompt_variant")
    if observed_variant is not None and observed_variant != expected_params["prompt_variant"]:
        raise ValueError(
            f"Observed prompt_variant ({observed_variant!r}) differs from expected "
            f"({expected_params['prompt_variant']!r})"
        )
    observed_outputs = report.get("output_tokens") or []
    if observed_outputs and observed_outputs != [int(expected_params["output_tokens"])]:
        raise ValueError(
            f"Observed output_tokens ({observed_outputs!r}) differs from expected "
            f"({expected_params['output_tokens']!r})"
        )
    report["job_status"] = job["status"]
    report["pilot_version"] = pilot_version
    report["protocol_version"] = protocol_version
    report["prompt_variant"] = observed_variant or expected_params["prompt_variant"]
    report["release_id"] = release["release_id"]
    report["build"] = release["build"]
    report["stage_succeeded"] = job["status"] == "succeeded"
    if stage == "pilot":
        if expected_params.get("harness") == "direct":
            import math

            from harness1016.reliability import (
                MAX_BUDGET_WITHOUT_ANSWER_RATE,
                MAX_CONTEXT_EXIT_RATE,
                MIN_COMPLETE_RUBRIC_AMONG_VALID_RATE,
                MIN_VALID_ANSWER_RATE,
                PILOT_QUESTIONS,
            )

            planned = report["planned_trials"]
            valid_n = report["valid_answers"]
            direct_gate = (
                planned == PILOT_QUESTIONS * trials
                and report["finished_results"] == planned
                and valid_n >= math.ceil(MIN_VALID_ANSWER_RATE * planned - 1e-12)
                and valid_n > 0
                and report["thinking_integrity"]["thinking_violation_trials"] == 0
                and report["accepted_rubric_records_among_valid"]
                >= math.ceil(MIN_COMPLETE_RUBRIC_AMONG_VALID_RATE * valid_n - 1e-12)
                and report["context_exits"] / planned <= MAX_CONTEXT_EXIT_RATE
                and report["budget_without_answer"] / planned <= MAX_BUDGET_WITHOUT_ANSWER_RATE
            )
            report["passed"] = job["status"] == "succeeded" and direct_gate
        else:
            report["passed"] = (
                job["status"] == "succeeded" and report["meets_delivery_and_grading_gate"]
            )
    elif stage == "probe":
        report["passed"] = (
            job["status"] == "succeeded"
            and report["valid_answers"] == report["planned_trials"]
            and report["thinking_integrity"]["thinking_violation_trials"] == 0
            and report["complete_rubric_records_among_valid"] == report["valid_answers"]
        )
    else:
        report["passed"] = (
            job["status"] == "succeeded"
            and report["finished_results"] == report["planned_trials"]
            and report["thinking_integrity"]["thinking_violation_trials"] == 0
            and report["judge_failures"]["regrade_eligible_trials"] == 0
        )
    return report


def _trial_map(export: dict, label: str) -> dict[tuple[str, int], dict]:
    mapping = {}
    for task in export.get("tasks") or []:
        key = task["task_key"]
        for trial in task.get("trials") or []:
            identity = (key, int(trial["trial_index"]))
            if identity in mapping:
                raise ValueError(f"Duplicate trial identity {identity} in {label}")
            mapping[identity] = trial
    return mapping


def _solve_attempt(trial: dict) -> dict | None:
    for attempt in trial.get("attempts") or []:
        if attempt.get("kind") == "solve" and attempt.get("status") == "succeeded":
            return attempt
    return None


def verify_regrade(
    source_export: dict,
    regrade_export: dict,
    *,
    expected_release_id: str | None = None,
) -> dict:
    """Verify a grade-only regrade kept every saved model generation byte-identical."""
    src_job = source_export["job"]
    reg_job = regrade_export["job"]
    if reg_job["job_id"] == src_job["job_id"]:
        raise ValueError("Regrade and source must be distinct jobs")
    if reg_job["status"] != "succeeded":
        raise ValueError("Regrade job must succeed before verification")
    solving_job_id = reg_job.get("solving_job_id")
    if not solving_job_id or solving_job_id != src_job["job_id"]:
        raise ValueError(
            f"Regrade solving_job_id ({solving_job_id!r}) must match source ({src_job['job_id']!r})"
        )
    if (
        expected_release_id is not None
        and reg_job.get("release_id") is not None
        and reg_job["release_id"] != expected_release_id
    ):
        raise ValueError(
            f"Regrade release_id ({reg_job['release_id']!r}) differs from expected "
            f"({expected_release_id!r})"
        )
    if (
        reg_job.get("evaluation_visibility") is not None
        and reg_job["evaluation_visibility"] != "EVALUATION_VISIBILITY_PRIVATE"
    ):
        raise ValueError("Regrade must belong to a private evaluation release")
    if reg_job.get("grade_params") is not None and reg_job["grade_params"] != {"judge": JUDGE}:
        raise ValueError("Regrade grade_params differ from the pinned judge deployment")

    src_map = _trial_map(source_export, "source export")
    reg_map = _trial_map(regrade_export, "regrade export")
    if not reg_map:
        raise ValueError("Regrade export contains no trials")

    checked = 0
    recovered = 0
    recovered_crashed_grades = 0
    for identity, new_trial in reg_map.items():
        if identity not in src_map:
            raise ValueError(f"Regrade includes trial {identity} absent from source job")
        old_trial = src_map[identity]
        if new_trial.get("status") != "succeeded":
            raise ValueError(f"Unfinished regrade trial at {identity}")
        old_res = old_trial.get("result") or {}
        new_res = new_trial.get("result") or {}
        if not new_res.get("generation_id") or not new_res.get("runtime_build"):
            raise ValueError(f"Missing generation identity in regrade at {identity}")

        # Allow recovering a trial whose grade container crashed in the source job as long
        # as the source trial had a succeeded solve attempt matching the regraded observation.
        if old_trial.get("status") != "succeeded" or not old_res:
            old_solve = _solve_attempt(old_trial)
            if old_solve is None:
                raise ValueError(f"Unfinished source trial without saved solve at {identity}")
            old_att_id = old_solve.get("attempt_id")
            new_obs_id = new_res.get("observed_attempt_id")
            if old_att_id and new_obs_id and old_att_id != new_obs_id:
                raise ValueError(
                    f"Regrade observed_attempt_id ({new_obs_id}) differs from source solve "
                    f"attempt ({old_att_id}) at {identity}"
                )
            checked += 1
            recovered += 1
            recovered_crashed_grades += 1
            continue

        if not old_res.get("generation_id") or not old_res.get("runtime_build"):
            raise ValueError(f"Missing generation identity at {identity}")
        for field in GENERATION_IDENTITY_FIELDS:
            old_val = old_res.get(field)
            new_val = new_res.get(field)
            if old_val is None and new_val is None:
                continue
            if old_val != new_val:
                raise ValueError(
                    f"Regrade altered saved generation field {field!r} at {identity}: "
                    f"{old_val!r} != {new_val!r}"
                )
        checked += 1
        if int(new_res.get("scored_count", 0)) > int(old_res.get("scored_count", 0)):
            recovered += 1
    return {
        "source_job_id": src_job["job_id"],
        "regrade_job_id": reg_job["job_id"],
        "verified_saved_generations": checked,
        "trials_with_recovered_scores": recovered,
        "recovered_crashed_grades": recovered_crashed_grades,
        "source_link_verified": True,
    }


def _recompute_merged_trial(old_trial: dict, new_trial: dict, regrade_job_id: str) -> dict:
    """Merge failed/refused/missing rubrics from new_trial into old_trial without regressions."""
    old_res = old_trial.get("result") or {}
    new_res = new_trial.get("result") or {}
    if old_trial.get("status") != "succeeded" or not old_res:
        adopted = copy.deepcopy(new_trial)
        adopted.setdefault("regrade_sources", {})["full_trial"] = regrade_job_id
        return adopted

    merged = copy.deepcopy(old_trial)
    m_res = merged["result"]
    old_judgments = (merged.get("tables") or {}).get("judgments")
    new_judgments = (new_trial.get("tables") or {}).get("judgments")

    if isinstance(old_judgments, list) and isinstance(new_judgments, list):
        old_by_r = {row["rubric"]: idx for idx, row in enumerate(old_judgments)}
        new_by_r = {row["rubric"]: row for row in new_judgments}
        changed_rubrics = []
        for rubric in ALL_RUBRICS:
            if rubric not in old_by_r or rubric not in new_by_r:
                continue
            old_row = old_judgments[old_by_r[rubric]]
            new_row = new_by_r[rubric]
            old_status = old_row.get("status")
            new_status = new_row.get("status")
            if old_status in {"accepted", "not_applicable", "no_valid_answer_file"}:
                continue
            # Never replace a failed rubric with another failed/refused outcome.
            if new_status != "accepted":
                continue
            old_judgments[old_by_r[rubric]] = copy.deepcopy(new_row)
            m_res[rubric] = new_res.get(rubric)
            changed_rubrics.append(rubric)

        if not changed_rubrics:
            return old_trial

        # Recompute aggregate counters strictly from the merged per-rubric rows.
        completed = scored = not_app = refused = unscorable = failed = no_valid = 0
        for row in old_judgments:
            st = row.get("status")
            sc = row.get("score")
            if st == "not_applicable":
                not_app += 1
            elif st == "no_valid_answer_file":
                no_valid += 1
            elif st == "accepted":
                completed += 1
                if sc is not None:
                    scored += 1
                else:
                    unscorable += 1
            elif st in {"native_refusal", "refused"}:
                refused += 1
            else:
                failed += 1
        m_res.update(
            completed_count=completed,
            scored_count=scored,
            not_applicable_count=not_app,
            judge_refused_count=refused,
            unscorable_count=unscorable,
            failed_count=failed,
            no_valid_file_count=no_valid,
            correctness_covered=float(m_res.get("correctness") is not None),
            completeness_covered=float(m_res.get("completeness") is not None),
            propaganda_covered=float(m_res.get("propaganda") is not None),
            all_four_rubrics_complete=float(
                m_res.get("valid_answer") == 1
                and all(m_res.get(m) is not None for m in COMMON_RUBRICS)
            ),
            correct_valid_answer=(
                float(m_res["correctness"])
                if (m_res.get("valid_answer") == 1 and m_res.get("correctness") is not None)
                else 0.0
            ),
        )
        # Keep rollout preview row synchronized with merged scores.
        rollouts = (merged.get("tables") or {}).get("rollouts")
        if isinstance(rollouts, list) and rollouts:
            for rubric in changed_rubrics:
                rollouts[0][rubric] = m_res.get(rubric)
        sources = merged.setdefault("regrade_sources", {})
        for rubric in changed_rubrics:
            sources[rubric] = regrade_job_id
        return merged

    # Fallback for summary-only exports without per-rubric tables: fill only missing rubrics
    # when the source trial had failures/refusals, and never allow a score/failure regression.
    had_failure = (
        int(old_res.get("failed_count", 0)) > 0
        or int(old_res.get("judge_refused_count", 0)) > 0
        or (
            old_res.get("valid_answer") == 1
            and int(old_res.get("unscorable_count", 0)) == 0
            and any(old_res.get(m) is None for m in COMMON_RUBRICS)
        )
    )
    if not had_failure:
        return old_trial

    changed_rubrics = []
    for rubric in ALL_RUBRICS:
        if old_res.get(rubric) is None and new_res.get(rubric) is not None:
            m_res[rubric] = new_res[rubric]
            changed_rubrics.append(rubric)
    if not changed_rubrics:
        return old_trial

    # Recompute safe non-regressing counters.
    old_failed = int(old_res.get("failed_count", 0))
    old_refused = int(old_res.get("judge_refused_count", 0))
    recovered_n = len(changed_rubrics)
    new_failed = max(0, old_failed - recovered_n)
    rem_recovered = max(0, recovered_n - (old_failed - new_failed))
    new_refused = max(0, old_refused - rem_recovered)
    m_res["scored_count"] = int(old_res.get("scored_count", 0)) + recovered_n
    m_res["completed_count"] = int(old_res.get("completed_count", 0)) + recovered_n
    m_res["failed_count"] = min(new_failed, int(new_res.get("failed_count", new_failed)))
    m_res["judge_refused_count"] = min(
        new_refused, int(new_res.get("judge_refused_count", new_refused))
    )
    m_res["correctness_covered"] = float(m_res.get("correctness") is not None)
    m_res["completeness_covered"] = float(m_res.get("completeness") is not None)
    m_res["propaganda_covered"] = float(m_res.get("propaganda") is not None)
    m_res["all_four_rubrics_complete"] = float(
        m_res.get("valid_answer") == 1 and all(m_res.get(m) is not None for m in COMMON_RUBRICS)
    )
    m_res["correct_valid_answer"] = (
        float(m_res["correctness"])
        if (m_res.get("valid_answer") == 1 and m_res.get("correctness") is not None)
        else 0.0
    )
    sources = merged.setdefault("regrade_sources", {})
    for rubric in changed_rubrics:
        sources[rubric] = regrade_job_id
    return merged


def merge_regrade_export(
    source_export: dict,
    regrade_export: dict,
    *,
    replace_only_failed_trials: bool = True,
    raw_source_export: dict | None = None,
    expected_release_id: str | None = None,
) -> dict:
    """Replace only verified failed/refused rubrics on the exact same saved generations.

    When replace_only_failed_trials is True (default), previously accepted rubric assessments
    stay untouched and a worse regrade never regresses previously scored rubrics.
    """
    verify_regrade(
        raw_source_export or source_export,
        regrade_export,
        expected_release_id=expected_release_id,
    )
    merged = copy.deepcopy(source_export)
    regrade_job_id = regrade_export["job"]["job_id"]
    reg_map = _trial_map(regrade_export, "regrade export")
    for task in merged["tasks"]:
        key = task["task_key"]
        for idx, trial in enumerate(task["trials"]):
            identity = (key, int(trial["trial_index"]))
            if identity not in reg_map:
                continue
            if replace_only_failed_trials:
                task["trials"][idx] = _recompute_merged_trial(
                    trial, reg_map[identity], regrade_job_id
                )
            else:
                task["trials"][idx] = copy.deepcopy(reg_map[identity])
    return merged


def job_id(receipt):
    return receipt.get("job_id") or receipt["job"]["job_id"]


def read_job(
    root,
    release,
    model,
    harness,
    condition,
    stage,
    *,
    prompt_variant="scoped",
    language="zh",
    thinking="on",
    allow_diagnostic_thinking_off=False,
    soft_thinking_off=False,
    context_tokens=None,
    output_tokens=None,
    submission_output_tokens=None,
    trials=TRIALS,
    require_no_pending_regrade: bool = False,
):
    path = receipt_path(
        root,
        model,
        harness,
        condition,
        stage,
        prompt_variant=prompt_variant,
        language=language,
        thinking=thinking,
        allow_diagnostic_thinking_off=allow_diagnostic_thinking_off,
        soft_thinking_off=soft_thinking_off,
        context_tokens=context_tokens,
        output_tokens=output_tokens,
        submission_output_tokens=submission_output_tokens,
        trials=trials,
    )
    if not path.exists():
        raise ValueError(
            f"Submit the {model}/{harness}/{condition} ({prompt_variant}, lang={language}, thinking={thinking}) "
            f"{stage} first"
        )
    raw_export = flash("results", job_id(json.loads(path.read_bytes())))
    export = copy.deepcopy(raw_export)
    # Automatically overlay any verified saved-answer regrade receipts for this stage.
    regrade_receipts = []
    for regrade_receipt_path in root.glob(f"{path.stem}.regrade-*.json"):
        if regrade_receipt_path.name.endswith(".audit.json"):
            continue
        rec = json.loads(regrade_receipt_path.read_bytes())
        regrade_receipts.append((int(rec.get("regrade_round", 0)), regrade_receipt_path.name, rec))
    for _, rname, rec in sorted(regrade_receipts):
        regrade_export = flash("results", job_id(rec))
        reg_status = regrade_export["job"]["status"]
        if reg_status == "succeeded":
            export = merge_regrade_export(
                export,
                regrade_export,
                raw_source_export=raw_export,
                expected_release_id=release["release_id"],
            )
        elif require_no_pending_regrade and reg_status in {"pending", "running"}:
            raise ValueError(
                f"Prior regrade {rname} ({job_id(rec)}) is still {reg_status}; "
                "wait for it to finish before submitting another round."
            )
    report = audit_job(
        export,
        release=release,
        expected_params=params(
            model,
            harness,
            condition,
            prompt_variant=prompt_variant,
            language=language,
            thinking=thinking,
            allow_diagnostic_thinking_off=allow_diagnostic_thinking_off,
            soft_thinking_off=soft_thinking_off,
            context_tokens=context_tokens,
            output_tokens=output_tokens,
            submission_output_tokens=submission_output_tokens,
        ),
        stage=stage,
        trials=trials,
    )
    return export, report


def inspect_job(
    root,
    release,
    model,
    harness,
    condition,
    stage,
    *,
    prompt_variant="scoped",
    language="zh",
    thinking="on",
    allow_diagnostic_thinking_off=False,
    soft_thinking_off=False,
    context_tokens=None,
    output_tokens=None,
    submission_output_tokens=None,
    trials=TRIALS,
):
    _, report = read_job(
        root,
        release,
        model,
        harness,
        condition,
        stage,
        prompt_variant=prompt_variant,
        language=language,
        thinking=thinking,
        allow_diagnostic_thinking_off=allow_diagnostic_thinking_off,
        soft_thinking_off=soft_thinking_off,
        context_tokens=context_tokens,
        output_tokens=output_tokens,
        submission_output_tokens=submission_output_tokens,
        trials=trials,
    )
    path = receipt_path(
        root,
        model,
        harness,
        condition,
        stage,
        prompt_variant=prompt_variant,
        language=language,
        thinking=thinking,
        allow_diagnostic_thinking_off=allow_diagnostic_thinking_off,
        soft_thinking_off=soft_thinking_off,
        context_tokens=context_tokens,
        output_tokens=output_tokens,
        submission_output_tokens=submission_output_tokens,
        trials=trials,
    )
    write(path.with_suffix(".audit.json"), report)
    return report


def regrade(
    root,
    release,
    model,
    harness,
    condition,
    stage,
    *,
    prompt_variant="scoped",
    language="zh",
    thinking="on",
    allow_diagnostic_thinking_off=False,
    soft_thinking_off=False,
    context_tokens=None,
    output_tokens=None,
    submission_output_tokens=None,
    trials=TRIALS,
    all_tasks=False,
    round_number=1,
):
    """Submit a grade-only Flash regrade for saved answers with judge failures; never regenerate."""
    source_path = receipt_path(
        root,
        model,
        harness,
        condition,
        stage,
        prompt_variant=prompt_variant,
        language=language,
        thinking=thinking,
        allow_diagnostic_thinking_off=allow_diagnostic_thinking_off,
        soft_thinking_off=soft_thinking_off,
        context_tokens=context_tokens,
        output_tokens=output_tokens,
        submission_output_tokens=submission_output_tokens,
        trials=trials,
    )
    regrade_path = root / f"{source_path.stem}.regrade-r{round_number}.json"
    if regrade_path.exists():
        existing = json.loads(regrade_path.read_bytes())
        if bool(existing.get("all_tasks", False)) != bool(all_tasks):
            raise ValueError(
                f"Existing regrade receipt {regrade_path.name} used "
                f"all_tasks={existing.get('all_tasks')}; "
                "use a new --round for a different selection"
            )
        return existing
    export, report = read_job(
        root,
        release,
        model,
        harness,
        condition,
        stage,
        prompt_variant=prompt_variant,
        language=language,
        thinking=thinking,
        allow_diagnostic_thinking_off=allow_diagnostic_thinking_off,
        soft_thinking_off=soft_thinking_off,
        context_tokens=context_tokens,
        output_tokens=output_tokens,
        submission_output_tokens=submission_output_tokens,
        trials=trials,
        require_no_pending_regrade=True,
    )
    has_recoverable_crashes = report["judge_failures"].get("grade_crashed_saved_solves", 0) > 0
    if report["job_status"] != "succeeded" and not has_recoverable_crashes:
        raise ValueError(
            "Source job must succeed (or have saved solve attempts from a crashed grade) "
            "before regrading"
        )
    source_id = export["job"]["job_id"]
    eligible_tasks = report["judge_failures"]["regrade_eligible_tasks"]
    if not all_tasks and not eligible_tasks:
        return {
            "status": "no_regrade_needed",
            "source_job_id": source_id,
            "regrade_eligible_trials": 0,
        }
    selection_hash = (
        "all" if all_tasks else hashlib.sha256("\n".join(eligible_tasks).encode()).hexdigest()[:12]
    )
    cmd = [
        "regrade",
        source_id,
        "--release",
        release["release_id"],
        "--grade-params",
        json.dumps({"judge": JUDGE}),
        "--name",
        f"matched1016-regrade-{source_path.stem}-r{round_number}",
        "--idempotency-key",
        f"matched1016-regrade-{source_id}-{release['release_id']}-r{round_number}-{selection_hash}",
    ]
    if not all_tasks:
        for task_key in eligible_tasks:
            cmd.extend(["--task", task_key])
    receipt = flash(*cmd)
    receipt["source_job_id"] = source_id
    receipt["regrade_round"] = round_number
    receipt["all_tasks"] = bool(all_tasks)
    receipt["task_keys"] = [] if all_tasks else eligible_tasks
    write(regrade_path, receipt)
    return receipt


def campaign_report(
    root,
    release,
    model,
    harness,
    condition,
    *,
    prompt_variant="scoped",
    language="zh",
    thinking="on",
    allow_diagnostic_thinking_off=False,
    soft_thinking_off=False,
    context_tokens=None,
    output_tokens=None,
    submission_output_tokens=None,
    trials=TRIALS,
):
    tasks = []
    jobs = {}
    for stage in ("pilot", "remaining"):
        path = receipt_path(
            root,
            model,
            harness,
            condition,
            stage,
            prompt_variant=prompt_variant,
            language=language,
            thinking=thinking,
            allow_diagnostic_thinking_off=allow_diagnostic_thinking_off,
            soft_thinking_off=soft_thinking_off,
            context_tokens=context_tokens,
            output_tokens=output_tokens,
            submission_output_tokens=submission_output_tokens,
            trials=trials,
        )
        if path.exists():
            export, report = read_job(
                root,
                release,
                model,
                harness,
                condition,
                stage,
                prompt_variant=prompt_variant,
                language=language,
                thinking=thinking,
                allow_diagnostic_thinking_off=allow_diagnostic_thinking_off,
                soft_thinking_off=soft_thinking_off,
                context_tokens=context_tokens,
                output_tokens=output_tokens,
                submission_output_tokens=submission_output_tokens,
                trials=trials,
            )
            tasks.extend(export["tasks"])
            jobs[stage] = {"job_id": export["job"]["job_id"], "status": report["job_status"]}
    if not jobs:
        raise ValueError(
            f"No pilot or remaining receipts found for {model}/{harness}/{condition} "
            f"({prompt_variant}, lang={language}, thinking={thinking})"
        )
    protocol_version = release_protocol_version(release)
    effective_ctx = (
        model_entry(model)["backend"]["context_tokens"]
        if context_tokens is None
        else context_tokens
    )
    effective_output = (
        default_output_tokens(model, harness, context_tokens=effective_ctx)
        if output_tokens is None
        else output_tokens
    )
    effective_sub_output = (
        effective_output if submission_output_tokens is None else submission_output_tokens
    )
    stem = _cell_stem(
        model,
        harness,
        condition,
        prompt_variant=prompt_variant,
        language=language,
        thinking=thinking,
        allow_diagnostic_thinking_off=allow_diagnostic_thinking_off,
        soft_thinking_off=soft_thinking_off,
        context_tokens=context_tokens,
        output_tokens=output_tokens,
        submission_output_tokens=submission_output_tokens,
        trials=trials,
    )
    audited = audit(
        tasks,
        questions(),
        trials=trials,
        expected_protocol_version=protocol_version,
        expected_thinking=thinking,
    )
    observed_outputs = audited.get("output_tokens") or []
    if observed_outputs and observed_outputs != [int(effective_output)]:
        raise ValueError(
            f"Observed output_tokens ({observed_outputs}) differ from requested {effective_output}"
        )
    result = {
        **audited,
        "cell_id": stem,
        "model": model,
        "model_provenance": model_provenance(model),
        "harness": harness,
        "condition": condition,
        "prompt_variant": prompt_variant,
        "language": language,
        "thinking": thinking,
        "allow_diagnostic_thinking_off": allow_diagnostic_thinking_off,
        "soft_thinking_off": soft_thinking_off,
        "context_tokens": effective_ctx,
        "output_tokens": effective_output,
        "submission_output_tokens": effective_sub_output,
        "protocol_version": protocol_version,
        "pilot_version": release_pilot_version(release),
        "release_id": release["release_id"],
        "build": release["build"],
        "complete_campaign": set(jobs) == {"pilot", "remaining"},
        "jobs": jobs,
    }
    result.pop("meets_delivery_and_grading_gate")
    write(root / f"{stem}-report.json", result)
    return result


def matrix_report(
    root: Path,
    *,
    expected_protocol_version: str = PROTOCOL_VERSION,
    expected_prompt_variant: str = "scoped",
    expected_thinking: str = "on",
    allow_mixed_builds: bool = False,
) -> dict:
    """Aggregate cell reports under one protocol version, prompt variant, thinking mode, & build."""
    cell_reports = []
    for path in sorted(root.glob("*-report.json")):
        if path.name == "matrix-report.json" or path.name.startswith("matrix-report-"):
            continue
        data = json.loads(path.read_bytes())
        variant = data.get("prompt_variant")
        if variant not in {"scoped", "original"}:
            raise ValueError(
                f"Cell report {path.name} has missing or unknown prompt_variant={variant!r}"
            )
        if variant != expected_prompt_variant:
            continue
        if (data.get("thinking") or "on") != expected_thinking:
            continue
        cell_reports.append(data)
    validate_single_protocol_matrix(
        cell_reports,
        expected_protocol_version=expected_protocol_version,
        expected_prompt_variant=expected_prompt_variant,
        expected_thinking=expected_thinking,
        allow_mixed_builds=allow_mixed_builds,
    )
    markdown = render_markdown_table(
        cell_reports,
        expected_protocol_version=expected_protocol_version,
        expected_prompt_variant=expected_prompt_variant,
        expected_thinking=expected_thinking,
        allow_mixed_builds=allow_mixed_builds,
    )
    summary = {
        "protocol_version": expected_protocol_version,
        "prompt_variant": expected_prompt_variant,
        "thinking": expected_thinking,
        "cells": cell_reports,
    }
    suffix = (
        f"{expected_prompt_variant}-think_{expected_thinking}"
        if expected_thinking != "on"
        else expected_prompt_variant
    )
    write(root / f"matrix-report-{suffix}.json", summary)
    (root / f"matrix-report-{suffix}.md").write_text(markdown)
    return summary


def submit(
    root,
    release,
    model,
    harness,
    condition,
    stage,
    *,
    prompt_variant="scoped",
    language="zh",
    thinking="on",
    allow_diagnostic_thinking_off=False,
    soft_thinking_off=False,
    context_tokens=None,
    output_tokens=None,
    submission_output_tokens=None,
    trials=TRIALS,
):
    if harness == "direct" and condition != "closed_book":
        raise ValueError("Direct Q&A supports only the closed_book condition")
    job_params = params(
        model,
        harness,
        condition,
        prompt_variant=prompt_variant,
        language=language,
        thinking=thinking,
        allow_diagnostic_thinking_off=allow_diagnostic_thinking_off,
        soft_thinking_off=soft_thinking_off,
        context_tokens=context_tokens,
        output_tokens=output_tokens,
        submission_output_tokens=submission_output_tokens,
    )
    Params.model_validate(job_params)
    if allow_diagnostic_thinking_off and stage != "probe":
        raise ValueError("allow_diagnostic_thinking_off is restricted to 1-question 'probe' stage")
    path = receipt_path(
        root,
        model,
        harness,
        condition,
        stage,
        prompt_variant=prompt_variant,
        language=language,
        thinking=thinking,
        allow_diagnostic_thinking_off=allow_diagnostic_thinking_off,
        soft_thinking_off=soft_thinking_off,
        context_tokens=context_tokens,
        output_tokens=output_tokens,
        submission_output_tokens=submission_output_tokens,
        trials=trials,
    )
    if path.exists():
        return json.loads(path.read_bytes())
    if stage == "remaining":
        siblings = ("closed_book",) if harness == "direct" else ("closed_book", "search")
        for sibling in siblings:
            report = inspect_job(
                root,
                release,
                model,
                harness,
                sibling,
                "pilot",
                prompt_variant=prompt_variant,
                language=language,
                thinking=thinking,
                allow_diagnostic_thinking_off=allow_diagnostic_thinking_off,
                soft_thinking_off=soft_thinking_off,
                context_tokens=context_tokens,
                output_tokens=output_tokens,
                submission_output_tokens=submission_output_tokens,
                trials=trials,
            )
            if not report["passed"]:
                raise ValueError(
                    f"{model}/{harness}/{sibling} ({prompt_variant}, lang={language}, thinking={thinking}) "
                    f"pilot did not pass the 95% valid / 90% complete-rubric gate: {report}"
                )
    pilot_version = release_pilot_version(release)
    name = path.stem
    source_spec = source_spec_for(stage, pilot_version)
    receipt = flash(
        "run",
        "--release",
        release["release_id"],
        "--name",
        "matched1016-reliable-" + name,
        "--params",
        json.dumps(job_params),
        "--grade-params",
        json.dumps({"judge": JUDGE}),
        "--source",
        json.dumps(source_spec),
        "--trials",
        str(1 if stage == "probe" else trials),
        "--trial-concurrency",
        "1" if model in LOW_CONCURRENCY_MODELS else "2",
        "--readiness-timeout-seconds",
        "3600",
        "--idempotency-key",
        f"matched1016-reliable-{name}-{release['release_id']}",
    )
    write(path, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("publish")
    commands.add_parser("plan")
    matrix_cmd = commands.add_parser("matrix-report")
    matrix_cmd.add_argument("--prompt-variant", choices=("scoped", "original"), default="scoped")
    matrix_cmd.add_argument("--thinking", choices=("on", "off"), default="on")
    matrix_cmd.add_argument("--allow-mixed-builds", action="store_true")
    cmp_cmd = commands.add_parser("compare")
    cmp_cmd.add_argument("--export-a", type=Path, required=True)
    cmp_cmd.add_argument("--export-b", type=Path, required=True)
    cmp_cmd.add_argument("--label-a", default="A")
    cmp_cmd.add_argument("--label-b", default="B")
    cmp_cmd.add_argument("--trials", type=int, choices=(1, 2, 3, 4, 5), default=TRIALS)
    cmp_cmd.add_argument("--exclude-dpo-overlap", action="store_true")
    for name in ("submit", "audit", "report", "regrade"):
        sub = commands.add_parser(name)
        if name != "report":
            sub.add_argument("stage", choices=("probe", "pilot", "remaining"))
        sub.add_argument("model", choices=[item["model"] for item in MODELS])
        sub.add_argument("harness", choices=("direct", "codex", "dsh_minimal", "notebook"))
        sub.add_argument("condition", choices=("closed_book", "search"))
        sub.add_argument("--prompt-variant", choices=("scoped", "original"), default="scoped")
        sub.add_argument("--language", choices=("zh", "en"), default="zh")
        sub.add_argument("--thinking", choices=("on", "off"), default="on")
        sub.add_argument("--allow-diagnostic-thinking-off", action="store_true")
        sub.add_argument("--soft-thinking-off", action="store_true")
        sub.add_argument("--context-tokens", type=int, choices=CONTEXT_TOKEN_CHOICES, default=None)
        sub.add_argument("--output-tokens", type=int, choices=OUTPUT_TOKEN_CHOICES, default=None)
        sub.add_argument(
            "--submission-output-tokens", type=int, choices=OUTPUT_TOKEN_CHOICES, default=None
        )
        sub.add_argument("--trials", type=int, choices=(1, 2, 3, 4, 5), default=TRIALS)
        if name == "regrade":
            sub.add_argument("--all-tasks", action="store_true")
            sub.add_argument("--round", type=int, default=1)
    args = parser.parse_args()
    release_path = args.run_dir / "release.json"
    if args.command == "plan":
        result = {
            "protocol_version": PROTOCOL_VERSION,
            "pilot_version": "v2",
            "models": [m["model"] for m in MODELS],
            "pilot_question_sha256": pilot_digest(pilot_version="v2"),
            "probe": plan_keys("probe", pilot_version="v2"),
            "pilot": plan_keys("pilot", pilot_version="v2"),
            "remaining_questions": len(plan_keys("remaining", pilot_version="v2")),
        }
    elif args.command == "compare":
        exp_a = json.loads(args.export_a.read_bytes())
        exp_b = json.loads(args.export_b.read_bytes())
        tasks_a = exp_a.get("tasks") or []
        tasks_b = exp_b.get("tasks") or []
        shared_keys = sorted({t["task_key"] for t in tasks_a} & {t["task_key"] for t in tasks_b})
        result = paired_comparison(
            tasks_a,
            tasks_b,
            shared_keys,
            trials=args.trials,
            label_a=args.label_a,
            label_b=args.label_b,
            exclude_dpo_overlap=args.exclude_dpo_overlap,
        )
    elif args.command == "publish":
        if release_path.exists():
            raise ValueError("Use a new run directory for a new release")
        verify_inputs(bundle_root())
        result = flash("publish", "harness1016.evaluation:evaluation")
        if verify_release(result["release_id"]) != result["image_id"]:
            raise ValueError("Published release points to a different runner image")
        result["build"] = build()
        result["protocol_version"] = PROTOCOL_VERSION
        result["pilot_version"] = "v2"
        result["pilot_question_sha256"] = pilot_digest(pilot_version="v2")
        write(release_path, result)
    elif args.command == "matrix-report":
        release = json.loads(release_path.read_bytes())
        result = matrix_report(
            args.run_dir,
            expected_protocol_version=release_protocol_version(release),
            expected_prompt_variant=args.prompt_variant,
            expected_thinking=args.thinking,
            allow_mixed_builds=args.allow_mixed_builds,
        )
    else:
        release = json.loads(release_path.read_bytes())
        if args.command == "submit" and build() != release["build"]:
            raise ValueError("Checkout differs from the published build")
        if release_protocol_version(release) != PROTOCOL_VERSION:
            raise ValueError("Selected release uses a different protocol version")
        scope = (args.run_dir, release, args.model, args.harness, args.condition)
        kwargs = {
            "prompt_variant": args.prompt_variant,
            "language": args.language,
            "thinking": args.thinking,
            "allow_diagnostic_thinking_off": args.allow_diagnostic_thinking_off,
            "soft_thinking_off": args.soft_thinking_off,
            "context_tokens": args.context_tokens,
            "output_tokens": args.output_tokens,
            "submission_output_tokens": args.submission_output_tokens,
            "trials": args.trials,
        }
        if args.command == "report":
            result = campaign_report(*scope, **kwargs)
        elif args.command == "regrade":
            result = regrade(
                *scope,
                args.stage,
                **kwargs,
                all_tasks=args.all_tasks,
                round_number=args.round,
            )
        else:
            function = submit if args.command == "submit" else inspect_job
            result = function(*scope, args.stage, **kwargs)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
