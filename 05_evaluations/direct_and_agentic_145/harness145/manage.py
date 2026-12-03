"""Publish a private release, enforce protocol-versioned 95%/90% pilot gates, and regrade."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

from harness145.config import (
    CONTEXT_TOKEN_CHOICES,
    DATASET_CANONICAL_SHA256,
    DATASET_FILE_SHA256,
    EVALUATION_KEY,
    JUDGE,
    JUDGE_POLICY_SHA256,
    JUDGE_RELEASE_ID,
    OUTPUT_TOKEN_CHOICES,
    PROTOCOL_VERSION,
    Params,
    actor_target,
    build,
    default_output_tokens,
)
from harness145.images import (
    CODEX_BIN_DIR,
    CODEX_BINARIES,
    CONTRACT8_WHEEL,
    PAIRED_ROOT,
    actor_image_manifest,
    ensure_actor_images,
)
from harness145.models import VALUE as MODELS
from harness145.models import model_entry, model_provenance
from harness145.reliability import (
    ALL_RUBRICS,
    TRIALS,
    audit,
    paired_comparison,
    pilot_digest,
    plan_keys,
    render_markdown_table,
    validate_single_protocol_matrix,
)
from harness145.safe_evidence import safe_evidence_sha256
from harness145.workspace import question_keys, verify_dataset_file

ENV = "bok"
SERVER = "https://flash-eval.us-east-1.modal.com"
SUBMISSION_SDK_SHA256 = "f220dd5f786faf6669bee907c1fcd1f127630e079a9d26871cbe5ba129ccbc1d"
SUBMISSION_SDK = CONTRACT8_WHEEL
SUBMISSION_SDK_MOUNT = Path("/tmp/matched145-contract8-submission-sdk")

GENERATION_IDENTITY_FIELDS = (
    "generation_id",
    "episode_sha256",
    "runtime_build",
    "protocol_version",
    "prompt_variant",
    "thinking",
    "context_tokens",
    "archive_document_count",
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


def ensure_contract8_sdk() -> Path | None:
    """Verify and unpack the pinned contract-8 Flash SDK wheel atomically."""
    if not SUBMISSION_SDK.is_file():
        return None
    actual = hashlib.sha256(SUBMISSION_SDK.read_bytes()).hexdigest()
    if actual != SUBMISSION_SDK_SHA256:
        raise ValueError(
            "Pinned stage-capable Flash submission SDK differs: "
            f"{actual} != {SUBMISSION_SDK_SHA256}"
        )
    marker = SUBMISSION_SDK_MOUNT / ".sha256"
    if not (
        marker.is_file() and marker.read_text(encoding="utf-8").strip() == SUBMISSION_SDK_SHA256
    ):
        SUBMISSION_SDK_MOUNT.mkdir(parents=True, exist_ok=True)
        with ZipFile(SUBMISSION_SDK) as archive:
            archive.extractall(SUBMISSION_SDK_MOUNT)
        tmp = marker.with_suffix(".tmp")
        tmp.write_text(SUBMISSION_SDK_SHA256 + "\n", encoding="utf-8")
        tmp.replace(marker)
    return SUBMISSION_SDK_MOUNT


def flash_env(_command: str = "") -> dict[str, str]:
    """Use the pinned contract-8 client and sealed paired-benchmarks canonical packages."""
    env = os.environ.copy()
    parts = []
    sdk_dir = ensure_contract8_sdk()
    if sdk_dir is not None:
        parts.append(str(sdk_dir))
    parts.append(str(PAIRED_ROOT))
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def flash(*args: str) -> dict:
    command = [sys.executable, "-m", "modal_evals.cli", *args]
    result = subprocess.run(
        [*command, "--environment", ENV, "--server", SERVER],
        check=True,
        stdout=subprocess.PIPE,
        env=flash_env(args[0] if args else ""),
        cwd=str(PAIRED_ROOT),
    )
    return json.loads(result.stdout)


def verify_release(release_id: str) -> dict:
    """Verify the published contract-8 release in a clean subprocess using the unpacked SDK."""
    script = (
        "import asyncio, json, sys\n"
        "from google.protobuf.json_format import MessageToDict\n"
        "from modal_evals.client import FlashEvalClient\n"
        "from modal_evals.proto import flash_eval_api_pb2 as proto\n"
        "async def check(env_name, server_url, expected_key, rid):\n"
        "    client = await FlashEvalClient.from_env(server_url)\n"
        "    try:\n"
        "        req = proto.GetEvaluationReleaseRequest(\n"
        "            environment_id=await client.environment_id(env_name), release_id=rid\n"
        "        )\n"
        "        rep = await client._stub.GetEvaluationRelease(\n"
        "            req, metadata=await client._metadata(), timeout=30\n"
        "        )\n"
        "        rel = rep.release\n"
        "        if rel.visibility != proto.EVALUATION_VISIBILITY_PRIVATE:\n"
        "            raise ValueError('Expected a private release')\n"
        "        if rel.definition.key != expected_key:\n"
        "            raise ValueError('Unexpected evaluation key on published release')\n"
        "        schema = MessageToDict(rel.definition.task_provider.source_schema)\n"
        "        stages = set(schema.get('properties', {}).get('stage', {}).get('enum', []))\n"
        "        if not {'probe', 'pilot', 'remaining'} <= stages:\n"
        "            raise ValueError('Published release dropped stage selectors')\n"
        "        grade_schema = MessageToDict(rel.definition.grader.params_schema)\n"
        "        if 'judge' not in grade_schema.get('properties', {}):\n"
        "            raise ValueError('Published release lacks grader judge parameter')\n"
        "        print(json.dumps({\n"
        "            'image_id': rel.definition.runner.image_id,\n"
        "            'stages': sorted(stages),\n"
        "            'has_grader': True,\n"
        "        }))\n"
        "    finally:\n"
        "        await client.close()\n"
        "asyncio.run(check(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, ENV, SERVER, EVALUATION_KEY, release_id],
        check=True,
        capture_output=True,
        text=True,
        env=flash_env("verify"),
        cwd=str(PAIRED_ROOT),
    )
    return json.loads(proc.stdout)


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def release_pilot_version(release: dict) -> str:
    version = release.get("pilot_version", "v1")
    if version != "v1":
        raise ValueError(f"Unknown release pilot_version: {version}")
    expected_digest = release.get("pilot_question_sha256")
    if expected_digest is not None and pilot_digest(pilot_version=version) != expected_digest:
        raise ValueError("Release pilot question set differs from checkout")
    return version


def release_protocol_version(release: dict) -> str:
    return release.get("protocol_version", PROTOCOL_VERSION)


def params(
    model: str,
    harness: str,
    condition: str,
    *,
    prompt_variant: str = "scoped",
    language: str = "en",
    thinking: str = "on",
    allow_diagnostic_thinking_off: bool = False,
    soft_thinking_off: bool = False,
    context_tokens: int | None = None,
    output_tokens: int | None = None,
    submission_output_tokens: int | None = None,
) -> dict:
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
        "dataset_sha256": DATASET_CANONICAL_SHA256,
        "dataset_file_sha256": DATASET_FILE_SHA256,
        "judge_policy_sha256": JUDGE_POLICY_SHA256,
        "actor": actor_target(model),
    }
    if language != "en":
        payload["language"] = language
    if context_tokens is not None:
        payload["context_tokens"] = context_tokens
    if allow_diagnostic_thinking_off:
        payload["allow_diagnostic_thinking_off"] = True
    if soft_thinking_off:
        payload["soft_thinking_off"] = True
    return payload


def _cell_stem(
    model: str,
    harness: str,
    condition: str,
    *,
    prompt_variant: str = "scoped",
    language: str = "en",
    thinking: str = "on",
    allow_diagnostic_thinking_off: bool = False,
    soft_thinking_off: bool = False,
    context_tokens: int | None = None,
    output_tokens: int | None = None,
    submission_output_tokens: int | None = None,
    trials: int = TRIALS,
) -> str:
    parts = [model, harness, condition]
    if prompt_variant != "scoped":
        parts.append(prompt_variant)
    if language != "en":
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
    root: Path,
    model: str,
    harness: str,
    condition: str,
    stage: str,
    *,
    prompt_variant: str = "scoped",
    language: str = "en",
    thinking: str = "on",
    allow_diagnostic_thinking_off: bool = False,
    soft_thinking_off: bool = False,
    context_tokens: int | None = None,
    output_tokens: int | None = None,
    submission_output_tokens: int | None = None,
    trials: int = TRIALS,
) -> Path:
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


def audit_job(
    export: dict,
    *,
    release: dict,
    expected_params: dict,
    stage: str,
    trials: int = TRIALS,
) -> dict:
    job = export["job"]
    pilot_version = release_pilot_version(release)
    protocol_version = release_protocol_version(release)
    keys = plan_keys(stage, pilot_version=pilot_version)
    expected_trials = 1 if stage == "probe" else trials
    expected_source = {"stage": stage, "pilot_version": pilot_version}
    job_source = job.get("source")
    source_ok = job_source in ({"stage": stage}, expected_source)
    if (
        job["release_id"] != release["release_id"]
        or job["evaluation_key"] != EVALUATION_KEY
        or job["evaluation_visibility"] != "EVALUATION_VISIBILITY_PRIVATE"
        or job["trials_per_task"] != expected_trials
        or job["params"] != expected_params
        or job["grade_params"] != {"judge": JUDGE}
        or not source_ok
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
        expected_prompt_variant=expected_params["prompt_variant"],
        expected_condition=expected_params["condition"],
        expected_thinking=expected_params.get("thinking", "on"),
    )
    report["job_status"] = job["status"]
    report["pilot_version"] = pilot_version
    report["protocol_version"] = protocol_version
    report["condition"] = expected_params["condition"]
    report["release_id"] = release["release_id"]
    report["build"] = release["build"]
    if stage == "pilot":
        if expected_params.get("harness") == "direct":
            import math

            from harness145.reliability import (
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
                and report["missing_answer_failures"]["context"] / planned <= MAX_CONTEXT_EXIT_RATE
                and report["budget_without_answer"] / planned <= MAX_BUDGET_WITHOUT_ANSWER_RATE
            )
            report["passed"] = job["status"] == "succeeded" and direct_gate
        else:
            report["passed"] = (
                job["status"] == "succeeded" and report["meets_delivery_and_grading_gate"]
            )
    else:
        report["passed"] = (
            job["status"] == "succeeded"
            and report["valid_answers"] == report["planned_trials"]
            and report["thinking_integrity"]["thinking_violation_trials"] == 0
            and report["complete_rubric_records_among_valid"] == report["valid_answers"]
        )
    return report


def _rollout_response(trial: dict) -> str | None:
    rollouts = (trial.get("tables") or {}).get("rollouts") or (trial.get("result") or {}).get(
        "rollouts"
    )
    if isinstance(rollouts, list) and rollouts and isinstance(rollouts[0], dict):
        return rollouts[0].get("response")
    return None


def verify_regrade(
    source_export: dict,
    regrade_export: dict,
    *,
    expected_release_id: str | None = None,
    expected_grade_params: dict | None = None,
) -> dict:
    """Verify a grade-only regrade kept every saved model generation byte-identical."""
    src_job = source_export["job"]
    reg_job = regrade_export["job"]
    if reg_job["job_id"] == src_job["job_id"]:
        raise ValueError("Regrade and source must be distinct jobs")
    if src_job["status"] != "succeeded" or reg_job["status"] != "succeeded":
        raise ValueError("Both source and regrade jobs must succeed before verification")
    solving_job_id = reg_job.get("solving_job_id")
    if not solving_job_id or solving_job_id != src_job["job_id"]:
        raise ValueError(
            f"Regrade solving_job_id ({solving_job_id!r}) must match source ({src_job['job_id']!r})"
        )
    if (
        src_job.get("evaluation_key")
        and reg_job.get("evaluation_key")
        and reg_job["evaluation_key"] != src_job["evaluation_key"]
    ):
        raise ValueError("Regrade evaluation_key differs from source job")
    if expected_release_id is not None and reg_job.get("release_id") != expected_release_id:
        raise ValueError(
            f"Regrade release_id ({reg_job.get('release_id')!r}) differs from "
            f"expected ({expected_release_id!r})"
        )
    target_grade_params = (
        {"judge": JUDGE} if expected_grade_params is None else expected_grade_params
    )
    if (
        reg_job.get("grade_params") is not None
        and reg_job.get("grade_params") != target_grade_params
    ):
        raise ValueError("Regrade grade_params differs from the pinned judge deployment")
    if expected_grade_params is not None and reg_job.get("grade_params") != expected_grade_params:
        raise ValueError("Regrade missing expected grade_params")

    src_map = {
        (task["task_key"], trial["trial_index"]): trial
        for task in source_export["tasks"]
        for trial in task["trials"]
    }
    reg_map = {
        (task["task_key"], trial["trial_index"]): trial
        for task in regrade_export["tasks"]
        for trial in task["trials"]
    }
    if not reg_map:
        raise ValueError("Regrade export contains no trials")
    checked = 0
    recovered = 0
    for identity, new_trial in reg_map.items():
        if identity not in src_map:
            raise ValueError(f"Regrade includes trial {identity} absent from source job")
        old_trial = src_map[identity]
        if old_trial.get("status") != "succeeded" or new_trial.get("status") != "succeeded":
            raise ValueError(f"Unfinished trial at {identity}")
        old_res = old_trial.get("result") or {}
        new_res = new_trial.get("result") or {}
        if (
            not old_res.get("generation_id")
            or not old_res.get("episode_sha256")
            or not old_res.get("runtime_build")
        ):
            raise ValueError(f"Missing generation or episode digest at {identity}")
        for field in GENERATION_IDENTITY_FIELDS:
            if old_res.get(field) != new_res.get(field):
                raise ValueError(
                    f"Regrade altered saved generation field {field!r} at {identity}: "
                    f"{old_res.get(field)!r} != {new_res.get(field)!r}"
                )
        old_resp = _rollout_response(old_trial)
        new_resp = _rollout_response(new_trial)
        if old_resp is not None and new_resp is not None and old_resp != new_resp:
            raise ValueError(f"Regrade rollout response text changed at {identity}")
        checked += 1
        if new_res.get("scored_count", 0) > old_res.get("scored_count", 0):
            recovered += 1
    return {
        "source_job_id": src_job["job_id"],
        "regrade_job_id": reg_job["job_id"],
        "verified_saved_generations": checked,
        "trials_with_recovered_scores": recovered,
        "source_link_verified": True,
    }


def merge_regrade_export(
    source_export: dict,
    regrade_export: dict,
    *,
    replace_only_failed_trials: bool = True,
    expected_release_id: str | None = None,
    expected_grade_params: dict | None = None,
) -> dict:
    """Replace failed trials only when regrade strictly preserves or improves scored coverage."""
    verify_regrade(
        source_export,
        regrade_export,
        expected_release_id=expected_release_id,
        expected_grade_params=expected_grade_params,
    )
    merged = copy.deepcopy(source_export)
    reg_map = {
        (task["task_key"], trial["trial_index"]): copy.deepcopy(trial)
        for task in regrade_export["tasks"]
        for trial in task["trials"]
    }
    for task in merged["tasks"]:
        key = task["task_key"]
        for idx, trial in enumerate(task["trials"]):
            identity = (key, trial["trial_index"])
            if identity not in reg_map:
                continue
            old_res = trial.get("result") or {}
            new_trial = reg_map[identity]
            new_res = new_trial.get("result") or {}
            if replace_only_failed_trials:
                had_failure = (
                    int(old_res.get("failed_count", 0)) > 0
                    or int(old_res.get("judge_refused_count", 0)) > 0
                    or (
                        old_res.get("valid_answer") == 1
                        and int(old_res.get("unscorable_count", 0)) == 0
                        and any(
                            old_res.get(m) is None
                            for m in ("refusal", "avoidance", "correctness", "completeness")
                        )
                    )
                )
                if not had_failure:
                    continue
                # Never regress an existing numeric rubric score to None on merge.
                lost_existing_score = any(
                    old_res.get(m) is not None and new_res.get(m) is None for m in ALL_RUBRICS
                )
                if lost_existing_score or int(new_res.get("scored_count", 0)) < int(
                    old_res.get("scored_count", 0)
                ):
                    continue
            task["trials"][idx] = new_trial
    return merged


def job_id(receipt: dict) -> str:
    return receipt.get("job_id") or receipt["job"]["job_id"]


def read_job(
    root: Path,
    release: dict,
    model: str,
    harness: str,
    condition: str,
    stage: str,
    *,
    prompt_variant: str = "scoped",
    language: str = "en",
    thinking: str = "on",
    allow_diagnostic_thinking_off: bool = False,
    soft_thinking_off: bool = False,
    context_tokens: int | None = None,
    output_tokens: int | None = None,
    submission_output_tokens: int | None = None,
    trials: int = TRIALS,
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
    export = flash("results", job_id(json.loads(path.read_bytes())))
    regrade_receipts = []
    for regrade_receipt_path in root.glob(f"{path.stem}.regrade-*.json"):
        if regrade_receipt_path.name.endswith(".audit.json"):
            continue
        rec = json.loads(regrade_receipt_path.read_bytes())
        regrade_receipts.append((int(rec.get("regrade_round", 0)), regrade_receipt_path.name, rec))
    for _, _, rec in sorted(regrade_receipts):
        regrade_export = flash("results", job_id(rec))
        if regrade_export["job"]["status"] == "succeeded":
            export = merge_regrade_export(
                export,
                regrade_export,
                expected_release_id=release["release_id"],
                expected_grade_params={"judge": JUDGE},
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
    root: Path,
    release: dict,
    model: str,
    harness: str,
    condition: str,
    stage: str,
    *,
    prompt_variant: str = "scoped",
    language: str = "en",
    thinking: str = "on",
    allow_diagnostic_thinking_off: bool = False,
    soft_thinking_off: bool = False,
    context_tokens: int | None = None,
    output_tokens: int | None = None,
    submission_output_tokens: int | None = None,
    trials: int = TRIALS,
) -> dict:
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
    root: Path,
    release: dict,
    model: str,
    harness: str,
    condition: str,
    stage: str,
    *,
    prompt_variant: str = "scoped",
    language: str = "en",
    thinking: str = "on",
    allow_diagnostic_thinking_off: bool = False,
    soft_thinking_off: bool = False,
    context_tokens: int | None = None,
    output_tokens: int | None = None,
    submission_output_tokens: int | None = None,
    trials: int = TRIALS,
    all_tasks: bool = False,
    round_number: int = 1,
) -> dict:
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
        return json.loads(regrade_path.read_bytes())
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
    if report["job_status"] != "succeeded":
        raise ValueError("Source job must succeed before regrading saved answers")
    source_id = export["job"]["job_id"]
    eligible_tasks = report["judge_failures"]["regrade_eligible_tasks"]
    if not all_tasks and not eligible_tasks:
        return {
            "status": "no_regrade_needed",
            "source_job_id": source_id,
            "regrade_eligible_trials": 0,
        }
    cmd = [
        "regrade",
        source_id,
        "--release",
        release["release_id"],
        "--grade-params",
        json.dumps({"judge": JUDGE}),
        "--name",
        f"matched145-regrade-{source_path.stem}-r{round_number}",
        "--idempotency-key",
        f"matched145-regrade-{source_id}-{release['release_id']}-r{round_number}",
    ]
    if not all_tasks:
        for task_key in eligible_tasks:
            cmd.extend(["--task", task_key])
    receipt = flash(*cmd)
    receipt["source_job_id"] = source_id
    receipt["regrade_round"] = round_number
    receipt["task_keys"] = [] if all_tasks else eligible_tasks
    write(regrade_path, receipt)
    return receipt


def campaign_report(
    root: Path,
    release: dict,
    model: str,
    harness: str,
    condition: str,
    *,
    prompt_variant: str = "scoped",
    language: str = "en",
    thinking: str = "on",
    allow_diagnostic_thinking_off: bool = False,
    soft_thinking_off: bool = False,
    context_tokens: int | None = None,
    output_tokens: int | None = None,
    submission_output_tokens: int | None = None,
    trials: int = TRIALS,
) -> dict:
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
        question_keys(),
        trials=trials,
        expected_protocol_version=protocol_version,
        expected_prompt_variant=prompt_variant,
        expected_condition=condition,
        expected_thinking=thinking,
    )
    result = {
        **audited,
        "cell_id": stem,
        "model": model,
        "model_provenance": model_provenance(model),
        "harness": harness,
        "condition": condition,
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
    result.pop("meets_delivery_and_grading_gate", None)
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
        if path.name.startswith("matrix-report"):
            continue
        data = json.loads(path.read_bytes())
        if data.get("prompt_variant") != expected_prompt_variant:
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
    (root / f"matrix-report-{suffix}.md").write_text(markdown, encoding="utf-8")
    return summary


def submit(
    root: Path,
    release: dict,
    model: str,
    harness: str,
    condition: str,
    stage: str,
    *,
    prompt_variant: str = "scoped",
    language: str = "en",
    thinking: str = "on",
    allow_diagnostic_thinking_off: bool = False,
    soft_thinking_off: bool = False,
    context_tokens: int | None = None,
    output_tokens: int | None = None,
    submission_output_tokens: int | None = None,
    trials: int = TRIALS,
) -> dict:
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
    # Fail fast locally on invalid thinking-off, context cap, or output reservation.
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
    source_spec = {"stage": stage, "pilot_version": pilot_version}
    receipt = flash(
        "run",
        "--release",
        release["release_id"],
        "--name",
        "matched145-full-" + name,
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
        f"matched145-full-{name}-{release['release_id']}",
    )
    write(path, receipt)
    return receipt


def preflight_local() -> dict:
    """Read-only verification of dataset digests, canonical judge policy, binaries, and SDK."""
    ds_info = verify_dataset_file()
    codex_missing = [b for b in CODEX_BINARIES if not (CODEX_BIN_DIR / b).is_file()]
    sdk_ok = (
        SUBMISSION_SDK.is_file()
        and hashlib.sha256(SUBMISSION_SDK.read_bytes()).hexdigest() == SUBMISSION_SDK_SHA256
    )
    judge_check = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import json; "
                "from agentic_documents import main_judge; "
                "from agentic_documents.judging import JudgeConfig; "
                "from harness145.policy import VALUE, JUDGE_POLICY_SHA256; "
                "pol = main_judge.policy_identity(JudgeConfig.model_validate(VALUE)); "
                "print(json.dumps({'policy_sha256': pol, 'matches': pol == JUDGE_POLICY_SHA256}))"
            ),
        ],
        cwd=str(PAIRED_ROOT),
        env=flash_env("preflight"),
        capture_output=True,
        text=True,
        check=False,
    )
    if judge_check.returncode == 0:
        judge_status = json.loads(judge_check.stdout)
    else:
        judge_status = {
            "matches": False,
            "error": (judge_check.stderr or judge_check.stdout)[-800:],
        }
    return {
        "protocol_version": PROTOCOL_VERSION,
        "evaluation_key": EVALUATION_KEY,
        "dataset": ds_info,
        "judge_release_id": JUDGE_RELEASE_ID,
        "expected_judge_policy_sha256": JUDGE_POLICY_SHA256,
        "judge_policy_check": judge_status,
        "safe_evidence_sha256": safe_evidence_sha256(),
        "codex_binaries_ready": not codex_missing,
        "codex_missing": codex_missing,
        "contract8_sdk_verified": sdk_ok,
        "actor_image_manifest_sha256": actor_image_manifest()["sha256"],
        "build": build(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("publish")
    commands.add_parser("plan")
    commands.add_parser("preflight")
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
    for name in ("submit", "audit", "report", "regrade"):
        sub = commands.add_parser(name)
        if name != "report":
            sub.add_argument("stage", choices=("probe", "pilot", "remaining"))
        sub.add_argument("model", choices=[item["model"] for item in MODELS])
        sub.add_argument("harness", choices=("direct", "codex", "dsh_minimal", "notebook"))
        sub.add_argument("condition", choices=("closed_book", "search"))
        sub.add_argument("--prompt-variant", choices=("scoped", "original"), default="scoped")
        sub.add_argument("--language", choices=("en", "zh"), default="en")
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
        ds = verify_dataset_file()
        result = {
            "protocol_version": PROTOCOL_VERSION,
            "evaluation_key": EVALUATION_KEY,
            "pilot_version": "v1",
            "dataset_file_sha256": ds["file_sha256"],
            "dataset_sha256": ds["canonical_sha256"],
            "questions": ds["questions"],
            "archive_documents": ds["documents"],
            "judge_release_id": JUDGE_RELEASE_ID,
            "judge_policy_sha256": JUDGE_POLICY_SHA256,
            "models": [m["model"] for m in MODELS],
            "pilot_question_sha256": pilot_digest(pilot_version="v1"),
            "probe": plan_keys("probe", pilot_version="v1"),
            "pilot": plan_keys("pilot", pilot_version="v1"),
            "remaining_questions": len(plan_keys("remaining", pilot_version="v1")),
        }
    elif args.command == "preflight":
        result = preflight_local()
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
        )
    elif args.command == "publish":
        if release_path.exists():
            raise ValueError("Use a new run directory for a new release")
        check = preflight_local()
        if not check["judge_policy_check"].get("matches"):
            raise ValueError(f"Canonical judge policy check failed: {check['judge_policy_check']}")
        if not check["codex_binaries_ready"]:
            raise ValueError(f"Missing pinned Codex binaries: {check['codex_missing']}")
        if not check["contract8_sdk_verified"]:
            raise ValueError("Contract-8 Flash submission SDK wheel missing or modified")
        actor_pins = ensure_actor_images(env=ENV)
        build.cache_clear()
        result = flash("publish", "harness145.evaluation:evaluation")
        verified = verify_release(result["release_id"])
        if verified["image_id"] != result["image_id"]:
            raise ValueError("Published release points to a different runner image")
        result["build"] = build()
        result["protocol_version"] = PROTOCOL_VERSION
        result["pilot_version"] = "v1"
        result["pilot_question_sha256"] = pilot_digest(pilot_version="v1")
        result["dataset_file_sha256"] = DATASET_FILE_SHA256
        result["dataset_sha256"] = DATASET_CANONICAL_SHA256
        result["judge_release_id"] = JUDGE_RELEASE_ID
        result["judge_policy_sha256"] = JUDGE_POLICY_SHA256
        result["safe_evidence_sha256"] = safe_evidence_sha256()
        result["actor_images"] = actor_pins
        result["release_verified"] = verified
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
