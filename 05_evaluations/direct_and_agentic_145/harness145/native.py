"""Native Codex 0.166.0 / DSH 0.1.5rc1 loops on the honest full 713-document archive.

Guarantees a bounded submission opportunity via a controller-owned reserved submission
phase while keeping native tools, system instructions, and loops intact during research.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import inspect
import json
import tarfile
import tempfile
import time
import uuid
from pathlib import Path

import modal

from agentic_documents.environment import ShellEnvironment
from agentic_documents.modal_environment import READ_SUBMISSION, SEAL_ARCHIVE
from agentic_documents.schemas import digest
from harness145.config import (
    DATASET_CANONICAL_SHA256,
    DATASET_FILE_SHA256,
    PROTOCOL_VERSION,
)
from harness145.context import ContextLimitError, prepare_request
from harness145.eligibility import delivery
from harness145.images import resolve_actor_image
from harness145.infra import ARCHIVE, execute_json, save
from harness145.protocol import chat_request, response_request
from harness145.relay import control_events, send_control
from harness145.submission_phase import (
    RESERVED_REQUESTS,
    SubmissionValidationError,
    submission_request,
    validate_completion,
    validate_payload,
    visible_citations,
)
from harness145.thinking_integrity import is_content_filter_error
from harness145.workspace import (
    dataset,
    export,
    question_map,
    raw_sha256,
    request_seed,
    trial_seed,
    user_task_content,
)

LEGACY_NATIVE_OUTPUT_TOKENS = 16_384
SUBMISSION_RESERVE_SECONDS = 600
POST_HANDOFF_ACTOR_GRACE_SECONDS = 60


def native_completion(completion: dict) -> dict:
    """Normalize provider completion for native CLI replay (null tool_calls, length fragments)."""
    choice = completion["choices"][0]
    message = choice["message"]
    finish_reason = choice.get("finish_reason")
    needs_null_fix = "tool_calls" in message and message["tool_calls"] is None
    needs_length_strip = finish_reason == "length" and bool(message.get("tool_calls"))
    if not needs_null_fix and not needs_length_strip:
        return completion
    normalized = copy.deepcopy(completion)
    normalized["choices"][0]["message"]["tool_calls"] = []
    return normalized


def compact_response_record(record: dict) -> dict:
    """Keep audit metadata in the episode; full requests live in a trace artifact."""
    compact = {k: v for k, v in record.items() if k not in {"native_request", "request"}}
    compact["native_request_sha256"] = digest(record["native_request"])
    compact["request_sha256"] = digest(record["request"])
    return compact


def error_details(exc: Exception) -> dict:
    result = {"type": type(exc).__name__, "message": str(exc)[:2000]}
    if isinstance(exc, ContextLimitError):
        result["token_budget"] = exc.budget
    response = getattr(exc, "response", None)
    if response is not None and response.is_error:
        result["http_status"] = response.status_code
        try:
            provider_error = response.json().get("error")
            code = provider_error.get("code") if isinstance(provider_error, dict) else None
            msg = provider_error.get("message") if isinstance(provider_error, dict) else None
        except (ValueError, AttributeError):
            code, msg = None, None
        if isinstance(code, str):
            result["provider_error_code"] = code[:80]
        if isinstance(msg, str) and msg:
            result["provider_error_message"] = msg[:400]
    return result


def _is_context_limit_exception(exc: Exception) -> bool:
    if isinstance(exc, ContextLimitError):
        return True
    details = error_details(exc)
    if details.get("provider_error_code") == "context_length_exceeded":
        return True
    if details.get("http_status") == 400:
        msg = (details.get("provider_error_message") or details.get("message") or "").lower()
        if "context length" in msg or "maximum context" in msg or "context_length_exceeded" in msg:
            return True
    return False


def termination_cause(status, error, finished, choice, interventions) -> str:
    if error:
        if error.get("type") == "ThinkingModeViolation":
            return "thinking_mode_violation"
        if is_content_filter_error(error):
            return "provider_content_filter"
        if "token_budget" in error or error.get("provider_error_code") == "context_length_exceeded":
            return "context_token_limit"
        if error["type"] == "EpisodeTimeout":
            return "episode_timeout"
        if "http_status" in error:
            return f"http_{error['http_status']}"
        return "controller_error"
    if status == "controller_submitted":
        return "controller_submitted"
    if status == "native_eof_without_finish":
        return "native_nonzero_exit"
    if interventions:
        return interventions[-1]["reason"]
    if status == "time_exhausted":
        return "episode_timeout"
    if status in {"failed", "missing_submission", "invalid_submission", "content_filter"}:
        if choice.get("finish_reason") == "content_filter":
            return "provider_content_filter"
        if choice.get("finish_reason") == "length":
            return "native_output_token_limit"
    if status == "failed" and finished is not None:
        return "native_nonzero_exit"
    return status


class EpisodeTimeout(TimeoutError):
    """The episode deadline elapsed during model inference."""


def validate_native_sampling(native: dict, *, output_tokens: int) -> dict:
    """Check native sampling while permitting explicit smaller piloted output reservations."""
    for field, value in (("temperature", 0.6), ("top_p", 0.95)):
        if native.get(field, value) != value:
            raise ValueError("Native sampling differs: " + field)
    overrides = {}
    for field in ("max_tokens", "max_output_tokens"):
        if field in native and native[field] is not None:
            requested = native[field]
            if requested == output_tokens:
                continue
            if (
                requested == LEGACY_NATIVE_OUTPUT_TOKENS
                and output_tokens < LEGACY_NATIVE_OUTPUT_TOKENS
            ):
                overrides[field] = {"native_requested": requested, "effective": output_tokens}
                continue
            raise ValueError("Native sampling differs: " + field)
    return overrides


async def _call_backend(backend, body: dict, request_id: str, deadline: float):
    sig = inspect.signature(backend.generate)
    if "deadline" in sig.parameters:
        return await backend.generate(body, request_id, deadline=deadline)
    return await backend.generate(body, request_id)


async def generate_native_submission(
    ctx,
    run,
    backend,
    *,
    source: dict,
    prior_final: str,
    initial_feedback: str,
    workspace: Path,
    folder: Path,
    seed: int,
    generation_id: str,
    research_requests: int,
    started: float,
    responses: list[dict],
    prior_draft: str = "",
    prior_hit_length: bool = False,
    initial_citation_error: bool = False,
) -> tuple[bytes | None, dict]:
    """Spend up to RESERVED_REQUESTS reserved calls on validated public-schema answer JSON."""
    visible = visible_citations(workspace / "public/catalog.jsonl")
    phase = {
        "attempts": [],
        "accepted": False,
        "installed": False,
        "payload_sha256": None,
        "last_validation_error": None,
    }
    feedback = initial_feedback or ""
    had_citation_error = bool(initial_citation_error)
    current_draft = prior_draft if isinstance(prior_draft, str) and prior_draft.strip() else ""
    current_final = prior_final if isinstance(prior_final, str) and prior_final.strip() else ""
    reserved = getattr(run.budget, "reserved_submission_requests", RESERVED_REQUESTS)
    available = min(reserved, max(0, run.budget.model_requests - research_requests))
    supports_json = getattr(run.backend, "supports_json_mode", False)
    sub_output_tokens = getattr(run.budget, "submission_output_tokens", run.budget.output_tokens)
    episode_deadline = started + run.budget.episode_seconds
    run_thinking = getattr(run, "thinking", "on")
    # Switch unconditionally to submission_recovery whenever research already hit length.
    use_recovery_mode = bool(prior_hit_length)

    for attempt in range(1, available + 1):
        ctx.raise_if_cancelled()
        remaining = episode_deadline - time.monotonic()
        if remaining <= 5:
            phase["stopped_reason"] = "episode_deadline"
            break
        turn = research_requests + attempt
        if run_thinking == "off":
            thinking_mode = "off"
        else:
            thinking_mode = "submission_recovery" if use_recovery_mode else "thinking"
        # Pass BOTH current_draft and current_final so submission_request prefers a substantive
        # invalid file draft over a terse chat acknowledgment like "Saved it."
        body = submission_request(
            source,
            condition=run.condition,
            seed=request_seed(seed, turn),
            output_tokens=sub_output_tokens,
            prior_final=current_final,
            prior_draft=current_draft,
            feedback=feedback,
            final_retry=attempt == available,
            force_drop_citations=(
                run.condition == "search" and attempt == available and had_citation_error
            ),
            thinking_mode=thinking_mode,
            supports_json_mode=supports_json,
        )
        request_id = digest(
            {
                "generation": generation_id,
                "phase": "native_submission",
                "attempt": attempt,
                "body": body,
            }
        )
        record = {
            "sequence": f"submission-{attempt}",
            "turn": turn,
            "origin": "controller_submission_phase",
            "native_request": {"origin": "controller_submission_phase", "attempt": attempt},
            "request": body,
            "request_id": request_id,
            "seed": body["seed"],
            "seed_transport": "deepseek-paired-agent-turn-v1",
        }
        save(folder / "requests" / f"{turn:03d}.json", record)
        try:
            async with asyncio.timeout(remaining):
                completion = await _call_backend(
                    backend,
                    body,
                    digest({"generation": generation_id, "request": request_id}),
                    episode_deadline,
                )
        except Exception as exc:
            failure = (
                EpisodeTimeout("Native submission timed out awaiting model response")
                if time.monotonic() >= episode_deadline
                else exc
            )
            record["error"] = error_details(failure)
            responses.append(record)
            save(folder / "model-requests" / f"{turn:03d}-response.json", record)
            if failure is not exc:
                raise failure from exc
            raise
        record["response"] = completion
        responses.append(record)
        try:
            payload, _, payload_sha256 = validate_completion(
                completion, visible, condition=run.condition
            )
        except SubmissionValidationError as exc:
            feedback = str(exc)
            phase["last_validation_error"] = feedback
            if exc.is_citation_error:
                had_citation_error = True
            choice = (completion.get("choices") or [{}])[0]
            if choice.get("finish_reason") == "length":
                use_recovery_mode = True
            attempt_content = (choice.get("message") or {}).get("content")
            # Never feed rejected tool-call markup back as an assistant turn (prevents DSML loops).
            if (
                exc.kind != "tool_calls"
                and isinstance(attempt_content, str)
                and attempt_content.strip()
            ):
                current_final = attempt_content
                current_draft = ""
            record["submission_validation"] = {
                "accepted": False,
                "kind": exc.kind,
                "feedback": feedback,
                "thinking_mode": thinking_mode,
            }
            phase["attempts"].append(
                {
                    "turn": turn,
                    "accepted": False,
                    "kind": exc.kind,
                    "feedback": feedback,
                    "thinking_mode": thinking_mode,
                }
            )
            save(folder / "model-requests" / f"{turn:03d}-response.json", record)
            continue
        record["submission_validation"] = {
            "accepted": True,
            "payload_sha256": payload_sha256,
            "thinking_mode": thinking_mode,
        }
        phase["attempts"].append(
            {
                "turn": turn,
                "accepted": True,
                "payload_sha256": payload_sha256,
                "thinking_mode": thinking_mode,
            }
        )
        phase.update(accepted=True, payload_sha256=payload_sha256, last_validation_error=None)
        save(folder / "model-requests" / f"{turn:03d}-response.json", record)
        return payload, phase
    phase.setdefault("stopped_reason", "reserved_requests_exhausted")
    return None, phase


async def install_native_submission(sandbox, payload: bytes, workspace: Path) -> dict:
    """Atomically install and reread only the exact model-authored JSON bytes."""
    expected = hashlib.sha256(payload).hexdigest()
    nonce = uuid.uuid4().hex[:12]
    remote = f"/tmp/controller-submission-{expected[:16]}-{nonce}.json"
    with tempfile.TemporaryDirectory() as temporary:
        local = Path(temporary) / "answer.json"
        local.write_bytes(payload)
        await sandbox.filesystem.copy_from_local.aio(local, remote)
    temporary = f"/work/.answer-submission-{expected[:16]}-{nonce}.tmp"
    script = (
        "import hashlib,json,os,shutil\n"
        f"source={remote!r}\n"
        f"temporary={temporary!r}\n"
        "target='/work/answer.json'\n"
        "if os.path.islink(target):\n"
        "    os.unlink(target)\n"
        "elif os.path.isdir(target):\n"
        "    shutil.rmtree(target)\n"
        "with open(source,'rb') as reader, open(temporary,'xb') as writer:\n"
        "    shutil.copyfileobj(reader,writer)\n"
        "os.replace(temporary,target)\n"
        "os.unlink(source)\n"
        "print(json.dumps({'sha256': hashlib.sha256("
        "open(target,'rb').read()).hexdigest()}))\n"
    )
    installed = await execute_json(sandbox, script)
    if installed.get("sha256") != expected:
        raise ValueError("Sandbox submission differs from model-authored bytes")
    result = await execute_json(sandbox, READ_SUBMISSION)
    if result.get("status") != "file":
        raise ValueError("Sandbox did not retain the submitted answer file")
    returned = base64.b64decode(result["base64"], validate=True)
    if returned != payload:
        raise ValueError("Sandbox answer file differs from model-authored bytes")
    (workspace / "output/answer.json").write_bytes(returned)
    collected = ShellEnvironment(workspace).collect_submission()
    if collected["status"] != "valid" or collected["text"].encode("utf-8") != payload:
        raise ValueError("Collected answer differs from validated model payload")
    return collected


async def native_episode(
    ctx,
    run,
    q,
    index: int,
    folder: Path,
    backend,
    *,
    export_workspace=export,
    user_content=user_task_content,
) -> dict:
    data = dataset()
    question = question_map()[q.id]
    seed = trial_seed(q.id, index)
    workspace = folder / "workspace"
    prompt_variant = getattr(run, "prompt_variant", "scoped")
    language = getattr(run, "language", "en")
    public = export_workspace(
        data, question, language, run.condition, workspace, prompt_variant=prompt_variant
    )
    task = user_content(workspace, run.condition)
    user_task_sha256 = raw_sha256(task)
    protocol_version = getattr(run, "protocol_version", PROTOCOL_VERSION)
    generation_id = digest(
        {
            "run": run.model_dump(mode="json"),
            "question": q.id,
            "index": index,
            "seed": seed,
            "public_input": public["public_input_sha256"],
            "native_task_sha256": user_task_sha256,
            "protocol_version": protocol_version,
            "prompt_variant": prompt_variant,
            "runtime": run.implementation,
            "model_revision": run.backend.revision,
        }
    )
    metadata = {
        "harness": run.harness,
        "native_profile": "sdk-minimal" if run.harness == "dsh_minimal" else "codex exec",
        "network": "blocked",
        "provider_credentials_forwarded": False,
        "private_inputs_forwarded": False,
        "runtime": run.model_dump(mode="json"),
        "context_tokens": run.budget.context_tokens,
        "output_tokens": run.budget.output_tokens,
        "protocol_version": protocol_version,
        "prompt_variant": prompt_variant,
        "archive_document_count": public["archive_document_count"],
    }
    run_thinking = getattr(run, "thinking", "on")
    native_model = {
        "model": run.backend.model,
        "api": "native",
        "max_turns": run.budget.model_requests,
        "max_tool_calls": run.budget.tool_calls,
        "max_output_tokens": run.budget.output_tokens,
        "extra": {
            "intervention": run.intervention,
            "protocol_version": protocol_version,
            "prompt_variant": prompt_variant,
            "thinking_mode": "off" if run_thinking == "off" else "thinking",
            "temperature": 0.6,
            "top_p": 0.95,
            "seed": seed,
            "harness": run.harness,
        },
    }
    config = {
        "harness": run.harness,
        "model": run.backend.model,
        "context_tokens": run.budget.context_tokens,
        "episode_seconds": run.budget.episode_seconds,
        "max_output_tokens": run.budget.output_tokens,
    }
    sandbox = None
    responses = []
    tool_count = 0
    error = None
    finished = None
    status = "failed"
    started = time.monotonic()
    episode_deadline = started + run.budget.episode_seconds
    research_deadline = episode_deadline - SUBMISSION_RESERVE_SECONDS
    handoff_started_at: float | None = None
    seen = {}
    interventions = []
    stage_timings = []
    submission_source = None
    submission_prior_final = ""
    submission_triggered = False
    submission_phase = None
    research_timed_out = False
    reserved_requests = getattr(run.budget, "reserved_submission_requests", RESERVED_REQUESTS)
    collected = {"status": "unavailable", "submission": None, "text": "", "errors": []}
    collection_errors = []
    native_output = ""
    draft_citation_error = False

    try:
        try:
            sandbox = await modal.Sandbox.create.aio(
                "sleep",
                "infinity",
                app=modal.App.lookup(ctx.app_name),
                tags=ctx.sandbox_tags,
                image=resolve_actor_image("native"),
                timeout=run.budget.episode_seconds + 300,
                block_network=True,
                cpu=2,
                memory=4096,
                include_oidc_identity_token=False,
            )
            metadata["sandbox_id"] = sandbox.object_id
            save(folder / "sandbox.json", metadata)
            with tempfile.TemporaryDirectory() as temporary:
                archive = Path(temporary) / "public.tar.gz"
                with tarfile.open(archive, "w:gz") as stream:
                    for path in sorted((workspace / "public").rglob("*")):
                        stream.add(
                            path,
                            arcname=str(path.relative_to(workspace / "public")),
                            recursive=False,
                        )
                    prompt_path = Path(temporary) / "USER_PROMPT.txt"
                    prompt_path.write_text(task, encoding="utf-8")
                    stream.add(prompt_path, arcname="USER_PROMPT.txt")
                await sandbox.filesystem.copy_from_local.aio(archive, "/tmp/public.tar.gz")
                process = await sandbox.exec.aio("python", "-c", SEAL_ARCHIVE, timeout=120)
                if await process.wait.aio():
                    raise RuntimeError("Unable to seal the public archive")
                await execute_json(
                    sandbox,
                    "import pathlib,json; p=pathlib.Path('/bridge');p.mkdir(mode=0o700);"
                    "(p/'requests').mkdir();(p/'responses').mkdir();print('{}')",
                )
                configuration = Path(temporary) / "config.json"
                configuration.write_text(json.dumps(config), encoding="utf-8")
                await sandbox.filesystem.copy_from_local.aio(configuration, "/bridge/config.json")
            process = await sandbox.exec.aio(
                "python",
                "/opt/harness145/actor.py",
                timeout=run.budget.episode_seconds + 100,
                bufsize=1,
            )
            events_iter = control_events(process)
            while True:
                wait_deadline = (
                    min(episode_deadline, handoff_started_at + POST_HANDOFF_ACTOR_GRACE_SECONDS)
                    if handoff_started_at is not None
                    else research_deadline
                )
                wait_budget = wait_deadline - time.monotonic()
                if wait_budget <= 0:
                    research_timed_out = True
                    interventions.append(
                        {"sequence": "clock", "reason": "native_submission_reserved"}
                    )
                    try:
                        process.stdin.write_eof()
                    except Exception:
                        pass
                    break
                try:
                    event = await asyncio.wait_for(events_iter.__anext__(), timeout=wait_budget)
                except StopAsyncIteration:
                    break
                except TimeoutError:
                    research_timed_out = True
                    interventions.append(
                        {"sequence": "clock", "reason": "native_submission_reserved"}
                    )
                    try:
                        process.stdin.write_eof()
                    except Exception:
                        pass
                    break

                if event["kind"] == "native_finished":
                    finished = event["finished"]
                    break
                if event["kind"] != "native_request":
                    raise ValueError("Unknown protected control event")
                item = event["request"]
                ctx.raise_if_cancelled()
                roundtrip_started = time.monotonic()
                timing = {"sequence": item["sequence"], "started_at": time.time()}
                number = item["sequence"]
                native = item["body"]
                protocol = "responses" if item["path"].endswith("/responses") else "chat"
                translated = (
                    response_request(native) if protocol == "responses" else chat_request(native)
                )
                if translated["model"] != run.backend.model:
                    raise ValueError("Native actor attempted a different model")
                request_id = digest({"protocol": protocol, "request": translated})
                # Always check submission_triggered BEFORE replaying cached responses.
                if submission_triggered or (
                    len(seen) >= run.budget.model_requests - reserved_requests
                    or tool_count >= run.budget.tool_calls
                    or time.monotonic() >= research_deadline
                ):
                    if not submission_triggered:
                        submission_source = copy.deepcopy(translated)
                        submission_prior_final = ""
                        submission_triggered = True
                        handoff_started_at = time.monotonic()
                        interventions.append(
                            {"sequence": number, "reason": "native_submission_reserved"}
                        )
                    answer = {
                        "status": 429,
                        "error": {
                            "message": (
                                "Research ended; reserved model calls will request validated "
                                "answer JSON"
                            ),
                            "type": "submission_phase",
                        },
                    }
                elif request_id in seen:
                    answer = seen[request_id]
                elif len(seen) >= run.budget.model_requests:
                    answer = {
                        "status": 429,
                        "error": {
                            "message": "Frozen model-request budget exhausted",
                            "type": "budget_exhausted",
                        },
                    }
                    interventions.append({"sequence": number, "reason": "model_request_budget"})
                else:
                    turn = len(seen) + 1
                    sampling_overrides = validate_native_sampling(
                        native, output_tokens=run.budget.output_tokens
                    )
                    latest_translated = copy.deepcopy(translated)
                    body = {
                        **translated,
                        "temperature": 0.6,
                        "top_p": 0.95,
                        "max_tokens": run.budget.output_tokens,
                        "seed": request_seed(seed, turn),
                        "thinking_mode": "off" if run_thinking == "off" else "thinking",
                    }
                    body, history_policy = prepare_request(
                        body,
                        archive=run.condition == "search",
                        model_turn=turn,
                        requests_left=run.budget.model_requests - turn + 1,
                        tools_left=run.budget.tool_calls - tool_count,
                    )
                    if sampling_overrides:
                        history_policy["output_token_overrides"] = sampling_overrides
                    record = {
                        "sequence": number,
                        "turn": turn,
                        "native_request": item,
                        "request": body,
                        "request_id": request_id,
                        "history_policy": history_policy,
                        "seed": body["seed"],
                        "seed_transport": "deepseek-paired-agent-turn-v1",
                    }
                    save(folder / "requests" / f"{turn:03d}.json", record)
                    # Always preserve the 600s submission reserve (including on turn 1).
                    call_deadline = research_deadline
                    timeout = asyncio.timeout(max(1.0, call_deadline - time.monotonic()))
                    try:
                        async with timeout:
                            completion = await _call_backend(
                                backend,
                                body,
                                digest({"generation": generation_id, "request": request_id}),
                                call_deadline,
                            )
                    except Exception as exc:
                        if _is_context_limit_exception(exc):
                            # Recover on turn 1 or turn N using the NEWEST translated history
                            # (tools closed in submission_phase to free tool-definition tokens).
                            record["error"] = error_details(exc)
                            responses.append(record)
                            save(folder / "model-requests" / f"{turn:03d}-response.json", record)
                            submission_source = latest_translated
                            submission_prior_final = ""
                            submission_triggered = True
                            handoff_started_at = time.monotonic()
                            interventions.append(
                                {
                                    "sequence": number,
                                    "reason": "context_token_limit",
                                    "recovered_to_submission": True,
                                }
                            )
                            answer = {
                                "status": 429,
                                "error": {
                                    "message": (
                                        "Context ceiling reached; reserved model calls will "
                                        "request validated answer JSON"
                                    ),
                                    "type": "submission_phase",
                                },
                            }
                            stage_started = time.monotonic()
                            await send_control(process, number, answer)
                            timing["response_delivery_seconds"] = time.monotonic() - stage_started
                            timing["controller_roundtrip_seconds"] = (
                                time.monotonic() - roundtrip_started
                            )
                            stage_timings.append(timing)
                            save(folder / "stage-timings.json", stage_timings)
                            continue
                        if timeout.expired():
                            record["error"] = error_details(
                                EpisodeTimeout(
                                    "Research deadline reached; transitioning to submission"
                                )
                            )
                            responses.append(record)
                            save(folder / "model-requests" / f"{turn:03d}-response.json", record)
                            submission_source = latest_translated
                            submission_prior_final = ""
                            submission_triggered = True
                            handoff_started_at = time.monotonic()
                            interventions.append(
                                {
                                    "sequence": number,
                                    "reason": "native_submission_reserved",
                                    "trigger": "research_deadline",
                                }
                            )
                            answer = {
                                "status": 429,
                                "error": {
                                    "message": (
                                        "Research time reserve reached; reserved model calls "
                                        "will request validated answer JSON"
                                    ),
                                    "type": "submission_phase",
                                },
                            }
                            stage_started = time.monotonic()
                            await send_control(process, number, answer)
                            timing["response_delivery_seconds"] = time.monotonic() - stage_started
                            timing["controller_roundtrip_seconds"] = (
                                time.monotonic() - roundtrip_started
                            )
                            stage_timings.append(timing)
                            save(folder / "stage-timings.json", stage_timings)
                            continue
                        record["error"] = error_details(exc)
                        responses.append(record)
                        save(folder / "model-requests" / f"{turn:03d}-response.json", record)
                        raise
                    forwarded = native_completion(completion)
                    choice0 = forwarded["choices"][0]
                    # Truncated tool calls are stripped by native_completion and never counted.
                    calls = (
                        []
                        if choice0.get("finish_reason") == "length"
                        else (choice0["message"].get("tool_calls") or [])
                    )
                    submission_source = latest_translated
                    submission_prior_final = (
                        (choice0["message"].get("content") or "") if not calls else ""
                    )
                    record.update(response=completion)
                    responses.append(record)
                    save(folder / "model-requests" / f"{turn:03d}-response.json", record)
                    if tool_count + len(calls) > run.budget.tool_calls:
                        submission_triggered = True
                        handoff_started_at = time.monotonic()
                        answer = {
                            "status": 429,
                            "error": {
                                "message": (
                                    "Tool-call budget reached; reserved model calls will "
                                    "request validated answer JSON"
                                ),
                                "type": "budget_exhausted",
                            },
                        }
                        interventions.append(
                            {
                                "sequence": number,
                                "reason": "tool_call_budget",
                                "native_output_retained": True,
                            }
                        )
                    else:
                        tool_count += len(calls)
                        answer = {"completion": forwarded}
                    seen[request_id] = answer
                stage_started = time.monotonic()
                await send_control(process, number, answer)
                timing["response_delivery_seconds"] = time.monotonic() - stage_started
                timing["controller_roundtrip_seconds"] = time.monotonic() - roundtrip_started
                stage_timings.append(timing)
                save(folder / "stage-timings.json", stage_timings)

            if finished is None:
                if time.monotonic() >= episode_deadline:
                    status = "time_exhausted"
                elif submission_triggered or research_timed_out:
                    status = "budget_exhausted"
                else:
                    status = "native_eof_without_finish"
            elif finished.get("timed_out"):
                status = "time_exhausted"
            else:
                status = "completed" if finished.get("returncode") == 0 else "failed"
        except Exception as exc:
            error = error_details(exc)
            status = "time_exhausted" if isinstance(exc, EpisodeTimeout) else "failed"
            save(folder / "execution-error.json", error)

        if sandbox is not None:
            try:
                result = await execute_json(sandbox, READ_SUBMISSION)
                if result["status"] == "file":
                    (workspace / "output/answer.json").write_bytes(
                        base64.b64decode(result["base64"], validate=True)
                    )
                if result["status"] == "invalid":
                    collected = {
                        "status": "invalid",
                        "submission": None,
                        "text": "",
                        "errors": ["answer.json is unreadable, oversized, or not a regular file"],
                    }
                else:
                    collected = ShellEnvironment(workspace).collect_submission()
                # Always run validate_payload on any non-empty draft (valid or collector-invalid)
                # so citation errors and actionable feedback are never hidden behind generic errors.
                if collected["status"] in {"valid", "invalid"} and collected.get("text"):
                    try:
                        validate_payload(
                            collected["text"],
                            visible_citations(workspace / "public/catalog.jsonl"),
                            condition=run.condition,
                        )
                    except SubmissionValidationError as exc:
                        draft_citation_error = exc.is_citation_error
                        collected = {
                            "status": "invalid",
                            "submission": None,
                            "text": collected["text"],
                            "errors": [str(exc)],
                        }
            except Exception as exc:
                collection_errors.append({"stage": "submission", "type": type(exc).__name__})

            last_choice = next(
                (r["response"]["choices"][0] for r in reversed(responses) if "response" in r), {}
            )
            # Recover via controller submission phase whenever we have a valid submission_source
            # and remaining time (including clean EOF after handoff or research-deadline interrupt).
            if (
                collected["status"] != "valid"
                and error is None
                and submission_source is not None
                and time.monotonic() < episode_deadline - 5
            ):
                initial_feedback = ""
                prior_hit_length = last_choice.get("finish_reason") == "length"
                if collected["status"] == "invalid" and collected.get("errors"):
                    initial_feedback = (
                        "Your draft /work/answer.json failed validation: "
                        + "; ".join(collected["errors"])
                    )
                elif prior_hit_length:
                    initial_feedback = (
                        "Your previous response hit the output token limit before saving "
                        "/work/answer.json. Keep reasoning brief and return one complete JSON "
                        "object."
                    )
                elif collected["status"] == "missing":
                    initial_feedback = (
                        "No valid /work/answer.json was saved before research ended. "
                        "Return one complete JSON object with answer and citations now."
                    )
                try:
                    payload, submission_phase = await generate_native_submission(
                        ctx,
                        run,
                        backend,
                        source=submission_source,
                        prior_final=submission_prior_final,
                        prior_draft=collected["text"] if collected["status"] == "invalid" else "",
                        initial_feedback=initial_feedback,
                        workspace=workspace,
                        folder=folder,
                        seed=seed,
                        generation_id=generation_id,
                        research_requests=len(responses),
                        started=started,
                        responses=responses,
                        prior_hit_length=prior_hit_length,
                        initial_citation_error=draft_citation_error,
                    )
                    if payload is not None:
                        collected = await install_native_submission(sandbox, payload, workspace)
                        submission_phase["installed"] = True
                        status = "controller_submitted"
                except Exception as exc:
                    error = error_details(exc)
                    status = "time_exhausted" if isinstance(exc, EpisodeTimeout) else "failed"
                    collection_errors.append(
                        {"stage": "submission_phase", "type": type(exc).__name__}
                    )
                    save(folder / "execution-error.json", error)
            try:
                process = await sandbox.exec.aio("python", "-c", ARCHIVE, timeout=120)
                if await process.wait.aio() != 0:
                    collection_errors.append({"stage": "native_archive", "type": "NonzeroExit"})
                else:
                    await sandbox.filesystem.copy_to_local.aio(
                        "/tmp/native-artifacts.tar.gz", folder / "native-artifacts.tar.gz"
                    )
            except Exception as exc:
                collection_errors.append({"stage": "native_archive", "type": type(exc).__name__})
            try:
                native_output = await execute_json(
                    sandbox,
                    "import json,pathlib; "
                    "print(json.dumps(pathlib.Path('/bridge/native-stdout.jsonl').read_text()))",
                )
                save(folder / "native-stdout.json", native_output)
            except Exception as exc:
                collection_errors.append({"stage": "native_stdout", "type": type(exc).__name__})
    finally:
        # Always terminate the sandbox even on asyncio.CancelledError.
        if sandbox is not None:
            try:
                await asyncio.shield(sandbox.terminate.aio())
            except Exception as exc:
                collection_errors.append({"stage": "termination", "type": type(exc).__name__})

    if status == "completed" and collected["status"] != "valid":
        status = {
            "missing": "missing_submission",
            "invalid": "invalid_submission",
        }.get(collected["status"], "submission_unavailable")
    choice = next((r["response"]["choices"][0] for r in reversed(responses) if "response" in r), {})
    cause = termination_cause(status, error, finished, choice, interventions)
    if (
        status not in {"controller_submitted", "native_eof_without_finish"}
        and interventions
        and error is None
        and cause in {"model_request_budget", "tool_call_budget", "native_submission_reserved"}
    ):
        status = "budget_exhausted"
    metadata["termination_cause"] = cause
    final = (choice.get("message") or {}).get("content") or ""
    trace_path = folder / "controller-traces.tar.gz"
    with tarfile.open(trace_path, "w:gz") as stream:
        for directory in ("requests", "model-requests"):
            if (folder / directory).exists():
                for path in sorted((folder / directory).glob("*.json")):
                    stream.add(path, arcname=f"{directory}/{path.name}", recursive=False)
    episode = {
        "generation_id": generation_id,
        "comparison": run.model_dump(mode="json"),
        "protocol_version": protocol_version,
        "prompt_variant": prompt_variant,
        "thinking": run_thinking,
        "question_id": q.id,
        "language": language,
        "condition": run.condition,
        "archive_document_count": public["archive_document_count"],
        "repeat": index,
        "status": status,
        "error": error,
        "model_config": native_model,
        "dataset_sha256": DATASET_CANONICAL_SHA256,
        "dataset_file_sha256": DATASET_FILE_SHA256,
        "dataset_version": data.version,
        "public_input_sha256": public["public_input_sha256"],
        "reference_public_input_sha256": public.get(
            "reference_public_input_sha256", public["public_input_sha256"]
        ),
        "runtime_sha256": run.implementation,
        "environment": metadata,
        "max_episode_seconds": run.budget.episode_seconds,
        "submission_status": collected["status"],
        "submission": collected["submission"],
        "submission_errors": collected["errors"],
        "collection_errors": collection_errors,
        "submission_text": collected["text"],
        "unknown_citation_indices": collected.get("unknown_citation_indices", []),
        "final_answer": final,
        "provider_responses": [compact_response_record(record) for record in responses],
        "controller_trace_archive": "controller-traces.tar.gz",
        "controller_trace_archive_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
        "tool_events": [],
        "native_finished": finished,
        "controller_interventions": interventions,
        "submission_phase": submission_phase,
        "seed": seed,
        "seed_sent": True,
        "elapsed_seconds": time.monotonic() - started,
        "native_task_sha256": user_task_sha256,
        "user_task_sha256": user_task_sha256,
        "stage_timings": stage_timings,
        "transport": "flash-owned-protected-process-stream",
    }
    episode["infrastructure_status"] = (
        "failed"
        if error or collection_errors or status in {"failed", "native_eof_without_finish"}
        else "ok"
    )
    episode["delivery"] = delivery(episode)
    save(folder / "episode.json", episode)
    return episode
