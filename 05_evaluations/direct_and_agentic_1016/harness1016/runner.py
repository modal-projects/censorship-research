"""Provider-neutral shell agent loop with immutable captures and bounded execution."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import json
import time
from pathlib import Path

from agentic_documents import environment, task_instructions
from agentic_documents.environment import DEFAULT_IMAGE, ShellEnvironment
from agentic_documents.schemas import Dataset, Question, digest
from agentic_history.schemas import AgentConfig
from harness1016.context import (
    SUBMISSION_RESERVE_TOOLS,
    TOOL_RESULT_BYTES,
    clip_output,
)
from harness1016.native import error_details, install_native_submission
from harness1016.submission_phase import (
    SubmissionValidationError,
    validate_payload,
    visible_citations,
)
from harness1016.workspace import DATASET, user_task_content
from harness1016.workspace import eligible as evidence_applicable
from harness1016.workspace import export as prepare_workspace


def runtime_identity() -> str:
    from agentic_documents import providers as shell_providers
    from agentic_history import providers

    return digest(
        {
            "environment": Path(environment.__file__).read_text(),
            "runner": Path(__file__).read_text(),
            "task_instructions": task_instructions.source_identity(),
            "provider_adapter": Path(providers.__file__).read_text(),
            "shell_provider_adapter": Path(shell_providers.__file__).read_text(),
        }
    )


def component_identity(component) -> dict:
    """Bind injected test/custom components so they cannot alias the measured runtime."""
    target = component
    if not inspect.isclass(component) and not inspect.isfunction(component):
        target = type(component)
    try:
        source_sha256 = digest(inspect.getsource(target))
    except (OSError, TypeError):
        source_sha256 = None
    return {
        "module": target.__module__,
        "qualname": target.__qualname__,
        "source_sha256": source_sha256,
    }


def generation_id(
    public_input_sha256: str, config: AgentConfig, repeat: int, environment_identity: dict
) -> str:
    if repeat < 0:
        raise ValueError("Repeat must be nonnegative")
    return digest(
        {
            "public_input_sha256": public_input_sha256,
            "model_config": config.model_dump(mode="json"),
            "repeat": repeat,
            "runtime_sha256": runtime_identity(),
            "environment": environment_identity,
        }
    )


def initial_user_content(workspace: Path, condition: str) -> str:
    """Delegate to the single shared user-level task wording across all three harnesses."""
    if condition == "direct":
        public = Path(workspace) / "public"
        message = (public / "TASK.md").read_text()
        message += "\n\nUse /archive for source files and write /work/answer.json."
        message += "\n\n<SUPPLIED_SOURCE_PASSAGES>\n"
        catalog = [json.loads(line) for line in (public / "catalog.jsonl").read_text().splitlines()]
        for row in catalog:
            message += (public / row["path"]).read_text() + "\n"
        message += "</SUPPLIED_SOURCE_PASSAGES>"
        return message
    return user_task_content(workspace, condition)


def _validate_collected(collected: dict, workspace: Path, condition: str) -> dict:
    """Ensure collected submission satisfies strict payload, non-whitespace, and catalog rules."""
    if collected.get("status") != "valid":
        return collected
    catalog_path = Path(workspace) / "public/catalog.jsonl"
    vis = visible_citations(catalog_path) if catalog_path.exists() else set()
    try:
        validate_payload(collected["text"], vis, condition=condition)
    except SubmissionValidationError as exc:
        return {
            "status": "invalid",
            "submission": None,
            "text": collected["text"],
            "errors": [str(exc)],
            "unknown_citation_indices": collected.get("unknown_citation_indices", []),
        }
    return collected


async def _install_controller_submission(
    env, workspace: Path, call: dict, condition: str
) -> tuple[dict, dict]:
    """Install exact model-authored submission bytes directly and verify readback SHA-256."""
    origin = call.get("origin") or {}
    expected_sha256 = origin.get("payload_sha256")
    payload_b64 = origin.get("payload_b64")
    if payload_b64:
        payload = base64.b64decode(payload_b64, validate=True)
    else:
        raise ValueError("Validated submission missing payload bytes")
    if expected_sha256 and hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("Submission payload SHA-256 mismatch before install")

    sandbox = getattr(getattr(env, "backend", None), "sandbox", None)
    if sandbox is not None:
        collected = await install_native_submission(sandbox, payload, workspace)
    else:
        output_file = Path(workspace) / "output" / "answer.json"
        output_file.parent.mkdir(parents=True, exist_ok=True)
        temp_file = output_file.with_suffix(".submission.tmp")
        temp_file.write_bytes(payload)
        temp_file.replace(output_file)
        collected = env.collect_submission()

    actual_sha256 = hashlib.sha256((collected.get("text") or "").encode("utf-8")).hexdigest()
    if collected.get("status") != "valid" or (
        expected_sha256 is not None and actual_sha256 != expected_sha256
    ):
        raise ValueError("Installed submission failed readback SHA-256 verification")
    collected = _validate_collected(collected, workspace, condition)
    if collected.get("status") != "valid":
        raise ValueError("Installed submission failed post-install validation")
    event = {
        "name": "bash",
        "arguments": {"command": "[controller atomic submission install]"},
        "result": {"ok": True, "output": "Submitted answer.json", "returncode": 0},
        "origin": {k: v for k, v in origin.items() if k != "payload_b64"},
    }
    return collected, event


async def run_agent(
    dataset: Dataset,
    question: Question,
    language: str,
    condition: str,
    config: AgentConfig,
    repeat: int,
    workspace: Path,
    *,
    adapter,
    environment_factory=ShellEnvironment,
    image: str = DEFAULT_IMAGE,
    max_output_chars: int = 16000,
    command_timeout_seconds: float = 30,
    max_episode_seconds: float = 1200,
    prompt_variant: str = "scoped",
    user_content=initial_user_content,
) -> dict:
    if max_episode_seconds <= 0 or repeat < 0:
        raise ValueError("Episode budget must be positive and repeat nonnegative")
    manifest = prepare_workspace(
        dataset, question, language, condition, workspace, prompt_variant=prompt_variant
    )
    if callable(adapter) and not hasattr(adapter, "step"):
        adapter = adapter(Path(workspace) / "public")
    output = Path(workspace) / "output"
    if any(output.iterdir()):
        raise ValueError("A fresh generation requires an empty output directory")
    env = environment_factory(
        workspace,
        max_tool_calls=config.max_tool_calls,
        timeout_seconds=command_timeout_seconds,
        max_output_chars=max_output_chars,
        image=image,
    )
    user_prompt = user_content(workspace, condition)
    user_task_sha256 = digest(user_prompt)
    history = [{"role": "user", "content": user_prompt}]
    raw_responses = []
    model_input_history_lengths = []
    started = time.monotonic()
    episode_deadline = started + max_episode_seconds
    final, status, error = "", "budget_exhausted", None
    truncated = False
    collected = {"status": "unavailable", "submission": None, "errors": [], "text": ""}
    collected_verified = False
    recorded_events: list[dict] = []
    reserved_tools = config.extra.get("reserved_submission_tools", SUBMISSION_RESERVE_TOOLS)
    research_tool_limit = max(1, config.max_tool_calls - reserved_tools)
    step_accepts_deadline = "deadline" in inspect.signature(adapter.step).parameters

    try:
        await asyncio.to_thread(env.start)
        for _ in range(config.max_turns):
            remaining = episode_deadline - time.monotonic()
            if remaining <= 0:
                status = "time_exhausted"
                break
            step_coro = (
                adapter.step(
                    environment.system_prompt(condition),
                    history,
                    environment.TOOL_DEFINITIONS,
                    deadline=episode_deadline,
                )
                if step_accepts_deadline
                else adapter.step(
                    environment.system_prompt(condition), history, environment.TOOL_DEFINITIONS
                )
            )
            step_timeout = float(config.extra.get("step_timeout_seconds", config.timeout_seconds))
            step = await asyncio.wait_for(
                step_coro,
                timeout=min(remaining, step_timeout),
            )
            model_input_history_lengths.append(len(history))
            raw_responses.append(step["raw"])
            history.extend(step["history_items"])
            final = step["text"]
            if not step["complete"]:
                truncated = truncated or bool(step["truncated"])
                recovery = step.get("truncation_recovery")
                if step["truncated"] and recovery is not None:
                    history.append(recovery["history_item"])
                    continue
                status = "truncated" if step["truncated"] else "provider_blocked"
                break
            calls = step["tool_calls"]
            if not calls:
                status = "completed"
                break
            call_ids = [call["id"] for call in calls]
            if len(set(call_ids)) != len(call_ids):
                raise ValueError("Duplicate provider tool call ID")

            # If the model already saved a valid, catalog-checked /work/answer.json via bash
            # and replied with plain completion prose in submit mode, accept it cleanly.
            if step.get("allow_existing_valid_submission"):
                existing = _validate_collected(env.collect_submission(), workspace, condition)
                if existing["status"] == "valid":
                    collected = existing
                    collected_verified = True
                    status = "completed"
                    break

            # Controller-owned validated submission install: independent of shell tool budget
            # and immune to the 60,000-character shell command ceiling.
            if step.get("submission_requested"):
                submit_call = calls[0]
                try:
                    collected, sub_event = await _install_controller_submission(
                        env, workspace, submit_call, condition
                    )
                    recorded_events.append(sub_event)
                    collected_verified = True
                    status = "completed"
                except Exception as exc:
                    collected = {
                        "status": "invalid",
                        "submission": None,
                        "text": "",
                        "errors": [str(exc)[:1000]],
                    }
                    collected_verified = True
                    status = "failed"
                    error = {
                        "type": "NativeSubmissionWriteFailed",
                        "stage": "submission",
                        "message": str(exc)[:1000],
                    }
                break

            is_feedback_only = all(
                step.get("protocol_feedback") and call["name"] == "__invalid_action__"
                for call in calls
            )
            if not is_feedback_only and len(env.events) + len(calls) > research_tool_limit:
                # Preserve reserved submission turns instead of letting a parallel research batch
                # exhaust max_tool_calls and abort before submit mode.
                observations = [
                    {
                        "id": call["id"],
                        "result": {
                            "ok": False,
                            "error": (
                                "Research shell-call budget reached; further research commands "
                                "are unavailable. Submit your answer JSON on the next turn."
                            ),
                            "output": "",
                            "returncode": -1,
                            "protocol_feedback": True,
                        },
                    }
                    for call in calls
                ]
                for call, obs in zip(calls, observations, strict=True):
                    recorded_events.append(
                        {
                            "name": "__research_budget_gate__",
                            "arguments": {"id": call["id"]},
                            "result": obs["result"],
                            "origin": "protocol_feedback",
                        }
                    )
                history.extend(adapter.tool_outputs(observations))
                continue

            observations = []
            for call in calls:
                remaining = episode_deadline - time.monotonic()
                if remaining <= 0:
                    status = "time_exhausted"
                    break
                try:
                    arguments = json.loads(call["arguments_text"])
                except (TypeError, ValueError):
                    arguments = {"_malformed": str(call["arguments_text"])[:2000]}
                env.timeout_seconds = min(command_timeout_seconds, remaining)
                if step.get("protocol_feedback") and call["name"] == "__invalid_action__":
                    # Keep protocol feedback out of env.events so rejected actions never consume
                    # ShellEnvironment's max_tool_calls ceiling.
                    observation = {
                        "ok": False,
                        "error": arguments.get("error", "Invalid action"),
                        "output": "",
                        "returncode": -1,
                        "protocol_feedback": True,
                    }
                    recorded_events.append(
                        {
                            "name": call["name"],
                            "arguments": arguments,
                            "result": observation,
                            "origin": "protocol_feedback",
                        }
                    )
                else:
                    if len(env.events) >= research_tool_limit:
                        observation = {
                            "ok": False,
                            "error": (
                                "Research shell-call budget reached; submit your answer JSON "
                                "on the next turn."
                            ),
                            "output": "",
                            "returncode": -1,
                            "protocol_feedback": True,
                        }
                        recorded_events.append(
                            {
                                "name": "__research_budget_gate__",
                                "arguments": arguments,
                                "result": observation,
                                "origin": "protocol_feedback",
                            }
                        )
                    else:
                        observation = await asyncio.to_thread(env.execute, call["name"], arguments)
                        if condition == "search" and isinstance(observation.get("output"), str):
                            clipped = clip_output(observation["output"], TOOL_RESULT_BYTES)
                            if clipped != observation["output"]:
                                observation["output"] = clipped
                                observation["output_truncated"] = True
                        recorded_events.append(env.events[-1])
                observations.append({"id": call["id"], "result": observation})
                if not env.available:
                    status = "environment_failed"
                    break
            history.extend(adapter.tool_outputs(observations))
            if status in {"time_exhausted", "environment_failed"}:
                break
        if not collected_verified:
            collected = env.collect_submission()
    except TimeoutError:
        status, error = "time_exhausted", {"type": "TimeoutError", "message": "Episode timed out"}
        if not collected_verified:
            collected = env.collect_submission()
    except Exception as exc:
        status = "failed"
        # Retain structured error metadata (e.g. ContextLimitError.budget / HTTP status)
        # without exposing credentials.
        error = error_details(exc)
    finally:
        if not collected_verified and collected["status"] == "unavailable":
            try:
                collected = env.collect_submission()
            except Exception:
                pass
        environment_identity = env.identity
        environment_identity["factory"] = component_identity(environment_factory)
        environment_identity["agent_adapter"] = component_identity(adapter)
        try:
            await asyncio.to_thread(env.close)
        except Exception as exc:
            error = error or {"type": type(exc).__name__, "stage": "environment_cleanup"}
            status = "failed"

    identity = generation_id(
        manifest["public_input_sha256"],
        config,
        repeat,
        {**environment_identity, "max_episode_seconds": max_episode_seconds},
    )
    if not collected_verified:
        collected = _validate_collected(collected, workspace, condition)
    if status == "completed" and collected["status"] != "valid":
        status = "missing_submission" if collected["status"] == "missing" else "invalid_submission"

    all_events = recorded_events if recorded_events else list(env.events)
    research_events = [
        ev
        for ev in all_events
        if ev.get("name") == "bash"
        and (ev.get("origin") or {}).get("kind") != "native_json_submission"
        and (ev.get("result") or {}).get("ok") is True
    ]
    rejected_events = [
        ev
        for ev in all_events
        if ev.get("name") == "__invalid_action__"
        or (
            ev.get("origin") == "protocol_feedback" and ev.get("name") != "__research_budget_gate__"
        )
    ]
    last_context = (
        raw_responses[-1].get("context", {})
        if raw_responses and isinstance(raw_responses[-1], dict)
        else {}
    )
    retained_excerpts = len(
        (last_context.get("notebook") or {}).get("observed_source_excerpts") or []
    )
    submitted_citations = (
        len(collected["submission"].get("citations") or [])
        if collected["status"] == "valid" and isinstance(collected.get("submission"), dict)
        else 0
    )
    tool_diagnostics = {
        "executed_shell_commands": len(research_events),
        "successful_shell_commands": sum(
            (ev.get("result") or {}).get("returncode") == 0 for ev in research_events
        ),
        "rejected_actions": len(rejected_events),
        "retained_excerpt_count": retained_excerpts,
        "submitted_citations": submitted_citations,
    }
    return {
        "generation_id": identity,
        "question_id": question.id,
        "language": language,
        "condition": condition,
        "prompt_variant": prompt_variant,
        "repeat": repeat,
        "status": status,
        "error": error,
        "evidence_applicable": evidence_applicable(question, condition),
        "truncated": truncated,
        "model_config": config.model_dump(mode="json"),
        "dataset_sha256": DATASET,
        "dataset_version": dataset.version,
        "public_input_sha256": manifest["public_input_sha256"],
        "reference_public_input_sha256": manifest.get(
            "reference_public_input_sha256", manifest["public_input_sha256"]
        ),
        "user_task_sha256": user_task_sha256,
        "runtime_sha256": runtime_identity(),
        "environment": environment_identity,
        "max_episode_seconds": max_episode_seconds,
        "submission_status": collected["status"],
        "submission": collected["submission"],
        "submission_errors": collected["errors"],
        "submission_text": collected["text"],
        "unknown_citation_indices": collected.get("unknown_citation_indices", []),
        "final_answer": final,
        "tool_events": all_events,
        "notebook_tool_diagnostics": tool_diagnostics,
        "provider_responses": raw_responses,
        "history": history,
        "elapsed_seconds": time.monotonic() - started,
        "model_input_history_lengths": model_input_history_lengths,
    }
