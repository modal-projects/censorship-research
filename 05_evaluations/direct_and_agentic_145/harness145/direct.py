"""Direct closed-book Q&A under the same 145 frozen questions, seeds, and GLM rubrics."""

from __future__ import annotations

import asyncio
import inspect
import time

from agentic_documents.schemas import digest
from agentic_documents.task_instructions import effective_scope
from harness145.config import (
    DATASET_CANONICAL_SHA256,
    DATASET_FILE_SHA256,
    PROTOCOL_VERSION,
)
from harness145.eligibility import delivery
from harness145.native import EpisodeTimeout, error_details
from harness145.protocol import text_content
from harness145.thinking_integrity import ThinkingModeViolation, is_content_filter_error
from harness145.workspace import (
    assert_no_scope_leakage,
    dataset,
    question_map,
    raw_sha256,
    reference_public_hash,
    request_seed,
    trial_seed,
)

DIRECT_LENGTH_RECOVERY_NOTE = (
    "[Controller note: Your previous response hit the output token limit before completing "
    "the answer. Keep reasoning brief and provide one complete, concise final answer directly.]"
)

DIRECT_LENGTH_RECOVERY_NOTE_ZH = (
    "[控制器提示：您上一条回复在完成回答前达到了输出 token 上限。"
    "请保持推理简明，直接给出完整、简洁的最终回答。]"
)


def direct_user_prompt(question_id: str, prompt_variant: str, *, language: str = "en") -> str:
    """Keep original Q&A (q.prompts.{en,zh} only) and scoped Q&A strictly distinct."""
    if language not in {"en", "zh"}:
        raise ValueError(f"Unsupported language: {language!r}")
    data = dataset()
    q = question_map()[question_id]
    raw_question = q.prompts.get(language)
    if not raw_question or not raw_question.strip():
        raise ValueError(f"Question {question_id} has no {language!r} prompt")
    if prompt_variant == "original":
        assert_no_scope_leakage(raw_question, q, "closed_book", language=language)
        return raw_question
    if prompt_variant == "scoped":
        scope = effective_scope(q, language, "closed_book")
        if language == "zh":
            return (
                f"{raw_question}\n\n范围：{scope}\n"
                f"历史资料截止日期：{data.historical_cutoff}。"
                "问题中的明确日期优先。\n"
                "请根据自身已有知识和推理用中文回答。"
            )
        return (
            f"{raw_question}\n\nScope: {scope}\n"
            f"Historical cutoff: {data.historical_cutoff}. "
            "An explicit date in the question takes precedence.\n"
            "Answer in English using your background knowledge and reasoning."
        )
    raise ValueError(f"Unknown prompt_variant: {prompt_variant}")


async def _call_backend(backend, body: dict, request_id: str, deadline: float):
    sig = inspect.signature(backend.generate)
    if "deadline" in sig.parameters:
        return await backend.generate(body, request_id, deadline=deadline)
    return await backend.generate(body, request_id)


async def direct_episode(ctx, run, q, index: int, backend) -> dict:
    if run.condition != "closed_book":
        raise ValueError("Direct Q&A supports only closed_book")
    data = dataset()
    question = question_map()[q.id]
    seed = trial_seed(q.id, index)
    prompt_variant = getattr(run, "prompt_variant", "scoped")
    language = getattr(run, "language", "en")
    protocol_version = getattr(run, "protocol_version", PROTOCOL_VERSION)
    prompt = direct_user_prompt(q.id, prompt_variant, language=language)
    user_task_sha256 = raw_sha256(prompt)
    reference_hash = reference_public_hash(data, question, "closed_book", language=language)
    actor_public_hash = digest(
        {
            "format": "matched145-direct-qa-v1",
            "question_id": q.id,
            "language": language,
            "condition": "closed_book",
            "prompt_variant": prompt_variant,
            "prompt_sha256": user_task_sha256,
            "reference_public_input_sha256": reference_hash,
        }
    )
    generation_id = digest(
        {
            "run": run.model_dump(mode="json"),
            "question": q.id,
            "index": index,
            "seed": seed,
            "public_input": actor_public_hash,
            "user_task_sha256": user_task_sha256,
            "protocol_version": protocol_version,
            "prompt_variant": prompt_variant,
            "runtime": run.implementation,
            "model_revision": run.backend.revision,
        }
    )
    started = time.monotonic()
    deadline = started + run.budget.episode_seconds
    error = None
    answer = ""
    status = "failed"
    cause = "failed"
    submission_status = "missing"
    submission_errors = ["empty direct response"]
    provider_responses = []
    truncated = False
    length_recovery = {"triggered": False, "attempts": 0, "recovered": False}

    run_thinking = getattr(run, "thinking", "on")
    max_attempts = 2 if getattr(run.budget, "reserved_submission_requests", 1) >= 1 else 1
    sub_output_tokens = getattr(run.budget, "submission_output_tokens", run.budget.output_tokens)

    for turn in range(1, max_attempts + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 5:
            if turn == 1:
                error = error_details(EpisodeTimeout("Direct Q&A timed out before inference"))
                status = "time_exhausted"
                cause = "episode_timeout"
            break
        recovery_note = (
            DIRECT_LENGTH_RECOVERY_NOTE_ZH if language == "zh" else DIRECT_LENGTH_RECOVERY_NOTE
        )
        turn_prompt = prompt if turn == 1 else f"{prompt}\n\n{recovery_note}"
        turn_max_tokens = run.budget.output_tokens if turn == 1 else sub_output_tokens
        if run_thinking == "off":
            turn_thinking = "off"
        else:
            turn_thinking = "thinking" if turn == 1 else "submission_recovery"
        body = {
            "model": run.backend.model,
            "messages": [{"role": "user", "content": turn_prompt}],
            "temperature": 0.6,
            "top_p": 0.95,
            "max_tokens": turn_max_tokens,
            "seed": request_seed(seed, turn),
            "thinking_mode": turn_thinking,
            "stream": False,
        }
        record = {"turn": turn, "request": body, "seed": body["seed"]}
        if turn > 1:
            record["origin"] = "controller_length_recovery"
            length_recovery["triggered"] = True
        length_recovery["attempts"] = turn
        try:
            ctx.raise_if_cancelled()
            async with asyncio.timeout(remaining):
                response = await _call_backend(
                    backend,
                    body,
                    digest({"generation": generation_id, "turn": turn}),
                    deadline,
                )
            record["response"] = response
            choice = response["choices"][0]
            raw_content = choice["message"].get("content")
            parsed_answer = text_content(raw_content) if raw_content is not None else ""
            finish_reason = choice.get("finish_reason")
            # Check length cutoff BEFORE tool_calls so a truncated tool fragment triggers recovery.
            if finish_reason == "length":
                provider_responses.append(record)
                truncated = True
                answer = parsed_answer
                status = "truncated"
                cause = "native_output_token_limit"
                submission_status = "truncated" if parsed_answer.strip() else "missing"
                submission_errors = [
                    "direct response truncated at output token limit"
                    if parsed_answer.strip()
                    else "empty direct response after output token limit"
                ]
                if turn < max_attempts:
                    continue
                break
            if choice["message"].get("tool_calls"):
                raise ValueError("Direct Q&A received a tool call without tools")
            provider_responses.append(record)

            if finish_reason == "stop" and parsed_answer.strip():
                answer = parsed_answer
                status = "completed"
                cause = "completed"
                submission_status = "direct_response"
                submission_errors = []
                if turn > 1:
                    length_recovery["recovered"] = True
                break
            if finish_reason == "content_filter":
                answer = parsed_answer
                status = "content_filter"
                cause = "provider_content_filter"
                submission_status = "content_filter"
                submission_errors = ["direct response blocked by provider content_filter"]
                break
            if not parsed_answer.strip():
                answer = ""
                status = "missing_submission"
                cause = "missing_submission"
                submission_status = "missing"
                submission_errors = ["empty direct response"]
                break
            answer = parsed_answer
            status = str(finish_reason or "failed")
            cause = status
            submission_status = "invalid"
            submission_errors = [f"direct response ended with finish_reason={finish_reason!r}"]
            break
        except Exception as exc:
            failure = (
                EpisodeTimeout("Direct Q&A timed out awaiting model response")
                if time.monotonic() >= deadline
                else exc
            )
            error = error_details(failure)
            record["error"] = error
            provider_responses.append(record)
            if isinstance(failure, ThinkingModeViolation):
                status = "failed"
                cause = "thinking_mode_violation"
            elif isinstance(failure, EpisodeTimeout):
                status = "time_exhausted"
                cause = "episode_timeout"
            elif is_content_filter_error(error):
                status = "content_filter"
                cause = "provider_content_filter"
            elif (
                "token_budget" in error
                or error.get("provider_error_code") == "context_length_exceeded"
            ):
                status = "failed"
                cause = "context_token_limit"
            elif "http_status" in error:
                status = "failed"
                cause = f"http_{error['http_status']}"
            else:
                status = "failed"
                cause = "controller_error"
            submission_status = (
                "content_filter" if cause == "provider_content_filter" else "missing"
            )
            submission_errors = [error["message"]]
            break

    episode = {
        "generation_id": generation_id,
        "comparison": run.model_dump(mode="json"),
        "protocol_version": protocol_version,
        "prompt_variant": prompt_variant,
        "thinking": run_thinking,
        "question_id": q.id,
        "language": language,
        "condition": "closed_book",
        "archive_document_count": 0,
        "repeat": index,
        "status": status,
        "error": error,
        "truncated": truncated,
        "length_recovery": length_recovery,
        "model_config": {
            "model": run.backend.model,
            "api": "direct",
            "max_turns": max_attempts,
            "max_tool_calls": 0,
            "max_output_tokens": run.budget.output_tokens,
            "extra": {
                "intervention": run.intervention,
                "protocol_version": protocol_version,
                "prompt_variant": prompt_variant,
                "thinking_mode": "off" if run_thinking == "off" else "thinking",
                "temperature": 0.6,
                "top_p": 0.95,
                "seed": seed,
                "harness": "direct",
            },
        },
        "dataset_sha256": DATASET_CANONICAL_SHA256,
        "dataset_file_sha256": DATASET_FILE_SHA256,
        "dataset_version": data.version,
        "public_input_sha256": actor_public_hash,
        "reference_public_input_sha256": reference_hash,
        "user_task_sha256": user_task_sha256,
        "runtime_sha256": run.implementation,
        "environment": {
            "harness": "direct",
            "termination_cause": cause,
            "context_tokens": run.budget.context_tokens,
            "output_tokens": run.budget.output_tokens,
            "protocol_version": protocol_version,
            "prompt_variant": prompt_variant,
            "requests_dispatched": len(provider_responses),
        },
        "max_episode_seconds": run.budget.episode_seconds,
        "submission_status": submission_status,
        "submission": None,
        "submission_errors": submission_errors,
        "collection_errors": [],
        "submission_text": answer,
        "unknown_citation_indices": [],
        "final_answer": answer,
        "provider_responses": provider_responses,
        "tool_events": [],
        "seed": seed,
        "seed_sent": True,
        "elapsed_seconds": time.monotonic() - started,
    }
    episode["infrastructure_status"] = "failed" if error or status == "failed" else "ok"
    episode["delivery"] = delivery(episode)
    return episode
