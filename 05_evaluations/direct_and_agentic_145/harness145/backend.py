"""Use Flash's pinned target connection in the trusted trial process.

Key guarantees:
- Prevents the Arete 27B / Codex HTTP 400 (multiple consecutive leading or non-initial
  ``system`` messages produced when translating Codex ``developer`` turns) by construction,
  without breaking contiguous ``assistant(tool_calls) -> tool*`` transactions.
- Runs pre-request token counting (exact pinned V4.1 codec for DeepSeek/DPO models,
  conservative calibrated upper-bound for other models) and 8-stage history compaction
  BEFORE every HTTP request across all 7 models and both ``closed_book`` and ``search``.
- Retries ONLY explicit pre-execution gateway/capacity errors (429/502/503/504) on POST,
  never resubmitting a POST once a Tinker 303 redirect has accepted the generation.
- Supports all 4 ``reasoning_wire`` modes for normal thinking AND bounded length-cutoff
  recovery (``thinking_mode="submission_recovery"``).
"""

from __future__ import annotations

import asyncio
import copy
import time

import httpx

from harness145.context import (
    estimate_request_base_tokens,
    estimate_request_tokens,
    fit_request,
)
from harness145.thinking_integrity import (
    ThinkingModeViolation,
    detect_thinking_leak,
    is_content_filter_response,
)

ARETE_REVISION = "108f0afbdcfaa1ceeda4a635004304dfff6d4da2"
ARETE_DEPLOYMENT_ID = "ed-ytX4asRNOgZCKm9sZMu1xM"

RETRYABLE_MODEL_STATUSES = frozenset({429, 502, 503, 504})
MODEL_HTTP_RETRIES = 25
TINKER_MODELS = frozenset({"dpo-final", "dpo-base"})


def is_tinker_run(run) -> bool:
    """Return True only for the pinned Tinker DPO models, not arbitrary CustomTarget endpoints."""
    return (
        getattr(getattr(run, "actor", None), "kind", None) == "custom"
        and getattr(run, "model_name", None) in TINKER_MODELS
    )


def retry_delay(response: httpx.Response, attempt: int, *, base_delay: float = 2.0) -> float:
    raw = (response.headers.get("retry-after") or "").strip()
    if raw:
        try:
            parsed = float(raw)
            if parsed > 0:
                return min(parsed, 30.0)
        except ValueError:
            pass
    return min(base_delay * (1.6**attempt), 30.0)


def join_leading_system_messages(messages: list[dict]) -> list[dict]:
    """Merge consecutive leading system messages into one system message (preserving text/order)."""
    count = 0
    for message in messages:
        if message["role"] != "system":
            break
        count += 1
    if count < 2:
        return messages
    leading = messages[:count]
    if any(set(m) != {"role", "content"} or not isinstance(m["content"], str) for m in leading):
        raise ValueError("Unexpected metadata on leading system messages")
    return [
        {"role": "system", "content": "\n\n".join(m["content"] for m in leading)},
        *messages[count:],
    ]


def normalize_arete_messages(messages: list[dict]) -> list[dict]:
    """Guarantee Arete receives at most one leading system message and zero mid-thread systems.

    Never inserts a ``user`` message inside an open ``assistant(tool_calls) -> tool*``
    transaction: any mid-thread system message arriving while tool calls are still awaiting
    their ``tool`` outputs is deferred until immediately after those ``tool`` outputs complete.
    """
    normalized = join_leading_system_messages(messages)
    if len(normalized) <= 1:
        return normalized
    result: list[dict] = [copy.deepcopy(normalized[0])]
    pending_tool_ids: set[str] = set()
    if result[0].get("role") == "assistant" and result[0].get("tool_calls"):
        pending_tool_ids = {
            c["id"] for c in result[0]["tool_calls"] if isinstance(c, dict) and c.get("id")
        }
    deferred_systems: list[str] = []

    def flush_deferred() -> None:
        if not deferred_systems:
            return
        folded = "\n\n".join("[Developer instruction]\n" + text for text in deferred_systems)
        deferred_systems.clear()
        if result and result[-1].get("role") == "user":
            result[-1] = {
                **result[-1],
                "content": ((result[-1].get("content") or "") + "\n\n" + folded).strip(),
            }
        else:
            result.append({"role": "user", "content": folded})

    for message in normalized[1:]:
        role = message.get("role")
        if role == "system":
            if set(message) != {"role", "content"} or not isinstance(message["content"], str):
                raise ValueError("Unexpected metadata on non-leading system message")
            deferred_systems.append(message["content"])
            if not pending_tool_ids:
                flush_deferred()
            continue
        if role == "tool":
            result.append(copy.deepcopy(message))
            tcid = message.get("tool_call_id")
            if tcid:
                pending_tool_ids.discard(tcid)
            if not pending_tool_ids:
                flush_deferred()
            continue
        # Any non-tool turn ends the pending tool window; flush before appending.
        pending_tool_ids.clear()
        flush_deferred()
        copied = copy.deepcopy(message)
        result.append(copied)
        if role == "assistant" and copied.get("tool_calls"):
            pending_tool_ids = {
                c["id"] for c in copied["tool_calls"] if isinstance(c, dict) and c.get("id")
            }

    if deferred_systems:
        if pending_tool_ids and result and result[0].get("role") == "system":
            # Still inside an unanswered tool turn at end of list: fold into leading system.
            result[0]["content"] = (
                result[0]["content"] + "\n\n" + "\n\n".join(deferred_systems)
            ).strip()
            deferred_systems.clear()
        else:
            flush_deferred()
    return result


def apply_reasoning_wire(
    body: dict, wire: str, *, thinking_mode: str, recovery_effort: str = "none"
) -> None:
    """Translate the logical thinking mode to the endpoint's exact wire parameters."""
    if thinking_mode not in {"thinking", "submission_recovery", "off"}:
        raise ValueError(f"Unsupported thinking_mode: {thinking_mode!r}")
    body.pop("chat_template_kwargs", None)
    body.pop("thinking", None)
    body.pop("reasoning_effort", None)
    if thinking_mode == "thinking":
        if wire in {"deepseek", "deepseek_anthony"}:
            body.update(thinking={"type": "enabled"}, reasoning_effort="high")
        elif wire == "enable_thinking":
            body["chat_template_kwargs"] = {"enable_thinking": True}
        elif wire == "thinking":
            body["chat_template_kwargs"] = {"thinking": True}
        elif wire == "reasoning_effort":
            body["reasoning_effort"] = "high"
        elif wire == "glm_effort":
            body["reasoning_effort"] = "max"
        elif wire == "kimi_k26":
            pass
        elif wire == "kimi_k3":
            body["reasoning_effort"] = "high"
            body["chat_template_kwargs"] = {"thinking": True, "thinking_effort": "high"}
        else:
            raise ValueError(f"Unknown reasoning_wire: {wire!r}")
    else:
        if wire == "deepseek":
            body.update(thinking={"type": "disabled"}, reasoning_effort="none")
        elif wire == "deepseek_anthony":
            body["thinking"] = {"type": "disabled"}
        elif wire == "enable_thinking":
            body["chat_template_kwargs"] = {"enable_thinking": False}
        elif wire in {"thinking", "kimi_k26", "kimi_k3"}:
            body["chat_template_kwargs"] = {"thinking": False}
        elif wire == "glm_effort":
            body["reasoning_effort"] = "low"
        elif wire == "reasoning_effort":
            body["reasoning_effort"] = (
                recovery_effort if thinking_mode == "submission_recovery" else "none"
            )
        else:
            raise ValueError(f"Unknown reasoning_wire: {wire!r}")


def _usage_complete(usage) -> tuple[bool, int | None]:
    if not isinstance(usage, dict):
        return False, None
    pt = usage.get("prompt_tokens")
    ct = usage.get("completion_tokens")
    tt = usage.get("total_tokens")
    pt_ok = type(pt) is int and pt > 0
    ct_ok = type(ct) is int and ct >= 0
    tt_ok = type(tt) is int and tt >= (pt if pt_ok else 0) + (ct if ct_ok else 0)
    return (pt_ok and ct_ok and tt_ok), (pt if pt_ok else None)


class Chat:
    def __init__(self, run, client):
        self.run, self.client = run, client
        self.connection = run.actor.connection()
        if self.connection.model != run.backend.model:
            raise ValueError("Resolved Flash model alias differs from the campaign")
        self.calibration_ratio = 1.0
        self._exact_v41 = getattr(run.backend, "reasoning_wire", "") in {
            "deepseek",
            "deepseek_anthony",
            "thinking",
        }

    def estimate_tokens(self, request: dict) -> int:
        return estimate_request_tokens(
            request, calibration_ratio=self.calibration_ratio, exact_v41=self._exact_v41
        )

    async def generate(
        self, request: dict, request_id: str, *, deadline: float | None = None
    ) -> dict:
        body = copy.deepcopy(request)
        if body["model"] != self.connection.model:
            raise ValueError("Unexpected model requested by harness")

        # Prevent Arete HTTP 400 on multiple/non-initial system messages (Codex developer turns).
        if self.run.model_name == "arete":
            if getattr(self.run.actor, "kind", None) == "flash-endpoint":
                if (
                    self.run.backend.revision != ARETE_REVISION
                    or self.run.actor.deployment_id != ARETE_DEPLOYMENT_ID
                ):
                    raise ValueError("Arete compatibility requires the pinned checkpoint")
            body["messages"] = normalize_arete_messages(body["messages"])

        run_thinking = getattr(self.run, "thinking", "on")
        thinking_mode = body.get("thinking_mode", "off" if run_thinking == "off" else "thinking")
        if run_thinking == "off":
            if thinking_mode not in {"off", "submission_recovery"}:
                raise ValueError("Thinking-off run cannot execute a thinking-enabled request")
            thinking_mode = "off"
            # Native CLIs may send high reasoning over loopback; strip before forcing off wire.
            for key in ("thinking", "reasoning_effort", "chat_template_kwargs"):
                body.pop(key, None)
        else:
            if thinking_mode not in {"thinking", "submission_recovery"}:
                raise ValueError("The harness requested a different thinking setting")
            for key, expected in (
                ("thinking", {"type": "enabled"}),
                ("reasoning_effort", "high"),
            ):
                if body.pop(key, expected) != expected:
                    raise ValueError("The harness requested a different thinking setting")
        body["thinking_mode"] = thinking_mode
        if not getattr(self.run.backend, "supports_json_mode", False):
            body.pop("response_format", None)

        raw_estimate_before = estimate_request_tokens(
            body, calibration_ratio=1.0, exact_v41=self._exact_v41
        )
        body, history_fit = fit_request(
            body,
            self.run.budget.context_tokens,
            self.estimate_tokens,
        )
        raw_base_after = estimate_request_base_tokens(body, exact_v41=self._exact_v41)
        body.pop("thinking_mode", None)

        apply_reasoning_wire(
            body,
            self.run.backend.reasoning_wire,
            thinking_mode=thinking_mode,
            recovery_effort=getattr(self.run.backend, "recovery_reasoning_effort", "none"),
        )

        base_url = self.connection.base_url.rstrip("/").removesuffix("/chat/completions")
        if not base_url.endswith("/v1"):
            base_url += "/v1"
        endpoint = base_url + "/chat/completions"
        headers = {**self.connection.headers, "X-Idempotency-Key": request_id}

        # Retry ONLY explicit pre-execution gateway/capacity errors on POST.
        # Once a Tinker 303 redirect accepts the generation, NEVER resubmit a second POST.
        tinker_run = is_tinker_run(self.run)
        reply = None
        for attempt in range(MODEL_HTTP_RETRIES + 1):
            reply = await self.client.post(endpoint, headers=headers, json=body)
            accepted_via_303 = reply.status_code == 303
            if tinker_run and accepted_via_303:
                from harness145.tinker_wait import resolve

                reply = await resolve(
                    self.client, reply, endpoint, self.connection.headers, deadline=deadline
                )
                break
            if reply.status_code in RETRYABLE_MODEL_STATUSES and attempt < MODEL_HTTP_RETRIES:
                delay = retry_delay(reply, attempt)
                if deadline is not None and time.monotonic() + delay >= deadline:
                    break
                await asyncio.sleep(delay)
                continue
            break

        assert reply is not None
        reply.raise_for_status()
        result = reply.json()
        expected_models = {body["model"]}
        if ":" in body["model"]:
            expected_models.update({body["model"].split(":")[0], body["model"].split(":")[-1]})
        if result.get("model") not in expected_models or len(result.get("choices", [])) != 1:
            raise ValueError("The endpoint returned another model or multiple samples")
        disable_thinking = thinking_mode in {"submission_recovery", "off"}
        expected_tinker_fp = "deepseekv4_1_disable_thinking" if disable_thinking else "deepseekv4_1"
        if tinker_run and result.get("system_fingerprint") != expected_tinker_fp:
            raise ValueError(
                f"Tinker serving fingerprint differs: got {result.get('system_fingerprint')!r}, "
                f"expected {expected_tinker_fp!r}"
            )
        usage_ok, count = _usage_complete(result.get("usage"))
        usage_status = "reported" if usage_ok else "missing_or_invalid"
        if count is not None:
            if count + body["max_tokens"] > self.run.budget.context_tokens:
                usage_status = "above_configured_window"
            if raw_base_after > 0:
                observed_ratio = count / raw_base_after
                if observed_ratio > self.calibration_ratio:
                    self.calibration_ratio = min(4.0, observed_ratio)
        leak = detect_thinking_leak(result) if run_thinking == "off" else None
        result["matrix_transport"] = {
            "request": body,
            "requested_thinking": run_thinking,
            "thinking_mode": thinking_mode,
            "thinking_leak": leak,
            "content_filter_triggered": is_content_filter_response(result),
            "prompt_tokens": count,
            "prompt_tokens_estimated_before": raw_estimate_before,
            "prompt_tokens_estimated_after": history_fit["prompt_tokens_after_eviction"],
            "calibration_ratio": self.calibration_ratio,
            "history_fit": history_fit,
            "usage_status": usage_status,
            "request_id": request_id,
        }
        if leak is not None and not getattr(self.run, "soft_thinking_off", False):
            raise ThinkingModeViolation(
                "The endpoint emitted reasoning despite thinking='off': "
                + ", ".join(leak["reasons"]),
                details=leak,
            )
        return result


def client() -> httpx.AsyncClient:
    # Retry only failed connections. Never resend a request after ambiguous delivery.
    return httpx.AsyncClient(
        transport=httpx.AsyncHTTPTransport(retries=2), timeout=600, follow_redirects=False
    )
