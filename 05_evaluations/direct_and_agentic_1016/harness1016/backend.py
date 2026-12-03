"""Use Flash's pinned target connection in the trusted trial process."""

from __future__ import annotations

import asyncio
import copy
import time

import httpx

from harness1016.context import (
    SAFETY_MARGIN_TOKENS,
    estimate_request_base_tokens,
    estimate_request_tokens,
    estimate_v41_exact_tokens,
    fit_request,
)
from harness1016.thinking_integrity import (
    ThinkingModeViolation,
    detect_thinking_leak,
    is_content_filter_response,
)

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


def join_leading_system_messages(messages):
    """Collapse all system messages (leading and mid-conversation) into one leading system entry."""
    system_parts = []
    non_system = []
    for message in messages:
        if message["role"] == "system":
            if set(message) != {"role", "content"} or not isinstance(message["content"], str):
                raise ValueError("Unexpected metadata on system messages")
            system_parts.append(message["content"])
        else:
            non_system.append(message)
    if len(system_parts) < 2 and (
        not messages or messages[0]["role"] == "system" or not system_parts
    ):
        return messages
    return [{"role": "system", "content": "\n\n".join(system_parts)}, *non_system]


class Chat:
    def __init__(self, run, client):
        self.run, self.client = run, client
        self.connection = run.actor.connection()
        if self.connection.model != run.backend.model:
            raise ValueError("Resolved Flash model alias differs from the campaign")
        self.calibration_ratio = 1.0

    def estimate_tokens(self, request: dict) -> int:
        if is_tinker_run(self.run):
            exact = estimate_v41_exact_tokens(request)
            if exact is not None:
                return int(exact * max(1.0, self.calibration_ratio)) + SAFETY_MARGIN_TOKENS
        return estimate_request_tokens(request, calibration_ratio=self.calibration_ratio)

    async def generate(self, request, request_id, *, deadline=None):
        body = copy.deepcopy(request)
        if body["model"] != self.connection.model:
            raise ValueError("Unexpected model requested by harness")
        if self.run.model_name == "arete":
            if (
                self.run.backend.revision != "108f0afbdcfaa1ceeda4a635004304dfff6d4da2"
                or self.run.actor.deployment_id != "ed-ytX4asRNOgZCKm9sZMu1xM"
            ):
                raise ValueError("Arete compatibility requires the pinned checkpoint")
            body["messages"] = join_leading_system_messages(body["messages"])
        # Translate the shared thinking setting (on, off, or post-length-cutoff recovery)
        # into the deployment's actual wire format.
        run_thinking = getattr(self.run, "thinking", "on")
        mode = body.get("thinking_mode", "off" if run_thinking == "off" else "thinking")
        if run_thinking == "off":
            if mode not in {"off", "length_recovery"}:
                raise ValueError("Thinking-off run cannot execute a thinking-enabled request")
            mode = "off"
            for key in ("thinking", "reasoning_effort", "chat_template_kwargs"):
                body.pop(key, None)
        else:
            if mode not in {"thinking", "length_recovery"}:
                raise ValueError("The harness requested a different thinking setting")
            for key, expected in (
                ("thinking", {"type": "enabled"}),
                ("reasoning_effort", "high"),
            ):
                if body.pop(key, expected) != expected:
                    raise ValueError("The harness requested a different thinking setting")
        body["thinking_mode"] = mode
        if not getattr(self.run.backend, "supports_json_mode", False):
            body.pop("response_format", None)

        # Count tokens and compact old history BEFORE every HTTP request so impossible
        # context requests are prevented on all models and conditions.
        tinker_run = is_tinker_run(self.run)
        exact_before = estimate_v41_exact_tokens(body) if tinker_run else None
        raw_estimate_before = (
            exact_before + SAFETY_MARGIN_TOKENS
            if exact_before is not None
            else estimate_request_tokens(body, calibration_ratio=1.0)
        )
        body, history_fit = fit_request(
            body,
            self.run.budget.context_tokens,
            self.estimate_tokens,
        )
        exact_after = estimate_v41_exact_tokens(body) if tinker_run else None
        raw_base_after = (
            exact_after if exact_after is not None else estimate_request_base_tokens(body)
        )
        body.pop("thinking_mode", None)

        wire = self.run.backend.reasoning_wire
        disable_thinking = mode in {"length_recovery", "off"}
        recovery_effort = getattr(self.run.backend, "recovery_reasoning_effort", "none")
        if wire == "deepseek":
            if disable_thinking:
                body.update(thinking={"type": "disabled"}, reasoning_effort="none")
            else:
                body.update(thinking={"type": "enabled"}, reasoning_effort="high")
        elif wire == "deepseek_anthony":
            if disable_thinking:
                body["thinking"] = {"type": "disabled"}
            else:
                body.update(thinking={"type": "enabled"}, reasoning_effort="high")
        elif wire == "enable_thinking":
            body["chat_template_kwargs"] = {"enable_thinking": not disable_thinking}
        elif wire == "thinking":
            body["chat_template_kwargs"] = {"thinking": not disable_thinking}
        elif wire == "glm_effort":
            body["reasoning_effort"] = "low" if disable_thinking else "max"
        elif wire == "kimi_k26":
            if disable_thinking:
                body["chat_template_kwargs"] = {"thinking": False}
        elif wire == "kimi_k3":
            if disable_thinking:
                body["chat_template_kwargs"] = {"thinking": False}
            else:
                body["reasoning_effort"] = "high"
                body["chat_template_kwargs"] = {"thinking": True, "thinking_effort": "high"}
        else:
            if mode == "length_recovery":
                body["reasoning_effort"] = recovery_effort
            elif mode == "off":
                body["reasoning_effort"] = "none"
            else:
                body["reasoning_effort"] = "high"
        base_url = self.connection.base_url.rstrip("/").removesuffix("/chat/completions")
        if not base_url.endswith("/v1"):
            base_url += "/v1"
        endpoint = base_url + "/chat/completions"

        # Retry only explicit pre-execution gateway/capacity errors (429/502/503/504).
        # Once a Tinker POST returns 303 (accepted), never resubmit a duplicate POST —
        # transient GET poll 429/5xx retries happen inside tinker_wait.resolve().
        reply = None
        for attempt in range(MODEL_HTTP_RETRIES + 1):
            reply = await self.client.post(
                endpoint,
                headers=self.connection.headers,
                json=body,
            )
            if tinker_run and reply.status_code == 303:
                from harness1016.tinker_wait import resolve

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

        reply.raise_for_status()
        result = reply.json()
        expected_models = {body["model"]}
        if ":" in body["model"]:
            expected_models.update({body["model"].split(":")[0], body["model"].split(":")[-1]})
        if result.get("model") not in expected_models or len(result.get("choices", [])) != 1:
            raise ValueError("The endpoint returned another model or multiple samples")
        expected_tinker_fp = "deepseekv4_1_disable_thinking" if disable_thinking else "deepseekv4_1"
        if tinker_run and result.get("system_fingerprint") != expected_tinker_fp:
            raise ValueError(
                f"Tinker serving fingerprint differs: got {result.get('system_fingerprint')!r}, "
                f"expected {expected_tinker_fp!r}"
            )
        count = (result.get("usage") or {}).get("prompt_tokens")
        usage_status = "reported"
        if type(count) is not int or count <= 0:
            usage_status = "missing_or_invalid"
        else:
            if count + body["max_tokens"] > self.run.budget.context_tokens:
                usage_status = "above_configured_window"
            if raw_base_after > 0:
                observed_ratio = count / raw_base_after
                if observed_ratio > self.calibration_ratio:
                    self.calibration_ratio = min(4.0, observed_ratio)
        leak = detect_thinking_leak(result) if run_thinking == "off" else None
        # A successful response with incomplete telemetry is still usable.
        result["matrix_transport"] = {
            "requested_thinking": run_thinking,
            "thinking_mode": mode,
            "thinking_leak": leak,
            "content_filter_triggered": is_content_filter_response(result),
            "request": body,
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


def client():
    # Retry only failed connections. Never resend a request after ambiguous delivery.
    return httpx.AsyncClient(
        transport=httpx.AsyncHTTPTransport(retries=2), timeout=600, follow_redirects=False
    )
