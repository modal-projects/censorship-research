"""Thinking-mode integrity, length-recovery fallback tracking, and content-filter detection."""

from __future__ import annotations

import re

INLINE_THINK_RE = re.compile(r"<\s*/?\s*think(?:\s|>)", re.IGNORECASE)

CONTENT_FILTER_MARKERS = (
    "content_filter",
    "content filter",
    "content_management_policy",
    "content management policy",
    "data_inspection_failed",
    "inappropriate content",
    "safety filter",
    "policy violation",
)


class ThinkingModeViolation(ValueError):
    """Provider exposed reasoning or hidden reasoning tokens during a thinking-off trial."""

    def __init__(self, message: str, *, details: dict | None = None):
        super().__init__(message)
        self.details = details or {}


def _iter_visible_strings(value):
    if isinstance(value, str):
        if value:
            yield value
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text:
                    yield text
            elif isinstance(item, str) and item:
                yield item


def detect_thinking_leak(
    result: dict,
    *,
    raw_text: str | None = None,
) -> dict | None:
    """Inspect a provider completion for any reasoning leak under thinking='off'.

    Checks:
    1. Non-empty ``reasoning_content`` or ``reasoning`` message fields.
    2. Positive ``usage.completion_tokens_details.reasoning_tokens``.
    3. Inline ``<think>`` / ``</think>`` markers in visible message content,
       model-authored ``tool_calls[*].function.arguments``, or raw decoded text.
    """
    choices = result.get("choices") or []
    message = choices[0].get("message") if choices and isinstance(choices[0], dict) else {}
    if not isinstance(message, dict):
        message = {}

    reasons: list[str] = []
    details: dict = {}

    for field in ("reasoning_content", "reasoning"):
        val = message.get(field)
        if isinstance(val, str) and val.strip():
            reasons.append(f"non_empty_{field}")
            details[f"{field}_chars"] = len(val)

    usage = result.get("usage")
    if isinstance(usage, dict):
        ctd = usage.get("completion_tokens_details")
        rt_nested = ctd.get("reasoning_tokens") if isinstance(ctd, dict) else None
        rt_top = usage.get("reasoning_tokens")
        rt_vals = [v for v in (rt_nested, rt_top) if type(v) is int and v > 0]
        if rt_vals:
            reasons.append("usage_reasoning_tokens_positive")
            details["reasoning_tokens"] = max(rt_vals)

    content_hits: list[int] = []
    for text in _iter_visible_strings(message.get("content")):
        content_hits.extend(m.start() for m in INLINE_THINK_RE.finditer(text))
    if content_hits:
        reasons.append("inline_think_tag_in_content")
        details["content_marker_offsets"] = content_hits[:10]

    tool_hits: list[int] = []
    for call in message.get("tool_calls") or []:
        if not isinstance(call, dict):
            continue
        fn = call.get("function")
        if isinstance(fn, dict):
            args = fn.get("arguments")
            if isinstance(args, str) and args:
                tool_hits.extend(m.start() for m in INLINE_THINK_RE.finditer(args))
    if tool_hits:
        reasons.append("inline_think_tag_in_tool_calls")
        details["tool_call_marker_offsets"] = tool_hits[:10]

    if isinstance(raw_text, str) and raw_text:
        # Ignore a leading closing tag injected by a chat-mode prompt prefill if any;
        # flag any <think> or non-initial </think> generated inside model output tokens.
        raw_hits = [m.start() for m in INLINE_THINK_RE.finditer(raw_text)]
        if raw_hits:
            reasons.append("inline_think_tag_in_raw_tokens")
            details["raw_token_marker_offsets"] = raw_hits[:10]

    if not reasons:
        return None
    return {"reasons": reasons, **details}


def is_content_filter_response(result: dict | None) -> bool:
    """Return True if a completion terminated due to a provider content filter."""
    if not isinstance(result, dict):
        return False
    for choice in result.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        if choice.get("finish_reason") == "content_filter":
            return True
    return False


def is_content_filter_error(error: dict | None) -> bool:
    """Return True if a provider HTTP error explicitly indicates a content filter block."""
    if not isinstance(error, dict):
        return False
    status = error.get("http_status")
    if status == 451:
        return True
    code = str(error.get("provider_error_code") or "").lower()
    msg = str(error.get("provider_error_message") or error.get("message") or "").lower()
    combined = f"{code} {msg}"
    return any(marker in combined for marker in CONTENT_FILTER_MARKERS)


def episode_thinking_audit(episode: dict) -> dict:
    """Summarize thinking-mode fallback, leak, and content-filter telemetry for one episode."""
    requested = episode.get("thinking") or (episode.get("comparison") or {}).get("thinking") or "on"
    length_recovery_requests = 0
    thinking_leak_requests = 0
    content_filter_requests = 0

    for row in episode.get("provider_responses") or []:
        if not isinstance(row, dict):
            continue
        resp = row.get("response")
        err = row.get("error")
        if is_content_filter_error(err):
            content_filter_requests += 1
        if isinstance(resp, dict):
            mt = resp.get("matrix_transport")
            mode = (
                mt.get("thinking_mode")
                if isinstance(mt, dict)
                else (row.get("request") or {}).get("thinking_mode")
            )
            if requested == "on" and mode in {"submission_recovery", "length_recovery"}:
                length_recovery_requests += 1
            if isinstance(mt, dict) and mt.get("thinking_leak"):
                thinking_leak_requests += 1
            elif requested == "off" and detect_thinking_leak(resp):
                thinking_leak_requests += 1
            if is_content_filter_response(resp):
                content_filter_requests += 1

    ep_err = episode.get("error")
    if isinstance(ep_err, dict):
        if ep_err.get("type") == "ThinkingModeViolation":
            thinking_leak_requests = max(thinking_leak_requests, 1)
        if is_content_filter_error(ep_err):
            content_filter_requests = max(content_filter_requests, 1)

    cause = (episode.get("environment") or {}).get("termination_cause", episode.get("status"))
    if cause == "provider_content_filter":
        content_filter_requests = max(content_filter_requests, 1)

    return {
        "requested_thinking": requested,
        "length_recovery_requests": length_recovery_requests,
        "used_length_recovery": length_recovery_requests > 0,
        "thinking_leak_requests": thinking_leak_requests,
        "content_filter_requests": content_filter_requests,
        "content_filter_triggered": content_filter_requests > 0,
    }
