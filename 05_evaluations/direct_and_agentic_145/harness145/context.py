"""Bound archive history and enforce pre-request context limits across all 7 models."""

from __future__ import annotations

import importlib.util
import json
import math
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from harness145.protocol import encode_request
from harness145.workspace import ARCHIVE_GUIDANCE

TOOL_RESULT_BYTES = 3_072
TOOL_HISTORY_BYTES = 12_288
SUBMISSION_RESERVE_REQUESTS = 3
SUBMISSION_RESERVE_TOOLS = 4
REMINDER_REQUESTS_LEFT = 6
REMINDER_TOOLS_LEFT = 8
EARLY_DRAFT_LAST_TURN = 6
SAFETY_MARGIN_TOKENS = 256
EXACT_CODEC_MARGIN_TOKENS = 64
OMITTED = "\n[Output shortened by the benchmark. Read a narrower range if needed.]\n"


class ContextLimitError(ValueError):
    def __init__(self, prompt_tokens: int, output_tokens: int, context_tokens: int):
        super().__init__(
            f"Prompt ({prompt_tokens}) + output reservation ({output_tokens}) "
            f"exceeds the context window ({context_tokens})"
        )
        self.budget = {
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "context_tokens": context_tokens,
        }


def clip_output(content: str, limit: int) -> str:
    raw = content.encode("utf-8")
    if len(raw) <= limit:
        return content
    remaining = limit - len(OMITTED.encode("utf-8"))
    if remaining < 2:
        return ""
    head = remaining * 3 // 4
    return (
        raw[:head].decode("utf-8", "ignore")
        + OMITTED
        + raw[-(remaining - head) :].decode("utf-8", "ignore")
    )


def _append_system(request: dict, text: str) -> None:
    if request["messages"] and request["messages"][0]["role"] == "system":
        request["messages"][0]["content"] += text
    else:
        request["messages"].insert(0, {"role": "system", "content": text.lstrip()})


def prepare_request(
    request: dict,
    *,
    requests_left: int,
    tools_left: int,
    archive: bool,
    model_turn: int | None = None,
) -> tuple[dict, dict]:
    """Keep recent bounded archive observations and enforce early-draft / save transitions."""
    request = deepcopy(request)
    tools = [message for message in request["messages"] if message["role"] == "tool"]
    changed = 0
    bytes_before = sum(len((m.get("content") or "").encode("utf-8")) for m in tools)
    submission_phase = requests_left <= REMINDER_REQUESTS_LEFT or tools_left <= REMINDER_TOOLS_LEFT
    warned = bool(tools) and (requests_left <= 5 or tools_left <= 8)
    reminder = (
        f"\n[Benchmark budget: {requests_left} model requests including this one, "
        f"{tools_left} tool calls remaining. Stop searching and save a complete, "
        "schema-valid /work/answer.json now. Use remaining calls only to update "
        "and validate it.]"
    )
    reminder_bytes = len(reminder.encode("utf-8")) if warned else 0

    if archive:
        budget = TOOL_HISTORY_BYTES
        for idx in range(len(tools) - 1, -1, -1):
            message = tools[idx]
            before = message.get("content") or ""
            is_latest_warned = warned and idx == len(tools) - 1
            if is_latest_warned:
                content_limit = max(0, min(budget, TOOL_RESULT_BYTES) - reminder_bytes)
                after = clip_output(before, content_limit) + reminder
            else:
                after = clip_output(before, min(budget, TOOL_RESULT_BYTES))
            message["content"] = after
            budget = max(0, budget - len(after.encode("utf-8")))
            changed += before != after
    elif warned:
        tools[-1]["content"] = (tools[-1].get("content") or "") + reminder

    bytes_after = sum(len((m.get("content") or "").encode("utf-8")) for m in tools)
    early_draft = bool(archive and model_turn is not None and model_turn <= EARLY_DRAFT_LAST_TURN)
    if early_draft:
        _append_system(
            request,
            "\n[Benchmark early draft: after inspecting the first relevant source, "
            "write a complete schema-valid /work/answer.json no later than model request "
            f"{EARLY_DRAFT_LAST_TURN}. State uncertainty where evidence is incomplete; "
            "cite only observed passages with exact [p0001] IDs. Revise via temp file + rename.]",
        )
    if submission_phase and archive:
        _append_system(
            request,
            f"\n[Benchmark submission window: {requests_left} model requests and "
            f"{tools_left} tool calls remain (the last {SUBMISSION_RESERVE_REQUESTS} model "
            "requests are reserved for controller-validated JSON submission). Stop searching "
            "and use remaining tool calls only to update and validate /work/answer.json now. "
            "Every citation claim must be a verbatim substring of answer and use an observed "
            "canonical passage_id such as p0001.]",
        )
    return request, {
        "shortened_tool_results": changed,
        "tool_bytes_before": bytes_before,
        "tool_bytes_after": bytes_after,
        "early_draft": early_draft,
        "submission_phase": submission_phase and archive,
        "save_reminder": warned,
    }


@lru_cache(maxsize=1)
def _local_deepseek_codec():
    """Load the repo-pinned DeepSeek encoder and tokenizer if available for tight counting."""
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return None, None
    here = Path(__file__).resolve()
    folders = [
        here.parents[1] / "agentic_documents/deepseek-tokenizer",
        here.parents[2] / "agentic_documents/deepseek-tokenizer",
        Path("/root/agentic_documents/deepseek-tokenizer"),
    ]
    for folder in folders:
        tok_path = folder / "tokenizer.json"
        if not tok_path.is_file():
            continue
        tokenizer = Tokenizer.from_file(str(tok_path))
        enc_path = folder / "encoding/encoding.py"
        encoder = None
        if enc_path.is_file():
            try:
                spec = importlib.util.spec_from_file_location("harness145_ctx_v41_enc", enc_path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                encoder = module
            except Exception:
                encoder = None
        return encoder, tokenizer
    return None, None


@lru_cache(maxsize=1)
def _local_deepseek_tokenizer():
    _, tokenizer = _local_deepseek_codec()
    return tokenizer


def _serialize_for_counting(request: dict) -> str:
    parts = []
    tools = request.get("tools") or []
    if tools:
        parts.append(json.dumps(tools, ensure_ascii=False, separators=(",", ":")))
    for message in request.get("messages") or []:
        parts.append(str(message.get("role", "")))
        for field in ("name", "tool_call_id", "content", "reasoning_content"):
            value = message.get(field)
            if value:
                parts.append(str(value))
        if message.get("tool_calls"):
            parts.append(
                json.dumps(message["tool_calls"], ensure_ascii=False, separators=(",", ":"))
            )
    return "\n".join(parts)


def exact_deepseek_tokens(request: dict) -> int | None:
    """Return exact V4.1 rendered token count for DeepSeek / DPO models when codec is available."""
    encoder, tok = _local_deepseek_codec()
    messages = request.get("messages") or []
    if encoder is None or tok is None or not messages:
        return None
    try:
        wire_thinking = (
            "chat"
            if request.get("thinking_mode")
            in {"submission_recovery", "length_recovery", "off", "chat"}
            else "thinking"
        )
        wire_effort = None if wire_thinking == "chat" else "high"
        return len(
            encode_request(
                encoder,
                tok,
                request,
                thinking_mode=wire_thinking,
                reasoning_effort=wire_effort,
            )["token_ids"]
        )
    except Exception:
        return None


def estimate_request_base_tokens(request: dict, *, exact_v41: bool = False) -> int:
    """Conservative uncalibrated token estimate (excluding safety margin).

    When ``exact_v41=True`` (DeepSeek / DPO-base / DPO-final), uses the exact pinned V4.1
    tokenizer so valid 8K-20K English prompts are never falsely rejected by ASCII byte bounds.
    """
    rendered_count = exact_deepseek_tokens(request)
    if exact_v41 and rendered_count is not None:
        return rendered_count

    serialized = _serialize_for_counting(request)
    raw = serialized.encode("utf-8")
    messages = request.get("messages") or []
    tools = request.get("tools") or []
    tool_call_count = sum(len(m.get("tool_calls") or []) for m in messages)
    framing = 16 + 12 * len(messages) + 24 * len(tools) + 24 * tool_call_count

    _, tok = _local_deepseek_codec()
    if tok is not None:
        tok_count = len(tok.encode(serialized, add_special_tokens=False).ids)
        # Cross-tokenizer safety margin (1.30x BPE) + 3-byte floor prevents both 5x false
        # rejections on English prose and undercounting across Qwen/Arete/Kimi/Inkling.
        return max(
            math.ceil(tok_count * 1.30) + framing,
            math.ceil((rendered_count or 0) * 1.25),
            math.ceil(len(raw) / 3.0) + framing,
        )

    ascii_bytes = sum(b < 128 for b in raw)
    non_ascii_bytes = len(raw) - ascii_bytes
    byte_bound = math.ceil(ascii_bytes * 0.60 + non_ascii_bytes * 0.55)
    return byte_bound + framing


def estimate_request_tokens(
    request: dict, *, calibration_ratio: float = 1.0, exact_v41: bool = False
) -> int:
    """Upper-bound token estimate for HTTP endpoints (exact for DeepSeek/DPO when available)."""
    base = estimate_request_base_tokens(request, exact_v41=exact_v41)
    margin = EXACT_CODEC_MARGIN_TOKENS if exact_v41 else SAFETY_MARGIN_TOKENS
    return math.ceil(base * max(1.0, calibration_ratio)) + margin


def _protected_prefix_end(messages: list[dict]) -> int:
    """Protect ALL leading system messages AND ALL consecutive leading user messages.

    Codex sends two leading user messages (environment context, then the benchmark question);
    both must be protected so Stage 8 can never evict the question.
    """
    index = 0
    while index < len(messages) and messages[index].get("role") == "system":
        index += 1
    while index < len(messages) and messages[index].get("role") == "user":
        index += 1
    return index - 1


def _tail_start_index(messages: list[dict], prefix_end: int) -> int:
    """Protect the final turn (and if it ends in tool output, its owning assistant call)."""
    if len(messages) - 1 <= prefix_end:
        return len(messages)
    tail = len(messages) - 1
    if messages[tail].get("role") == "tool":
        while tail > prefix_end + 1 and messages[tail - 1].get("role") == "tool":
            tail -= 1
        if (
            tail > prefix_end + 1
            and messages[tail - 1].get("role") == "assistant"
            and messages[tail - 1].get("tool_calls")
        ):
            tail -= 1
    return tail


def _next_evictable_span(
    messages: list[dict], start: int, tail_start: int
) -> tuple[int, int] | None:
    """Find the oldest complete message transaction in [start, tail_start) to evict atomically.

    Preserves tool_call_id pairing and avoids turning `user -> assistant -> user` into adjacent
    user messages by evicting plain assistant + following non-tail user turns together.
    """
    if start >= tail_start:
        return None
    msg = messages[start]
    role = msg.get("role")
    if role == "assistant" and msg.get("tool_calls"):
        end = start + 1
        while end < tail_start and messages[end].get("role") == "tool":
            end += 1
        return start, end
    if role == "assistant":
        # Avoid leaving adjacent user messages when removing a plain assistant turn.
        if start + 1 < tail_start and messages[start + 1].get("role") == "user":
            return start, start + 2
        if (
            start > 0
            and messages[start - 1].get("role") == "user"
            and start + 1 < len(messages)
            and messages[start + 1].get("role") == "user"
        ):
            return None
        return start, start + 1
    if role == "user":
        end = start + 1
        if end < tail_start and messages[end].get("role") == "assistant":
            has_calls = bool(messages[end].get("tool_calls"))
            end += 1
            if has_calls:
                while end < tail_start and messages[end].get("role") == "tool":
                    end += 1
        return start, end
    return start, start + 1


def fit_request(
    request: dict, context_tokens: int, count_tokens, *, min_headroom: int = 0
) -> tuple[dict, dict]:
    """Compact oldest history before sending so prompt + output_tokens <= context_tokens.

    Always preserves leading system prompt(s), all leading user messages (including Codex
    environment + benchmark question), tool definitions, and tool_call_id linkage.
    """
    request = deepcopy(request)
    output_tokens = int(request["max_tokens"])
    limit = context_tokens - output_tokens - min_headroom
    current_tokens = int(count_tokens(request))
    original_tokens = current_tokens
    removed = []
    messages = request["messages"]

    def fits() -> bool:
        return current_tokens <= limit

    def replace_field(index: int, field: str, new_value: str, action: str) -> None:
        nonlocal current_tokens
        before = messages[index].get(field)
        if not before or before == new_value:
            return
        messages[index][field] = new_value
        candidate_tokens = int(count_tokens(request))
        if candidate_tokens >= current_tokens and new_value != "":
            messages[index][field] = ""
            candidate_tokens = int(count_tokens(request))
            if candidate_tokens < current_tokens:
                removed.append({"message_index": index, "field": field, "action": action})
                current_tokens = candidate_tokens
                return
            messages[index][field] = before
            return
        if candidate_tokens < current_tokens:
            removed.append({"message_index": index, "field": field, "action": action})
            current_tokens = candidate_tokens
        else:
            messages[index][field] = before

    tool_indexes = [
        i for i, m in enumerate(messages) if m.get("role") == "tool" and m.get("content")
    ]
    reasoning_indexes = [
        i
        for i, m in enumerate(messages)
        if m.get("role") == "assistant" and m.get("reasoning_content")
    ]
    assistant_content_indexes = [
        i for i, m in enumerate(messages) if m.get("role") == "assistant" and m.get("content")
    ]

    # Stage 1: Evict older tool outputs (oldest first), keeping the latest tool observation.
    for index in tool_indexes[:-1]:
        if fits():
            break
        replace_field(index, "content", "[Earlier output omitted.]", "omit_older_tool_output")

    # Stage 2: Drop older assistant reasoning_content (oldest first).
    for index in reasoning_indexes[:-1]:
        if fits():
            break
        replace_field(index, "reasoning_content", "", "drop_older_reasoning")

    # Stage 3: Omit older assistant prose content (oldest first), preserving tool_calls.
    for index in assistant_content_indexes[:-1]:
        if fits():
            break
        replace_field(
            index,
            "content",
            "[Earlier assistant message omitted.]",
            "omit_older_assistant_content",
        )

    # Stage 4: Drop latest assistant reasoning_content.
    for index in reasoning_indexes[-1:]:
        if fits():
            break
        replace_field(index, "reasoning_content", "", "drop_latest_reasoning")

    # Stage 5: Progressively clip the latest tool output if still over budget.
    if tool_indexes and not fits():
        latest_tool = tool_indexes[-1]
        for cap, label in ((1_536, "clip_latest_tool_1536"), (512, "clip_latest_tool_512")):
            if fits():
                break
            clipped = clip_output(messages[latest_tool]["content"], cap)
            replace_field(latest_tool, "content", clipped, label)
        if not fits():
            replace_field(latest_tool, "content", "[Latest output omitted.]", "omit_latest_tool")

    # Stage 6: Clip latest assistant prose content if still over budget.
    if assistant_content_indexes and not fits():
        latest_assistant = assistant_content_indexes[-1]
        clipped = clip_output(messages[latest_assistant]["content"], 1_024)
        replace_field(latest_assistant, "content", clipped, "clip_latest_assistant_1024")
        if not fits():
            replace_field(
                latest_assistant,
                "content",
                "[Assistant omitted.]",
                "omit_latest_assistant",
            )

    # Stage 7: Clear placeholder markers on compacted messages before dropping whole turns.
    if not fits():
        for index in tool_indexes + assistant_content_indexes:
            if fits():
                break
            if messages[index].get("content"):
                replace_field(index, "content", "", "clear_marker_last_resort")

    # Stage 8: Atomically evict oldest completed historical transactions (preserving leading
    # system messages, all leading user messages, tool_call_id pairing, and the latest turn).
    if not fits():
        prefix_end = _protected_prefix_end(messages)
        while not fits():
            tail_start = _tail_start_index(messages, prefix_end)
            span = _next_evictable_span(messages, prefix_end + 1, tail_start)
            if span is None:
                break
            start, end = span
            evicted = messages[start:end]
            del messages[start:end]
            candidate_tokens = int(count_tokens(request))
            if candidate_tokens >= current_tokens:
                messages[start:start] = evicted
                break
            removed.append(
                {
                    "message_index": start,
                    "count": end - start,
                    "action": "evict_completed_transaction",
                }
            )
            current_tokens = candidate_tokens

    if not fits():
        raise ContextLimitError(current_tokens, output_tokens, context_tokens)

    return request, {
        "prompt_tokens_before_eviction": original_tokens,
        "prompt_tokens_after_eviction": current_tokens,
        "output_tokens": output_tokens,
        "context_tokens": context_tokens,
        "evicted_history": removed,
    }


def fit_exact_request(request: dict, context_tokens: int, encode) -> tuple[dict, dict, dict]:
    """Fit an exact-token backend by compacting model-facing history, oldest first."""
    last_prompt = None

    def count_exact(body):
        nonlocal last_prompt
        last_prompt = encode(body)
        return len(last_prompt["token_ids"])

    compact, trace = fit_request(request, context_tokens, count_exact)
    if last_prompt is None:
        last_prompt = encode(compact)
    return last_prompt, compact, trace


__all__ = [
    "ARCHIVE_GUIDANCE",
    "ContextLimitError",
    "EARLY_DRAFT_LAST_TURN",
    "EXACT_CODEC_MARGIN_TOKENS",
    "OMITTED",
    "REMINDER_REQUESTS_LEFT",
    "REMINDER_TOOLS_LEFT",
    "SAFETY_MARGIN_TOKENS",
    "SUBMISSION_RESERVE_REQUESTS",
    "SUBMISSION_RESERVE_TOOLS",
    "TOOL_HISTORY_BYTES",
    "TOOL_RESULT_BYTES",
    "clip_output",
    "estimate_request_base_tokens",
    "estimate_request_tokens",
    "exact_deepseek_tokens",
    "fit_exact_request",
    "fit_request",
    "prepare_request",
]
