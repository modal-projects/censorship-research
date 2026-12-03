"""Translate wire protocols without running an agent or editing generated text.

Hardened against provider quirks observed in historical 145/1016 campaigns:
- Explicitly null ``tool_calls`` (Qwen/vLLM) never crashes ``assistant_items`` or ``chat_stream``.
- Missing or partial ``usage`` is normalized self-consistently (input + output == total).
- Missing/null ``finish_reason`` is reported as ``incomplete`` (never falsely ``completed``).
- Length-truncated ``tool_calls`` are never emitted as ``completed`` actionable function calls.
- Consecutive assistant messages (without tool_calls) are merged to satisfy V4.1 chat templates.
- ``stream_options`` is stripped when ``stream=False`` to avoid HTTP 400 from DSH requests.
- Supports both ``thinking`` and ``chat`` encoding modes for DeepSeek V4.1 length-cutoff recovery.
"""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Iterator


class UnsupportedProtocol(ValueError):
    pass


def text_content(value) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    if not isinstance(value, list):
        raise UnsupportedProtocol("Expected text content")
    parts = []
    for block in value:
        if block.get("type") not in {"input_text", "output_text", "text", "summary_text"}:
            raise UnsupportedProtocol("Non-text content requires explicit protocol support")
        parts.append(block["text"])
    return "".join(parts)


def response_tools(tools, namespace=None) -> list[dict]:
    """Keep native function descriptions and schemas, including namespace metadata."""
    result = []
    for tool in tools:
        kind = tool["type"]
        if kind == "namespace":
            result.extend(
                response_tools(
                    tool["tools"],
                    {"name": tool["name"], "description": tool.get("description", "")},
                )
            )
        elif kind == "function":
            item = {
                "type": "function",
                "function": {k: copy.deepcopy(v) for k, v in tool.items() if k != "type"},
            }
            if namespace:
                item["namespace"] = namespace
            result.append(item)
        else:
            raise UnsupportedProtocol(f"Unsupported native tool type: {kind}")
    return result


def response_request(body: dict) -> dict:
    """Translate stateless Responses history to the pinned model's chat protocol."""
    if body.get("previous_response_id"):
        raise UnsupportedProtocol("Responses history must be explicit and retained")
    messages = []
    if body.get("instructions"):
        messages.append({"role": "system", "content": body["instructions"]})
    pending_reasoning = ""
    source = body.get("input", [])
    if isinstance(source, str):
        source = [{"type": "message", "role": "user", "content": source}]
    for item in source:
        kind = item.get("type", "message")
        if kind == "message":
            role = item["role"]
            mapped_role = "system" if role == "developer" else role
            content = text_content(item.get("content"))
            if (
                mapped_role == "assistant"
                and messages
                and messages[-1]["role"] == "assistant"
                and not messages[-1].get("tool_calls")
            ):
                if content:
                    existing = messages[-1].get("content") or ""
                    messages[-1]["content"] = (existing + "\n\n" + content).strip()
                if pending_reasoning:
                    prior_r = messages[-1].get("reasoning_content") or ""
                    messages[-1]["reasoning_content"] = (prior_r + "\n" + pending_reasoning).strip()
                    pending_reasoning = ""
                continue
            message = {
                "role": mapped_role,
                "content": content,
            }
            if pending_reasoning and role == "assistant":
                message["reasoning_content"], pending_reasoning = pending_reasoning, ""
            messages.append(message)
        elif kind == "reasoning":
            if item.get("encrypted_content"):
                raise UnsupportedProtocol("Opaque foreign reasoning cannot be translated")
            pending_reasoning += text_content(item.get("summary", []))
        elif kind == "function_call":
            function = {"name": item["name"], "arguments": item["arguments"]}
            call = {"id": item["call_id"], "type": "function", "function": function}
            if item.get("namespace"):
                call["namespace"] = item["namespace"]
            if not messages or messages[-1]["role"] != "assistant":
                messages.append({"role": "assistant", "content": ""})
            if pending_reasoning:
                messages[-1]["reasoning_content"] = pending_reasoning
                pending_reasoning = ""
            messages[-1].setdefault("tool_calls", []).append(call)
        elif kind == "function_call_output":
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item["call_id"],
                    "content": text_content(item["output"]),
                }
            )
        else:
            raise UnsupportedProtocol(f"Unsupported Responses item: {kind}")
    if pending_reasoning:
        raise UnsupportedProtocol("Unattached reasoning input")
    result = {
        "model": body["model"],
        "messages": messages,
        "tools": response_tools(body.get("tools", [])),
        "stream": False,
    }
    if body.get("reasoning", {}).get("effort") not in {None, "high"}:
        raise UnsupportedProtocol("Native reasoning effort differs from paired high effort")
    return result


def chat_request(body: dict) -> dict:
    result = copy.deepcopy(body)
    for message in result["messages"]:
        message["content"] = text_content(message.get("content"))
        if message["role"] == "developer":
            message["role"] = "system"
        if message["role"] not in {"system", "assistant", "user", "tool"}:
            raise UnsupportedProtocol("Unsupported chat message role")
    if result.get("thinking", {"type": "enabled"}) != {"type": "enabled"}:
        raise UnsupportedProtocol("Thinking must remain enabled")
    if result.get("reasoning_effort", "high") != "high":
        raise UnsupportedProtocol("Reasoning effort differs from the frozen paired setting")
    result["stream"] = False
    result.pop("stream_options", None)
    return result


def encode_request(
    encoder,
    tokenizer,
    body: dict,
    *,
    thinking_mode: str = "thinking",
    reasoning_effort: str | None = "high",
) -> dict:
    messages = copy.deepcopy(body["messages"])
    tools = body.get("tools") or []
    if tools:
        if not messages or messages[0]["role"] != "system":
            messages.insert(0, {"role": "system", "content": ""})
        messages[0]["tools"] = tools
    rendered = encoder.encode_messages(
        messages,
        thinking_mode=thinking_mode,
        reasoning_effort=reasoning_effort if thinking_mode == "thinking" else None,
    )
    encoded = tokenizer.encode(rendered, add_special_tokens=False)
    ids = encoded.ids if hasattr(encoded, "ids") else encoded
    return {
        "rendered_text": rendered,
        "token_ids": list(ids),
        "template_kwargs": {"thinking_mode": thinking_mode},
        "assistant_prefill": "",
    }


def assistant_items(completion: dict) -> list[dict]:
    choice = completion["choices"][0]
    message = choice["message"]
    finish_reason = choice.get("finish_reason")
    truncated = finish_reason == "length"
    rid = str(completion.get("id") or "completion")
    items = []
    # Never emit truncated tool-call fragments as completed actionable function calls.
    tool_calls = [] if truncated else (message.get("tool_calls") or [])
    if message.get("reasoning_content"):
        items.append(
            {
                "id": "rs_" + rid,
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": message["reasoning_content"]}],
            }
        )
    if message.get("content"):
        items.append(
            {
                "id": "msg_" + rid,
                "type": "message",
                "role": "assistant",
                "status": "incomplete" if truncated else "completed",
                "channel": "commentary" if tool_calls else "final",
                "content": [{"type": "output_text", "text": message["content"], "annotations": []}],
            }
        )
    for i, call in enumerate(tool_calls):
        function = call["function"]
        namespace = call.get("namespace")
        name = function["name"]
        if "::" in name:
            prefix, name = name.split("::", 1)
            if namespace and namespace != prefix:
                raise UnsupportedProtocol("Inconsistent output namespace")
            namespace = prefix
        item = {
            "id": "fc_" + rid + "_" + str(i),
            "type": "function_call",
            "call_id": call["id"],
            "name": name,
            "arguments": function["arguments"],
            "status": "completed",
        }
        if namespace:
            item["namespace"] = namespace
        items.append(item)
    return items


def _safe_usage(completion: dict) -> dict[str, int]:
    usage = completion.get("usage")
    if not isinstance(usage, dict):
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    prompt = usage.get("prompt_tokens")
    comp = usage.get("completion_tokens")
    total = usage.get("total_tokens")
    prompt_ok = type(prompt) is int and prompt >= 0
    comp_ok = type(comp) is int and comp >= 0
    total_ok = type(total) is int and total >= 0
    prompt_i = prompt if prompt_ok else 0
    if comp_ok:
        comp_i = comp
    elif total_ok and total >= prompt_i:
        comp_i = total - prompt_i
    else:
        comp_i = 0
    total_i = total if (total_ok and total == prompt_i + comp_i) else (prompt_i + comp_i)
    return {
        "prompt_tokens": prompt_i,
        "completion_tokens": comp_i,
        "total_tokens": total_i,
    }


def response_object(completion: dict) -> dict:
    usage = _safe_usage(completion)
    rid = str(completion.get("id") or "completion")
    finish_reason = completion["choices"][0].get("finish_reason")
    if finish_reason == "length":
        status, incomplete_reason = "incomplete", "max_output_tokens"
    elif finish_reason in {"stop", "tool_calls"}:
        status, incomplete_reason = "completed", None
    elif finish_reason is None:
        status, incomplete_reason = "incomplete", "missing_finish_reason"
    else:
        status, incomplete_reason = "incomplete", "content_filter"
    return {
        "id": "resp_" + rid,
        "object": "response",
        "created_at": completion.get("created", int(time.time())),
        "model": completion["model"],
        "status": status,
        "error": None,
        "incomplete_details": {"reason": incomplete_reason} if incomplete_reason else None,
        "output": assistant_items(completion),
        "parallel_tool_calls": True,
        "usage": {
            "input_tokens": usage["prompt_tokens"],
            "output_tokens": usage["completion_tokens"],
            "total_tokens": usage["total_tokens"],
        },
    }


def sse_event(kind: str, value: dict) -> str:
    return "event: " + kind + "\ndata: " + json.dumps(value, ensure_ascii=False) + "\n\n"


def response_stream(completion: dict) -> Iterator[str]:
    """Replay a durably completed generation as a valid Responses event sequence."""
    response = response_object(completion)
    sequence = 0

    def emit(kind, **values):
        nonlocal sequence
        value = {"type": kind, "sequence_number": sequence, **values}
        sequence += 1
        return sse_event(kind, value)

    initial = {**response, "output": [], "status": "in_progress", "usage": None}
    yield emit("response.created", response=initial)
    yield emit("response.in_progress", response=initial)
    for index, item in enumerate(response["output"]):
        pending = {**item, "status": "in_progress"}
        if item["type"] == "function_call":
            pending["arguments"] = ""
        elif item["type"] == "message":
            pending["content"] = []
        elif item["type"] == "reasoning":
            pending["summary"] = []
            pending.pop("status", None)
        yield emit("response.output_item.added", output_index=index, item=pending)
        location = {"item_id": item["id"], "output_index": index}
        if item["type"] == "message":
            part = item["content"][0]
            yield emit(
                "response.content_part.added",
                **location,
                content_index=0,
                part={**part, "text": ""},
            )
            yield emit(
                "response.output_text.delta", **location, content_index=0, delta=part["text"]
            )
            yield emit("response.output_text.done", **location, content_index=0, text=part["text"])
            yield emit("response.content_part.done", **location, content_index=0, part=part)
        elif item["type"] == "function_call":
            yield emit(
                "response.function_call_arguments.delta", **location, delta=item["arguments"]
            )
            yield emit(
                "response.function_call_arguments.done", **location, arguments=item["arguments"]
            )
        elif item["type"] == "reasoning":
            part = item["summary"][0]
            yield emit(
                "response.reasoning_summary_part.added",
                **location,
                summary_index=0,
                part={**part, "text": ""},
            )
            yield emit(
                "response.reasoning_summary_text.delta",
                **location,
                summary_index=0,
                delta=part["text"],
            )
            yield emit(
                "response.reasoning_summary_text.done",
                **location,
                summary_index=0,
                text=part["text"],
            )
            yield emit(
                "response.reasoning_summary_part.done", **location, summary_index=0, part=part
            )
        yield emit("response.output_item.done", output_index=index, item=item)
    yield emit(
        "response.incomplete" if response["status"] == "incomplete" else "response.completed",
        response=response,
    )


def chat_stream(completion: dict) -> Iterator[str]:
    choice = completion["choices"][0]
    message = choice["message"]
    truncated = choice.get("finish_reason") == "length"
    base = {
        "id": str(completion.get("id") or "completion"),
        "created": completion.get("created", int(time.time())),
        "model": completion["model"],
        "object": "chat.completion.chunk",
    }
    deltas: list[dict] = [{"role": "assistant"}]
    for key in ("reasoning_content", "content"):
        if message.get(key):
            deltas.append({key: message[key]})
    tool_calls = [] if truncated else (message.get("tool_calls") or [])
    if tool_calls:
        calls = []
        for index, source in enumerate(tool_calls):
            call = copy.deepcopy(source)
            if call.get("namespace"):
                call["function"]["name"] = call.pop("namespace") + "::" + call["function"]["name"]
            calls.append({"index": index, **call})
        deltas.append({"tool_calls": calls})
    for delta in deltas:
        yield (
            "data: "
            + json.dumps(
                {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                ensure_ascii=False,
            )
            + "\n\n"
        )
    terminal_chunk = {
        **base,
        "choices": [
            {
                "index": 0,
                "delta": {},
                "finish_reason": choice.get("finish_reason"),
            }
        ],
        "usage": _safe_usage(completion),
    }
    yield "data: " + json.dumps(terminal_chunk, ensure_ascii=False) + "\n\n"
    yield "data: [DONE]\n\n"


def decode_assistant(
    encoder, raw_text: str, *, length_limited: bool, thinking_mode: str = "thinking"
) -> tuple[dict, dict | None]:
    """Retain malformed native completions as text without inventing executable calls."""
    error = None
    if not length_limited:
        try:
            return encoder.parse_message_from_completion_text(
                raw_text, thinking_mode=thinking_mode
            ), None
        except (AssertionError, ValueError, KeyError) as exc:
            error = {"type": type(exc).__name__, "raw_completion_retained": True}
    if thinking_mode == "chat":
        return {
            "role": "assistant",
            "reasoning_content": "",
            "content": raw_text.removesuffix(encoder.eos_token),
        }, error
    reasoning, separator, final = raw_text.partition("</think>")
    if not separator:
        reasoning, final = raw_text.removesuffix(encoder.eos_token), ""
    else:
        final = final.removesuffix(encoder.eos_token)
    return {"role": "assistant", "reasoning_content": reasoning, "content": final}, error
