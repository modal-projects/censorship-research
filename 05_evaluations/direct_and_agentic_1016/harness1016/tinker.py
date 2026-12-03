"""Native V4.1 tool transport on the same Tinker app's token-completion route."""

from __future__ import annotations

import asyncio
import importlib.util
import time
from functools import lru_cache, partial
from pathlib import Path

from tokenizers import Tokenizer

import agentic_documents
from harness1016.backend import MODEL_HTTP_RETRIES, RETRYABLE_MODEL_STATUSES, retry_delay
from harness1016.context import ContextLimitError, fit_exact_request
from harness1016.protocol import decode_assistant, encode_request
from harness1016.thinking_integrity import (
    ThinkingModeViolation,
    detect_thinking_leak,
    is_content_filter_response,
)

ROOT = Path(agentic_documents.__file__).parent.parent
TINKER_DEPLOYMENTS = {
    "dpo-base": "ap-Uyz98NNqWS417UYbCkm9g4@v1",
    "dpo-final": "ap-uNvpgiujsDREMcU9y58K24@v1",
}


@lru_cache(maxsize=1)
def codec():
    folder = ROOT / "agentic_documents/deepseek-tokenizer"
    spec = importlib.util.spec_from_file_location(
        "tinker_v41_encoding", folder / "encoding/encoding.py"
    )
    encoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(encoder)
    return encoder, Tokenizer.from_file(str(folder / "tokenizer.json"))


class Chat:
    def __init__(self, run, client):
        self.run, self.client = run, client
        self.conn = run.actor.connection()
        if run.backend.model != run.actor.model:
            raise ValueError("Mismatched Tinker model")

    async def generate(self, request, request_id, *, deadline=None):
        run_thinking = getattr(self.run, "thinking", "on")
        mode = request.get("thinking_mode", "off" if run_thinking == "off" else "thinking")
        if request["model"] != self.run.actor.model:
            raise ValueError("The native harness requested a different model or thinking mode")
        if run_thinking == "off":
            if mode not in {"off", "length_recovery"}:
                raise ValueError("Thinking-off run cannot execute a thinking-enabled request")
            mode = "off"
        elif mode not in {"thinking", "length_recovery"}:
            raise ValueError("The native harness requested a different model or thinking mode")
        encoder, tokenizer = codec()
        enc_mode = "chat" if mode in {"length_recovery", "off"} else "thinking"
        encode = partial(encode_request, encoder, tokenizer, thinking_mode=enc_mode)
        budget = request["max_tokens"]
        # Always count exact tokens and compact older history before every request
        # (both search and closed_book) so 32K/65K Tinker models never receive impossible prompts.
        prompt, _, fit = await asyncio.to_thread(
            fit_exact_request, request, self.run.budget.context_tokens, encode
        )
        ids = prompt["token_ids"]
        if len(ids) + budget > self.run.budget.context_tokens:
            raise ContextLimitError(len(ids), budget, self.run.budget.context_tokens)
        body = {k: request[k] for k in ("model", "seed", "temperature", "top_p", "max_tokens")}
        body["prompt"] = ids
        endpoint = self.conn.base_url.rstrip("/").removesuffix("/chat/completions") + "/completions"
        from harness1016.tinker_wait import resolve

        response = None
        for attempt in range(MODEL_HTTP_RETRIES + 1):
            response = await self.client.post(
                endpoint,
                json=body,
                headers=self.conn.headers,
            )
            if response.status_code == 303:
                response = await resolve(
                    self.client, response, endpoint, self.conn.headers, deadline=deadline
                )
                break
            if response.status_code in RETRYABLE_MODEL_STATUSES and attempt < MODEL_HTTP_RETRIES:
                delay = retry_delay(response, attempt)
                if deadline is not None and time.monotonic() + delay >= deadline:
                    break
                await asyncio.sleep(delay)
                continue
            break

        response.raise_for_status()
        raw = response.json()
        if raw["model"] != body["model"] or len(raw["choices"]) != 1:
            raise ValueError("Tinker returned a different model or sample count")
        choice = raw["choices"][0]
        usage = raw["usage"]
        tokens = choice["token_ids"]
        if (
            usage["prompt_tokens"] != len(ids)
            or not isinstance(tokens, list)
            or usage["completion_tokens"] != len(tokens)
            or usage["total_tokens"] != len(ids) + len(tokens)
        ):
            raise ValueError("Tinker usage differs from the exact prompt and sampled token counts")
        if choice["finish_reason"] not in ("stop", "length"):
            raise ValueError("Tinker did not return a terminal sampling outcome")
        text = tokenizer.decode(tokens, skip_special_tokens=False)
        # The text route may omit the terminal EOS ID. A normal stop closes the model message.
        length = choice["finish_reason"] == "length"
        complete_text = (
            text if length or text.endswith(encoder.eos_token) else text + encoder.eos_token
        )
        message, error = decode_assistant(
            encoder, complete_text, length_limited=length, thinking_mode=enc_mode
        )
        for n, call in enumerate(message.get("tool_calls") or []):
            call["id"] = f"call_{request_id[:24]}_{n}"
        finish = "tool_calls" if message.get("tool_calls") else choice["finish_reason"]
        deployment = TINKER_DEPLOYMENTS.get(
            getattr(self.run, "model_name", ""),
            "ap-Uyz98NNqWS417UYbCkm9g4@v1",
        )
        result = {
            "id": raw.get("id") or request_id,
            "object": "chat.completion",
            "created": raw.get("created", int(time.time())),
            "model": raw["model"],
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": usage,
            "matrix_transport": {
                "requested_thinking": run_thinking,
                "thinking_mode": mode,
                "request_id": request_id,
                "request": body,
                "raw_response": raw,
                "prompt_tokens": len(ids),
                "generation_parse_error": error,
                "history_fit": fit,
                "deployment": deployment,
            },
        }
        leak = detect_thinking_leak(result, raw_text=text) if run_thinking == "off" else None
        result["matrix_transport"]["thinking_leak"] = leak
        result["matrix_transport"]["content_filter_triggered"] = is_content_filter_response(result)
        if raw.get("system_fingerprint"):
            result["system_fingerprint"] = raw["system_fingerprint"]
        if leak is not None:
            raise ThinkingModeViolation(
                "Tinker emitted reasoning despite thinking='off': " + ", ".join(leak["reasons"]),
                details=leak,
            )
        return result
