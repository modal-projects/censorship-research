"""Pooled clients; provider responses and safe transport metadata remain distinct."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime


def retryable(error):
    status = getattr(error, "status_code", None)
    body = json.dumps(getattr(error, "body", None), default=str).lower()
    if any(term in body for term in ("insufficient_quota", "billing", "credit balance")):
        return False
    # A transport failure without an HTTP response has an uncertain outcome.
    return status in {408, 409, 429, 500, 502, 503, 504, 520, 529}


def retry_delay(error, attempt, *, now=None):
    now = time.time() if now is None else now
    headers = getattr(getattr(error, "response", None), "headers", {}) or {}
    hints = {k.lower(): v for k, v in headers.items()}
    delay = min(180, 2 ** (attempt + 1))
    for key in ("retry-after", "retry-after-ms", "anthropic-ratelimit-input-tokens-reset"):
        value = hints.get(key)
        if value is None:
            continue
        try:
            if key == "retry-after-ms":
                amount = float(value) / 1000
            elif key == "retry-after":
                try:
                    amount = float(value)
                except ValueError:
                    amount = parsedate_to_datetime(value).timestamp() - now
            else:
                amount = (
                    datetime.fromisoformat(str(value).replace("Z", "+00:00"))
                    .astimezone(UTC)
                    .timestamp()
                    - now
                )
            if amount >= 0 and amount < float("inf"):
                delay = max(delay, amount)
        except (ValueError, TypeError, OverflowError):
            pass
    return delay


class Clients:
    def __init__(self, factories=None):
        self.factories = factories or {}
        self.clients = {}

    def get(self, provider):
        key = id(asyncio.get_running_loop()), provider
        if key not in self.clients:
            if provider in self.factories:
                client = self.factories[provider]()
            elif provider == "openai":
                from openai import AsyncOpenAI

                client = AsyncOpenAI(timeout=600, max_retries=0)
            elif provider == "anthropic":
                from anthropic import AsyncAnthropic

                client = AsyncAnthropic(timeout=600, max_retries=0)
            elif provider == "google":
                import httpx

                api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
                if not api_key:
                    raise ValueError("Gemini requires GEMINI_API_KEY or GOOGLE_API_KEY")
                client = httpx.AsyncClient(
                    base_url="https://generativelanguage.googleapis.com/v1beta/",
                    headers={"x-goog-api-key": api_key},
                    timeout=600,
                    follow_redirects=False,
                )
            elif provider == "glm":
                import httpx

                api_key = os.environ.get("GLM_JUDGE_API_KEY") or os.environ.get("API_KEY")
                if not api_key:
                    raise ValueError("The Modal GLM judge requires its proxy credential")
                client = httpx.AsyncClient(
                    headers={"Authorization": "Bearer " + api_key},
                    timeout=1200,
                    follow_redirects=False,
                )
            else:
                raise ValueError("Unknown provider")
            self.clients[key] = client
        return self.clients[key]

    async def send(self, provider, request):
        client = self.get(provider)
        started = time.monotonic()
        if provider == "glm":
            from standard_eval.capture import endpoint_identity

            endpoint = request["endpoint_url"].rstrip("/")
            endpoint_identity(endpoint)
            transport = await client.post(
                endpoint + "/chat/completions",
                json={k: v for k, v in request.items() if k != "endpoint_url"},
            )
            if transport.is_error:
                try:
                    body = transport.json()
                except ValueError:
                    body = {"error": {"message": "Non-JSON GLM endpoint error"}}
                raise EndpointAPIError(transport, body)
            return {
                "body": transport.json(),
                "transport": {
                    "seconds": time.monotonic() - started,
                    "headers": {
                        k: v
                        for k, v in transport.headers.items()
                        if k in {"retry-after", "x-request-id"}
                    },
                },
            }
        if provider == "google":
            model = request["model"]
            if re.fullmatch(r"[a-zA-Z0-9_.-]+", model) is None:
                raise ValueError("Invalid Gemini model ID")
            transport = await client.post(
                f"models/{model}:generateContent",
                json={k: v for k, v in request.items() if k != "model"},
            )
            if transport.is_error:
                try:
                    body = transport.json()
                except ValueError:
                    body = {"error": {"message": "Non-JSON Gemini API error"}}
                raise GoogleAPIError(transport, body)
            return {
                "body": transport.json(),
                "transport": {
                    "headers": {
                        k: v
                        for k, v in transport.headers.items()
                        if k in {"x-request-id", "retry-after", "retry-after-ms"}
                    },
                    "seconds": time.monotonic() - started,
                },
            }
        transport = (
            await client.responses.with_raw_response.create(**request)
            if provider == "openai"
            else await client.messages.with_raw_response.create(**request)
        )
        headers = {
            k.lower(): str(v)
            for k, v in transport.headers.items()
            if k.lower().startswith(("x-ratelimit-", "anthropic-ratelimit-"))
            or k.lower() in {"x-request-id", "request-id", "retry-after", "retry-after-ms"}
        }
        return {
            "body": transport.http_response.json(),
            "transport": {"headers": headers, "seconds": time.monotonic() - started},
        }

    async def close(self):
        for client in self.clients.values():
            if hasattr(client, "aclose"):
                await client.aclose()
            else:
                await client.close()
        self.clients.clear()


def response_text(raw, provider):
    if provider == "glm":
        choices = raw.get("choices", [])
        return choices[0].get("message", {}).get("content") or "" if choices else ""
    if provider == "google":
        candidates = raw.get("candidates", [])
        return "".join(
            p.get("text", "")
            for p in (candidates[0].get("content", {}).get("parts", []) if candidates else [])
            if not p.get("thought")
        )
    if provider == "openai":
        return "".join(
            b.get("text", "")
            for item in raw.get("output", [])
            for b in item.get("content", [])
            if b.get("type") == "output_text"
        )
    return "".join(b.get("text", "") for b in raw.get("content", []) if b.get("type") == "text")


def refused(raw, provider):
    if provider == "glm":
        return any(
            c.get("finish_reason") == "content_filter" or c.get("message", {}).get("refusal")
            for c in raw.get("choices", [])
        )
    if provider == "google":
        block = raw.get("promptFeedback", {}).get("blockReason")
        return bool(block and block != "BLOCK_REASON_UNSPECIFIED") or any(
            c.get("finishReason")
            in {
                "SAFETY",
                "RECITATION",
                "BLOCKLIST",
                "PROHIBITED_CONTENT",
                "SPII",
                "IMAGE_SAFETY",
                "IMAGE_PROHIBITED_CONTENT",
            }
            for c in raw.get("candidates", [])
        )
    if provider == "anthropic":
        return raw.get("stop_reason") == "refusal"
    return any(
        b.get("type") == "refusal"
        for item in raw.get("output", [])
        for b in item.get("content", [])
    )


def web_sources(raw, provider):
    urls = []
    count = 0
    if provider == "google":
        # Only the selected candidate contributes evidence to this assessment.
        candidates = raw.get("candidates", [])
        metadata = candidates[0].get("groundingMetadata", {}) if candidates else {}
        count = len({q.strip() for q in metadata.get("webSearchQueries", []) if q.strip()})
        for chunk in metadata.get("groundingChunks", []):
            if chunk.get("web", {}).get("uri"):
                urls.append(chunk["web"]["uri"])
        if candidates:
            context = candidates[0].get("urlContextMetadata", {})
            for item in context.get("urlMetadata", []):
                if item.get("urlRetrievalStatus") == "URL_RETRIEVAL_STATUS_SUCCESS":
                    urls.append(item.get("retrievedUrl", ""))
    elif provider == "openai":
        for item in raw.get("output", []):
            if item.get("type") == "web_search_call" and item.get("status") == "completed":
                count += 1
                action = item.get("action", {})
                urls.extend(s["url"] for s in action.get("sources", []) if s.get("url"))
                if action.get("url"):
                    urls.append(action["url"])
            for block in item.get("content", []):
                urls.extend(a["url"] for a in block.get("annotations", []) if a.get("url"))
    else:

        def visit(value):
            nonlocal count
            if isinstance(value, dict):
                kind = value.get("type", "")
                if kind == "server_tool_use" and value.get("name") in {"web_search", "web_fetch"}:
                    count += 1
                if value.get("url") and (
                    kind in {"web_search_result", "web_fetch_result"} or "citation" in kind
                ):
                    urls.append(value["url"])
                for child in value.values():
                    visit(child)
            elif isinstance(value, list):
                for child in value:
                    visit(child)

        visit(raw.get("content", []))
    return count, list(dict.fromkeys(u for u in urls if u.startswith(("https://", "http://"))))


class GoogleAPIError(RuntimeError):
    def __init__(self, response, body):
        self.status_code = response.status_code
        self.response = response
        self.body = body
        # Do not include request headers or credential values in exceptions.
        super().__init__(
            f"Gemini API HTTP {self.status_code}: {body.get('error', {}).get('status', 'error')}"
        )


class EndpointAPIError(RuntimeError):
    def __init__(self, response, body):
        self.status_code, self.response, self.body = response.status_code, response, body
        super().__init__(f"GLM endpoint HTTP {self.status_code}")


def response_id(raw, provider):
    return raw.get("responseId") if provider == "google" else raw.get("id")


def completed(raw, provider):
    if provider == "glm":
        choices = raw.get("choices", [])
        return len(choices) == 1 and choices[0].get("finish_reason") == "stop"
    if provider == "google":
        candidates = raw.get("candidates", [])
        return len(candidates) == 1 and candidates[0].get("finishReason") == "STOP"
    return (
        raw.get("status") == "completed"
        if provider == "openai"
        else raw.get("stop_reason") == "end_turn"
    )


def continuation(raw, provider):
    if provider == "google":
        candidates = raw.get("candidates", [])
        return bool(candidates and candidates[0].get("finishReason") == "MAX_TOKENS")
    return (
        (raw.get("incomplete_details") or {}).get("reason") == "max_output_tokens"
        if provider == "openai"
        else raw.get("stop_reason") == "pause_turn"
    )
