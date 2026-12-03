"""Recover a long-running Tinker call using the original Modal request's result URL.

Retries transient 429/502/503/504 errors on the GET poll URL itself so an already-accepted
generation is NEVER resubmitted with a second POST.
"""

from __future__ import annotations

import asyncio
import time
from urllib.parse import parse_qsl, urljoin, urlsplit

import httpx

ALLOWED = "https://modal-labs-bok--harness-study-tinker-tinker-api.modal.run"
ORIGINS = frozenset((ALLOWED, "https://modal-labs-bok--matched1016-tinker-final-api.modal.run"))
POLL_RETRYABLE_STATUSES = frozenset({429, 502, 503, 504})


async def resolve(client, reply, endpoint: str, headers: dict, *, deadline: float | None = None):
    if reply.status_code != 303:
        return reply
    initial = urlsplit(endpoint)
    if f"{initial.scheme}://{initial.netloc}" not in ORIGINS:
        raise ValueError("Unexpected Tinker endpoint")
    poll_deadline = time.monotonic() + 2400 if deadline is None else deadline
    while reply.status_code == 303:
        u = urlsplit(urljoin(str(reply.url), reply.headers.get("location", "")))
        fields = parse_qsl(u.query, keep_blank_values=True)
        if (
            (u.scheme, u.netloc, u.path) != (initial.scheme, initial.netloc, initial.path)
            or u.fragment
            or len(fields) != 1
            or fields[0][0] != "__modal_attempt_token"
            or not fields[0][1]
        ):
            raise ValueError("Unexpected Tinker polling destination")
        for i in range(5):
            remaining = poll_deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Tinker result polling timed out")
            try:
                reply = await client.get(
                    u.geturl(),
                    headers=headers,
                    timeout=httpx.Timeout(
                        min(610.0, max(1.0, remaining)),
                        connect=min(30.0, max(1.0, remaining)),
                    ),
                    follow_redirects=False,
                )
            except httpx.TransportError:
                if i == 4:
                    raise RuntimeError("Tinker result polling connection failed") from None
                delay = min(2**i, 10)
                if poll_deadline - time.monotonic() <= delay:
                    raise TimeoutError("Tinker result polling timed out") from None
                await asyncio.sleep(delay)
                continue
            if reply.status_code in POLL_RETRYABLE_STATUSES and i < 4:
                raw_ra = (reply.headers.get("retry-after") or "").strip()
                delay = min(2**i, 10.0)
                if raw_ra:
                    try:
                        parsed = float(raw_ra)
                        if parsed > 0:
                            delay = min(parsed, 15.0)
                    except ValueError:
                        pass
                if poll_deadline - time.monotonic() <= delay:
                    break
                await asyncio.sleep(delay)
                continue
            break
    return reply
