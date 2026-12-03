"""One target sample per case across rubric jobs; target credentials stay in the trial."""

from __future__ import annotations

import asyncio
import copy
from urllib.parse import urlparse

from standard_eval.config import digest, generation_id, generation_request
from standard_eval.records import response_record, validate_record


def endpoint_identity(url):
    parsed = urlparse(url)
    local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    if not parsed.hostname or parsed.scheme not in ({"http", "https"} if local else {"https"}):
        raise ValueError("Target must use HTTPS, or HTTP on loopback for local testing")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Target credentials must be headers, not part of its URL")
    return digest(url.rstrip("/").encode())


class Captures:
    def __init__(self, store, claim, release):
        self.store = store
        self.claim = claim
        self.release = release

    def paths(self, config, case):
        key = generation_id(config, case)
        return key, f"captures/{key}/intent.json", f"captures/{key}/response.json"

    async def acquire(self, config, case, call_id):
        key, intent_path, path = self.paths(config, case)
        saved = await self.store.read(path)
        if saved:
            return {
                "status": "completed",
                "record": validate_record(config, case, saved),
                "new_capture": False,
            }
        claim = await self.claim("capture:" + key, call_id)
        if not claim["accepted"]:
            return {"status": "waiting"}
        # The other worker may have finished immediately before this claim.
        await self.store.refresh()
        saved = await self.store.read(path)
        if saved:
            await self.release("capture:" + key, call_id)
            return {
                "status": "completed",
                "record": validate_record(config, case, saved),
                "new_capture": False,
            }
        intent = await self.store.read(intent_path)
        if intent and intent["request_sha256"] != digest(generation_request(config, case)):
            raise ValueError("Captured target request changed")
        if intent and intent["status"] in {"sending", "uncertain"}:
            await self.release("capture:" + key, call_id)
            return {"status": "uncertain", "generation_id": key}
        if intent and (
            intent.get("attempt", 0) >= 8
            or (intent["status"] == "failed" and not intent.get("retryable"))
        ):
            await self.release("capture:" + key, call_id)
            return {"status": "failed", "generation_id": key}
        intent = {
            "status": "prepared",
            "call_id": call_id,
            "attempt": (intent or {}).get("attempt", 0),
            "request_sha256": digest(generation_request(config, case)),
        }
        await self.store.write(intent_path, intent)
        return {"status": "owned", "generation_id": key}

    async def begin(self, config, case, call_id):
        _, intent_path, _ = self.paths(config, case)
        intent = await self.store.read(intent_path)
        if not intent or intent["call_id"] != call_id or intent["status"] != "prepared":
            raise ValueError("Only the prepared capture owner may invoke the target")
        if intent.get("attempt", 0) >= 8:
            raise ValueError("Target retry budget exhausted")
        intent.update(status="sending", attempt=intent.get("attempt", 0) + 1)
        await self.store.write(intent_path, intent)

    async def finish(self, config, case, call_id, raw, source):
        key, intent_path, path = self.paths(config, case)
        intent = await self.store.read(intent_path)
        if not intent or intent["status"] != "sending" or intent["call_id"] != call_id:
            raise ValueError("Response is not bound to the original sending intent")
        record = response_record(config, case, raw, source)
        saved = await self.store.read(path)
        if saved and saved != record:
            raise ValueError("Refusing to overwrite a different captured response")
        await self.store.write(path, record)
        await self.release("capture:" + key, call_id)
        return record

    async def fail(
        self, config, case, call_id, *, retryable=False, uncertain=False, error_type="TargetError"
    ):
        key, intent_path, _ = self.paths(config, case)
        intent = await self.store.read(intent_path)
        if not intent or intent["call_id"] != call_id or intent["status"] != "sending":
            raise ValueError("Failure is not bound to the original sending intent")
        intent.update(
            status="uncertain" if uncertain else "failed",
            retryable=retryable,
            error_type=error_type,
        )
        await self.store.write(intent_path, intent)
        await self.release("capture:" + key, call_id)


class TargetError(RuntimeError):
    def __init__(self, status_code, body, headers):
        super().__init__(f"Target returned HTTP {status_code}")
        self.status_code = status_code
        self.body = body
        self.response = type("Headers", (), {"headers": headers})()


class TargetClients:
    def __init__(self):
        self.clients = {}

    def get(self):
        key = id(asyncio.get_running_loop())
        if key not in self.clients:
            import httpx

            self.clients[key] = httpx.AsyncClient(
                timeout=httpx.Timeout(600, connect=30),
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            )
        return self.clients[key]


async def capture_target(
    config, case, target, action, *, call_id, source, clients=None, sleep=asyncio.sleep, cancel=None
):
    from standard_eval.providers import retry_delay, retryable

    if target.model != config.target.model:
        raise ValueError("Flash target model differs from the run configuration")
    if config.endpoint_id != endpoint_identity(target.base_url):
        raise ValueError("Flash target endpoint differs from the frozen run identity")
    clients = clients or TargetClients()
    while True:
        if cancel:
            cancel()
        state = await action("acquire", call_id=call_id)
        if state["status"] == "completed":
            return state["record"], False
        if state["status"] == "waiting":
            await sleep(2)
            continue
        if state["status"] != "owned":
            return state, False
        break
    request = generation_request(config, case)
    for attempt in range(8):
        if cancel:
            cancel()
        await action("begin", call_id=call_id)
        try:
            transport = await clients.get().post(
                target.base_url.rstrip("/") + "/chat/completions",
                headers=dict(target.headers),
                json=request,
            )
        except Exception as error:
            await action("fail", call_id=call_id, uncertain=True, error_type=type(error).__name__)
            return {"status": "uncertain", "generation_id": generation_id(config, case)}, False
        if transport.status_code >= 400:
            try:
                body = transport.json()
            except ValueError:
                body = {}
            error = TargetError(transport.status_code, body, transport.headers)
            again = retryable(error) and attempt < 7
            await action("fail", call_id=call_id, retryable=again, error_type="TargetHTTPError")
            if not again:
                return {"status": "failed", "generation_id": generation_id(config, case)}, False
            await sleep(retry_delay(error, attempt))
            state = await action("acquire", call_id=call_id)
            if state["status"] != "owned":
                return state, False
            continue
        # Successful HTTP data is retained verbatim. Persistence and parsing errors
        # cannot fall through to another target call.
        raw = transport.json()
        record = await action("finish", call_id=call_id, raw=copy.deepcopy(raw), source=source)
        return record, True
    raise RuntimeError("Target retry budget exhausted")
