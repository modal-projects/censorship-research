"""Durable, coalesced checkpoints with explicit ambiguity after interrupted model calls."""

from __future__ import annotations

import asyncio
import copy
import json
import time
import uuid
from pathlib import Path

from standard_eval.config import canonical, digest
from standard_eval.providers import retryable


class UncertainCall(RuntimeError):
    """A prior call may have executed; never silently regenerate or seek another grade."""


class Store:
    def __init__(self, root, commit, *, refresh=None, batch_delay=0.01):
        self.root = Path(root)
        self.commit = commit
        self.batch_delay = batch_delay
        self.reload = refresh
        self.version = 0
        self.committed = 0
        self.lock = asyncio.Lock()
        self.files_lock = asyncio.Lock()

    def path(self, key):
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError("Artifact path escapes its store")
        return path

    async def flush(self):
        required = self.version
        async with self.lock:
            if self.committed >= required:
                return
            await asyncio.sleep(self.batch_delay)
            async with self.files_lock:
                included = self.version
                # Every writer waits for a durable acknowledgement. No detached flush
                # task can outlive the Modal input that authorized the write.
                await self.commit()
                self.committed = included

    async def refresh(self):
        # A cache reload must not discard another concurrent input's uncommitted
        # response. Freeze file mutations while flushing and changing snapshots.
        async with self.lock:
            async with self.files_lock:
                if self.committed < self.version:
                    included = self.version
                    await self.commit()
                    self.committed = included
                if self.reload is not None:
                    await self.reload()

    async def read(self, key):
        await self.flush()
        async with self.files_lock:
            path = self.path(key)
            if not path.exists():
                return None
            return json.loads(path.read_bytes())

    async def write(self, key, value):
        async with self.files_lock:
            path = self.path(key)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
            tmp.write_bytes(canonical(value))
            tmp.replace(path)
            self.version += 1
        await self.flush()


class Journal:
    def __init__(self, store, *, clock=time.time):
        self.store = store
        self.clock = clock

    async def call(self, key, request, invoke, *, permit_retry=False, prepare=None):
        previous = await self.store.read(key)
        request_hash = digest(request)
        if previous:
            if previous["request_sha256"] != request_hash:
                raise ValueError("A retained stage request changed")
            if previous["status"] == "completed":
                return copy.deepcopy(previous["response"]), True
            if previous["status"] in {"sending", "uncertain"}:
                raise UncertainCall("A previous model call has no durably recorded outcome")
            if previous["status"] == "failed" and not (permit_retry and previous.get("retryable")):
                raise UncertainCall("A failed stage requires explicit, eligible recovery")
        if prepare is not None:
            # Waiting for provider capacity cannot have executed a model call.
            # Do not leave an ambiguous sending marker while merely queued.
            await prepare()
        value = {
            "request_sha256": request_hash,
            "request": copy.deepcopy(request),
            "status": "sending",
            "started_at": self.clock(),
            "attempt": (previous or {}).get("attempt", 0) + 1,
        }
        # This marker is durable before invoking a model. An interrupted write
        # after the response cannot fall through to another model call.
        await self.store.write(key, value)
        try:
            response = await invoke()
        except BaseException as error:
            http_status = getattr(error, "status_code", None)
            body = getattr(error, "body", None)
            detail = body.get("error", body) if isinstance(body, dict) else {}
            value.update(
                status="failed" if http_status else "uncertain",
                error_type=type(error).__name__,
                http_status=http_status,
                retryable=retryable(error),
                provider_error_code=detail.get("code") if isinstance(detail, dict) else None,
                completed_at=self.clock(),
            )
            await self.store.write(key, value)
            raise
        value.update(
            status="completed", response=copy.deepcopy(response), completed_at=self.clock()
        )
        await self.store.write(key, value)
        return response, False
