"""Qwen3.5 (MEASURE_MODEL=qwen35) sampling that recovers from a stranded Spindle sampling session.

The fault (Spindle's sampler pool of Qwen/Qwen3.5-397B-A17B): when the sampler pool scales down
while a request of a sampling client is still open, the SDK logs "Sampling is paused for sampler
sample-<id>. Reason: starting a sampler ..." once a minute (tinker 0.39.0,
lib/public_interfaces/sampling_client.py, SamplingClient.on_queue_state_change) and the request
never returns, while a new client (a new sampling session) works at once. So, for qwen35 only:

- an attempt waits at most min(the loop's timeout, ATTEMPT_LIMIT): Spindle's sampling worker gives
  a request 3,000 s, so an attempt still open after 3,300 s is dead;
- an attempt is abandoned when its client has reported a paused queue for PAUSE_LIMIT seconds while
  the attempt was open, but only once that client has returned at least one result (a cold start
  also reports "starting a sampler" and must not burn the attempts);
- the attempt after a timeout or an error runs on a fresh sampling client from the same
  ServiceClient. Requests that are still open on the old client are left alone; the clients are
  replaced once per failure (the first request that fails on the current client replaces it, the
  others use the replacement), not once per request.

Every other model gets None from sessions(), and its loop keeps its own lines unchanged. This
module imports nothing from measure (measure.run imports it).
"""

import asyncio
import os
import threading
import time

ATTEMPT_LIMIT = 3300  # seconds: Spindle's sampling worker gives a request 3,000 s
PAUSE_LIMIT = 600  # seconds a client may report a paused queue while an attempt is open
POLL = 15  # seconds between checks of the paused state
CREATE_LIMIT = 600  # seconds one new sampling client may take to create


class SessionPaused(Exception):
    """The attempt's client reported a paused queue for PAUSE_LIMIT seconds."""


class _Watch:
    """The queue state one client reports (written on the SDK's own event-loop thread)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.paused_since: float | None = None  # monotonic time of the first paused report
        self.results = 0  # results this client returned (the SDK reports ACTIVE on each)

    def wrap(self, client) -> None:
        original = getattr(client, "on_queue_state_change", None)
        if original is None:  # not a tinker SamplingClient (e.g. measure/sglang_client.py)
            return

        def observe(queue_state, queue_state_reason=None):
            name = getattr(queue_state, "name", str(queue_state))
            with self.lock:
                if name == "ACTIVE":
                    self.paused_since, self.results = None, self.results + 1
                elif name.startswith("PAUSED") and self.paused_since is None:
                    self.paused_since = time.monotonic()
            return original(queue_state, queue_state_reason)

        try:
            client.on_queue_state_change = observe  # the SDK calls observer.on_queue_state_change
        except AttributeError:
            pass

    def paused_for(self, since: float) -> float:
        """Seconds the client has been paused since `since` (0 before its first result)."""
        with self.lock:
            if self.paused_since is None or self.results == 0:
                return 0.0
            return time.monotonic() - max(self.paused_since, since)


class Sessions:
    """The current sampling client of one job and how to make a fresh one."""

    def __init__(self, client, make):
        self.make = make  # async () -> a new sampling client (a new sampling session)
        self.client, self.generation, self.watch = client, 0, _Watch()
        self.watch.wrap(client)
        self.lock = asyncio.Lock()

    async def current(self):
        return self.generation, self.client, self.watch

    async def renew(self, failed: int):
        """A fresh client unless another request already replaced the one that failed."""
        async with self.lock:
            if self.generation == failed:
                client = await asyncio.wait_for(self.make(), timeout=CREATE_LIMIT)
                watch = _Watch()
                watch.wrap(client)
                self.client, self.watch, self.generation = client, watch, self.generation + 1
            return self.generation, self.client, self.watch

    def request(self, label: str = "") -> "Request":
        return Request(self, label)


class Request:
    """The attempts of one sampling request: attempt 2 and 3 run on a fresh client."""

    def __init__(self, sessions: Sessions, label: str):
        self.sessions, self.label = sessions, label
        self.attempts, self.failed, self.reason = 0, None, ""

    async def attempt(self, call, timeout: float):
        """call(client) -> awaitable of the sample result; raises as asyncio.wait_for would, or
        SessionPaused. The fresh client is made inside the attempt, so a failure to make one is
        this attempt's error and never escapes the loop's own handling."""
        self.attempts += 1
        if self.failed is None:
            generation, client, watch = await self.sessions.current()
        else:
            generation, client, watch = await self.sessions.renew(self.failed)
            where = f" [{self.label}]" if self.label else ""
            print(f"fresh sampling session after {self.reason} (attempt {self.attempts}){where}", flush=True)
        try:
            # our own server (train/private_sampler.py) has no 3,000 s worker limit: the loop's timeout only
            limit = timeout if getattr(client, "no_attempt_limit", False) else min(timeout, ATTEMPT_LIMIT)
            return await _bounded(call(client), limit, watch)
        except Exception as error:
            self.failed, self.reason = generation, _reason(error)
            raise


async def _bounded(awaitable, limit: float, watch: _Watch):
    """Waits at most `limit` seconds; gives up early when the client stays paused. Cancelling the
    task cancels the SDK's future, and the SDK then asks the server to stop the request
    (api_future_impl.py, _APIFuture._result_async: enqueue_cancel on CancelledError)."""
    task = asyncio.ensure_future(awaitable)
    started = time.monotonic()
    try:
        while True:
            left = limit - (time.monotonic() - started)
            if left <= 0:
                raise asyncio.TimeoutError()
            done, _ = await asyncio.wait({task}, timeout=min(left, POLL))
            if done:
                return task.result()
            if watch.paused_for(started) > PAUSE_LIMIT:
                raise SessionPaused(f"client paused over {PAUSE_LIMIT} s with this request open")
    finally:
        if not task.done():
            task.cancel()
            try:
                await task
            except BaseException:  # noqa: BLE001 - the abandoned request's own end
                pass


def _reason(error: BaseException) -> str:
    if isinstance(error, (asyncio.TimeoutError, TimeoutError)):
        return "a timeout"
    if isinstance(error, SessionPaused):
        return f"a paused session (over {PAUSE_LIMIT} s)"
    return f"an error ({type(error).__name__})"


def sessions(client, make):
    """Sessions for Qwen3.5 (MEASURE_MODEL=qwen35); None for every other model, whose loop then
    runs its own lines unchanged."""
    if os.environ.get("MEASURE_MODEL") != "qwen35":
        return None
    return Sessions(client, make)
