"""A tinker-shaped sampling client on a DeepSeek V4.1 Flash server of our own (the server's code is
not in this folder), used in place of Spindle's shared sampler when OPEN_TOOLS_DSV_SAMPLER=1.

Callers keep their code: measure.run.spindle_service() returns Service(<tinker service client>), whose
create_sampling_client[_async](model_path=..., base_model=...) gives
  - our own server's client for the base model (base_model == BASE_MODEL, no model_path), and for
    every tinker sampler path listed in the line's map file OPEN_LINE_VOLUME_NAME:/train/dsvo/own-sampler.json
    ({"tinker://<run>:train:0/sampler_weights/<name>": "dsvo-<stage>", ...}; read through the
    server's /map route, so the caller needs no volume mount);
  - the normal Spindle client for anything else.
The choice is printed once per client. A path in the map never falls back to Spindle: if its adapter
is not on the volume yet (OPEN_LINE_VOLUME_NAME:/adapters/dsvo-<stage>/), the request is tried again for about 20
minutes and then fails loudly. So the order for a new stage is: export the adapter, then add the map entry.

`sample(prompt, num_samples, sampling_params)` (awaitable, or `.result()`) and `sample_async(...)`
send the renderer's prompt token ids as they are, with max_tokens, temperature, top_p, top_k and the
stop tokens exactly as given (a field left at None gets tinker's own default: temperature 1.0,
top_p 1.0, top_k -1, so nothing cuts the distribution), and return sequences with `.tokens` (ending in
the stop token when one was hit) and `.stop_reason` ("stop" or "length"), which the caller parses
with the same renderer. The caller's seed is NOT sent, and the server passes no seed to the engine:
every answer is a fresh random draw, as on Spindle's sampler (which gave a new answer for the same
seed in 8 of 8 cases, measured 2026-12-08). A seeded row beside a row with a cut ends this engine.
`compute_logprobs[_async](prompt)` gives the log-probability of each prompt token (None for the first).

Transport: a call of N samples is sent as N single-sample requests in parallel, so a cut connection
loses one answer. The N requests of one call share one Modal-Session-ID (same replica, same prompt
prefix); every call has its own id, so a run spreads over all replicas (one id per run would pin the
whole run to one replica); a retry takes a new id and may land on another replica. Dropped requests
(connection errors, HTTP 408/425/429/5xx, a cut reply) are retried with backoff; one try is given up
as hung after a time that follows max_tokens (try_seconds) and tried again. At most
OPEN_TOOLS_DSV_SEQUENCES (768) requests are in flight per process. The proxy token is API_KEY of the
Modal secret OPEN_SERVER_TOKEN_SECRET_NAME (environment MODAL_ENV_NAME), sent as a bearer token, never printed.
This module imports nothing from measure.
"""

import asyncio
import atexit
import os
import random
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field

ENV = "OPEN_TOOLS_DSV_SAMPLER"
URL = (os.environ.get("OPEN_TOOLS_DSV_URL")
       or "https://OPEN_DEEPSEEK_SERVER_HOST").rstrip("/")
BASE_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
ADAPTER_PREFIX = "dsvo-"
CONTEXT = 131072  # the server's context: prompt plus new tokens
ATTEMPTS = int(os.environ.get("OPEN_TOOLS_DSV_ATTEMPTS") or 8)  # tries per request
DEADLINE = float(os.environ.get("OPEN_TOOLS_DSV_DEADLINE") or 3 * 3600)  # seconds for all tries of one request
SEQUENCES = int(os.environ.get("OPEN_TOOLS_DSV_SEQUENCES") or 768)  # requests in flight per process
RETRY_STATUS = {404, 408, 425, 429, 500, 502, 503, 504}  # 404: the adapter is not on the volume yet
MAP_SECONDS = 30.0  # how long a read of the map file is reused
STATS_EVERY = 600.0
TOKEN_KEY = "API_KEY"


def on() -> bool:
    """The switch: OPEN_TOOLS_DSV_SAMPLER=1 (carried into Modal containers by the image environment)."""
    return os.environ.get(ENV, "").strip() == "1"


class OwnSamplerError(RuntimeError):
    """A request or answer that a retry will not change (an invalid request, a refused token, the wrong
    model served, an adapter that never appeared)."""

    permanent = True


@dataclass
class Sequence:
    tokens: list
    stop_reason: str
    logprobs: list | None = None


@dataclass
class Result:
    sequences: list = field(default_factory=list)


def auth() -> dict:
    token = os.environ.get(TOKEN_KEY)
    if not token:
        raise OwnSamplerError(f"{ENV}=1 but {TOKEN_KEY} is not in this process: the function needs the Modal "
                              "secret OPEN_SERVER_TOKEN_SECRET_NAME (environment MODAL_ENV_NAME)")
    return {"Authorization": f"Bearer {token}"}


def _ids(prompt) -> list[int]:
    if hasattr(prompt, "to_ints"):
        return [int(t) for t in prompt.to_ints()]
    return [int(t) for t in prompt]


def request_body(prompt, params, model: str, adapter: str | None) -> dict:
    """The body of one single-sample /generate request: the prompt's token ids and the caller's
    settings as given."""
    pick = lambda name, default: default if getattr(params, name, None) is None else getattr(params, name)  # noqa: E731
    sampling = {
        "max_new_tokens": params.max_tokens,
        "temperature": pick("temperature", 1.0),
        "top_p": pick("top_p", 1.0),
        "top_k": pick("top_k", -1),
    }
    ids = _ids(prompt)
    cap = params.max_tokens
    if not isinstance(cap, int) or cap < 1 or len(ids) + cap > CONTEXT:
        raise OwnSamplerError(f"prompt {len(ids)} + max_tokens {cap!r} tokens do not fit the context of {CONTEXT}")
    stop = getattr(params, "stop", None)
    if stop is not None:  # None: the model's own end token (tinker's meaning); []: no stop at all
        stop = [stop] if isinstance(stop, (str, int)) else list(stop)
        sampling["stop_token_ids"] = [int(s) for s in stop if isinstance(s, int)]
        sampling["stop"] = [s for s in stop if isinstance(s, str)]
        if len(sampling["stop_token_ids"]) + len(sampling["stop"]) != len(stop):
            raise OwnSamplerError("stop sequences must be token ids or strings")
        sampling["ignore_eos"] = not stop
    return {"input_ids": ids, "n": 1, "sampling_params": sampling, "seed": None, "model": model, "adapter": adapter}


def parse_reply(reply: dict, model: str, adapter: str | None) -> Sequence:
    """The reply's one sequence; the server must say it served the model and adapter asked for."""
    if reply.get("model") != model or reply.get("adapter") != adapter:
        raise OwnSamplerError(f"asked for {model} (adapter {adapter}), the server answered with "
                              f"{reply.get('model')!r} (adapter {reply.get('adapter')!r})")
    sequences = reply.get("sequences")
    if not isinstance(sequences, list) or len(sequences) != 1:
        raise OwnSamplerError(f"server gave {len(sequences or [])} sequences for 1 asked")
    reason = sequences[0].get("stop_reason")
    if reason not in ("stop", "length"):
        raise OwnSamplerError(f"unknown stop reason {reason!r}")
    return Sequence([int(t) for t in sequences[0]["tokens"]], reason)


def try_seconds(body: dict) -> float:
    """How long one try may take before it is given up as hung and tried again: 15 minutes of queueing
    plus the answer's token cap at a slow 15 tokens per second (4,096 tokens: 20 minutes; 8,192: 24).
    OPEN_TOOLS_DSV_TRY_SECONDS sets one fixed value."""
    fixed = os.environ.get("OPEN_TOOLS_DSV_TRY_SECONDS")
    if fixed:
        return float(fixed)
    sp = body.get("sampling_params") or {}
    caps = [(one or {}).get("max_new_tokens") or 0 for one in (sp if isinstance(sp, list) else [sp])]
    return 900.0 + float(max(caps, default=0)) / 15.0


class _Stats:
    """Requests of this process: how many, their retries, the longest in seconds. One short line every
    STATS_EVERY seconds and at exit, on stderr."""

    def __init__(self):
        self.lock = threading.Lock()
        self.requests = self.retries = 0
        self.longest = 0.0
        self.printed = time.monotonic()

    def add(self, seconds: float, tries: int) -> None:
        with self.lock:
            self.requests += 1
            self.retries += max(0, tries - 1)
            self.longest = max(self.longest, seconds)
            due = time.monotonic() - self.printed >= STATS_EVERY
            if due:
                self.printed = time.monotonic()
        if due:
            self.report()

    def report(self) -> None:
        if self.requests:
            print(f"own DeepSeek sampler: requests {self.requests}, retries {self.retries}, "
                  f"longest request {self.longest:.0f} s", file=sys.stderr, flush=True)


STATS = _Stats()
atexit.register(STATS.report)
_SLOTS: dict = {}  # event loop -> semaphore of SEQUENCES
_HTTP: dict = {}  # event loop -> httpx.AsyncClient


def _slots() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    if loop not in _SLOTS:
        _SLOTS[loop] = asyncio.Semaphore(SEQUENCES)
    return _SLOTS[loop]


def _http():
    import httpx

    loop = asyncio.get_running_loop()
    client = _HTTP.get(loop)
    if client is None or client.is_closed:
        client = _HTTP[loop] = httpx.AsyncClient(
            timeout=httpx.Timeout(DEADLINE, connect=30.0), follow_redirects=True,
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=256))
    return client


class _Call:
    """What `sample` returns: awaitable (as tinker's APIFuture) or read with .result()."""

    def __init__(self, make):
        self.make = make

    def __await__(self):
        return self.make().__await__()

    def result(self, timeout: float | None = None):
        return _background().submit(self.make()).result(timeout)


class _Loop:
    def __init__(self):
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True, name="own-dsv-sampler").start()

    def submit(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop)


_LOOP: _Loop | None = None
_LOOP_LOCK = threading.Lock()


def _background() -> _Loop:
    global _LOOP
    with _LOOP_LOCK:
        if _LOOP is None:
            _LOOP = _Loop()
        return _LOOP


async def post(url: str, path: str, body: dict, session: str = "", attempts: int = ATTEMPTS,
               deadline_seconds: float = DEADLINE, backoff: float = 15.0, tries: list | None = None) -> dict:
    """One POST with the retries described at the top. `session`: the call's session id; a retry
    after a failure takes a new one."""
    import httpx

    error: Exception | None = None
    deadline = time.monotonic() + deadline_seconds  # one deadline for all tries of this request
    for attempt in range(attempts):
        if tries is not None:
            tries[0] = attempt + 1
        if attempt:
            wait = min(300.0, backoff * 2 ** (attempt - 1)) * (0.75 + 0.5 * random.random())
            if time.monotonic() + wait >= deadline:
                break
            print(f"own DeepSeek sampler: retry {attempt} after {type(error).__name__}: {str(error)[:160]}", flush=True)
            await asyncio.sleep(wait)
        headers = {"content-type": "application/json", **auth(),
                   "Modal-Session-ID": session if session and not attempt else f"dsvo-{uuid.uuid4().hex[:20]}"}
        left = min(deadline - time.monotonic(), try_seconds(body))
        try:
            reply = await asyncio.wait_for(_http().post(f"{url}{path}", json=body, headers=headers), timeout=left)
        except (httpx.TransportError, asyncio.TimeoutError, TimeoutError) as exc:
            error = exc if str(exc) else type(exc)(f"no reply within {left:.0f} s")
            continue
        if reply.status_code in RETRY_STATUS:
            error = RuntimeError(f"HTTP {reply.status_code}: {reply.text[:200]}")
            continue
        if reply.status_code != 200:
            raise OwnSamplerError(f"{path}: HTTP {reply.status_code}: {reply.text[:500]}")
        try:
            return reply.json()
        except ValueError as exc:  # a reply cut after its keep-alive bytes: retried
            error = exc
            continue
    if isinstance(error, RuntimeError) and "HTTP 404" in str(error):
        raise OwnSamplerError(f"{path}: {error} (the adapter is not exported to OPEN_LINE_VOLUME_NAME:/adapters/)")
    raise error or asyncio.TimeoutError(f"no try left before the deadline of {deadline_seconds:.0f} s")


class OwnSamplingClient:
    """A tinker-shaped sampling client on our own server. `adapter`: None for the untrained model, or
    the folder name dsvo-<stage> under OPEN_LINE_VOLUME_NAME:/adapters/; `model`: "base" or the stage's label
    (its tinker sampler path), echoed by the server."""

    no_attempt_limit = True

    def __init__(self, model: str = "base", adapter: str | None = None, url: str | None = None):
        if (model == "base") != (adapter is None):
            raise OwnSamplerError('model "base" goes with no adapter, any other model with its adapter')
        self.model, self.adapter, self.url = model, adapter, (url or URL).rstrip("/")
        self.server = f"own:{self.url}"

    async def _one(self, body: dict, session: str) -> Sequence:
        async with _slots():
            start, tries = time.monotonic(), [0]
            try:
                reply = await post(self.url, "/generate", body, session, tries=tries)
            finally:
                STATS.add(time.monotonic() - start, tries[0])
        return parse_reply(reply, self.model, self.adapter)

    async def _sample(self, prompt, num_samples, sampling_params) -> Result:
        n = int(num_samples)
        if n < 1:
            raise OwnSamplerError(f"num_samples {num_samples!r}: at least 1")
        body = request_body(prompt, sampling_params, self.model, self.adapter)  # refusals before any request
        session = f"dsvo-{uuid.uuid4().hex[:20]}"
        tasks = [asyncio.ensure_future(self._one(dict(body), session)) for _ in range(n)]
        try:
            return Result(list(await asyncio.gather(*tasks)))
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    def sample(self, prompt=None, num_samples=1, sampling_params=None, *args, **kwargs) -> _Call:
        if args or any(v for v in kwargs.values()):  # prompt logprobs and the like: not served
            raise NotImplementedError("our own DeepSeek sampler serves plain sampling only")
        return _Call(lambda: self._sample(prompt, num_samples, sampling_params))

    async def sample_async(self, prompt=None, num_samples=1, sampling_params=None, *args, **kwargs) -> Result:
        return await self.sample(prompt, num_samples, sampling_params, *args, **kwargs)

    async def _logprobs(self, prompt) -> list:
        """The log-probability of each prompt token given the tokens before it (None for the first),
        as tinker's compute_logprobs: read on the engine's own route (unscaled log-probabilities)."""
        body = {"input_ids": _ids(prompt), "return_logprob": True, "logprob_start_len": 0,
                # one sampled token that is not used; never a greedy row beside the line's sampled rows
                "sampling_params": {"max_new_tokens": 1, "temperature": 1.0, "top_p": 1.0, "top_k": -1},
                **({"adapter": self.adapter} if self.adapter else {})}
        async with _slots():
            reply = await post(self.url, "/probe_generate", body)
        return [x[0] for x in reply["meta_info"]["input_token_logprobs"]]

    def compute_logprobs(self, prompt) -> _Call:
        return _Call(lambda: self._logprobs(prompt))

    async def compute_logprobs_async(self, prompt) -> list:
        return await self._logprobs(prompt)


_MAP: dict = {"at": 0.0, "map": {}}


async def stage_map(url: str | None = None, fresh: bool = False) -> dict:
    """The line's map file as the server reads it now: tinker sampler path -> adapter name. Reused for
    MAP_SECONDS. A server that cannot be reached is tried for about 10 minutes, then this fails loudly
    (with the switch on, a stage must never go to Spindle because the map could not be read)."""
    import httpx

    if not fresh and time.monotonic() - _MAP["at"] < MAP_SECONDS and _MAP["at"]:
        return _MAP["map"]
    error = None
    for attempt in range(12):
        try:
            reply = await _http().get(f"{(url or URL).rstrip('/')}/map", headers=auth(), timeout=60)
            if reply.status_code == 200:
                found = reply.json().get("map")
                if isinstance(found, dict):
                    _MAP.update(at=time.monotonic(), map=found)
                    return found
            if reply.status_code in (401, 403):
                raise OwnSamplerError(f"/map: HTTP {reply.status_code} (proxy token refused)")
            error = RuntimeError(f"HTTP {reply.status_code}: {reply.text[:200]}")
        except (httpx.HTTPError, ValueError) as exc:
            error = exc
        await asyncio.sleep(min(60.0, 5.0 * (attempt + 1)))
    raise OwnSamplerError(f"the map of our own DeepSeek sampler cannot be read: {type(error).__name__}: {str(error)[:200]}")


def adapter_folder(name: str) -> str:
    return name if name.startswith(ADAPTER_PREFIX) else ADAPTER_PREFIX + name


class Service:
    """Spindle's service client, with the base model and this line's mapped stages answered by our
    own server. Everything else (training clients, other models, unmapped paths) goes to Spindle."""

    def __init__(self, spindle):
        self.spindle = spindle

    async def _client(self, model_path, base_model):
        if not model_path:
            if base_model != BASE_MODEL:
                return None
            print(f"sampler for {BASE_MODEL} (untrained): our own server {URL}", flush=True)
            return OwnSamplingClient()
        found = await stage_map()
        if model_path not in found:
            found = await stage_map(fresh=True)
        if model_path not in found:
            print(f"sampler for {model_path}: Spindle (not in OPEN_LINE_VOLUME_NAME:/train/dsvo/own-sampler.json)", flush=True)
            return None
        adapter = adapter_folder(str(found[model_path]))
        print(f"sampler for {model_path}: our own server {URL}, adapter {adapter}", flush=True)
        return OwnSamplingClient(model_path, adapter)

    async def _create(self, model_path, base_model, kwargs):
        client = await self._client(model_path, base_model)
        if client is not None:
            return client
        made = self.spindle.create_sampling_client(model_path=model_path, base_model=base_model, **kwargs)
        return await made if hasattr(made, "__await__") else made

    def create_sampling_client(self, model_path=None, base_model=None, **kwargs) -> _Call:
        """Awaitable, or read with .result() (both forms are used on tinker's own service client)."""
        return _Call(lambda: self._create(model_path, base_model, kwargs))

    async def create_sampling_client_async(self, model_path=None, base_model=None, **kwargs):
        return await self._create(model_path, base_model, kwargs)

    def __getattr__(self, name):
        return getattr(self.spindle, name)


def wait_ready(url: str | None = None, limit: float = 3600.0) -> float:
    """Seconds until the server's /health answers 200; a refused token (401, 403) stops at once."""
    import httpx

    url, start = (url or URL).rstrip("/"), time.time()
    while time.time() - start < limit:
        try:
            status = httpx.get(f"{url}/health", headers=auth(), timeout=60, follow_redirects=True).status_code
            if status == 200:
                return time.time() - start
            if status in (401, 403):
                raise OwnSamplerError(f"{url}/health: HTTP {status} (proxy token refused)")
        except httpx.HTTPError:
            pass
        time.sleep(10)
    raise TimeoutError(f"{url} not ready after {limit:.0f} s")
