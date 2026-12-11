"""Qwen3.5-397B training-side sampling on our own GPU servers: the client side (the server is not in this
folder; "the server's contract" below is what the client and the server agree on).

QWEN35_PRIVATE_SAMPLER=<server app name> on a command's own line (never exported, as QWEN35_SAMPLING; the
round scripts put it there from QWEN35_ROUND_PRIVATE) sends the training-side sampling of rounds r11 to r29 to
our own SGLang server instead of the production sampler pool:
    env QWEN35_SAMPLING=k20 QWEN35_PRIVATE_SAMPLER=based-qwen35-own-sampler modal run -e MODAL_ENV_NAME ...

Tokens in, tokens out, by Modal function calls (a Modal class with concurrent inputs; no long HTTP requests
through the gateway). The client has the surface our code uses from a tinker sampling client:
`sample(prompt, num_samples, sampling_params)` (awaitable, or `.result()`), `sample_async(...)`, and a result
whose `sequences` have `.tokens` and `.stop_reason` ("stop" or "length"). It sends the renderer's prompt token
ids as they are (no text, no re-rendering, no chat template on the server), with max_tokens, temperature, top_p,
top_k and stop exactly as given (no seed: the engine's sampler refuses a seed with top_k and top_p), and the
stage's sampler path (None: the untrained model); it returns the sampled token ids, so the renderer parses them
as on the pool (reasoning split, answers cut at the cap keep their sampled ids).

Guards (the callers apply them): model key qwen35 only; the shipped sampling (QWEN35_SAMPLING=k20) required,
except for the GLM part (qwen35/glm_part.sh SERVER=private: set val52-qwen35-<stage>-p-off), which keeps the
evaluation suite's own sampling (temperature 0.6, top_p 0.95, no top_k: sent as top_k -1, SGLang's "disabled",
as the pool gets it from tinker's default);
with the variable set, a run is round data of rounds r11 to r29 (names unchanged; the run folder and every row
record the server) or a run whose stage key ends in -p (base-k20-p, r11-k20-p; the untrained model's safety run
qwen35-v3-<round>-safety-base-k20-p); a -p key without the variable is refused; a run folder or answers file holds
answers of one server kind; with the variable set, no sampling client of the production pool is ever made
(`no_pool`). This module imports nothing from measure.
"""

import asyncio
import os
import random
import re
import threading
from dataclasses import dataclass, field

ENV = "QWEN35_PRIVATE_SAMPLER"
APP = os.environ.get(ENV, "").strip()
URL = APP  # a second name for the switch's value (an app name, not a URL)
CLASS = os.environ.get("QWEN35_PRIVATE_CLASS") or "Sampler"  # the server's Modal class (the server's contract)
SERVER_ENV = os.environ.get("QWEN35_PRIVATE_ENV") or "MODAL_ENV_NAME"  # the Modal environment of the server app
PRODUCTION = "production pool"
ATTEMPTS = int(os.environ.get("QWEN35_PRIVATE_ATTEMPTS") or 7)  # tries per request (a replica that lost its engine)
# seconds one try may take (a thinking-on task answer at the cap, 16,384 tokens, takes many minutes)
ATTEMPT_TIMEOUT = float(os.environ.get("QWEN35_PRIVATE_TIMEOUT") or 2 * 3600)
APP_NAME = re.compile(r"based-qwen35-own-[a-z0-9-]+")


def label(app: str | None = None) -> str:
    """The server kind a run asks for: "own:<app>" or "production pool". Every row records the server's own full
    label of its reply (the server's contract: own:<app>:<gpu><count>:tp<t>ep<e>:<fork commit>)."""
    app = APP if app is None else app
    return f"own:{app}" if app else PRODUCTION


def stage_of(model: str | None) -> str | None:
    """The stage name of a sampler path (the server's contract: a request names its stage and the sampler path the client
    expects): QWEN35_PRIVATE_STAGES (a JSON map sampler path -> stage, which measure.run puts into its image from
    qwen35/checkpoints.json), else qwen35/checkpoints.json of the code copy. None: the untrained model."""
    import json

    if not model:
        return None
    table = json.loads(os.environ.get("QWEN35_PRIVATE_STAGES") or "{}")
    if not table:
        from pathlib import Path

        path = Path(__file__).resolve().parents[1] / "qwen35" / "checkpoints.json"
        if path.exists():
            table = {v: k for k, v in json.loads(path.read_text()).items()}
    if model not in table:
        raise PrivateServerError(f"{model}: no stage of qwen35/checkpoints.json has this sampler path")
    return table[model]


SERVER = label()


# the GLM part's sets on our own servers (qwen35/glm_part.sh SERVER=private): the evaluation suite's own sampling
GLM_PART = re.compile(r"val52-qwen35-[a-z0-9]+-p-off")
GLM_SAMPLING = {"temperature": 0.6, "top_p": 0.95}  # measure/rubric_answers.py SAMPLING, no top_k


def glm_part(name: str | None) -> bool:
    return bool(name) and bool(GLM_PART.fullmatch(name))


def check_switch(model_key: str, sampling_name: str, name: str | None = None) -> None:
    """The variable is for qwen35 only and names our app (at import of measure.run, name None). Per run (name
    given): the shipped sampling (QWEN35_SAMPLING=k20) for every name except the GLM part's sets, which never
    take it (they keep the evaluation suite's own sampling)."""
    if not APP:
        return
    if model_key != "qwen35":
        raise SystemExit(f"{ENV} is for MEASURE_MODEL=qwen35 only (got {model_key!r})")
    if not APP_NAME.fullmatch(APP):
        raise SystemExit(f"{ENV} must be our server's Modal app name, based-qwen35-own-... (got {APP!r})")
    if name is None:
        return
    if glm_part(name):
        if sampling_name:
            raise SystemExit(f"{name}: the GLM part keeps the evaluation suite's sampling; unset QWEN35_SAMPLING")
    elif sampling_name != "k20":
        raise SystemExit(f"{name}: {ENV} needs the shipped sampling: QWEN35_SAMPLING=k20 on the same command line")


def round_data(name: str) -> bool:
    """Training data of a round r11 to r29 (run names qwen35-v3-r11-off-pool-sft, qwen35-v3-r11-on-safety-sft, task
    names qwen35-v3-rr11off): the round's number as a whole part of the name."""
    return name.startswith("qwen35-v3-") and bool(re.search(r"(-r|-rr)(?:1[1-9]|2[0-9])(-|off$|on$)", name))


def private_key(name: str) -> bool:
    """A run on our own server whose name holds "k20-p" as a whole part: scoring runs (qwen35-base-k20-p-p145x3,
    base-k20-p-off, qwen35-base-k20-p[-thinking]) and the untrained model's safety runs of rounds sampled on our
    own servers (qwen35-v3-<round>-safety-base-k20-p, ...-k20-p-on)."""
    return bool(re.search(r"(^|-)k20-p(-|$)", name))


def server_of(name: str, production_asked: bool = False) -> str:
    """The server a qwen35 run samples on, or SystemExit. With the switch set: round data of rounds r11 to r29
    and runs with a -p key go to our own server, and nothing goes to the production pool (a caller asking for it
    is refused: no silent pool call); any other run is refused. Without the switch: the production pool, and a
    -p key is refused (it would be read as a run on our own server)."""
    if not APP:
        if glm_part(name):
            raise SystemExit(f"{name}: a GLM part set ending in -p-off is sampled on our own server; put {ENV}=<our app> "
                             "on the command line (qwen35/glm_part.sh SERVER=private), or use val52-qwen35-<stage>-off")
        if private_key(name):
            raise SystemExit(f"{name}: a name with k20-p names a run on our own server; put {ENV}=<our app> on the "
                             "command line, or use the name without -p for the production pool")
        return PRODUCTION
    if production_asked:
        raise SystemExit(f"{name}: with {ENV} set, no run of this command samples on the production pool")
    if round_data(name) or private_key(name) or glm_part(name):
        # per run, for every entry point: the shipped sampling, or none for the GLM part (the command line's
        # QWEN35_SAMPLING, which the job images carry too)
        check_switch("qwen35", os.environ.get("QWEN35_SAMPLING", ""), name)
        return label()
    raise SystemExit(f"{name}: with {ENV} set, a run is round data of rounds r11 to r29, a run whose name holds "
                     "k20-p (e.g. base-k20-p, r11-k20-p) or a GLM part set val52-qwen35-<stage>-p-off, so its files "
                     "never mix with the production pool's")


def check_name(name: str, what: str = "run") -> None:
    """server_of's refusals, for an entry point (names the thing refused)."""
    try:
        server_of(name)
    except SystemExit as error:
        raise SystemExit(f"{what}: {error}") from None


def no_pool(what: str) -> None:
    """Called where a production-pool sampling client would be made: with the switch set, refused (a round
    sampled on our own servers never sends a sampling request to the pool)."""
    if APP:
        raise RuntimeError(f"{what}: {ENV}={APP} is set, so no sampling client of the production pool is made")


def folder_label(rows) -> str | None:
    """The full server label of a folder's own-server rows (None: no such rows)."""
    own = {r.get("server") for r in rows if str(r.get("server") or "").startswith("own:")}
    if len(own) > 1:
        raise RuntimeError(f"rows of several own servers in one folder: {sorted(own)}")
    return own.pop() if own else None


def check_folder(rows, server: str, where: str) -> None:
    """One server kind per run folder: rows without a record were made on the production pool."""
    kinds = {r.get("server") or PRODUCTION for r in rows}
    other = {k.split(":", 1)[0] for k in kinds} - {server.split(":", 1)[0]}
    if other:
        raise RuntimeError(f"{where} already holds answers from {sorted(kinds)}; this run samples on {server}. "
                           "A run folder holds answers of one server kind (amendment 11): use a new run name.")


@dataclass
class Sequence:
    tokens: list
    stop_reason: str
    logprobs: list | None = None


@dataclass
class Result:
    sequences: list = field(default_factory=list)
    server: object = None  # the server's own label of the reply (app, GPUs, layout, engine commit)


class PrivateServerError(RuntimeError):
    """An answer the server gave that a retry will not change (HTTP 4xx other than 408/425/429)."""


def _ids(prompt) -> list[int]:
    if hasattr(prompt, "to_ints"):
        return [int(t) for t in prompt.to_ints()]
    return [int(t) for t in prompt]


def request_body(prompt, num_samples: int, params, model: str | None, tag: str | None = None) -> dict:
    """One generate request (the server's contract): the prompt's token ids and the caller's settings as given; the stage
    and the sampler path it must match (None: the untrained model); no seed (the engine ignores it)."""
    stop = getattr(params, "stop", None)
    if stop is not None:  # None: the model's own end token (tinker's meaning); []: no stop at all
        stop = [stop] if isinstance(stop, (str, int)) else list(stop)
        if any(not isinstance(x, int) for x in stop):
            raise PrivateServerError(f"stop strings are not served (token ids only): {stop}")
    top_k = getattr(params, "top_k", None)
    if glm_part(tag):  # the GLM part: the suite's own sampling, exactly; no top_k is top_k -1 (SGLang: disabled)
        got = {"temperature": params.temperature, "top_p": params.top_p}
        if got != GLM_SAMPLING or top_k not in (None, -1):
            raise PrivateServerError(f"{tag}: the GLM part samples at {GLM_SAMPLING} without top_k (got {got}, top_k {top_k})")
        top_k = -1
    elif params.temperature is None or params.top_p is None or top_k in (None, -1):
        raise PrivateServerError("temperature, top_k and top_p are all required on our own server (the shipped sampling)")
    return {
        "input_ids": _ids(prompt),
        "n": int(num_samples),
        "max_new_tokens": int(params.max_tokens),
        "temperature": params.temperature,
        "top_k": int(top_k),
        "top_p": params.top_p,
        "stop_token_ids": stop,
        "stage": stage_of(model),
        "sampler_path": model or None,
        **({"tag": tag} if tag else {}),
    }


def parse_reply(reply: dict, num_samples: int) -> Result:
    if "error" in reply:  # the server's contract: permanent errors are a reply; transient ones are retried by the caller
        e = reply["error"] or {}
        if e.get("permanent", True):
            raise PrivateServerError(f"{e.get('kind')}: {str(e.get('message'))[:400]}")
        raise RuntimeError(f"transient {e.get('kind')}: {str(e.get('message'))[:200]}")
    sequences = reply.get("sequences")
    if not isinstance(sequences, list) or len(sequences) != num_samples:
        raise PrivateServerError(f"server gave {len(sequences or [])} sequences for {num_samples} asked")
    out = []
    for s in sequences:
        reason = s.get("stop_reason")
        if reason not in ("stop", "length"):
            raise PrivateServerError(f"unknown stop reason {reason!r}")
        out.append(Sequence([int(t) for t in s["tokens"]], reason))
    return Result(out, reply.get("server"))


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
        threading.Thread(target=self.loop.run_forever, daemon=True, name="private-sampler").start()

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


class PrivateSamplingClient:
    """A tinker-shaped sampling client on our own server, by Modal function calls. `model`: None for the
    untrained model, or the tinker:// sampler path of a stage whose adapter is exported to
    based-answers:/adapters/qwen35-<stage>/ (the server refuses a stage whose EXPORT.json names another path)."""

    no_attempt_limit = True  # train/fresh_sampler.py: the production pool's 3,300 s attempt cap does not apply

    def __init__(self, app: str | None = None, model: str | None = None, session_id: str | None = None,
                 attempts: int = ATTEMPTS, attempt_timeout: float = ATTEMPT_TIMEOUT, backoff: float = 30.0, call=None,
                 expect: str | None = None):
        self.app = app or APP
        if not self.app:
            raise RuntimeError(f"{ENV} is not set")
        self.model = model or None
        self.session_id = session_id  # kept for the callers' logs; function calls need no sticky routing
        self.attempts, self.attempt_timeout, self.backoff = attempts, attempt_timeout, backoff
        self._call_fn = call  # tests: a stand-in for the server's generate call
        self.retries = 0
        self.last_server = None
        self.expect = expect  # the full label of the folder's earlier own-server rows: every reply must carry it

    def _server_call(self):
        if self._call_fn is None:
            import modal

            server = modal.Cls.from_name(self.app, CLASS, environment_name=SERVER_ENV)()
            self._call_fn = server.generate.remote.aio
        return self._call_fn

    async def _post(self, body: dict) -> dict:
        error: Exception | None = None
        for attempt in range(self.attempts):
            if attempt:
                self.retries += 1
                wait = min(300.0, self.backoff * 2 ** (attempt - 1)) * (0.75 + 0.5 * random.random())
                print(f"own server: retry {attempt} after {type(error).__name__}: {str(error)[:160]}", flush=True)
                await asyncio.sleep(wait)
            try:
                reply = await asyncio.wait_for(self._server_call()(body), timeout=self.attempt_timeout)
                result = parse_reply(reply, int(body["n"]))  # a permanent error raises here; a transient one is retried
                return reply
            except PrivateServerError:
                raise
            except Exception as exc:  # noqa: BLE001 - a lost replica, a timeout, a transient engine error: retried
                error = exc
        raise error or RuntimeError("no attempt made")

    async def _sample(self, prompt, num_samples, sampling_params) -> Result:
        body = request_body(prompt, num_samples, sampling_params, self.model, self.session_id)
        result = parse_reply(await self._post(body), int(num_samples))
        if not str(result.server or "").startswith(f"own:{self.app}:"):
            raise PrivateServerError(f"the reply names server {result.server!r}, not own:{self.app}:...")
        if self.expect and result.server != self.expect:  # one server kind per folder, by its full label
            raise PrivateServerError(f"this folder holds answers of {self.expect}; the server answers as {result.server}")
        self.last_server = result.server
        return result

    def sample(self, prompt, num_samples, sampling_params, *args, **kwargs) -> "_Call":
        if args or any(v for v in kwargs.values()):  # prompt logprobs and the like: not served by this path
            raise NotImplementedError("our own server serves plain sampling on this path")
        return _Call(lambda: self._sample(prompt, num_samples, sampling_params))

    async def sample_async(self, prompt, num_samples, sampling_params, *args, **kwargs) -> Result:
        return await self.sample(prompt, num_samples, sampling_params, *args, **kwargs)

    def fresh(self) -> "PrivateSamplingClient":
        """The client a retry on a 'fresh session' gets (train/fresh_sampler.py): the same server and model."""
        return PrivateSamplingClient(self.app, self.model, self.session_id, self.attempts, self.attempt_timeout,
                                     self.backoff, self._call_fn, self.expect)


def client_for(model: str | None, session_id: str | None = None, rows=None) -> PrivateSamplingClient:
    """The client of one run: `rows` are the run folder's earlier answers (their own-server label is the one
    every reply must carry)."""
    return PrivateSamplingClient(APP, model, session_id, expect=folder_label(rows or []))


def sessions_for(client: PrivateSamplingClient):
    """train/fresh_sampler.py's retry loop on a private client: a 'fresh session' is the same server,
    model and session id."""
    from train import fresh_sampler

    async def fresh():
        return client.fresh()

    return fresh_sampler.sessions(client, fresh)
