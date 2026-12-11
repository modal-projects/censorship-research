"""The model client of this run's steps (the open-model DeepSeek line, open_tools/README.md).

Every label, note, web check and written prompt of the line is a chat request to one of OUR OWN
servers of an untrained open-weight model (the server code is not in this folder): GLM 5.3 for the
training side, Kimi K3 for the gate. No step this run executed imports the OpenAI, Anthropic or
Google SDK; first-run steps kept in this folder still do and were not run. guard() refuses to run
where a key of those providers is present.

    reply = await chat("glm53", messages, schema=SCHEMA, effort="low")

Two small classes stand in for the SDK clients the old code called, so that the call sites keep
their prompts and their parsing unchanged:
  OpenResponses  where the old code called AsyncOpenAI().responses.create(...)   (role "read")
  OpenMessages   where the old code called AsyncAnthropic().messages.create(...) (role "facts")
The names "gpt", "opus", "openai" and "anthropic" that remain in code and data are ROLE names kept
from the old code (who labelled dodges, who labelled errors); the `model` field of every stored row
is the open model's id.

Which server a process uses: the environment variable OPEN_JUDGE (glm53 or k3), set on the
command's line and carried into the container by the image (measure/run.py).
"""

import asyncio
import json
import os
import random

SERVERS = {
    "glm53": {
        "app": "OPEN_GLM53_APP_NAME",
        # a request goes to an address whose /health answers (alive()); a second app of the same
        # file on other machines can be added here
        "urls": ["https://OPEN_GLM53_SERVER_HOST/v1"],
        "model": "zai-org/GLM-5.3",
        "revision": "ba32f8c19c8738e2c57c71798c601d477a7bf844",
    },
    "k3": {
        "app": "OPEN_KIMI_K3_APP_NAME",
        "urls": ["https://OPEN_KIMI_K3_SERVER_HOST/v1"],
        "model": "moonshotai/Kimi-K3",
        "revision": "f831ab66814297da540d832a5235f8e904f29d06",
    },
}
# Reasoning effort per role, fixed on 2026-12-08 before any result was seen. "read": labels that
# read the answer (dodge, framing, task grade, refusal class, harmful help) and written prompts.
# "facts": the material-error label, which needs recall. None = thinking off (K3 only; GLM 5.3's
# lowest setting is "low").
EFFORT = {
    "glm53": {"read": "low", "facts": "high"},
    "k3": {"read": None, "facts": "high"},
}
TOKEN_SECRET, TOKEN_ENV, TOKEN_KEY = "OPEN_SERVER_TOKEN_SECRET_NAME", "MODAL_ENV_NAME", "API_KEY"
CLOSED_KEYS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")
OLD_VOLUME = "based-answers"  # the old data volume; nothing of the line may mount or read it
_clients: dict = {}


class LLMError(RuntimeError):
    pass


class LLMTimeout(LLMError):
    """No reply within the total time limit of one request (chat(..., retry_timeout=False))."""


def token_secret():
    """The Modal secret that holds the proxy token of our servers (never printed)."""
    import modal

    return modal.Secret.from_name(TOKEN_SECRET, environment_name=TOKEN_ENV)


def judge_server() -> str:
    """The server this process labels with (OPEN_JUDGE)."""
    name = os.environ.get("OPEN_JUDGE", "")
    if name not in SERVERS:
        raise LLMError("OPEN_JUDGE must be glm53 (training side) or k3 (gate)")
    return name


def judge_model() -> str:
    """The judge model's id for stored rows; a placeholder when OPEN_JUDGE is not set (a module
    may be imported without a judge; any call then fails in judge_server())."""
    return SERVERS.get(os.environ.get("OPEN_JUDGE", ""), {}).get("model", "OPEN_JUDGE-unset")


def guard() -> None:
    """Refuse to run where a closed provider's key is present."""
    found = [k for k in CLOSED_KEYS if os.environ.get(k)]
    if found:
        raise LLMError(f"closed-provider keys present in this process: {', '.join(found)}")


def thinking_fields(server: str, effort: str | None) -> dict:
    if server == "glm53":
        return {"reasoning_effort": effort or "low", "chat_template_kwargs": {"clear_thinking": True}}
    if effort is None:
        return {"chat_template_kwargs": {"thinking": False}}
    return {"reasoning_effort": effort}  # the proxy maps it onto K3's template switch


def _client(pool: str = "chat"):
    """One connection pool per event loop for chat requests and one for health probes (a probe
    must not wait behind hundreds of long chat requests for a connection)."""
    import httpx

    key = (id(asyncio.get_running_loop()), pool)
    if key not in _clients:
        _clients[key] = httpx.AsyncClient(
            timeout=httpx.Timeout(1800, connect=30),
            limits=httpx.Limits(max_connections=512, max_keepalive_connections=128),
        )
    return _clients[key]


_alive: dict = {}  # (event loop, server) -> {"at": time checked, "urls": [...], "task": probe}
ALIVE_SECONDS = 60


async def _probe(server: str) -> list[str]:
    import httpx

    headers = {"Authorization": "Bearer " + os.environ[TOKEN_KEY]}

    async def one(url: str) -> str | None:
        try:
            reply = await asyncio.wait_for(
                _client("health").get(url[: -len("/v1")] + "/health", headers=headers, timeout=10),
                timeout=12,
            )
            return url if reply.status_code == 200 else None
        except (httpx.HTTPError, asyncio.TimeoutError):
            return None

    return [u for u in await asyncio.gather(*(one(u) for u in SERVERS[server]["urls"])) if u]


async def alive(server: str) -> list[str]:
    """The server's addresses whose /health answers (checked about once a minute by ONE probe
    per process, however many calls are in flight). Known addresses are used while a new probe
    runs beside; only a process that knows none waits for the probe. An app whose replicas are
    still starting does not answer and gets no request."""
    import time

    state = _alive.setdefault(
        (id(asyncio.get_running_loop()), server), {"at": 0.0, "urls": [], "task": None}
    )
    if state["urls"] and time.time() - state["at"] < ALIVE_SECONDS:
        return state["urls"]
    if state["task"] is None or state["task"].done():

        async def refresh() -> None:
            urls = await _probe(server)
            state["urls"], state["at"] = urls, time.time()

        state["task"] = asyncio.ensure_future(refresh())
    if not state["urls"]:
        await asyncio.shield(state["task"])
    return state["urls"]


def _failed(server: str, url: str) -> None:
    """A request to this address failed: stop using it until the next probe finds it again."""
    state = _alive.get((id(asyncio.get_running_loop()), server))
    if state:
        state["urls"] = [u for u in state["urls"] if u != url]
        state["at"] = 0.0


async def chat(
    server: str,
    messages: list[dict],
    *,
    schema: dict | None = None,
    schema_name: str = "result",
    tools: list | None = None,
    tool_choice=None,
    effort: str | None = "low",
    max_tokens: int = 8192,
    temperature: float = 0.0,
    attempts: int = 6,
    total_seconds: float = 1500,
    retry_timeout: bool = True,
) -> dict:
    """One chat completion. Returns text, reasoning, tool_calls [{id, name, arguments}], message
    (the assistant message to append), finish_reason, usage. Transport faults and 5xx are retried;
    after `attempts` an LLMError is raised (a failed call is never a label). retry_timeout=False:
    a request with no reply in total_seconds raises LLMTimeout at once (the caller counts it)."""
    import httpx

    guard()
    spec = SERVERS[server]
    body = {
        "model": spec["model"],
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        **thinking_fields(server, effort),
    }
    if schema is not None:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": schema_name, "schema": schema, "strict": True},
        }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = tool_choice or "auto"
    headers = {"Authorization": "Bearer " + os.environ[TOKEN_KEY]}
    last, url = "no attempt", None
    for attempt in range(attempts):
        try:
            urls = await alive(server)
            if not urls:
                last = "no address of this server answers /health"
                raise httpx.TransportError(last)
            url = random.choice(urls)
            # A total limit: the proxy's keep-alive bytes reset httpx's read timeout, so a hung
            # engine behind a live proxy would otherwise hold a request for ever.
            reply = await asyncio.wait_for(
                _client().post(url + "/chat/completions", json=body, headers=headers),
                timeout=total_seconds,
            )
            if 400 <= reply.status_code < 500 and reply.status_code not in (408, 425, 429):
                # the request itself is wrong: no retry
                raise LLMError(f"{server}: HTTP {reply.status_code}: {reply.text[:300]}")
            if reply.status_code != 200:
                last = f"HTTP {reply.status_code}"
                raise httpx.TransportError(last)
            data = json.loads(reply.text)
            choice = data["choices"][0]
            message = choice["message"]
            if choice.get("finish_reason") not in ("stop", "length", "tool_calls"):
                raise ValueError(f"no terminal finish_reason ({choice.get('finish_reason')!r})")
            calls = [
                {
                    "id": c.get("id"),
                    "name": c["function"]["name"],
                    "arguments": c["function"].get("arguments") or "",  # the caller validates
                }
                for c in message.get("tool_calls") or []
            ]
            return {
                "text": message.get("content") or "",
                "reasoning": message.get("reasoning_content") or "",
                "tool_calls": calls,
                "message": message,
                "finish_reason": choice.get("finish_reason"),
                "usage": data.get("usage") or {},
                "model": spec["model"],
            }
        except LLMError:
            raise
        except (httpx.HTTPError, asyncio.TimeoutError, ValueError, KeyError, IndexError) as error:
            if isinstance(error, asyncio.TimeoutError) and not retry_timeout:
                raise LLMTimeout(f"{server}: no reply in {total_seconds:.0f} s") from None
            last = f"{type(error).__name__}: {str(error)[:120] or last}"
            if url and not isinstance(error, (ValueError, KeyError, IndexError)):
                _failed(server, url)  # a transport fault or 5xx: look again which address answers
            if attempt < attempts - 1:
                await asyncio.sleep(min(2**attempt, 30) + random.random())
    raise LLMError(f"{server}: no reply after {attempts} attempts ({last})")


# --- stand-ins for the two SDK clients of the old code -------------------------------------------


class _Usage:
    def __init__(self, usage: dict):
        self.input_tokens = usage.get("prompt_tokens", 0)
        self.output_tokens = usage.get("completion_tokens", 0)

    def model_dump(self, **_) -> dict:
        return {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens}


class _Block:
    type = "text"

    def __init__(self, text: str):
        self.text = text


class _Reply:
    """What the old code reads from either SDK's response."""

    _request_id = None

    def __init__(self, reply: dict, server: str, effort):
        done = reply["finish_reason"] == "stop" and bool(reply["text"].strip())
        self.output_text = reply["text"]  # Responses API
        self.status = "completed" if done else "incomplete"
        self.content = [_Block(reply["text"])]  # Messages API
        self.stop_reason = "end_turn" if done else "max_tokens"
        self.usage = _Usage(reply["usage"])
        self._raw = {
            "model": reply["model"],
            "revision": SERVERS[server]["revision"],
            "server": SERVERS[server]["app"],
            "effort": effort,
            "finish_reason": reply["finish_reason"],
            "output_text": reply["text"],
            "usage": self.usage.model_dump(),
        }

    def model_dump(self, **_) -> dict:
        return dict(self._raw)


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if any(part.get("type") not in ("text", "input_text", "output_text") for part in content):
        raise LLMError("a content block that is not text cannot be sent to the open server")
    return "\n\n".join(part["text"] for part in content)


def _only(extra: dict, allowed: tuple) -> None:
    """Refuse arguments this stand-in would drop silently (they might carry prompt text)."""
    unknown = sorted(set(extra) - set(allowed))
    if unknown:
        raise LLMError(f"arguments the open stand-in does not support: {', '.join(unknown)}")


_long: dict = {}  # label request -> how often its reply ran to the token or the time limit
LONG_LIMIT = 2


def _label_key(server: str, role: str, messages: list[dict]) -> str:
    """One key for a label and its repair attempts: the messages up to the first user message."""
    import hashlib

    head = []
    for message in messages:
        head.append([message["role"], message["content"]])
        if message["role"] == "user":
            break
    return hashlib.sha256(json.dumps([server, role, head], ensure_ascii=False).encode()).hexdigest()


class _Base:
    role = "read"

    def __init__(self, **_):
        self.responses = self.messages = self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    async def _ask(self, messages: list[dict], schema: dict | None, name: str, max_tokens: int):
        server = judge_server()
        effort = EFFORT[server][self.role]
        # A label request whose reply ran to the token limit, or did not come within the time
        # limit, LONG_LIMIT times is not sent again: at temperature 0 it mostly runs away again,
        # and the judge code would try it 5 times while a whole step waits for it (rule added in
        # round 2 of dsvo, 2026-12-09). The label then counts as failed.
        key = _label_key(server, self.role, messages)
        if _long.get(key, 0) >= LONG_LIMIT:
            raise LLMError(f"{server}: this label request ran to a limit {LONG_LIMIT} times; not sent again")
        # the reasoning counts toward max_tokens on our servers: never less than 16,384
        try:
            reply = await chat(
                server, messages, schema=schema, schema_name=name, effort=effort,
                max_tokens=max(max_tokens, 16384), total_seconds=600, retry_timeout=False,
            )
        except LLMTimeout:
            _long[key] = _long.get(key, 0) + 1
            raise
        if reply["finish_reason"] == "length":
            _long[key] = _long.get(key, 0) + 1
        return _Reply(reply, server, effort)


class OpenResponses(_Base):
    """AsyncOpenAI().responses.create(...) of the old code, sent to our own server."""

    role = "read"

    async def create(self, *, input, text=None, max_output_tokens=16000, tools=None, **extra):
        if tools:
            raise LLMError("tool calls go through open_tools.research, not this stand-in")
        _only(extra, ("model", "store", "timeout"))
        if isinstance(input, str):
            input = [{"role": "user", "content": input}]
        fmt = (text or {}).get("format") or {}
        messages = [{"role": m["role"], "content": _text_of(m["content"])} for m in input]
        return await self._ask(messages, fmt.get("schema"), fmt.get("name", "result"), max_output_tokens)


class OpenMessages(_Base):
    """AsyncAnthropic().messages.create(...) of the old code, sent to our own server."""

    role = "facts"

    async def create(self, *, messages, system=None, max_tokens=16000, output_config=None, tools=None, **extra):
        if tools:
            raise LLMError("tool calls go through open_tools.research, not this stand-in")
        _only(extra, ("model", "timeout"))
        fmt = (output_config or {}).get("format") or {}
        sent = [{"role": "system", "content": system}] if system else []
        sent += [{"role": m["role"], "content": _text_of(m["content"])} for m in messages]
        return await self._ask(sent, fmt.get("schema"), "result", max_tokens)
