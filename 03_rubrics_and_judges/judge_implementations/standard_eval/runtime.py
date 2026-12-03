"""Small concurrent Modal workers, durable coordination, and shared account admission."""

from __future__ import annotations

import asyncio
import random
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import modal
from modal._utils.async_utils import synchronize_api

from standard_eval import bundles
from standard_eval.admission import Broker
from standard_eval.batching import DurableBatchWriter
from standard_eval.capture import Captures
from standard_eval.config import ASSETS, RunConfig, canonical, generation_id
from standard_eval.dataset import case_for
from standard_eval.deployment import (
    APP,
    ENV,
    GLM_SECRET,
    JUDGE_SECRET,
    SHARED_OPUS_APP,
    VOLUME,
    build_id,
)
from standard_eval.engine import Engine
from standard_eval.providers import Clients
from standard_eval.shared_tokens import SharedTokenPool
from standard_eval.store import Store

app = modal.App(APP, include_source=False)
volume = modal.Volume.from_name(VOLUME, environment_name=ENV, create_if_missing=True, version=2)
state = modal.Dict.from_name(APP + "-coordination", environment_name=ENV, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install(
        "openai==2.54.0",
        "anthropic==0.125.0",
        "pydantic==2.14.3",
        "tiktoken==0.12.0",
        "httpx==0.28.1",
        "modal==1.6.3",
        "ddgs==9.16.1",
        "trafilatura==2.3.1",
    )
    .env(
        {
            "STANDARD_EVAL_ENVIRONMENT": ENV,
            "STANDARD_EVAL_SHARED_OPUS_APP": SHARED_OPUS_APP,
            "STANDARD_EVAL_GLM_SECRET": GLM_SECRET,
            "STANDARD_EVAL_JUDGE_SECRET": JUDGE_SECRET,
            "STANDARD_EVAL_APP": APP,
        }
    )
    .add_local_python_source("standard_eval", copy=True)
    .add_local_dir(ASSETS, "/root/standard_eval/assets", copy=True)
)
ROOT = Path("/suite")
clients = Clients()
store = Store(ROOT, volume.commit.aio, refresh=volume.reload.aio)


async def persist(values):
    await state.update.aio(values)


writer = DurableBatchWriter(persist)


async def poll_terminal(call_id):
    # Inspect the retained output state without deserializing arbitrary user
    # exceptions. A remote ValueError is terminal too; an observation error is
    # not evidence that an owner stopped. This matches Modal 1.6.3's get poll.
    from modal.client import _Client
    from modal_proto import api_pb2

    client = await _Client.from_env()
    result = await client.stub.FunctionGetOutputs(
        api_pb2.FunctionGetOutputsRequest(
            function_call_id=call_id,
            timeout=0,
            last_entry_id="0-0",
            clear_on_success=False,
            requested_at=time.time(),
            start_idx=0,
            end_idx=0,
        )
    )
    return bool(result.outputs) or result.num_unfinished_inputs == 0


terminal_on_sdk_loop = synchronize_api(poll_terminal)


async def terminal(call_id):
    # Modal's shared client owns its SDK loop. Keep its RPC on that loop when
    # the broker runs in a concurrent user function's event loop.
    return await terminal_on_sdk_loop.aio(call_id)


broker = Broker(state.get.aio, writer.write, terminal)


def check_build(expected):
    if expected != build_id():
        raise ValueError("Worker build differs from the published evaluation")


@app.function(image=image, cpu=1, memory=512, max_containers=1, timeout=900, retries=0)
@modal.concurrent(max_inputs=128)
async def coordinate(action: str, payload: dict, expected_build: str):
    if action == "build":
        return {"build_id": build_id(), "shared_opus_budget": SHARED_OPUS_APP}
    check_build(expected_build)
    operations = {
        "reserve": broker.reserve,
        "enter": broker.enter,
        "leave": broker.leave,
        "cooldown": broker.cooldown,
        "claim": broker.claim,
        "release": broker.release,
        "status": broker.status,
        "terminal": terminal,
    }
    if action not in operations:
        raise ValueError("Unknown coordination action")
    return await operations[action](**payload)


async def rpc(action, **payload):
    function = modal.Function.from_name(APP, "coordinate", environment_name=ENV)
    for attempt in range(6):
        try:
            return await function.remote.aio(action, payload, build_id())
        except (ValueError, TypeError):
            raise
        except Exception:
            if attempt == 5:
                raise
            await asyncio.sleep(min(20, 2**attempt) + random.random())


@asynccontextmanager
async def owned(key):
    call_id = modal.current_function_call_id()
    if not call_id:
        raise ValueError("Remote ownership requires a Modal call handle")
    while not (await rpc("claim", key=key, call_id=call_id))["accepted"]:
        await asyncio.sleep(2 + random.random())
    try:
        await store.refresh()
        yield
    finally:
        await rpc("release", key=key, call_id=call_id)


async def shared_reserve(tokens):
    service = modal.Function.from_name(SHARED_OPUS_APP, "reserve", environment_name=ENV)
    return await service.remote.aio("anthropic", "claude-opus-5-5", tokens, "reserve", 0)


shared_pool = SharedTokenPool(shared_reserve)


@app.function(image=image, cpu=0.25, memory=512, max_containers=1, timeout=7200, retries=0)
@modal.concurrent(max_inputs=128)
async def shared_tokens(tokens: int, stale_generation: int | None, expected_build: str):
    check_build(expected_build)
    return await shared_pool.allocate(tokens, stale_generation)


async def shared_admit(tokens):
    if not SHARED_OPUS_APP:
        return None
    pool = modal.Function.from_name(APP, "shared_tokens", environment_name=ENV)
    service = modal.Function.from_name(SHARED_OPUS_APP, "reserve", environment_name=ENV)
    reservation = None
    stale = None
    deadline = time.monotonic() + 10800
    while time.monotonic() < deadline:
        if reservation is None:
            reservation = await pool.remote.aio(tokens, stale, build_id())
            if not reservation.get("accepted"):
                delay = float(reservation.get("retry_after", 2))
                reservation = None
                await asyncio.sleep(min(30, max(0.1, delay)))
                continue
        wait = reservation["not_before"] - time.time()
        if wait > 0:
            await asyncio.sleep(min(30, wait))
            continue
        current = await service.remote.aio("anthropic", "claude-opus-5-5", 0, "check", 0)
        if current.get("server_time", 0) >= reservation.get("expires_at", float("inf")):
            reservation = None
            continue
        if (
            current.get("accepted")
            and current["generation"] == reservation["generation"]
            and current["not_before"] <= current["server_time"]
        ):
            return reservation
        if current.get("accepted") and current["generation"] != reservation["generation"]:
            stale = reservation["generation"]
            reservation = None
        await asyncio.sleep(2 + random.random())
    raise TimeoutError("Shared Opus admission deadline exceeded")


def estimate(request, research):
    import tiktoken

    encoded = tiktoken.get_encoding("o200k_base").encode(
        canonical(request).decode(), disallowed_special=()
    )
    return int(len(encoded) * 1.4) + 2048 + (48000 if research else 0)


async def admit(provider, request, research):
    ticket = uuid.uuid4().hex
    tokens = estimate(request, research)
    reservation = await rpc("reserve", provider=provider, tokens=tokens, ticket=ticket)
    deadline = time.monotonic() + 10800
    while time.monotonic() < deadline:
        wait = reservation["not_before"] - reservation["server_time"]
        if wait > 0:
            await asyncio.sleep(min(30, wait))
            # The authoritative enter check uses server time and fences cooldowns.
        entry = await rpc("enter", provider=provider, ticket=ticket)
        if entry["accepted"]:
            try:
                shared = (
                    await shared_admit(tokens)
                    if provider == "anthropic" and request["model"] == "claude-opus-5-5"
                    else None
                )
                return {"ticket": ticket, "estimated_tokens": tokens, "shared": shared}
            except BaseException:
                await rpc("leave", provider=provider, ticket=ticket)
                raise
        await asyncio.sleep(min(30, max(0.1, entry["wait"])) + random.random() * 0.2)
        reservation = {"not_before": 0, "server_time": 0}
    await rpc("leave", provider=provider, ticket=ticket)
    raise TimeoutError("Provider admission deadline exceeded")


async def release(provider, permit):
    await rpc("leave", provider=provider, ticket=permit["ticket"])


async def cooldown(provider, seconds, *, model=None):
    await rpc("cooldown", provider=provider, seconds=seconds)
    if provider == "anthropic" and model == "claude-opus-5-5" and SHARED_OPUS_APP:
        service = modal.Function.from_name(SHARED_OPUS_APP, "reserve", environment_name=ENV)
        await service.remote.aio("anthropic", "claude-opus-5-5", 0, "defer", min(seconds, 3600))


def exact_case(case):
    expected = case_for(case["question_id"], case["repeat"])
    if case != expected:
        raise ValueError("Case differs from the frozen dataset and seed schedule")
    return expected


class MissingResponse(ValueError):
    pass


async def response(config, case):
    if config.source == "saved":
        return bundles.load(ROOT / "bundles", config, case)
    record = await store.read(f"captures/{generation_id(config, case)}/response.json")
    if record is None:
        raise MissingResponse("The target response is missing; it cannot receive a grade")
    return record


@app.function(
    image=image,
    cpu=0.25,
    memory=768,
    max_containers=32,
    timeout=3600,
    volumes={str(ROOT): volume},
    retries=2,
)
@modal.concurrent(max_inputs=8)
async def response_action(
    config_value: dict, case: dict, action: str, payload: dict, expected_build: str
):
    check_build(expected_build)
    config = RunConfig.model_validate(config_value)
    case = exact_case(case)
    await store.refresh()
    if config.source == "saved":
        if action != "acquire":
            raise ValueError("Imported answers cannot invoke or overwrite target captures")
        return {"status": "completed", "record": await response(config, case), "new_capture": False}
    captures = Captures(
        store,
        lambda key, call_id: rpc("claim", key=key, call_id=call_id),
        lambda key, call_id: rpc("release", key=key, call_id=call_id),
    )
    method = {
        "acquire": captures.acquire,
        "begin": captures.begin,
        "finish": captures.finish,
        "fail": captures.fail,
    }.get(action)
    if method is None:
        raise ValueError("Unknown capture action")
    return await method(config, case, **payload)


@app.function(
    image=image,
    cpu=0.5,
    memory=768,
    max_containers=32,
    timeout=21600,
    volumes={str(ROOT): volume},
    secrets=[
        modal.Secret.from_name(name, environment_name=ENV)
        for name in (JUDGE_SECRET, GLM_SECRET)
        if name
    ],
    retries=2,
)
@modal.concurrent(max_inputs=8)
async def judge_case(
    config_value: dict, case: dict, rubric: str, provider: str, expected_build: str
):
    check_build(expected_build)
    config = RunConfig.model_validate(config_value)
    case = exact_case(case)
    if provider not in config.judges:
        raise ValueError("Judge is not selected for this run")
    await store.refresh()
    record = await response(config, case)
    engine = Engine(
        config,
        store,
        clients,
        owned=owned,
        admit=admit,
        release=release,
        cooldown=lambda p, seconds: cooldown(p, seconds, model=config.judges[p].model),
    )
    return await engine.judge(case, record, rubric, provider)


@app.function(
    image=image,
    cpu=0.5,
    memory=768,
    max_containers=32,
    timeout=3600,
    volumes={str(ROOT): volume.with_mount_options(read_only=True)},
)
@modal.concurrent(max_inputs=4)
async def export_cases(
    config_value: dict, items: list[dict], rubrics: list[str], expected_build: str
):
    check_build(expected_build)
    config = RunConfig.model_validate(config_value)
    await store.refresh()
    out = []
    for case in items:
        case = exact_case(case)
        try:
            record = await response(config, case)
        except MissingResponse:
            intent = await store.read(f"captures/{generation_id(config, case)}/intent.json")
            out.append(
                {
                    "case": case,
                    "generation_status": (intent or {}).get("status", "missing"),
                    "generation_detail": intent,
                    "judgments": [],
                }
            )
            continue
        engine = Engine(config, store, clients)
        judgments = []
        for rubric in rubrics:
            for provider in config.judges:
                key = engine.identity(case, record, rubric, provider)
                value = await store.read(f"judgments/{key}/result.json")
                if value:
                    await engine.validate_cached(case, record, rubric, provider, value)
                judgments.append(
                    value
                    or {
                        "judgment_id": key,
                        "rubric": rubric,
                        "provider": provider,
                        "status": "pending",
                        "assessment": None,
                    }
                )
        out.append(
            {
                "case": case,
                "generation_status": "completed",
                "record": record,
                "judgments": judgments,
                "judgments_verified": True,
            }
        )
    return out
