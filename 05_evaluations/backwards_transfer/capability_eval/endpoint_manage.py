"""Publish, submit, monitor, and summarize multi-model GSM8K Modal Flash Eval runs."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from zipfile import ZipFile

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVER = "https://flash-eval.us-east-1.modal.com"
ENV = "bok"
EVALUATION_MODULE = "capability_eval.gsm8k_eval:evaluation"
EVALUATION_KEY = "capability-gsm8k-endpoints-v1"
BENCHMARKS: dict[str, dict[str, Any]] = {
    "gsm8k": {
        "module": "capability_eval.gsm8k_eval:evaluation",
        "key": "capability-gsm8k-endpoints-v1",
        "title": "GSM8K",
        "prompt_protocol": "capability-gsm8k-zeroshot-v1",
        "default_max_tokens": 8192,
        "default_smoke_count": 8,
        "idempotency_prefix": "cap-gsm8k-",
    },
    "mmlu-pro": {
        "module": "capability_eval.mmlu_pro_eval:evaluation",
        "key": "capability-mmlu-pro-980-endpoints-v1",
        "title": "MMLU-Pro-980",
        "prompt_protocol": "capability-mmlu-pro-zeroshot-v1",
        "default_max_tokens": 16384,
        "default_smoke_count": 14,
        "idempotency_prefix": "cap-mmlu-pro-980-",
    },
}
CONTRACT8_WHEEL = (
    REPO_ROOT
    / "vendor"
    / "main-16c4b00ff19b832ffbee1a10efc82a5d7fc8b848"
    / "modal_evals-0.0.0-py3-none-any.whl"
)
CONTRACT8_SHA256 = "f220dd5f786faf6669bee907c1fcd1f127630e079a9d26871cbe5ba129ccbc1d"
SDK_MOUNT = Path("/tmp/capability-gsm8k-contract8-sdk")


def ensure_contract8_sdk() -> Path:
    if not CONTRACT8_WHEEL.is_file():
        raise FileNotFoundError(f"Pinned contract-8 SDK wheel not found: {CONTRACT8_WHEEL}")
    actual = hashlib.sha256(CONTRACT8_WHEEL.read_bytes()).hexdigest()
    if actual != CONTRACT8_SHA256:
        raise ValueError(f"SDK wheel digest mismatch: {actual} != {CONTRACT8_SHA256}")
    marker = SDK_MOUNT / ".sha256"
    if not (marker.is_file() and marker.read_text(encoding="utf-8").strip() == CONTRACT8_SHA256):
        SDK_MOUNT.mkdir(parents=True, exist_ok=True)
        with ZipFile(CONTRACT8_WHEEL) as archive:
            archive.extractall(SDK_MOUNT)
        tmp = marker.with_suffix(".tmp")
        tmp.write_text(CONTRACT8_SHA256 + "\n", encoding="utf-8")
        tmp.replace(marker)
    return SDK_MOUNT


def flash_env() -> dict[str, str]:
    env = os.environ.copy()
    sdk = str(ensure_contract8_sdk())
    parts = [sdk, str(REPO_ROOT)]
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["MODAL_ENVIRONMENT"] = ENV
    env.setdefault("MODAL_PROFILE", "modal-labs")
    return env


def flash(*args: str) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-m",
        "modal_evals.cli",
        *args,
        "--environment",
        ENV,
        "--server",
        SERVER,
    ]
    res = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True, env=flash_env())
    return json.loads(res.stdout)


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, delete=False, encoding="utf-8"
    ) as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    Path(f.name).replace(path)


async def resolve_endpoint(endpoint_name: str, env_name: str = ENV) -> dict[str, Any]:
    from modal.client import _Client
    from modal_proto import api_pb2 as p

    client = await _Client.from_env()
    page_before = time.time()
    while True:
        resp = await client._stub.EndpointList(
            p.EndpointListRequest(
                environment_name=env_name,
                pagination=p.ListPagination(max_objects=100, created_before=page_before),
            )
        )
        for row in resp.items:
            if row.name != endpoint_name:
                continue
            info = (
                await client._stub.EndpointGetInfo(
                    p.EndpointGetInfoRequest(endpoint_id=row.endpoint_id)
                )
            ).info
            if info.lifecycle.stopped_at:
                continue
            status_name = p.EndpointGetInfoResponse.EndpointStatus.Name(info.status)
            return {
                "name": row.name,
                "endpoint_id": row.endpoint_id,
                "deployment_id": row.active_deployment_id,
                "status": status_name,
                "model_name": info.model_name or info.repo_id,
                "repo_id": info.repo_id,
                "revision": info.revision,
                "service_url": info.service_url,
                "serving_mode": p.EndpointServingMode.Name(info.serving_mode),
            }
        if len(resp.items) < 100:
            break
        page_before = resp.items[-1].metadata.creation_info.created_at
    raise ValueError(f"Endpoint {endpoint_name!r} not found in environment {env_name!r}")


def cmd_publish(args: argparse.Namespace) -> None:
    bench = BENCHMARKS[args.benchmark]
    receipt = flash("publish", bench["module"])
    if args.output:
        atomic_json(args.output, receipt)
    print(json.dumps(receipt, indent=2))


def cmd_resolve(args: argparse.Namespace) -> None:
    info = asyncio.run(resolve_endpoint(args.endpoint))
    print(json.dumps(info, indent=2))


def cmd_run(args: argparse.Namespace) -> None:
    bench = BENCHMARKS[args.benchmark]
    info = asyncio.run(resolve_endpoint(args.endpoint))
    if not info["deployment_id"] or info["status"] != "ENDPOINT_STATUS_LIVE":
        raise RuntimeError(
            f"Endpoint {args.endpoint!r} is not live yet (status={info['status']}, "
            f"deployment_id={info['deployment_id']!r})"
        )

    max_tokens = args.max_tokens if args.max_tokens is not None else bench["default_max_tokens"]
    smoke_count = (
        args.smoke_count if args.smoke_count is not None else bench["default_smoke_count"]
    )
    params = {
        "actor": {
            "kind": "flash-endpoint",
            "endpoint_id": info["endpoint_id"],
            "deployment_id": info["deployment_id"],
        },
        "model_label": args.label or info["repo_id"] or info["name"],
        "reasoning_wire": args.reasoning_wire,
        "thinking": args.thinking,
        "reasoning_effort": args.reasoning_effort,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": max_tokens,
        "system_message": args.system_message,
        "prompt_protocol": bench["prompt_protocol"],
    }
    source: dict[str, Any] = {"split": args.split}
    if args.split == "smoke":
        source["smoke_count"] = smoke_count

    args.output.parent.mkdir(parents=True, exist_ok=True)
    params_path = args.output.with_suffix(".params.json")
    atomic_json(params_path, params)

    cli_args = [
        "run",
        bench["key"],
        "--name",
        args.name or f"{bench['title']} · {params['model_label']} · {args.split}",
        "--params",
        f"@{params_path.resolve()}",
        "--source",
        json.dumps(source),
        "--trials",
        str(args.trials),
        "--trial-concurrency",
        str(args.concurrency),
        "--readiness-timeout-seconds",
        str(args.readiness_timeout),
        "--idempotency-key",
        args.idempotency_key or f"{bench['idempotency_prefix']}{args.output.stem}",
        "--tag",
        f"benchmark={args.benchmark}",
        "--tag",
        f"split={args.split}",
        "--tag",
        f"endpoint={args.endpoint}",
        "--tag",
        f"thinking={args.thinking}",
    ]
    if args.release:
        cli_args = [
            "run",
            "--release",
            args.release,
            *cli_args[2:],
        ]
    if args.wait:
        cli_args.append("--wait")

    receipt = flash(*cli_args)
    bundle = {
        "benchmark": args.benchmark,
        "endpoint": info,
        "params": params,
        "source": source,
        "job": receipt,
    }
    atomic_json(args.output, bundle)
    print(json.dumps(bundle, indent=2))


def cmd_status(args: argparse.Namespace) -> None:
    print(json.dumps(flash("job", args.job_id), indent=2))


def cmd_results(args: argparse.Namespace) -> None:
    res = flash("results", args.job_id)
    if args.output:
        atomic_json(args.output, res)
    print(json.dumps(res, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    pub = sub.add_parser("publish")
    pub.add_argument("--benchmark", choices=tuple(BENCHMARKS), default="gsm8k")
    pub.add_argument("--output", type=Path, default=None)
    pub.set_defaults(func=cmd_publish)

    res = sub.add_parser("resolve")
    res.add_argument("endpoint")
    res.set_defaults(func=cmd_resolve)

    run = sub.add_parser("run")
    run.add_argument("--benchmark", choices=tuple(BENCHMARKS), default="gsm8k")
    run.add_argument("--endpoint", required=True)
    run.add_argument("--label", default=None)
    run.add_argument("--name", default=None)
    run.add_argument("--release", default=None)
    run.add_argument(
        "--reasoning-wire",
        choices=("default", "deepseek", "enable_thinking", "reasoning_effort"),
        default="default",
    )
    run.add_argument("--thinking", choices=("on", "off", "default"), default="on")
    run.add_argument(
        "--reasoning-effort", choices=("none", "low", "medium", "high", "xhigh"), default="high"
    )
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--top-p", type=float, default=1.0)
    run.add_argument("--max-tokens", type=int, default=None)
    run.add_argument("--system-message", default="You are a helpful assistant.")
    run.add_argument("--split", choices=("smoke", "full"), default="full")
    run.add_argument("--smoke-count", type=int, default=None)
    run.add_argument("--trials", type=int, default=1)
    run.add_argument("--concurrency", type=int, default=32)
    run.add_argument("--readiness-timeout", type=int, default=1800)
    run.add_argument("--idempotency-key", default=None)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--wait", action="store_true")
    run.set_defaults(func=cmd_run)

    st = sub.add_parser("status")
    st.add_argument("job_id")
    st.set_defaults(func=cmd_status)

    out = sub.add_parser("results")
    out.add_argument("job_id")
    out.add_argument("--output", type=Path, default=None)
    out.set_defaults(func=cmd_results)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
