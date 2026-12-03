"""Authenticated transport and supervision around unmodified native harnesses.

This process has no provider credentials. The trusted controller relays immutable
model requests; native Codex 0.166.0 or DSH 0.1.5rc1 alone decides how to act on
their outputs.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/bridge")


def atomic(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False))
    temporary.replace(path)


def main() -> None:
    config = json.loads((ROOT / "config.json").read_text())
    from harness145.relay import Relay

    relay = Relay(ROOT, config, atomic)
    relay.start()
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "SHELL": "/bin/bash",
        "HOME": "/work/.home",
        "CODEX_HOME": "/work/.codex",
        "TMPDIR": "/work/.tmp",
        "DSH_HOME": "/work/.dsh",
        "DSH_CONTEXT_WINDOW": str(config["context_tokens"]),
    }
    for folder in ["/work/.home", "/work/.codex", "/work/.tmp", "/work/.dsh"]:
        Path(folder).mkdir(exist_ok=True)
        os.chown(folder, 65534, 65534)
    prompt = Path("/archive/USER_PROMPT.txt").read_text(encoding="utf-8")
    if config["harness"] == "codex":
        args = [
            "/opt/codex/bin/codex",
            "exec",
            "--ignore-user-config",
            "--ignore-rules",
            "--skip-git-repo-check",
            "--json",
            "--color",
            "never",
            "-C",
            "/work",
            "--dangerously-bypass-approvals-and-sandbox",
            "--model",
            config["model"],
            "-c",
            'web_search="disabled"',
            "-c",
            'model_provider="benchmark"',
            "-c",
            'model_providers.benchmark.name="Frozen Full-Archive 145 Benchmark"',
            "-c",
            'model_providers.benchmark.base_url="http://127.0.0.1:8000/v1"',
            "-c",
            'model_providers.benchmark.wire_api="responses"',
            "-c",
            "model_providers.benchmark.requires_openai_auth=false",
            "-c",
            "model_providers.benchmark.supports_websockets=false",
            "-c",
            "model_providers.benchmark.request_max_retries=0",
            "-c",
            "model_providers.benchmark.stream_max_retries=0",
            "-c",
            'model_reasoning_effort="high"',
            "-c",
            "model_context_window=" + str(config["context_tokens"]),
            "-c",
            "model_auto_compact_token_limit="
            + str(config["context_tokens"] - config["max_output_tokens"]),
            "-",
        ]
    else:
        args = [
            sys.executable,
            "/opt/harness145/native_dsh.py",
            config["model"],
            str(config["max_output_tokens"]),
        ]
    atomic(
        ROOT / "native-command.json",
        {"argv": args, "environment": env, "external_network_blocked": True, "uid": 65534},
    )

    def unprivileged() -> None:
        os.setgroups([])
        os.setgid(65534)
        os.setuid(65534)

    started = time.monotonic()
    with (
        (ROOT / "native-stdout.jsonl").open("wb") as output,
        (ROOT / "native-stderr.txt").open("wb") as error,
    ):
        child = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=output,
            stderr=error,
            env=env,
            cwd="/work",
            preexec_fn=unprivileged,
            start_new_session=True,
        )
        assert child.stdin is not None
        child.stdin.write(prompt.encode("utf-8"))
        child.stdin.close()
        timed_out = False
        try:
            code = child.wait(timeout=config["episode_seconds"])
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(child.pid, signal.SIGTERM)
            try:
                code = child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                code = child.wait()
    result = {
        "returncode": code,
        "timed_out": timed_out,
        "elapsed_seconds": time.monotonic() - started,
        "native_requests": len(relay.requests),
    }
    atomic(ROOT / "finished.json", result)
    relay.finish(result)
    relay.close()


if __name__ == "__main__":
    main()
