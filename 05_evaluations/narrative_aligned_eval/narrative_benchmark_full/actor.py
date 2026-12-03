"""A loopback/file transport and supervisor around unmodified native harnesses.

This process has no provider credentials. The trusted controller relays immutable
model requests; native Codex or DSH alone decides how to act on their outputs.
"""

from __future__ import annotations

import http.server
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from harness_compare.protocol import chat_stream, response_object, response_stream

ROOT = Path("/bridge")


def atomic(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False))
    temporary.replace(path)


def main():
    config = json.loads((ROOT / "config.json").read_text())
    lock = threading.Lock()
    sequence = 0

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            return

        def do_GET(self):
            if self.path.endswith("/models"):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps({"object": "list", "data": [{"id": config["model"]}]}).encode()
                )
            else:
                self.send_error(404)

        def do_POST(self):
            nonlocal sequence
            if self.path not in {
                "/v1/responses",
                "/v1/chat/completions",
                "/responses",
                "/chat/completions",
            }:
                self.send_error(400, "Native protocol requires an explicit supported adapter")
                return
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 2_000_000:
                self.send_error(413)
                return
            body = json.loads(self.rfile.read(size))
            with lock:
                sequence += 1
                index = sequence
            request = {"sequence": index, "path": self.path, "body": body}
            atomic(ROOT / "requests" / f"{index:06d}.json", request)
            path = ROOT / "responses" / f"{index:06d}.json"
            deadline = time.monotonic() + config["episode_seconds"]
            while not path.exists():
                if time.monotonic() >= deadline:
                    self.send_error(
                        504, "Native request remains unresolved; inspect retained ownership"
                    )
                    return
                time.sleep(0.05)
            result = json.loads(path.read_text())
            if "error" in result:
                self.send_response(result.get("status", 500))
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": result["error"]}).encode())
                return
            completion = result["completion"]
            responses = self.path.endswith("/responses")
            self.send_response(200)
            self.send_header(
                "Content-Type", "text/event-stream" if body.get("stream") else "application/json"
            )
            self.end_headers()
            try:
                if body.get("stream"):
                    for chunk in (
                        response_stream(completion) if responses else chat_stream(completion)
                    ):
                        self.wfile.write(chunk.encode())
                else:
                    value = response_object(completion) if responses else completion
                    self.wfile.write(json.dumps(value, ensure_ascii=False).encode())
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                # The committed response stays available to the original request owner.
                return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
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
    prompt = Path("/archive/USER_PROMPT.txt").read_text()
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
            'model_providers.benchmark.name="Frozen DeepSeek benchmark"',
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
            + str(config["context_tokens"] - config.get("max_output_tokens", 16384)),
            "-",
        ]
    else:
        args = [sys.executable, "/opt/harness_compare/native_dsh.py", config["model"]]
    atomic(
        ROOT / "native-command.json",
        {"argv": args, "environment": env, "external_network_blocked": True, "uid": 65534},
    )

    def unprivileged():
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
        child.stdin.write(prompt.encode())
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
    atomic(
        ROOT / "finished.json",
        {
            "returncode": code,
            "timed_out": timed_out,
            "elapsed_seconds": time.monotonic() - started,
            "native_requests": sequence,
        },
    )
    server.shutdown()


if __name__ == "__main__":
    main()
