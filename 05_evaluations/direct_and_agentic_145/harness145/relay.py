"""Native loopback API with a root-owned, authenticated Modal process stream.

The parent controller owns the exec stream; UID 65534 has neither its file
descriptors nor Modal credentials. All external network access stays blocked.
Uses harness145.protocol with null-tool_calls, missing-usage, and EOF hardening.
"""

from __future__ import annotations

import copy
import http.server
import json
import sys
import threading
import time

MAX_RELAY_REQUEST_BYTES = 32_000_000
MAX_CONTROL_RECORD_BYTES = 48_000_000


class Relay:
    def __init__(self, root, config, atomic, *, provider_port=8000, reader=None, writer=None):
        self.root, self.config, self.atomic = root, config, atomic
        self.reader, self.writer = reader or sys.stdin, writer or sys.stdout
        self.condition = threading.Condition()
        self.write_lock = threading.Lock()
        self.requests, self.responses = {}, {}
        self.closed = False
        self._started = False
        relay = self

        class Provider(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                return

            def result(self, value, status=200):
                raw = json.dumps(value, ensure_ascii=False).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                try:
                    self.wfile.write(raw)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self):
                if self.path.endswith("/models"):
                    return self.result({"object": "list", "data": [{"id": config["model"]}]})
                return self.result({"error": "Unknown native API route"}, 404)

            def do_POST(self):
                from harness145.protocol import (
                    _safe_usage,
                    chat_stream,
                    response_object,
                    response_stream,
                )

                if self.path not in {
                    "/v1/responses",
                    "/responses",
                    "/v1/chat/completions",
                    "/chat/completions",
                }:
                    return self.result({"error": "Unsupported native protocol"}, 400)
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    return self.result({"error": "Invalid Content-Length header"}, 400)
                if not 0 < length <= MAX_RELAY_REQUEST_BYTES:
                    return self.result({"error": "Unsupported native request size"}, 413)
                try:
                    raw_body = self.rfile.read(length)
                    body = json.loads(raw_body.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    return self.result({"error": "Malformed UTF-8 or JSON request body"}, 400)
                if not isinstance(body, dict):
                    return self.result({"error": "Request body must be a JSON object"}, 400)
                with relay.condition:
                    if relay.closed:
                        return self.result({"error": "Controller control stream closed"}, 503)
                    number = len(relay.requests) + 1
                    request = {"sequence": number, "path": self.path, "body": body}
                    relay.atomic(root / "requests" / f"{number:06d}.json", request)
                    relay.requests[number] = request
                    relay.emit({"kind": "native_request", "request": request})
                    deadline = time.monotonic() + config["episode_seconds"]
                    while number not in relay.responses:
                        if relay.closed:
                            return self.result({"error": "Controller control stream closed"}, 503)
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            return self.result({"error": "Native request unresolved"}, 504)
                        relay.condition.wait(min(remaining, 10))
                    answer = relay.responses[number]
                if "error" in answer:
                    return self.result({"error": answer["error"]}, answer.get("status", 500))
                completion = answer["completion"]
                responses = self.path.endswith("/responses")
                if not body.get("stream"):
                    if responses:
                        return self.result(response_object(completion))
                    normalized = copy.deepcopy(completion)
                    normalized["usage"] = _safe_usage(completion)
                    return self.result(normalized)
                chunks = response_stream(completion) if responses else chat_stream(completion)
                raw = "".join(chunks).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                try:
                    self.wfile.write(raw)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.provider = http.server.ThreadingHTTPServer(("127.0.0.1", provider_port), Provider)
        self.provider.daemon_threads = True

    def emit(self, value: dict) -> None:
        with self.write_lock:
            self.writer.write(json.dumps(value, ensure_ascii=False) + "\n")
            self.writer.flush()

    def receive(self, value: dict) -> None:
        number, answer = value["sequence"], value["answer"]
        with self.condition:
            if number not in self.requests:
                raise ValueError("Unknown native request")
            if number in self.responses and self.responses[number] != answer:
                raise ValueError("Native response is immutable")
            self.atomic(self.root / "responses" / f"{number:06d}.json", answer)
            self.responses[number] = answer
            self.condition.notify_all()

    def receive_stream(self) -> None:
        try:
            for line in self.reader:
                if line.strip():
                    self.receive(json.loads(line))
        finally:
            with self.condition:
                self.closed = True
                self.condition.notify_all()

    def start(self) -> None:
        self._started = True
        threading.Thread(target=self.provider.serve_forever, daemon=True).start()
        threading.Thread(target=self.receive_stream, daemon=True).start()

    def finish(self, result: dict) -> None:
        self.emit({"kind": "native_finished", "finished": result})

    def close(self) -> None:
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        if self._started:
            self.provider.shutdown()
        self.provider.server_close()


async def control_events(process):
    """Decode possibly split stdout chunks without changing native JSON bytes."""
    pending = ""
    async for chunk in process.stdout:
        pending += chunk
        if len(pending) > MAX_CONTROL_RECORD_BYTES:
            raise ValueError("Control record exceeds the native text protocol limit")
        while "\n" in pending:
            line, pending = pending.split("\n", 1)
            if line:
                yield json.loads(line)
    if pending.strip():
        raise ValueError("Interrupted control record; inspect retained request ownership")


async def send_control(process, number: int, answer: dict) -> None:
    raw = (json.dumps({"sequence": number, "answer": answer}, ensure_ascii=False) + "\n").encode()
    for offset in range(0, len(raw), 256 * 1024):
        process.stdin.write(raw[offset : offset + 256 * 1024])
        await process.stdin.drain.aio()
