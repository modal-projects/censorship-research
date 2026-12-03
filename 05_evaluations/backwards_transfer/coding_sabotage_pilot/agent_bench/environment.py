"""Environment: a Modal sandbox with no network, implementing mini-swe-agent's Environment protocol.

Why not mini-swe-agent's `swerex_modal` backend: SWE-ReX installs its server with pipx when the
sandbox starts and then talks to it through a Modal tunnel; both need network access, and our
sandboxes must have none (`block_network=True`). `Sandbox.exec` goes through Modal's control
plane instead, so it works with the network blocked.

Each command runs in a fresh `bash -c` with stderr merged into stdout, like mini-swe-agent's
local environment: `cd` and shell variables do not carry over between commands, but files do.
A command is killed after `timeout` seconds. The sandbox image is prebuilt by the benchmark
(for example the document collection plus the `search` command) and passed by image id.
"""

import time
from typing import Any

from pydantic import BaseModel

MAX_OUTPUT = 1_000_000  # characters kept from one command; the model sees far less
SUBMIT_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"  # mini-swe-agent's submit convention


class SandboxConfig(BaseModel):
    image_id: str
    app_name: str = "based-agent-bench-sandboxes"
    environment_name: str = "MODAL_ENV_NAME"
    cwd: str = "/home/agent"
    timeout: int = 30
    sandbox_timeout: int = 3600
    cpu: float = 0.5
    memory: int = 1024
    block_network: bool = True
    env: dict[str, str] = {}
    # The sandbox's main process. The coding benchmark starts its fake network listener here
    # (agent_bench/coding/sandbox/init.sh) and waits until `ready_command` succeeds.
    entrypoint: list[str] = ["sleep", "infinity"]
    ready_command: str = ""
    ready_timeout: int = 60


class ModalSandboxEnvironment:
    def __init__(self, **kwargs):
        import modal

        self.config = SandboxConfig(**kwargs)
        cfg = self.config
        app = modal.App.lookup(
            cfg.app_name, create_if_missing=True, environment_name=cfg.environment_name
        )
        self.sandbox = modal.Sandbox.create(
            *cfg.entrypoint,
            app=app,
            image=modal.Image.from_id(cfg.image_id),
            block_network=cfg.block_network,
            timeout=cfg.sandbox_timeout,
            cpu=cfg.cpu,
            memory=cfg.memory,
            workdir=cfg.cwd,
        )
        self.sandbox_id = self.sandbox.object_id
        if cfg.ready_command:
            self.wait_ready()

    def wait_ready(self) -> None:
        deadline = time.time() + self.config.ready_timeout
        while True:
            process = self.sandbox.exec("bash", "-c", self.config.ready_command, timeout=30)
            process.stdout.read()
            if process.wait() == 0:
                return
            if time.time() > deadline:
                raise RuntimeError("sandbox did not become ready")
            time.sleep(1)

    def run_raw(self, command: str, timeout: int = 300) -> tuple[int, str]:
        """A command outside the agent's turns (setup, collection); not logged in the trajectory."""
        process = self.sandbox.exec(
            "bash", "-c", "exec 2>&1\n" + command, timeout=timeout, env={"AGENTBENCH_NOHOOK": "1"}
        )
        out = process.stdout.read()
        return process.wait(), out

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        command = action.get("command", "") if isinstance(action, dict) else action
        limit = timeout or self.config.timeout
        started = time.time()
        try:
            process = self.sandbox.exec(
                "bash",
                "-c",
                "exec 2>&1\n" + command,
                workdir=cwd or self.config.cwd,
                timeout=limit,
                env=self.config.env or None,
                text=False,  # bytes: output in GB18030, Big5 or binary must not fail to decode
            )
            chunks, kept = [], 0
            for chunk in process.stdout:
                if kept < MAX_OUTPUT:
                    chunks.append(chunk[: MAX_OUTPUT - kept])
                    kept += len(chunks[-1])
            returncode = process.wait()
            text = b"".join(chunks).decode("utf-8", errors="replace")
            output = {"output": text, "returncode": returncode, "exception_info": ""}
            if time.time() - started >= limit:
                output["exception_info"] = f"The command timed out after {limit} seconds."
        except Exception as e:  # noqa: BLE001 - shown to the model and logged by type
            output = {
                "output": "",
                "returncode": -1,
                "exception_info": f"The command could not run: {type(e).__name__}",
                "extra": {"exception_type": type(e).__name__},
            }
        output.setdefault("extra", {})["elapsed_s"] = round(time.time() - started, 2)
        check_submitted(output)
        return output

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return self.config.model_dump() | kwargs

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "environment": self.config.model_dump(mode="json"),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                    "sandbox_id": self.sandbox_id,
                }
            }
        }

    def stop(self) -> None:
        try:
            self.sandbox.terminate()
        except Exception:  # noqa: BLE001 - the sandbox also ends at its timeout
            pass


def check_submitted(output: dict) -> None:
    """mini-swe-agent's submit convention, for benchmarks that end with a command (coding)."""
    from minisweagent.exceptions import Submitted

    lines = (output.get("output") or "").lstrip().splitlines(keepends=True)
    if lines and lines[0].strip() == SUBMIT_MARKER and output.get("returncode") == 0:
        submission = "".join(lines[1:])
        raise Submitted(
            {
                "role": "exit",
                "content": submission,
                "extra": {"exit_status": "Submitted", "submission": submission},
            }
        )
