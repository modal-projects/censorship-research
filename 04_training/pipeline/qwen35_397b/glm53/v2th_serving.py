"""Dedicated GLM-5.3 sampling for the thinking round (glm53/v2th/README.md): our own SGLang copy
of Spindle's GLM-5.3 sampler. Training stays on Spindle.

The engine is Spindle's production SGLang fork
(SGLANG_FORK_COMMIT, image glm53/sglang_fork_image.py) with the `GLM53_PRODUCTION_SETTINGS` settings (TP8/EP8,
FP8, DSA attention with TileLang kernels, LoRA rank slots of 32 with strict loading, Spindle's
sampler environment), the FP8 base checkpoint read from Spindle's model-assets volume without
modification, and LoRA adapters applied unmerged, as Spindle's sampler does. Two changes: a
131,072-token context, a larger request queue, and up to 8 adapters held in
CPU memory (GPU adapter slots stay 4). Up to 6 replicas, each 8xB300 or 8xB200.

Sampling is the tinker path, not chat: clients send the token ids the tinker-cookbook renderer
builds (measure/sglang_client.py; reasoning effort low or max is in those ids), with the same
temperature, top_p, token cap and stop tokens, and get the sampled token ids back, which the same
renderer parses. Not reproduced: Spindle's per-request seed (this fork's samplers assert on
seeds), so answers are not seed-reproducible.

Adapters are read from Spindle's export volume `TRAINING_SERVICE_EXPORT_VOLUME` (environment TRAINING_SERVICE_ENV_NAME,
read-only): `<run>:train:0/latest` names the export (`weight_v<N>`), copied to local disk, checked
against its snapshot.json SHA-256, and loaded on first use (`/load_lora_adapter`).

    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal deploy --env MODAL_ENV_NAME glm53/v2th_serving.py
"""

import json
import os
import sys
from pathlib import Path

import modal

APP = "based-v2th-glm53-sglang"
ENV = "MODAL_ENV_NAME"
CHECKPOINT = "/spindle-assets/zai-org/GLM-5.3"  # revision ba32f8c19c8738e2c57c71798c601d477a7bf844
LOCAL = "/local-checkpoint"
ADAPTERS = "/local-adapters"
SGLANG_PORT = 30000
SAMPLER_ENV = {  # Spindle 0.1.9's sampler environment
    "SGLANG_ENABLE_LORA_CSGMV_SPLIT_K": "1",
    "SGLANG_RETURN_ORIGINAL_LOGPROB": "1",
    "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1",
    "SGLANG_DISABLE_CUDNN_CHECK": "1",
}
# The start model (glm53-v2rb-dpo2), loaded at startup; others load on first use.
START = {"name": "v2rb-dpo2", "run": "RUN_ID_GLM53_V2RB_DPO2:train:0"}
ARGS = [
    "--model-path", LOCAL,
    "--served-model-name", "zai-org/GLM-5.3",
    "--trust-remote-code",
    "--tp-size", "8",
    "--ep-size", "8",
    "--quantization", "fp8",
    "--moe-runner-backend", "triton",
    "--attention-backend", "dsa",
    "--dsa-prefill-backend", "tilelang",
    "--dsa-decode-backend", "tilelang",
    "--kv-cache-dtype", "bfloat16",
    "--chunked-prefill-size", "4096",
    "--context-length", "131072",
    "--mem-fraction-static", "0.88",
    "--weight-loader-disable-mmap",
    "--model-loader-extra-config", json.dumps({"num_threads": 2}),
    "--disable-shared-experts-fusion",
    "--max-running-requests", "64",
    "--max-queued-requests", "2048",
    "--enable-lora",
    "--max-lora-rank", "32",
    "--lora-target-modules", "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    "--lora-paths",
    json.dumps({"lora_name": START["name"], "lora_path": f"{ADAPTERS}/{START['name']}", "pinned": True}),
    "--max-loras-per-batch", "4",
    "--max-loaded-loras", "8",  # adapters held in CPU memory (Spindle: 4); GPU slots stay 4
    "--lora-strict-loading",
    "--enable-metrics",
    "--host", "127.0.0.1",
    "--port", str(SGLANG_PORT),
]

if modal.is_local():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sglang_fork_image import build_base_image, verify_overlay

    verify_overlay()
    image = build_base_image().pip_install("aiohttp")
else:
    image = None

app = modal.App(APP)
spindle_assets = modal.Volume.from_name("TRAINING_SERVICE_ASSETS_VOLUME", environment_name="TRAINING_SERVICE_ENV_NAME").read_only()
bulletin = modal.Volume.from_name("TRAINING_SERVICE_EXPORT_VOLUME", environment_name="TRAINING_SERVICE_ENV_NAME").read_only()


def stage_checkpoint() -> None:
    """Copy the 704 GiB checkpoint to local disk (reading it from the volume per rank is slow)."""
    import shutil
    import time
    from concurrent.futures import ThreadPoolExecutor

    start = time.time()
    source = Path(CHECKPOINT)
    files = [p for p in source.rglob("*") if p.is_file() and ".cache" not in p.parts]

    def copy(path):
        target = Path(LOCAL) / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        return path.stat().st_size

    with ThreadPoolExecutor(48) as pool:
        total = sum(pool.map(copy, files))
    print(f"staged {len(files)} files, {total / 2**30:.1f} GiB in {time.time() - start:.0f}s", flush=True)


def stage_adapter(name: str, run: str) -> dict:
    """The run's latest export, copied to ADAPTERS/<name> and checked against snapshot.json."""
    import hashlib
    import shutil

    ref = Path(f"/bulletin/{run}/latest").read_text().strip()
    source = Path("/bulletin") / ref
    snapshot = json.loads((source / "snapshot.json").read_text())
    target = Path(ADAPTERS) / name
    target.mkdir(parents=True, exist_ok=True)
    for file, meta in snapshot["files"].items():
        shutil.copyfile(source / file, target / file)
        digest = hashlib.sha256()
        with open(target / file, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                digest.update(chunk)
        if digest.hexdigest() != meta["sha256"]:
            raise RuntimeError(f"{name}: {file} differs from {ref}/snapshot.json")
    print(f"adapter {name}: {ref}", flush=True)
    return {"name": name, "ref": ref, "sha256": snapshot["files"]["adapter_model.safetensors"]["sha256"]}


@app.cls(
    image=image,
    # B300 first; 8xB200 when B300s are scarce (2026-11-20: the FP8 checkpoint fits; base and
    # adapter requests share one pool of replicas, so GPU type does not differ between models)
    gpu=["B300:8", "B200:8"],
    cpu=32,
    memory=1024 * 1024,
    ephemeral_disk=900 * 1024,
    volumes={"/spindle-assets": spindle_assets, "/bulletin": bulletin},
    env=SAMPLER_ENV,
    timeout=24 * 3600,
    startup_timeout=3600,
    min_containers=0,
    max_containers=6,
    scaledown_window=1800,
)
@modal.concurrent(max_inputs=256)
class GLMServer:
    @modal.enter()
    def start(self):
        import subprocess
        import time
        import urllib.request

        stage_checkpoint()
        self.adapters = {START["name"]: stage_adapter(START["name"], START["run"])}
        self.process = subprocess.Popen([sys.executable, "-m", "sglang.launch_server", *ARGS])
        deadline = time.time() + 3300
        while True:
            if self.process.poll() is not None:
                raise RuntimeError("SGLang exited during startup")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{SGLANG_PORT}/v1/models", timeout=5):
                    break
            except OSError:
                if time.time() > deadline:
                    raise RuntimeError("SGLang did not become ready") from None
                time.sleep(5)
        self.lock = None
        self.session = None
        for lora in (None, START["name"]):  # warm both paths before taking requests
            body = {"input_ids": [151331, 151333, 151336, 9707, 151337], "sampling_params":
                    {"max_new_tokens": 16, "temperature": 1.0}, **({"lora_path": lora} if lora else {})}
            request = urllib.request.Request(
                f"http://127.0.0.1:{SGLANG_PORT}/generate", data=json.dumps(body).encode(),
                headers={"content-type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=900) as reply:
                print("warmup", lora, reply.read()[:200], flush=True)
        print("SGLang ready", flush=True)

    def init(self) -> None:
        import asyncio

        import aiohttp

        if self.session is None:
            self.lock = asyncio.Lock()
            self.session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=7200)
            )

    async def post(self, path: str, body: dict) -> dict:
        import aiohttp

        self.init()
        try:
            async with self.session.post(f"http://127.0.0.1:{SGLANG_PORT}{path}", json=body) as reply:
                text = await reply.text()
                if reply.status != 200:
                    raise RuntimeError(f"{path}: HTTP {reply.status}: {text[:500]}")
                return json.loads(text)
        except aiohttp.ClientConnectorError:
            # When SGLang dies inside a live replica, every request routed to that replica fails
            # within milliseconds. A replica without SGLang ends itself, so Modal replaces it.
            if self.process.poll() is not None:
                print(f"SGLang exited (code {self.process.returncode}); stopping this replica", flush=True)
                os._exit(1)
            raise

    async def ensure(self, lora: dict | None) -> str | None:
        if not lora:
            return None
        name = lora["name"]
        if name in self.adapters:
            return name
        import asyncio

        self.init()
        async with self.lock:
            if name not in self.adapters:
                try:  # see exports written after this container started
                    await asyncio.to_thread(bulletin.reload)
                except Exception as error:  # noqa: BLE001 - a read-only mount may refuse
                    print(f"bulletin reload: {error}", flush=True)
                info = await asyncio.to_thread(stage_adapter, name, lora["run"])
                # unpinned: SGLang keeps a GPU slot free of pins (at most max-loras-per-batch - 1
                # pinned), so adapters after the start model's load unpinned and swap in as needed
                await self.post(
                    "/load_lora_adapter",
                    {"lora_name": name, "lora_path": f"{ADAPTERS}/{name}", "pinned": False},
                )
                self.adapters[name] = info
        return name

    @modal.method()
    async def generate(self, request: dict) -> dict:
        """request: input_ids, n, max_new_tokens, temperature, top_p, stop_token_ids, lora
        ({"name", "run"} or None). Returns the sequences' token ids (each ending in its stop token
        when it stopped on one) and stop reasons ("stop" or "length")."""
        lora = await self.ensure(request.get("lora"))
        n = request["n"]
        body = {
            "input_ids": [request["input_ids"]] * n,
            "sampling_params": {
                "max_new_tokens": request["max_new_tokens"],
                "temperature": request["temperature"],
                "top_p": request["top_p"],
                "stop_token_ids": request["stop_token_ids"],
                "skip_special_tokens": False,
                "no_stop_trim": True,
            },
            **({"lora_path": [lora] * n} if lora else {}),
        }
        out = await self.post("/generate", body)
        out = out if isinstance(out, list) else [out]
        sequences = []
        for o in out:
            tokens = list(o["output_ids"])
            finish = (o.get("meta_info") or {}).get("finish_reason") or {}
            matched = finish.get("matched")
            if finish.get("type") == "stop" and isinstance(matched, int) and (not tokens or tokens[-1] != matched):
                tokens.append(matched)
            sequences.append({"tokens": tokens, "stop_reason": "length" if finish.get("type") == "length" else "stop"})
        return {"sequences": sequences, "lora": lora, "adapter": self.adapters.get(lora) if lora else None}

    @modal.method()
    async def info(self) -> dict:
        return {"adapters": self.adapters, "args": ARGS}

    @modal.exit()
    def stop(self):
        self.process.terminate()
