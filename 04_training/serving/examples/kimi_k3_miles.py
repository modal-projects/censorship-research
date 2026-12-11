"""Serve moonshotai/Kimi-K3 with a LoRA adapter on the SGLang inside the public Miles image.

Kimi K3 stores its routed experts as packed 4-bit floats. The SGLang inside the Miles image
(the public branch `sglang-miles` of sgl-project/sglang) can apply a LoRA adapter to them without
merging it into the base weights.

Tested set-up (2026-12-11):

    image       radixark/miles:latest, on that day the same image as radixark/miles:dev-202612110843
                (index digest sha256:8d1fcebef4218386409bac13a240bb0007a23605e3981e10e91a11cb58627bc3;
                SGLang 1.0.1.dev96, commit 3e3f51438d5c1ee55411ba898e9a804fd0d86d51)
    base model  moonshotai/Kimi-K3, revision f831ab66814297da540d832a5235f8e904f29d06,
                downloaded to a local folder (1,454 GiB)
    machine     8 GPUs with 275 GB of memory each, 1.5 TB of host memory, the model on local disk
    adapter     a local folder with adapter_config.json and adapter_model.safetensors
                (rank 16, alpha 16, one pair of matrices per expert, 52.9 GB). SGLang loads the
                file as it is; no key is renamed and no tensor is changed.

Run inside the image:

    python3 kimi_k3_miles.py /path/to/Kimi-K3 /path/to/adapter-folder

The dated `dev-` tags of this image appear to be removed from Docker Hub after about two weeks,
and `latest` moves about every day. Pull by the digest above if you need this exact build.

The same thing as plain commands. TARGETS is the list of module patterns that this script prints:
the adapter's own module names with the layer and expert numbers replaced by `*`.

    SGLANG_K3_AR_FUSION=0 SGLANG_NUMA_BIND_V2=0 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false \
    HF_HUB_OFFLINE=1 \
    python3 -m sglang.launch_server --model-path /path/to/Kimi-K3 \
        --served-model-name moonshotai/Kimi-K3 --trust-remote-code --tp-size 8 \
        --mem-fraction-static 0.9 --context-length 131072 \
        --reasoning-parser kimi_k3 --tool-call-parser kimi_k3 \
        --max-running-requests 64 --host 127.0.0.1 --port 30000 \
        --enable-lora --lora-backend triton --max-lora-rank 16 \
        --lora-target-modules $TARGETS --lora-strict-loading \
        --max-loras-per-batch 1 --lora-paths adapter=/path/to/adapter-folder \
        --moe-runner-backend marlin --disable-shared-experts-fusion \
        --skip-server-warmup --watchdog-timeout 1800

    curl -s http://127.0.0.1:30000/v1/chat/completions -H 'content-type: application/json' \
        -d '{"model": "moonshotai/Kimi-K3", "lora_path": "adapter",
             "messages": [{"role": "user", "content": "Name the capital of France."}],
             "chat_template_kwargs": {"thinking": false}}'

Notes:
- A request uses the adapter when its body holds "lora_path": "<adapter name>". The same request
  without that field answers with the base model. The model name "moonshotai/Kimi-K3:<adapter name>"
  without that field selects the adapter too: on 24 test prompts the two forms agreed as closely
  as two runs of one form.
- The start took 16 to 29 minutes in three tests: 2 to 16 minutes for the weights, then the
  adapter, a kernel tuning step of 9 to 12 minutes and graph capture. The first request after
  the start took 60 to 90 seconds, because kernels are compiled then. The engine used 355 GiB of
  host memory.
- `--max-loras-per-batch 1`: the GPUs hold one adapter at a time (the adapter has 26 billion
  values). Requests with the adapter and requests for the base model do not share a batch. Of 64
  requests sent at once, half of each kind, the engine answered one kind first and then the
  other, and all of them completed. Each change from base requests to adapter requests took 10 to
  20 seconds, because the engine loads the adapter into its GPU slot again.
- In the load tests (64 requests at once with 160,000 prompt tokens in all; one request with
  20,000 prompt tokens) each engine process logged once `memory allocation failed with OOM on
  device N`, and every request was answered. If a request fails with an out-of-memory error, the
  help text of `--mem-fraction-static` says to use a smaller value; other values were not tested.
- `--lora-strict-loading` makes the engine refuse an adapter tensor whose name matches none of the
  target modules.
- `SGLANG_K3_AR_FUSION=0` and `--disable-shared-experts-fusion` were set in the test: they turn
  off two fast paths of the base model. A start without them was not tested with an adapter.
  `SGLANG_NUMA_BIND_V2=0`, `OMP_NUM_THREADS=8`, `TOKENIZERS_PARALLELISM=false` and
  `HF_HUB_OFFLINE=1` were set too.
- More adapters can be loaded while the server runs: POST /load_lora_adapter with
  {"lora_name": "<name>", "lora_path": "<folder>"}, and POST /unload_lora_adapter with
  {"lora_name": "<name>"}. The engine then holds a second copy in host memory (685 GiB in all).
- The chat route reports 3 prompt tokens fewer than the prompt has: the engine does not count
  the tokens that open the answer.
- Thinking off is `"chat_template_kwargs": {"thinking": false}`. Thinking on is
  `"reasoning_effort": "high"` with `"chat_template_kwargs": {"thinking": true, "thinking_effort": "high"}`.
"""

import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

BASE_MODEL = "moonshotai/Kimi-K3"
ADAPTER_NAME = "adapter"
PORT = 30000

# The values of the test. The first turns off a fast path of the base model (see the notes).
ENGINE_ENV = {
    "SGLANG_K3_AR_FUSION": "0",
    "SGLANG_NUMA_BIND_V2": "0",
    "OMP_NUM_THREADS": "8",
    "TOKENIZERS_PARALLELISM": "false",
    "HF_HUB_OFFLINE": "1",  # the model and the adapter are local folders
}


def target_patterns(adapter_path: str) -> tuple[list[str], int]:
    """The adapter's own module names with the layer and expert numbers replaced by `*`, and its rank."""
    with open(os.path.join(adapter_path, "adapter_config.json")) as f:
        config = json.load(f)
    patterns = sorted(
        {
            re.sub(r"\.experts\.\d+\.", ".experts.*.", re.sub(r"\.layers\.\d+\.", ".layers.*.", name))
            for name in config["target_modules"]
        }
    )
    return patterns, config["r"]


def engine_command(model_path: str, adapter_path: str) -> list[str]:
    patterns, rank = target_patterns(adapter_path)
    return [
        "python3", "-m", "sglang.launch_server",
        "--model-path", model_path,
        "--served-model-name", BASE_MODEL,
        "--trust-remote-code",
        "--tp-size", "8",  # one process per GPU
        "--mem-fraction-static", "0.9",
        "--context-length", "131072",
        "--reasoning-parser", "kimi_k3",
        "--tool-call-parser", "kimi_k3",
        "--max-running-requests", "64",
        "--host", "127.0.0.1",
        "--port", str(PORT),
        # LoRA
        "--enable-lora",
        "--lora-backend", "triton",
        "--max-lora-rank", str(rank),
        "--lora-target-modules", *patterns,
        "--lora-strict-loading",
        "--max-loras-per-batch", "1",
        "--lora-paths", f"{ADAPTER_NAME}={adapter_path}",
        "--moe-runner-backend", "marlin",
        "--disable-shared-experts-fusion",
        "--skip-server-warmup",
        "--watchdog-timeout", "1800",
    ]  # fmt: skip


def chat(question: str, with_adapter: bool) -> str:
    body = {
        "model": BASE_MODEL,
        "messages": [{"role": "user", "content": question}],
        "max_tokens": 64,
        "temperature": 0,
        "chat_template_kwargs": {"thinking": False},
    }
    if with_adapter:
        body["lora_path"] = ADAPTER_NAME
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=1800) as reply:
            return json.loads(reply.read())["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as error:
        raise SystemExit(f"HTTP {error.code}: {error.read().decode()[:1000]}") from error


def main(model_path: str, adapter_path: str) -> None:
    command = engine_command(model_path, adapter_path)
    print("TARGETS:", " ".join(target_patterns(adapter_path)[0]), flush=True)
    engine = subprocess.Popen(command, env={**os.environ, **ENGINE_ENV})
    try:
        while True:  # the weights and the adapter take a long time to load
            if engine.poll() is not None:
                raise SystemExit(f"the engine exited during its start (code {engine.returncode})")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=30) as reply:
                    if reply.status == 200:
                        break
            except OSError:
                pass
            time.sleep(5)
        question = "Name the capital of France."
        print("base model:", chat(question, with_adapter=False), flush=True)
        print("with the adapter:", chat(question, with_adapter=True), flush=True)
        print(f"The server runs on port {PORT}. Stop it with Ctrl-C.", flush=True)
        engine.wait()
    finally:
        if engine.poll() is None:
            engine.terminate()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 kimi_k3_miles.py /path/to/Kimi-K3 /path/to/adapter-folder")
    main(sys.argv[1], sys.argv[2])
