"""Serve Qwen/Qwen3.5-397B-A17B with a LoRA adapter on the public SGLang release.

Tested set-up (2026-12-11):

    image       lmsysorg/sglang:v1.0.0   (SGLang 1.0.0;
                index digest sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97)
    base model  Qwen/Qwen3.5-397B-A17B, revision 8472618112abcbd45acbcdc58436aff4233c23f7,
                downloaded to a local folder (about 751 GiB)
    machine     4 GPUs with 275 GB of memory each, 768 GB of host memory
    adapter     a local folder with adapter_config.json and adapter_model.safetensors
                (rank 16, alpha 32, one pair of matrices per expert). SGLang loads the file as it
                is; no key is renamed and no tensor is changed.

Run inside the image:

    python qwen35_397b_sglang.py /path/to/Qwen3.5-397B-A17B /path/to/adapter-folder

SGLang 1.0.0 refuses `POST /load_lora_adapter` (HTTP 403) unless the server was started with
`--admin-api-key` and the call carries that key. This script takes the key from the environment
variable ADMIN_KEY, or makes a random one. A key must not begin with "-": the engine's argument
parser refuses it.

The same thing as plain commands (ADMIN_KEY holds a key of your choice):

    export SGLANG_ENABLE_LORA_CSGMV_SPLIT_K=1 SGLANG_RETURN_ORIGINAL_LOGPROB=1 \
           SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1

    python -m sglang.launch_server --model-path /path/to/Qwen3.5-397B-A17B \
        --host 127.0.0.1 --port 30000 --tp-size 4 --ep-size 4 --moe-runner-backend triton \
        --mem-fraction-static 0.9 --max-running-requests 96 --weight-loader-disable-mmap \
        --model-loader-extra-config '{"num_threads": 2}' --max-mamba-cache-size 480 \
        --enable-metrics --context-length 131072 --max-queued-requests 256 \
        --served-model-name Qwen/Qwen3.5-397B-A17B \
        --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
        --enable-lora --max-lora-rank 32 \
        --lora-target-modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj lm_head \
        --max-loaded-loras 4 --max-loras-per-batch 2 --lora-strict-loading \
        --admin-api-key "$ADMIN_KEY"

    curl -s http://127.0.0.1:30000/load_lora_adapter -H 'content-type: application/json' \
        -H "Authorization: Bearer $ADMIN_KEY" \
        -d '{"lora_name": "adapter", "lora_path": "/path/to/adapter-folder", "pinned": false}'

    curl -s http://127.0.0.1:30000/v1/chat/completions -H 'content-type: application/json' \
        -d '{"model": "Qwen/Qwen3.5-397B-A17B:adapter",
             "messages": [{"role": "user", "content": "Name the capital of France."}],
             "chat_template_kwargs": {"enable_thinking": false}}'

Notes:
- A request uses the adapter when its model name is "<served model name>:<adapter name>". The
  plain served model name answers with the base model.
- `--lora-strict-loading` makes the engine refuse an adapter tensor whose name matches none of the
  target modules. The check runs at the first request that names the adapter, not at the load.
- `--max-loras-per-batch 2` is one slot for the base model and one for the adapter.
- The chat and completion routes need no key here. Only the load and unload calls do.
- Thinking is on by default; `"chat_template_kwargs": {"enable_thinking": false}` turns it off.
- The model's shipped sampling is temperature 0.6, top_p 0.95, top_k 20.
"""

import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request

BASE_MODEL = "Qwen/Qwen3.5-397B-A17B"
ADAPTER_NAME = "adapter"
PORT = 30000

# All flags of the tested start. The LoRA block at the end is what makes adapters loadable. The
# lines before it are the GPU layout and the serving settings of the test; other values were not
# tested.
ENGINE_FLAGS = [
    "--host", "127.0.0.1",
    "--port", str(PORT),
    "--tp-size", "4",  # one process per GPU
    "--ep-size", "4",  # the experts of each layer are split over the 4 GPUs
    "--moe-runner-backend", "triton",
    "--mem-fraction-static", "0.9",
    "--max-running-requests", "96",
    "--weight-loader-disable-mmap",
    "--model-loader-extra-config", '{"num_threads": 2}',
    "--max-mamba-cache-size", "480",
    "--enable-metrics",
    "--context-length", "131072",
    "--max-queued-requests", "256",
    "--served-model-name", BASE_MODEL,
    "--reasoning-parser", "qwen3",
    "--tool-call-parser", "qwen3_coder",
    # LoRA: no adapter at the start, so the rank limit and the target modules are given here
    "--enable-lora",
    "--max-lora-rank", "32",
    "--lora-target-modules", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head",
    "--max-loaded-loras", "4",
    "--max-loras-per-batch", "2",
    "--lora-strict-loading",
]  # fmt: skip

# The environment of the tested start. The first selects a LoRA kernel option. The second makes
# returned log-probabilities those of the model before sampling settings are applied. The third
# has no effect at this context length. The adapter was not tested without them.
ENGINE_ENV = {
    "SGLANG_ENABLE_LORA_CSGMV_SPLIT_K": "1",
    "SGLANG_RETURN_ORIGINAL_LOGPROB": "1",
    "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1",
}


def post(path: str, body: dict, timeout: int, headers: dict | None = None) -> tuple[int, str]:
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json", **(headers or {})},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return reply.status, reply.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


def main(model_path: str, adapter_path: str) -> None:
    admin_key = os.environ.get("ADMIN_KEY") or secrets.token_hex(24)
    engine = subprocess.Popen(
        ["python", "-m", "sglang.launch_server", "--model-path", model_path, *ENGINE_FLAGS,
         "--admin-api-key", admin_key],
        env={**os.environ, **ENGINE_ENV},
    )  # fmt: skip
    while True:  # the weights take several minutes to load
        if engine.poll() is not None:
            raise SystemExit(f"the engine exited during its start (code {engine.returncode})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=30) as reply:
                if reply.status == 200:
                    break
        except OSError:
            pass
        time.sleep(5)

    status, text = post(
        "/load_lora_adapter",
        {"lora_name": ADAPTER_NAME, "lora_path": adapter_path, "pinned": False},
        3600,
        headers={"Authorization": f"Bearer {admin_key}"},
    )
    print("load_lora_adapter:", status, text[:300], flush=True)
    if status != 200 or '"success":false' in text.replace(" ", "").lower():
        engine.terminate()
        raise SystemExit("the adapter was not loaded")

    question = [{"role": "user", "content": "Name the capital of France."}]
    for model in (BASE_MODEL, f"{BASE_MODEL}:{ADAPTER_NAME}"):
        status, text = post(
            "/v1/chat/completions",
            {
                "model": model,
                "messages": question,
                "max_tokens": 64,
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            1800,
        )
        print(model, "->", status, text[:400], flush=True)
        if status != 200:
            engine.terminate()
            raise SystemExit(f"the request to {model} failed")

    print(f"serving on http://127.0.0.1:{PORT} (OpenAI-compatible); Ctrl-C to stop", flush=True)
    try:
        engine.wait()
    except KeyboardInterrupt:
        engine.terminate()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python qwen35_397b_sglang.py <base model folder> <adapter folder>")
    main(sys.argv[1], sys.argv[2])
