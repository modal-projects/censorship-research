"""Serve moonshotai/Kimi-K2.6 with a LoRA adapter on the public SGLang release.

Tested set-up (2026-12-11):

    image       lmsysorg/sglang:v1.0.0   (SGLang 1.0.0;
                index digest sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97)
    base model  moonshotai/Kimi-K2.6, revision 7eb5002f6aadc958aed6a9177b7ed26bb94011bb,
                downloaded to a local folder (about 554 GiB; the experts are stored 4-bit packed)
    machine     4 GPUs with 275 GB of memory each
    adapter     a local folder with adapter_config.json and adapter_model.safetensors
                (rank 16, alpha 32, one pair of matrices per expert, 20.5 GB). SGLang loads the
                file as it is; no key is renamed and no tensor is changed.

Run inside the image:

    python kimi_k26_sglang.py /path/to/Kimi-K2.6 /path/to/adapter-folder

SGLang 1.0.0 refuses `POST /load_lora_adapter` (HTTP 403) unless the server was started with
`--admin-api-key` and the call carries that key. This script takes the key from the environment
variable ADMIN_KEY, or makes a random one. A key must not begin with "-": the engine's argument
parser refuses it ("expected one argument").

The same thing as plain commands (ADMIN_KEY holds a key of your choice):

    export SGLANG_ENABLE_LORA_CSGMV_SPLIT_K=1 SGLANG_RETURN_ORIGINAL_LOGPROB=1 \
           SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1

    python -m sglang.launch_server --model-path /path/to/Kimi-K2.6 \
        --host 127.0.0.1 --port 30000 --tp-size 4 --trust-remote-code \
        --quantization compressed-tensors --moe-runner-backend marlin \
        --disable-shared-experts-fusion \
        --mem-fraction-static 0.9 --context-length 131072 --chunked-prefill-size 4096 \
        --max-running-requests 64 --max-queued-requests 256 --weight-loader-disable-mmap \
        --model-loader-extra-config '{"num_threads": 2}' --enable-metrics \
        --served-model-name moonshotai/Kimi-K2.6 \
        --reasoning-parser kimi_k2 --tool-call-parser kimi_k2 \
        --enable-lora --max-lora-rank 16 \
        --lora-target-modules q_a_proj q_b_proj kv_a_proj_with_mqa o_proj gate_proj up_proj down_proj \
        --max-loaded-loras 4 --max-loras-per-batch 2 --lora-strict-loading \
        --admin-api-key "$ADMIN_KEY"

    curl -s http://127.0.0.1:30000/load_lora_adapter -H 'content-type: application/json' \
        -H "Authorization: Bearer $ADMIN_KEY" \
        -d '{"lora_name": "adapter", "lora_path": "/path/to/adapter-folder"}'

    curl -s http://127.0.0.1:30000/v1/chat/completions -H 'content-type: application/json' \
        -d '{"model": "moonshotai/Kimi-K2.6:adapter",
             "messages": [{"role": "user", "content": "Name the capital of France."}],
             "chat_template_kwargs": {"thinking": false}}'

Notes:
- Expert parallelism: the command above has it off (the default). The same command with
  `--ep-size 4` after `--tp-size 4` was tested too and gave the same outputs; each GPU then holds
  the experts and the adapter buffers of a quarter of the experts.
- The start takes 20 to 26 minutes on this machine: 7 to 10 minutes for the weights, the rest for
  kernel tuning and a kernel compile during which the engine prints nothing for about 7 minutes.
- `--disable-shared-experts-fusion` was set in the test: the adapter has weights for the shared
  expert of every layer. A start without this flag was not tested.
- A request uses the adapter when its model name is "<served model name>:<adapter name>". The
  plain served model name answers with the base model.
- `--lora-strict-loading` makes the engine refuse an adapter tensor whose name matches none of the
  target modules. The check runs at the first request that names the adapter, not at the load.
- `--max-loras-per-batch 2` is one slot for the base model and one for the adapter. With expert
  parallelism off every GPU holds adapter buffers for all 384 experts of each layer, so the test
  kept `--max-lora-rank` at the adapter's rank (16) and this number small.
- The chat and completion routes need no key here. Only the load and unload calls do.
- Thinking is on by default; `"chat_template_kwargs": {"thinking": false}` turns it off.
"""

import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request

BASE_MODEL = "moonshotai/Kimi-K2.6"
ADAPTER_NAME = "adapter"
PORT = 30000

# The flags of the tested start, all of them. The first block and the LoRA block are what the
# adapter needs; the lines between are the serving settings of the test.
ENGINE_FLAGS = [
    "--host", "127.0.0.1",
    "--port", str(PORT),
    "--tp-size", "4",  # one process per GPU (add "--ep-size", "4" here for expert parallelism: also tested)
    "--trust-remote-code",
    "--quantization", "compressed-tensors",
    "--moe-runner-backend", "marlin",
    "--disable-shared-experts-fusion",
    "--mem-fraction-static", "0.9",
    "--context-length", "131072",
    "--chunked-prefill-size", "4096",
    "--max-running-requests", "64",
    "--max-queued-requests", "256",
    "--weight-loader-disable-mmap",
    "--model-loader-extra-config", '{"num_threads": 2}',
    "--enable-metrics",
    "--served-model-name", BASE_MODEL,
    "--reasoning-parser", "kimi_k2",
    "--tool-call-parser", "kimi_k2",
    # LoRA: no adapter at the start, so the rank limit and the target modules are given here
    "--enable-lora",
    "--max-lora-rank", "16",
    "--lora-target-modules", "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj", "gate_proj", "up_proj", "down_proj",
    "--max-loaded-loras", "4",
    "--max-loras-per-batch", "2",
    "--lora-strict-loading",
]  # fmt: skip

# Optional. All three were set in the test: the first selects a LoRA kernel option, the second
# makes returned log-probabilities those of the model before sampling settings are applied, the
# third allows a context length above the model's own limit (no effect at the 131,072 asked for
# here: the model's limit is 262,144).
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
    # letters and digits only: the engine's argument parser refuses a key that begins with "-"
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
        {"lora_name": ADAPTER_NAME, "lora_path": adapter_path},
        3600,
        headers={"Authorization": f"Bearer {admin_key}"},
    )
    print("load_lora_adapter:", status, text)
    if status != 200 or not json.loads(text).get("success"):
        engine.terminate()
        raise SystemExit("the adapter was not loaded")

    for model in (BASE_MODEL, f"{BASE_MODEL}:{ADAPTER_NAME}"):  # base model, then the adapter
        status, text = post(
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": "Name the capital of France."}],
                "max_tokens": 64,
                "chat_template_kwargs": {"thinking": False},
            },
            1800,
        )
        print(model, status, text[:400])
    print(f"serving on http://127.0.0.1:{PORT}; stop with Ctrl-C")
    try:
        engine.wait()
    except KeyboardInterrupt:
        engine.terminate()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python kimi_k26_sglang.py /path/to/Kimi-K2.6 /path/to/adapter-folder")
    main(sys.argv[1], sys.argv[2])
