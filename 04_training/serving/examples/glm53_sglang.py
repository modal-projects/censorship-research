"""Serve zai-org/GLM-5.3 with a LoRA adapter on the public SGLang release.

Tested set-up (2026-12-11):

    image       lmsysorg/sglang:v1.0.0   (SGLang 1.0.0;
                index digest sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97)
    base model  zai-org/GLM-5.3, revision ba32f8c19c8738e2c57c71798c601d477a7bf844,
                downloaded to a local folder (about 704 GiB)
    machine     8 GPUs with 275 GB of memory each, 1,024 GB of host memory
    adapter     a local folder with adapter_config.json and adapter_model.safetensors
                (rank 16, alpha 32, one pair of matrices per module, 58,146 modules). SGLang loads
                the file as it is, with or without the prefix `base_model.model.` on the tensor
                names; no key is renamed and no tensor is changed.

Run inside the image:

    python serve_example.py /path/to/GLM-5.3 /path/to/adapter-folder

SGLang 1.0.0 refuses `POST /load_lora_adapter` (HTTP 403) unless the server was started with
`--admin-api-key` and the call carries that key. This script takes the key from the environment
variable ADMIN_KEY, or makes a random one.

The same thing as plain commands (ADMIN_KEY holds a key of your choice):

    export SGLANG_ENABLE_LORA_CSGMV_SPLIT_K=1 SGLANG_RETURN_ORIGINAL_LOGPROB=1 \
           SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1

    python -m sglang.launch_server --model-path /path/to/GLM-5.3 \
        --host 127.0.0.1 --port 30000 --served-model-name zai-org/GLM-5.3 --trust-remote-code \
        --tp-size 8 --ep-size 8 --quantization fp8 --moe-runner-backend triton \
        --attention-backend dsa --dsa-prefill-backend tilelang --dsa-decode-backend tilelang \
        --kv-cache-dtype bfloat16 --chunked-prefill-size 4096 --context-length 131072 \
        --mem-fraction-static 0.88 --weight-loader-disable-mmap \
        --model-loader-extra-config '{"num_threads": 2}' \
        --disable-shared-experts-fusion \
        --max-running-requests 64 --max-queued-requests 256 \
        --tool-call-parser glm47 --reasoning-parser glm45 --enable-metrics \
        --enable-lora --max-lora-rank 32 \
        --lora-target-modules q_a_proj q_b_proj kv_a_proj_with_mqa o_proj gate_proj up_proj down_proj \
        --max-loras-per-batch 4 --max-loaded-loras 4 --lora-strict-loading \
        --admin-api-key "$ADMIN_KEY"

    curl -s http://127.0.0.1:30000/load_lora_adapter -H 'content-type: application/json' \
        -H "Authorization: Bearer $ADMIN_KEY" \
        -d '{"lora_name": "adapter", "lora_path": "/path/to/adapter-folder", "pinned": false}'

    curl -s http://127.0.0.1:30000/v1/chat/completions -H 'content-type: application/json' \
        -d '{"model": "zai-org/GLM-5.3:adapter", "reasoning_effort": "low",
             "messages": [{"role": "user", "content": "Name the capital of Australia."}]}'

Notes:
- A request uses the adapter when its model name is "<served model name>:<adapter name>" (chat
  route) or when it has the field "lora_path": "<adapter name>" (route /generate). The plain
  served model name answers with the base model.
- Keep `--disable-shared-experts-fusion`. The adapter has matrices for the shared expert of
  layers 3 to 77. With the flag, the shared expert is a layer of its own and SGLang applies them
  (tested). Without the flag the engine may fuse the shared expert into the routed experts; by
  the source of SGLang, the adapter's shared-expert matrices are then not applied and no message
  says so (not tested).
- `--lora-strict-loading` makes the engine refuse an adapter tensor whose name matches none of the
  target modules. The check runs at the first request that names the adapter, not at the load.
- The chat and completion routes need no key here. Only the load and unload calls do.
- Each loaded adapter of this size takes roughly 15 GB of host memory in each of the 8 processes
  (roughly 125 GB in all; read from the machine's free-memory counter, so approximate). The first
  load took 48 seconds, later loads 11 to 38 seconds.
- The engine was ready about 20 minutes after its start, with the weights on local disk.
- The older release `lmsysorg/sglang:v0.5.23` also loads this adapter with the same command line
  (it needs no admin key), and gave the same answers as the server the adapter was developed on.
  But there the load call took 21 minutes and the first request with the adapter 6 more.
- Check after loading: compare one answer, or the log-probabilities of its first tokens, with and
  without the adapter. The base model gives the same log-probabilities every time on this set-up,
  so any difference comes from the adapter.
- Thinking. `"reasoning_effort": "max"` (the default of the model's chat template) is thinking on.
  The adapter's "thinking off" is reasoning effort low with a CLOSED, empty think block at the end
  of the prompt: `...<|assistant|><think></think>`. The model's own chat template ends the prompt
  with an open `<think>`, so the chat route cannot make this form. `thinking_off_request` below
  makes it: it renders the prompt with the model's template, adds `</think>`, and sends the text
  to the route /generate. This is the form in which the adapter was tested here.
"""

import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request

BASE_MODEL = "zai-org/GLM-5.3"
ADAPTER_NAME = "adapter"
PORT = 30000

# All flags of the tested start. The LoRA block at the end is what makes adapters loadable. The
# lines before it are the GPU layout and the serving settings of the test; other values were not
# tested.
ENGINE_FLAGS = [
    "--host", "127.0.0.1",
    "--port", str(PORT),
    "--served-model-name", BASE_MODEL,
    "--trust-remote-code",
    "--tp-size", "8",  # one process per GPU
    "--ep-size", "8",  # the 256 routed experts of each layer are split over the 8 GPUs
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
    "--model-loader-extra-config", '{"num_threads": 2}',
    "--disable-shared-experts-fusion",  # keep: the adapter changes the shared expert (see the notes)
    "--max-running-requests", "64",
    "--max-queued-requests", "256",
    "--tool-call-parser", "glm47",
    "--reasoning-parser", "glm45",
    "--enable-metrics",
    # LoRA: no adapter at the start, so the rank limit and the target modules are given here
    "--enable-lora",
    "--max-lora-rank", "32",
    "--lora-target-modules", "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj", "gate_proj", "up_proj", "down_proj",
    "--max-loras-per-batch", "4",
    "--max-loaded-loras", "4",
    "--lora-strict-loading",
]  # fmt: skip

# The environment of the tested start. The first selects a LoRA kernel option. The second makes
# returned log-probabilities those of the model before sampling settings are applied. The third
# allows the context length above. The adapter was not tested without them.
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


def thinking_off_request(model_path: str, question: str, adapter: str | None) -> dict:
    """The request body of one question with thinking off: reasoning effort low and a closed,
    empty think block. The prompt is rendered with the model's own chat template."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="low",
    ) + "</think>"  # the prompt now ends with <|assistant|><think></think>
    body = {
        "input_ids": tokenizer(prompt, add_special_tokens=False)["input_ids"],
        "sampling_params": {"temperature": 0, "max_new_tokens": 64},
    }
    if adapter:
        body["lora_path"] = adapter
    return body


def main(model_path: str, adapter_path: str) -> None:
    admin_key = os.environ.get("ADMIN_KEY") or secrets.token_urlsafe(24)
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

    question = "Name the capital of Australia."
    for adapter in (None, ADAPTER_NAME):  # thinking off, the base model and then the adapter
        status, text = post("/generate", thinking_off_request(model_path, question, adapter), 1800)
        print("thinking off,", adapter or "base model", "->", status, text[:300], flush=True)
        if status != 200:
            engine.terminate()
            raise SystemExit("the request failed")
    status, text = post(  # the OpenAI chat route (the model's own template: an open think block)
        "/v1/chat/completions",
        {
            "model": f"{BASE_MODEL}:{ADAPTER_NAME}",
            "messages": [{"role": "user", "content": question}],
            "max_tokens": 64,
            "temperature": 0,
            "reasoning_effort": "low",
        },
        1800,
    )
    print("chat route,", f"{BASE_MODEL}:{ADAPTER_NAME}", "->", status, text[:400], flush=True)

    print(f"serving on http://127.0.0.1:{PORT} (OpenAI-compatible); Ctrl-C to stop", flush=True)
    try:
        engine.wait()
    except KeyboardInterrupt:
        engine.terminate()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python serve_example.py <base model folder> <adapter folder>")
    main(sys.argv[1], sys.argv[2])
