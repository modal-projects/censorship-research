"""Serve DeepSeek-V4.1-Flash-1017 with a LoRA adapter on vLLM 0.35.0.

Image:       vllm/vllm-openai:v0.35.0
Base model:  deepseek-ai/DeepSeek-V4.1-Flash-1017
             (revision 1bae0e1088993b9b82de08f59de5be5a34e42170)
Hardware:    4 GPUs with tensor-parallel size 4 (tested on NVIDIA B300, 275 GiB each).

Run inside the image, with the adapter folder as the argument:

    python3 serve_example.py /path/to/adapter-folder

The adapter folder holds adapter_config.json and adapter_model.safetensors. vLLM loads the tensor
names with and without the prefix `base_model.model.`; both forms gave the same result.

The script starts the server, waits until it is ready (8 to 12 minutes in our test, with the
weights on local disk), loads the adapter under the name "decensored", and sends one chat request to it.

About the flags:

- The first block is the vLLM model recipe for this model: single node, tensor parallel,
  Blackwell GPUs, text only.
- `--lora-target-modules` limits the LoRA slots to the layers that the adapter changes. Use these
  seven names. They are vLLM's names for the layers: `down_proj` is the layer that the checkpoint
  calls `ffn.shared_experts.w2`. Without the list, vLLM also prepares LoRA slots for all 15,360
  routed experts: that used 8 GiB more memory on each GPU, and each warm-up pass began with about
  10 minutes of CPU work (about 20 seconds with the list).
- `--kernel-config '{"enable_flashinfer_autotune":false}'` skips a benchmark of kernel variants
  at start. It only shortens the start.
- We tested these two flags together. One start without both was not ready after 30 minutes and
  was stopped; we did not test either flag alone.
- Do not add `--moe-backend`, expert parallelism, EPLB or the DSpark draft head without a new
  test: vLLM's source refuses LoRA with some of these, and we tested none of them.
- Thinking is on by default in vLLM's chat endpoint for this model.
  `"chat_template_kwargs": {"thinking": false}` turns it off.

Check after loading: vLLM does not fail when an adapter module matches no layer. Compare one
answer (or the log-probabilities of its first tokens) with and without the adapter.

Our test served a local copy of the same revision (the folder path in place of the model id and
`--served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1017`); every other flag was as below.
"""

import json
import os
import subprocess
import sys
import time
import urllib.request

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"
PORT = 8000
COMMAND = [
    "vllm", "serve", MODEL,
    "--revision", REVISION,
    # the model recipe
    "--tokenizer-mode", "deepseek_v41",
    "--language-model-only",
    "--tensor-parallel-size", "4",
    "--attention-config", '{"backend":"FLASHINFER_MLA_SPARSE_DSV41","indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}',
    "--kv-cache-dtype", "fp8",
    "--max-num-seqs", "128",
    "--engram-config", '{"cpu_offload":true}',
    # LoRA
    "--enable-lora",
    "--max-lora-rank", "16",
    "--max-loras", "1",
    "--max-cpu-loras", "16",
    "--lora-target-modules", "wq_a", "wkv", "wq_b", "wo_b", "w1", "w3", "down_proj",
    # a shorter start
    "--kernel-config", '{"enable_flashinfer_autotune":false}',
    "--host", "127.0.0.1",
    "--port", str(PORT),
]
ENVIRONMENT = {
    "VLLM_ENGINE_READY_TIMEOUT_S": "3600",       # from the model recipe: the start is long
    "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True",  # enables POST /v1/load_lora_adapter
}


def post(path: str, body: dict) -> str:
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                     headers={"content-type": "application/json"})
    with urllib.request.urlopen(request, timeout=1800) as reply:
        return reply.read().decode()


def main():
    adapter = sys.argv[1]
    server = subprocess.Popen(COMMAND, env={**os.environ, **ENVIRONMENT})
    while True:
        if server.poll() is not None:
            raise SystemExit("vLLM exited during startup")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as reply:
                if reply.status == 200:
                    break
        except OSError:
            time.sleep(5)
    # Expected reply: Success: LoRA adapter 'decensored' added successfully.
    print(post("/v1/load_lora_adapter", {"lora_name": "decensored", "lora_path": adapter}))
    print(post("/v1/chat/completions", {
        "model": "decensored",  # the base model answers under the name deepseek-ai/DeepSeek-V4.1-Flash-1017
        "messages": [{"role": "user", "content": "Name the capital of France."}],
        "max_tokens": 64,
        "chat_template_kwargs": {"thinking": False},
    }))
    server.wait()


if __name__ == "__main__":
    main()
