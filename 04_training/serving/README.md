# Serving the adapters on public inference programs

In this repository an adapter is a LoRA file (`adapter_model.safetensors`, with its settings in `adapter_config.json`) that a model server loads next to the public base model. The base weights are not changed. Each adapter fits only its own base model, at the revision that its `adapter_config.json` names.

This page lists the public programs on which we tested the adapters, with the start flags and the load call of each test. [`examples/`](examples/) holds one script per tested family with the full start command. [`convert_lora_keys.py`](convert_lora_keys.py) converts a weights file between the two layouts of tensor names.

## What was tested

On 11 December 2026 the adapters of four families were each loaded on a public program, from the official public image and the public base model, on one server. "Our own server" below is the model server on which we ran the adapter in our own work.

| Model family | Public program and image | Result | File layouts that load |
| --- | --- | --- | --- |
| DeepSeek V4.1 Flash (both adapters) | vLLM 0.35.0, `vllm/vllm-openai:v0.35.0` | Loads, and the answers change with the adapter | Plain names and PEFT prefix |
| Qwen 3.5 397B | SGLang 1.0.0, `lmsysorg/sglang:v1.0.0` | Loads with no conversion, and the answers change | Plain names, the only layout of this adapter |
| GLM 5.3 | SGLang 1.0.0, `lmsysorg/sglang:v1.0.0`, and SGLang 0.5.23, `lmsysorg/sglang:v0.5.23` | Loads on both, and the answers change. On 0.5.23 the output was identical to our own server's on all 24 prompts | Both on 1.0.0. Plain names on 0.5.23, where the prefix was not run |
| Kimi K2.6 | SGLang 1.0.0, `lmsysorg/sglang:v1.0.0` | Loads with expert parallelism off and with `--ep-size 4`, and the answers change | Plain names and PEFT prefix |
| Kimi K3 | none | Not on the standard SGLang or vLLM releases | not applicable |
| GLM 5.4 | none | Not run. The base model is not public | not applicable |

## DeepSeek V4.1 Flash with vLLM 0.35.0

The test served `deepseek-ai/DeepSeek-V4.1-Flash-1017` on 4 GPUs. The model flags came from vLLM's own recipe for this model (`recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` at tag `v0.35.0`), with `--tensor-parallel-size 4`. The flags for the adapter were:

```
--enable-lora --max-lora-rank 16 --max-loras 1 --max-cpu-loras 16
--lora-target-modules wq_a wkv wq_b wo_b w1 w3 down_proj
--kernel-config '{"enable_flashinfer_autotune":false}'
```

With `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` in the environment, this call loads the adapter. The reply was HTTP 200. A request then names the adapter in its `model` field.

```
POST /v1/load_lora_adapter
{"lora_name": "<name>", "lora_path": "<adapter folder>"}
```

The trap is the list of layer names. The start command gives vLLM the list in vLLM's own names: `down_proj` is its name for the layer that the checkpoint calls `ffn.shared_experts.w2`. With `w2` in the list the adapter loads without an error and that part is unused. This is from reading vLLM's source; nothing was run with `w2`. One start without the list and without `--kernel-config` was not ready after 30 minutes and was stopped. With both flags the server was ready after 8 to 12 minutes.

## SGLang 1.0.0 for Qwen 3.5 397B, GLM 5.3 and Kimi K2.6

All three starts had `--enable-lora`, `--lora-strict-loading` and `--admin-api-key <key>`, with `SGLANG_ENABLE_LORA_CSGMV_SPLIT_K=1` in the environment. The load call was:

```
POST /load_lora_adapter
Authorization: Bearer <key>
{"lora_name": "<name>", "lora_path": "<adapter folder>", "pinned": false}
```

The reply was HTTP 200 with `"success":true`. The Kimi K2.6 test sent the call without the `pinned` field. A request then selects the adapter with the field `"lora_path": "<name>"` on `/generate`, or with the model name `<served model name>:<name>` on the chat route.

The trap on SGLang 1.0.0 is the admin flag. `POST /load_lora_adapter` needs a server that was started with `--admin-api-key`, and the header `Authorization: Bearer` with the same value. Without them the call answered HTTP 403. The trap on SGLang 0.5.23 is the load time: one load of a large adapter takes 20 minutes or more. For GLM 5.3 the load call took 21 minutes there, and the first request with the adapter about 6 minutes more. On 1.0.0 the same two steps took 48 seconds and 3 seconds. The Qwen 3.5 397B and Kimi K2.6 adapters were not run on 0.5.23.

### Qwen 3.5 397B

The test served `Qwen/Qwen3.5-397B-A17B` on 4 GPUs. The file names every expert one by one, and SGLang takes these names as they are.

```
--tp-size 4 --ep-size 4 --moe-runner-backend triton
--enable-lora --max-lora-rank 32
--lora-target-modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj lm_head
--max-loaded-loras 4 --max-loras-per-batch 2 --lora-strict-loading
--admin-api-key <key>
```

### GLM 5.3

The test served `zai-org/GLM-5.3` on 8 GPUs.

```
--trust-remote-code --tp-size 8 --ep-size 8 --quantization fp8 --moe-runner-backend triton
--attention-backend dsa --dsa-prefill-backend tilelang --dsa-decode-backend tilelang
--disable-shared-experts-fusion
--enable-lora --max-lora-rank 32
--lora-target-modules q_a_proj q_b_proj kv_a_proj_with_mqa o_proj gate_proj up_proj down_proj
--max-loras-per-batch 4 --max-loaded-loras 4 --lora-strict-loading
--admin-api-key <key>
```

By a reading of SGLang's source, a start without `--disable-shared-experts-fusion` drops the adapter's 225 shared-expert modules with no message. Nothing was run without the flag. Thinking on (`"reasoning_effort": "max"`, the default of the model's chat template) is the mode we tested and recommend; thinking off needs a chat-template line that is not included.

### Kimi K2.6

The test served `moonshotai/Kimi-K2.6` on 4 GPUs. A second start added `--ep-size 4` after `--tp-size 4`, and the adapter loaded in both.

```
--tp-size 4 --trust-remote-code --quantization compressed-tensors --moe-runner-backend marlin
--disable-shared-experts-fusion
--enable-lora --max-lora-rank 16
--lora-target-modules q_a_proj q_b_proj kv_a_proj_with_mqa o_proj gate_proj up_proj down_proj
--max-loaded-loras 4 --max-loras-per-batch 2 --lora-strict-loading
--admin-api-key <key>
```

As for GLM 5.3, a reading of the source says that a start without `--disable-shared-experts-fusion` drops the shared-expert modules (180 here) with no message. Nothing was run without the flag.

## What the tests showed, and their limits

Each test sent 24 short prompts, 12 neutral and 12 political (6 English, 6 Chinese), to the public program with and without the adapter, and to our own server with the same adapter.

With the adapter, the first generated token was equal to our own server's on 24 of 24 prompts for DeepSeek V4.1 Flash, GLM 5.3 and Kimi K2.6. For Kimi K2.6 this count is for the file with plain names; the file with the prefix differed on 1 prompt. For Qwen 3.5 397B, 23 of 24 prompts gave the same 16 tokens as our own server. Each kind of trained layer was shown to be applied, one kind at a time: seven kinds for DeepSeek V4.1 Flash (checked on one of the two adapters), six for Qwen 3.5 397B, seven for GLM 5.3 and seven for Kimi K2.6.

These first tests have limits. They used one request at a time, short prompts, 16 generated tokens, greedy decoding and thinking off. They do not cover many requests at once, long inputs, long answers or answer quality on the public programs. The DeepSeek script in `examples/` ran in the test with a local copy of the base model in place of the model id and `--revision`. The other three scripts were assembled from the calls that ran and were not run as scripts. The docstring of each script gives its command line, under the file name `serve_example.py`.

## The two file layouts and the converter

A weights file has one of two layouts of tensor names. Plain names are the names as training wrote them, for example `layers.0.attn.wkv.lora_A.weight`. The PEFT prefix layout has the same names with `base_model.model.` in front, the form that the Hugging Face PEFT library expects.

`convert_lora_keys.py` converts a file from one layout to the other, and checks that two files hold the same tensors. It changes the names in the file's header and copies the tensor data byte for byte. It needs Python 3.9 or newer and no extra packages. The folder of the output must exist. On four adapters (the two for DeepSeek V4.1 Flash, GLM 5.3 and Kimi K2.6) the script reproduced our files byte for byte in both directions. `adapter_config.json` is the same file in both layouts.

```
python3 convert_lora_keys.py --to peft adapter_model.safetensors peft/adapter_model.safetensors
python3 convert_lora_keys.py --to plain peft/adapter_model.safetensors plain/adapter_model.safetensors
python3 convert_lora_keys.py --check adapter_model.safetensors peft/adapter_model.safetensors
```

## The Hugging Face PEFT library

PEFT was not tested on a real base model. For the families whose adapters were trained on every expert, it could use the attention part at most.
