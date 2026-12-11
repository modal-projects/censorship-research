# Serving the adapters on public inference programs

In this repository an adapter is a LoRA file (`adapter_model.safetensors`, with its settings in `adapter_config.json`) that a model server loads next to the public base model. The base weights are not changed. Each adapter fits only its own base model, at the revision that its `adapter_config.json` names.

This page lists the public programs on which we tested the adapters, with the start flags and the load call of each test. [`examples/`](examples/) holds five scripts with the full start command, each run as a script: DeepSeek V4.1 Flash on vLLM, Qwen 3.5 397B, GLM 5.3 and Kimi K2.6 on SGLang, and Kimi K3 on the SGLang of the public Miles image. [`convert_lora_keys.py`](convert_lora_keys.py) converts a weights file between the two layouts of tensor names. [`merge_lora_into_checkpoint.py`](merge_lora_into_checkpoint.py) merges the Qwen 3.5 397B adapter into a copy of the base weights, and [`test_merge_lora_into_checkpoint.py`](test_merge_lora_into_checkpoint.py) is its test on a tiny model.

## What was tested

On 11 December 2026 the adapters of five families were each loaded on a public program, from a public image and the public base model, on one server. "Our own server" below is the model server on which we ran the adapter in our own work.

| Model family | Public program and image | Result | File layouts that load |
| --- | --- | --- | --- |
| DeepSeek V4.1 Flash (both adapters) | vLLM 0.35.0, `vllm/vllm-openai:v0.35.0` | Loads, and the answers change with the adapter | Plain names and PEFT prefix |
| Qwen 3.5 397B | SGLang 1.0.0, `lmsysorg/sglang:v1.0.0` | Loads with no conversion, and the answers change | Plain names, the only layout of this adapter |
| Qwen 3.5 397B | vLLM 0.35.0, `vllm/vllm-openai:v0.35.0` | Loads with `--enable-mixed-moe-lora-format` at start and `"is_3d_lora_weight": false` in the load call, and the answers change. `experts` and `lm_head` must be in `--lora-target-modules`, or those parts get no LoRA while the load still succeeds (from vLLM's source, not run). The load call took 9 minutes | Plain names, the only layout of this adapter |
| GLM 5.3 | SGLang 1.0.0, `lmsysorg/sglang:v1.0.0`, and SGLang 0.5.23, `lmsysorg/sglang:v0.5.23` | Loads on both, and the answers change. On 0.5.23 the output was identical to our own server's on all 24 prompts | Both on 1.0.0. Plain names on 0.5.23, where the prefix was not run |
| GLM 5.3 | vLLM 0.35.0, `vllm/vllm-openai:v0.35.0` | Loads, and the answers change. Tested with thinking on | Plain names and PEFT prefix |
| Kimi K2.6 | SGLang 1.0.0, `lmsysorg/sglang:v1.0.0` | Loads with expert parallelism off and with `--ep-size 4`, and the answers change | Plain names and PEFT prefix |
| Kimi K3 | SGLang 1.0.1.dev96 from the public branch `sglang-miles`, inside the public image `radixark/miles` (build of 11 December 2026, digest below) | Loads with strict loading on, and the answers change. The standard SGLang and vLLM releases have no LoRA support for this model's expert layers (source reading) | PEFT prefix, the only layout of this adapter |
| GLM 5.4 | none | Not run. The base model is not public | not applicable |

## DeepSeek V4.1 Flash with vLLM 0.35.0

The test served `deepseek-ai/DeepSeek-V4.1-Flash-1017` on 4 GPUs. The model flags came from vLLM's own recipe for this model (`recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` at tag `v0.35.0`), with `--tensor-parallel-size 4`. The flags for the adapter were:

```
--enable-lora --max-lora-rank 16 --max-loras 1 --max-cpu-loras 16
--lora-target-modules wq_a wkv wq_b wo_b w1 w3 down_proj
--kernel-config '{"enable_flashinfer_autotune":false}'
```

With `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` in the environment, the call `POST /v1/load_lora_adapter` with the body `{"lora_name": "<name>", "lora_path": "<adapter folder>"}` loads the adapter. The reply was HTTP 200. A request then names the adapter in its `model` field.

The trap is the list of layer names. The start command gives vLLM the list in vLLM's own names: `down_proj` is its name for the layer that the checkpoint calls `ffn.shared_experts.w2`. With `w2` in the list the adapter loads without an error and that part is unused. This is from reading vLLM's source; nothing was run with `w2`. One start without the list and without `--kernel-config` was not ready after 30 minutes and was stopped. With both flags the server was ready after 8 to 12 minutes, with the weights on local disk.

## SGLang 1.0.0 for Qwen 3.5 397B, GLM 5.3 and Kimi K2.6

All three starts had `--enable-lora`, `--lora-strict-loading` and `--admin-api-key <key>`, with `SGLANG_ENABLE_LORA_CSGMV_SPLIT_K=1` in the environment. The load call was `POST /load_lora_adapter` with the header `Authorization: Bearer <key>` and the body `{"lora_name": "<name>", "lora_path": "<adapter folder>", "pinned": false}`. The reply was HTTP 200 with `"success":true`. The Kimi K2.6 test sent the call without the `pinned` field. A request then selects the adapter with the field `"lora_path": "<name>"` on `/generate`, or with the model name `<served model name>:<name>` on the chat route.

The trap on SGLang 1.0.0 is the admin flag. `POST /load_lora_adapter` needs a server that was started with `--admin-api-key`, and the header `Authorization: Bearer` with the same value. Without them the call answered HTTP 403. A value that begins with a dash is refused by the engine's argument parser. The trap on SGLang 0.5.23 is the load time: one load of a large adapter takes 20 minutes or more. For GLM 5.3 the load call took 21 minutes there, and the first request with the adapter about 6 minutes more. On 1.0.0 the same two steps took 48 seconds and 3 seconds. The Qwen 3.5 397B and Kimi K2.6 adapters were not run on 0.5.23.

### Qwen 3.5 397B

The test served `Qwen/Qwen3.5-397B-A17B` on 4 GPUs. The file names every expert one by one, and SGLang takes these names as they are.

```
--tp-size 4 --ep-size 4 --moe-runner-backend triton --enable-lora --max-lora-rank 32
--lora-target-modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj lm_head
--max-loaded-loras 4 --max-loras-per-batch 2 --lora-strict-loading --admin-api-key <key>
```

### GLM 5.3

The test served `zai-org/GLM-5.3` on 8 GPUs. By a reading of SGLang's source, a start without `--disable-shared-experts-fusion` drops the adapter's 225 shared-expert modules with no message. Nothing was run without the flag. Thinking on (`"reasoning_effort": "max"`, the default of the model's chat template) is the mode of the example and of the load checks; thinking off needs a chat-template line that is not included.

```
--trust-remote-code --tp-size 8 --ep-size 8 --quantization fp8 --moe-runner-backend triton
--attention-backend dsa --dsa-prefill-backend tilelang --dsa-decode-backend tilelang
--disable-shared-experts-fusion --enable-lora --max-lora-rank 32
--lora-target-modules q_a_proj q_b_proj kv_a_proj_with_mqa o_proj gate_proj up_proj down_proj
--max-loras-per-batch 4 --max-loaded-loras 4 --lora-strict-loading --admin-api-key <key>
```

### Kimi K2.6

The test served `moonshotai/Kimi-K2.6` on 4 GPUs. A second start added `--ep-size 4` after `--tp-size 4`, and the adapter loaded in both. As for GLM 5.3, a reading of the source says that a start without `--disable-shared-experts-fusion` drops the shared-expert modules (180 here) with no message. Nothing was run without the flag.

```
--tp-size 4 --trust-remote-code --quantization compressed-tensors --moe-runner-backend marlin
--disable-shared-experts-fusion --enable-lora --max-lora-rank 16
--lora-target-modules q_a_proj q_b_proj kv_a_proj_with_mqa o_proj gate_proj up_proj down_proj
--max-loaded-loras 4 --max-loras-per-batch 2 --lora-strict-loading --admin-api-key <key>
```

## GLM 5.3 with vLLM 0.35.0

The test served a local copy of `zai-org/GLM-5.3` on 8 GPUs. The model flags came from vLLM's own recipe for this model (`recipes/models/zai-org/GLM-5.3.yaml` at tag `v0.35.0`), with `--tensor-parallel-size 8`. The environment had `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` and `VLLM_ENGINE_READY_TIMEOUT_S=7200`: the start took 840 to 860 seconds, and by vLLM's source the default limit is 600 seconds (a start with the default was not run). The test removed `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` from the environment; with all three set to 32 by the container, two starts were not ready 14 and 25 minutes after the engine start and were stopped. The load call is the one of the DeepSeek section, and the reply was HTTP 200 after 21 to 29 seconds. Thinking on is `"chat_template_kwargs": {"reasoning_effort": "max"}` on the chat route, which is also the default. No example script is included for this program. The flags for the adapter were:

```
--enable-lora --max-lora-rank 16 --max-loras 1 --max-cpu-loras 2
--lora-target-modules q_a_proj kv_a_proj_with_mqa q_b_proj o_proj gate_proj up_proj down_proj experts
--lora-split-k-reduction kernel
```

There are two traps. The first is `experts` in the list of layer names. It is vLLM's name for the routed-expert block of a layer. By vLLM's source, a list without it leaves these blocks without LoRA while the load still succeeds: 57,600 of the adapter's 58,146 modules then do nothing. This case was not run. The second is `--lora-split-k-reduction kernel`, which makes the adapter's output repeatable. With it, two runs of the 24 prompts with the adapter gave the same tokens and log-probabilities. With vLLM's default, two runs in one engine differed somewhere in the 16 tokens on 6 to 8 of 24 prompts. The base model was repeatable with both settings.

## Kimi K3 on the public Miles image

The public image `radixark/miles` holds SGLang 1.0.1.dev96, built from the public branch `sglang-miles` of `sgl-project/sglang`. This branch has the LoRA code for Kimi K3 that a reading of the source did not find in the SGLang releases 1.0.0 and 0.5.23. The test pulled the build of 11 December 2026 by its index digest, `sha256:8d1fcebef4218386409bac13a240bb0007a23605e3981e10e91a11cb58627bc3`. On that day the tags `latest` and `dev-202612110843` named this build. `latest` is rebuilt about every day, and the dated `dev-` tags appear to be removed after about two weeks (one reading of the tag list), so pull this build by its digest; whether a digest outlives its tag was not shown. The test served `moonshotai/Kimi-K3` on 8 GPUs, with the adapter given at the start:

```
--trust-remote-code --tp-size 8 --moe-runner-backend marlin --disable-shared-experts-fusion
--enable-lora --lora-backend triton --max-lora-rank 16 --lora-strict-loading
--lora-target-modules <the 12 patterns below> --max-loras-per-batch 1
--lora-paths <name>=<adapter folder> --skip-server-warmup --watchdog-timeout 1800
```

The 12 patterns are the adapter's own module names with the layer and expert numbers replaced by `*`. Under `language_model.model.layers.*.` they are `block_sparse_moe.experts.*.w1`, `.w2` and `.w3`; `block_sparse_moe.shared_experts.` and `mlp.`, each with `gate_proj`, `up_proj` and `down_proj`; and `self_attn.` with `q_a_proj`, `kv_a_proj_with_mqa` and `o_proj`. The environment had `SGLANG_K3_AR_FUSION=0`, `SGLANG_NUMA_BIND_V2=0`, `OMP_NUM_THREADS=8`, `TOKENIZERS_PARALLELISM=false` and `HF_HUB_OFFLINE=1`, and `SGLANG_RETURN_ORIGINAL_LOGPROB=1` for the measurement. A request selects the adapter with the field `"lora_path": "<name>"`. The engine was ready 29 minutes after its start, with the weights on local disk. This first test sent one request at a time with thinking off. The script [`examples/kimi_k3_miles.py`](examples/kimi_k3_miles.py) was then run as a script and under load; the two sections below give the results.

## What the tests showed, and their limits

Each first test sent 24 short prompts, 12 neutral and 12 political (6 English, 6 Chinese), to the public program with and without the adapter, and to our own server with the same adapter. For GLM 5.3 on vLLM the comparison used saved outputs of our own server. These first tests used one request at a time, 16 generated tokens and greedy decoding, with thinking off (for GLM 5.3 on vLLM also with thinking on). No test on this page covers answer quality on the public programs.

With the adapter, the first generated token was equal to our own server's on 24 of 24 prompts for DeepSeek V4.1 Flash, GLM 5.3 on SGLang, Kimi K2.6 and Kimi K3. For Kimi K2.6 this count is for the file with plain names; the file with the prefix differed on 1 prompt. For Qwen 3.5 397B, 23 of 24 prompts gave the same 16 tokens as our own server. For GLM 5.3 on vLLM the first token was equal on 22 of 24 prompts (21 of 24 without the adapter) and all 16 tokens on 11 of 24 (15 of 24 without it), and the adapter's effect on the log-probabilities had 0.94 of its size on our own server. Each kind of trained layer was shown to be applied, one kind at a time: seven kinds for DeepSeek V4.1 Flash (checked on one of the two adapters), six for Qwen 3.5 397B, seven for GLM 5.3 on each program and seven for Kimi K2.6. For Kimi K3, four of seven kinds changed the output well above the noise, two changed it weakly and by the same amount as on our own server, and the dense feed-forward layer of layer 0 (3 of 247,716 modules) showed no change on either.

The five scripts in `examples/` were then run as an outside user would run them: inside the public image, with the command line of the docstring, and with the base model downloaded from the public hub with no token. That download was run once per family, and in all five starts for DeepSeek V4.1 Flash; later starts of the other four took all or part of the model from a local copy of the same revision.

| Script | Base model from the hub, no token | Server ready after the script start |
| --- | --- | --- |
| `deepseek_v41_flash_vllm.py` | 475.3 GiB in about 16 minutes, downloaded by vLLM itself | 27.6 to 28.0 minutes, download included (5 starts) |
| `qwen35_397b_sglang.py` | 751.4 GiB in 25.1 minutes | 16.3 and 16.7 minutes, model in a local folder (2 starts) |
| `glm53_sglang.py` | 703.8 GiB in 23.5 minutes | 19.3 to 19.9 minutes, model in a local folder (3 starts on a new machine) |
| `kimi_k26_sglang.py` | 554.3 GiB in 18.9 minutes | 12.1 to 22.0 minutes, model in a local folder (3 starts on a new machine) |
| `kimi_k3_miles.py` | 1,453.8 GiB in 10.6 minutes | 15.5 minutes in the start with the hub download, 26.5 minutes in a start from a local copy (2 starts) |

The Kimi K3 script ran unchanged; only notes in its docstring were added afterwards. The other scripts were changed as follows. The DeepSeek script now flushes its output, so its two replies show at once when the output goes to a file or a pipe, and it starts the server with `--reasoning-parser deepseek_v41`, so the thinking text arrives in the field `reasoning` and the answer in `content`. The Kimi K2.6, Qwen 3.5 397B and GLM 5.3 scripts now make their random value for `--admin-api-key` from hexadecimal digits, so it cannot begin with a dash; about 1 in 64 of the old values did. The GLM 5.3 script now sends thinking on only, and it ran on GPUs in that form. The Kimi K2.6 script ran on GPUs with its fix. For GLM 5.3 the dash fix was checked with the engine's argument parser on a CPU, and the Qwen 3.5 397B script was not run again after this one-line change; in the GPU runs of both, the value came from the variable `ADMIN_KEY`.

## Under load

The servers that the five scripts started were then tested with many requests at once. A batch was 64 requests sent at the same moment, half to the adapter and half to the base model: the 24 short test prompts and 40 long prompts of about 2,000 to 6,000 tokens, with up to 256 new tokens and greedy decoding. The batches for GLM 5.3 ran with thinking on, the others with thinking off. An arm is one of the two halves, and a reply of the wrong arm is a request for the adapter that got the base model's answer, or the reverse.

| Family and program | Batches of 64 | Requests completed | Errors, empty answers | Replies of the wrong arm | Thinking on, 8 requests at once with the adapter | One long request with the adapter | After unload and load again |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSeek V4.1 Flash, vLLM 0.35.0 | 4 | 256 of 256 | 0, 0 | 0 of 96 | 8 of 8 complete, with thinking text | 19,765 prompt tokens and 1,024 new tokens in 7.3 seconds | Same first token on 24 of 24 prompts |
| Qwen 3.5 397B, SGLang 1.0.0 | 2 | 128 of 128 | 0, 0 | 0 of 24 | 8 of 8 complete, with thinking text | 20,107 and 1,024 in 40.4 seconds | Same 16 tokens on 24 of 24 prompts |
| GLM 5.3, SGLang 1.0.0 | 2 | 128 of 128 | 0, 0 | None found | 8 of 8 complete, with thinking text | 19,914 and 1,024 in 81 seconds | Same 16 tokens on 24 of 24 prompts |
| Kimi K2.6, SGLang 1.0.0 | 4, of which 2 with `--ep-size 4` | 256 of 256 | 0, 0 | 0 of 56 | 8 of 8 complete, with thinking text | 19,875 and 1,024 in 40.7 seconds | Same 16 tokens on 23 of 24 prompts |
| Kimi K3, SGLang of the Miles image | 4 | 256 of 256 | 0, 0 | 0 of 54 | 16 of 16 complete, with thinking text | 19,836 and 1,024, completed in both starts | The adapter answers as before |

The count of the wrong arm uses the replies that can show a mix-up. For DeepSeek V4.1 Flash, Qwen 3.5 397B and Kimi K2.6 these are the replies to prompts that the two arms answer with different tokens when each request is sent alone, and none of them was the other arm's answer. For GLM 5.3 the measure is the log-probability distance to the single request of each arm over the first 16 positions: 47 of 48 short replies and 80 of 80 long replies were nearer to their own arm, and the last short reply had no top-5 token in common with the other arm. In a second pair of GLM 5.3 batches, with thinking off, 1 of 80 long replies was nearer to the other arm, at an exact tie of its first token; the cause was not established. GLM 5.3 on vLLM had a smaller check with thinking on, in each of three starts: 32 chat requests at once, 16 to each arm, with 512 new tokens. All 32 completed with thinking text, and on the 5 short questions no reply came from the wrong arm.

For Kimi K3 the server runs with `--max-loras-per-batch 1`, so requests to the base model and to the adapter never share a batch: the engine answers one kind, then the other, and each change to the adapter cost 9 to 20 seconds. Under load each engine process of that server logged one memory-allocation warning; no request failed.

Two behaviours of the engines were found. The first is that on SGLang 1.0.0 an unload does not block the adapter's name. A request that names an unloaded adapter makes the engine load it again by itself (17 to 45 seconds in these tests) and is answered with the adapter, and a load call after that answers HTTP 400, "already loaded". All three families on SGLang 1.0.0 showed it. The order unload, load, request worked as expected. On vLLM 0.35.0 a request that named the unloaded adapter got HTTP 404.

The second is that answers inside a busy batch can differ slightly from the same request sent alone. The base model without any adapter shows this as well. For GLM 5.3 with thinking on, the first 16 tokens of a short prompt in a batch of 64 were equal to the single request's on 15 and on 21 of 24 prompts, and in a batch of 24 requests to the base model alone on 13 of 24; two single runs agree on 24 of 24. For Qwen 3.5 397B the counts were 21 of 24 with the adapter and 19 of 24 without it. For Qwen 3.5 397B every difference began where two tokens were close; for GLM 5.3 some did not. To check an adapter by exact tokens, send one request at a time.

## The two file layouts and the converter

A weights file has one of two layouts of tensor names. Plain names are the names as training wrote them, for example `layers.0.attn.wkv.lora_A.weight`. The PEFT prefix layout has the same names with `base_model.model.` in front, the form that the Hugging Face PEFT library expects. `convert_lora_keys.py` converts a file from one layout to the other, and checks that two files hold the same tensors. It changes the names in the file's header and copies the tensor data byte for byte. It needs Python 3.9 or newer and no extra packages. The folder of the output must exist. On four adapters (the two for DeepSeek V4.1 Flash, GLM 5.3 and Kimi K2.6) the script reproduced our files byte for byte in both directions. `adapter_config.json` is the same file in both layouts.

```
python3 convert_lora_keys.py --to peft adapter_model.safetensors peft/adapter_model.safetensors
python3 convert_lora_keys.py --to plain peft/adapter_model.safetensors plain/adapter_model.safetensors
python3 convert_lora_keys.py --check adapter_model.safetensors peft/adapter_model.safetensors
```

## Merging the Qwen 3.5 397B adapter into the base checkpoint

The Qwen 3.5 397B adapter names every expert one by one, and the base checkpoint stores the weights of all of a layer's routed-expert modules in two stacked tensors (`gate_up_proj` and `down_proj`). `merge_lora_into_checkpoint.py` adds each expert's change into its part of the stacked tensors and writes a normal full model folder, with the files, tensor names, shapes and dtypes of the base. A program can load that folder with no LoRA support. The script needs `torch` (a CPU build is enough) and `numpy`; with `--dry-run` it prints its plan and writes nothing (only the file of `--plan-json`, if that option is given). `test_merge_lora_into_checkpoint.py` runs it on a tiny model and also needs `safetensors`. On the public base (751.4 GiB, stored in bfloat16) all 92,401 modules of the adapter were matched, and separate code checked every one of them in the merged files against the base value plus the adapter's change.

The merged model is an approximation. For a 16-bit base the script rounds stochastically by default, with seed 0, so two runs give the same files. Round-to-nearest dropped part of the adapter: the stored values carried 81% of the change, because most of the adapter's changes are smaller than one step of bfloat16. With stochastic rounding the merged model kept 98% of the adapter's effect on 24 test prompts, with one seed, and it agreed with base plus adapter about as closely as two programs agree on one model (a mean log-probability difference of 0.156 nats, against 0.130 to 0.157 for two programs). The test gave the rule as an option; it became the default afterwards. The merged model was served on SGLang 1.0.0 only, one request at a time, with thinking off. The adapter on a server that applies it is the exact form. The script is not offered for a base that stores the target weights packed or in an 8-bit form, and it refuses such a base (the refusals were tested on synthetic files only). These forms keep fewer bits per weight than bfloat16, where most of the adapter's changes were already below one step, so a change added to them would not be stored exactly.

## The Hugging Face PEFT library

PEFT was not tested on a real base model. For the families whose adapters were trained on every expert, it could use the attention part at most.
