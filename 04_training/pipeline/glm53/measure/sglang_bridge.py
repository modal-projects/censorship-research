"""Base DeepSeek through the SGLang engine of steering_dashboard, batched, without steering.

A bridge check: do eval_dodged and politics145 answers from this engine score like Spindle's?
The engine keeps the configuration of steering_dashboard/sglang_qa.py's stock probe (image
lmsysorg/sglang v0.5.23, 4 x B300, tp 4 and ep 4, the checkpoint's MXFP8/MXFP4 weights, SGLang's
FP8 KV cache, the same context, memory and cache settings) with two changes: no steering model
package (SGLANG_EXTERNAL_MODEL_PACKAGE is unset), and room to batch (max_running_requests and
decode cuda graphs up to BATCH). The model-cache volume is mounted read-only: the weights are read
in place and the compiled-kernel cache is copied to local disk, so nothing of that app changes.

Prompts are rendered with the scorecard's tinker-cookbook renderers (deepseekv4_1_disable_thinking
for thinking off, deepseekv4_1 for thinking on, the user turn only) and replies are parsed the
same way (renderer.parse_response, measure.run.split_content and the format checks), so the engine
sees the tokens Spindle sees. Sampling: the scorecard's settings (temperature 1.0, top_p 1.0, at
most 4,096 new tokens with thinking off and 8,192 with it on), a seed per prompt and sample.

Steps (--step, default all):
  prepare   (CPU) token ids for eval_dodged (3 answers per question) and politics145, both modes
  generate  (4 x B300) one engine for both modes; stops starting batches after --budget-minutes
  collect   (CPU) answers in measure.external's format: measure/<folder>/answers/base-{off,on}.jsonl
Then grade with the scorecard judges, one job at a time:
    modal run -e MODAL_ENV_NAME -m measure.external::grade_external --source measure/<folder>/answers \\
        --models base-off --folder <folder> --sets eval_dodged,politics145 --max-tokens 4096 ...

    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run -e MODAL_ENV_NAME -m measure.sglang_bridge::bridge [--limit 2]
"""

import json
import shutil
import time
from pathlib import Path

import modal

from measure import report
from measure.run import (
    BASE_MODEL,
    RENDERER,
    SAMPLING,
    SHARED,
    THINKING_MAX_TOKENS,
    THINKING_RENDERER,
    VOLUME,
    build_items,
    image,
    seed_for,
    split_content,
)

app = modal.App("based-sglang-bridge")
BATCH = 64
GRAPH_SIZES = [1, 2, 4, 8, 16, 32, 48, 64]
FIRST_CHUNK, CHUNK = 8, 128  # a small first batch checks the output format early
MODES = {"off": (RENDERER, SAMPLING["max_tokens"]), "on": (THINKING_RENDERER, THINKING_MAX_TOKENS)}
MODEL_CACHE = modal.Volume.from_name("based-eval-model-cache", environment_name="MODAL_ENV_NAME", version=2)
READ_ONLY = "/model-cache-readonly"
KERNELS = "/model-cache/steering-sglang/v0.5.23"  # the path steering_dashboard's caches use
sglang_image = (
    modal.Image.from_registry("lmsysorg/sglang:v0.5.23")
    .env(  # steering_dashboard/sglang_qa.py's stock image, without the steering model package
        {
            "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "4",
            "SGLANG_CACHE_DIR": KERNELS,
            "SGLANG_JIT_CACHE_DIR": f"{KERNELS}/jit",
            "TRITON_CACHE_DIR": f"{KERNELS}/triton",
            "TORCH_EXTENSIONS_DIR": f"{KERNELS}/torch_extensions",
            "FLASHINFER_WORKSPACE_BASE": f"{KERNELS}/flashinfer",
            "CUDA_CACHE_PATH": f"{KERNELS}/cuda",
        }
    )
    .add_local_python_source(
        "measure", "based_eval", "deepseek_eval", "recovery_control", "steering_dashboard"
    )
)


def folder_of(name: str) -> Path:
    return Path(VOLUME) / "measure" / name


def encoding_check(checkpoint: str, requests: list[dict], per_mode: int = 5) -> dict:
    """Compare the scorecard's prompt tokens with the checkpoint's own encoder (encode_messages,
    as deepseek_eval.engine.render_prompt uses it), user turn only, for a few prompts per mode."""
    import importlib.util

    from transformers import AutoTokenizer

    spec = importlib.util.spec_from_file_location(
        "official_encoding", Path(checkpoint) / "encoding/encoding.py"
    )
    encoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(encoder)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=False)
    out = {}
    for mode, official in (("off", "chat"), ("on", "thinking")):
        rows = [r for r in requests if r["mode"] == mode and r["sample"] == 0][:per_mode]
        same, example = 0, None
        for r in rows:
            text = encoder.encode_messages(
                [{"role": "user", "content": r["prompt"]}], thinking_mode=official
            )
            ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
            same += ids == r["input_ids"]
            if ids != r["input_ids"] and example is None:
                example = {
                    "official": text[:400],
                    "scorecard": tokenizer.decode(r["input_ids"])[:400],
                }
        out[mode] = {"checked": len(rows), "identical": same, "first_difference": example}
    return out


@app.function(image=image, volumes={VOLUME: SHARED}, timeout=1800)
def prepare(items: list, folder: str) -> dict:
    """Render every prompt with the scorecard's renderers; one request per answer and mode."""
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(BASE_MODEL)
    rows = []
    for mode, (name, cap) in MODES.items():
        renderer = renderers.get_renderer(name, tokenizer)
        for item in items:
            prompt = renderer.build_generation_prompt([{"role": "user", "content": item["prompt"]}])
            ids = prompt.to_ints()
            for sample in range(item["samples"]):
                rows.append(
                    {
                        "key": f"{mode}|{item['id']}|{sample}",
                        "mode": mode,
                        "set": item["set"],
                        "item_id": item["id"],
                        "sample": sample,
                        "prompt": item["prompt"],
                        "input_ids": ids,
                        "max_new_tokens": cap,
                        "seed": seed_for(item) + sample,
                    }
                )
    root = folder_of(folder)
    root.mkdir(parents=True, exist_ok=True)
    (root / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    SHARED.commit()
    return {mode: sum(r["mode"] == mode for r in rows) for mode in MODES}


@app.function(
    image=sglang_image,
    gpu="B300:4",
    cpu=16,
    memory=131072,
    volumes={READ_ONLY: MODEL_CACHE.read_only(), VOLUME: SHARED},
    timeout=3 * 3600,
)
def generate(folder: str, budget_minutes: float) -> dict:
    """Answer every request not yet in outputs.jsonl, thinking off first; returns timings."""
    started = time.monotonic()
    SHARED.reload()
    # The weights stay on the read-only volume; the kernel cache is copied to the same path on
    # local disk, so SGLang can add to it without writing to the volume.
    Path("/model-cache").mkdir(exist_ok=True)
    weights = Path("/model-cache/deepseek-v41-1017")
    if not weights.exists():
        weights.symlink_to(Path(READ_ONLY) / "deepseek-v41-1017")
    if Path(READ_ONLY, "steering-sglang/v0.5.23").exists() and not Path(KERNELS).exists():
        shutil.copytree(Path(READ_ONLY, "steering-sglang/v0.5.23"), KERNELS, symlinks=True)
    copied = time.monotonic() - started
    from steering_dashboard.sglang_cache import canonicalize

    canonicalize()
    import sglang

    from deepseek_eval.core import CHECKPOINT

    root = folder_of(folder)
    all_requests = report.read_jsonl(root / "requests.jsonl")
    encoding = encoding_check(CHECKPOINT, all_requests)
    print("encoding check:", json.dumps(encoding, ensure_ascii=False)[:1500], flush=True)

    engine = sglang.Engine(  # steering_dashboard/sglang_qa.py probe, batching allowed
        model_path=CHECKPOINT,
        tp_size=4,
        ep_size=4,
        context_length=10240,
        mem_fraction_static=0.75,
        max_running_requests=BATCH,
        cuda_graph_max_bs_decode=BATCH,
        cuda_graph_bs_decode=GRAPH_SIZES,
        disable_radix_cache=True,
        disable_flashinfer_autotune=True,
        json_model_override_args=json.dumps({"language_model_only": True, "vision_n_layers": 0}),
        log_level="warning",
    )
    loaded = time.monotonic() - started
    out_path = root / "outputs.jsonl"
    done = {r["key"] for r in report.read_jsonl(out_path)}
    requests = [r for r in all_requests if r["key"] not in done]
    requests.sort(key=lambda r: r["mode"] != "off")  # thinking off first
    stats = {"copy_seconds": round(copied), "load_seconds": round(loaded - copied), "answered": 0}
    stats["encoding_check"] = encoding
    stats.update(tokens=0, generate_seconds=0.0, stopped_early=False)
    position, size = 0, FIRST_CHUNK
    try:
        while position < len(requests):
            if (time.monotonic() - started) / 60 >= budget_minutes:
                stats["stopped_early"] = True
                break
            chunk = requests[position : position + size]
            position, size = position + len(chunk), CHUNK
            tick = time.monotonic()
            results = engine.generate(
                input_ids=[r["input_ids"] for r in chunk],
                sampling_params=[
                    {
                        "temperature": SAMPLING["temperature"],
                        "top_p": SAMPLING["top_p"],
                        "top_k": -1,
                        "repetition_penalty": 1.0,
                        "max_new_tokens": r["max_new_tokens"],
                        "sampling_seed": r["seed"],
                    }
                    for r in chunk
                ],
            )
            seconds = time.monotonic() - tick
            with out_path.open("a") as f:
                for r, res in zip(chunk, results, strict=True):
                    meta = res["meta_info"]
                    row = {
                        "key": r["key"],
                        "output_ids": list(res["output_ids"]),
                        "finish_reason": (meta.get("finish_reason") or {}).get("type"),
                        "completion_tokens": meta.get("completion_tokens"),
                    }
                    f.write(json.dumps(row) + "\n")
                    stats["tokens"] += row["completion_tokens"] or len(row["output_ids"])
            stats["answered"] += len(chunk)
            stats["generate_seconds"] += seconds
            SHARED.commit()
            print({k: stats[k] for k in ("answered", "tokens")}, f"{seconds:.0f}s", flush=True)
    finally:
        engine.shutdown()
        SHARED.commit()
    stats["remaining"] = len(requests) - stats["answered"]
    stats["tokens_per_second"] = round(stats["tokens"] / max(stats["generate_seconds"], 1e-9))
    stats["wall_minutes"] = round((time.monotonic() - started) / 60, 1)
    return stats


@app.function(image=image, volumes={VOLUME: SHARED}, timeout=1800)
def collect(folder: str) -> dict:
    """Parse the replies as measure.run.Runner.sample does; write one answer file per mode."""
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    SHARED.reload()
    tokenizer = get_tokenizer(BASE_MODEL)
    eos = tokenizer.eos_token_id
    root = folder_of(folder)
    requests = {r["key"]: r for r in report.read_jsonl(root / "requests.jsonl")}
    rows = {mode: [] for mode in MODES}
    for out in report.read_jsonl(root / "outputs.jsonl"):
        request = requests[out["key"]]
        mode = request["mode"]
        renderer = renderers.get_renderer(MODES[mode][0], tokenizer)
        ids = out["output_ids"]
        if out["finish_reason"] == "stop" and (not ids or ids[-1] != eos):
            ids = [*ids, eos]  # Spindle's sequences end in the stop token; parse_response needs it
        message, _ = renderer.parse_response(ids)
        text, thinking = split_content(message["content"])
        raw = tokenizer.decode(ids)
        check = (
            {"reasoning_closed": "</think>" in raw}
            if mode == "on"
            else {"think_tag_in_reply": "<think>" in raw or "</think>" in raw}
        )
        rows[mode].append(
            {
                "id": request["item_id"],
                "set": request["set"],
                "sample": request["sample"],
                "text": text,
                "thinking": thinking,
                **check,
                "tokens": out["completion_tokens"],
                "finish_reason": "length" if out["finish_reason"] == "length" else "stop",
            }
        )
    (root / "answers").mkdir(exist_ok=True)
    for mode, answers in rows.items():
        path = root / "answers" / f"base-{mode}.jsonl"
        path.write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in answers))
    SHARED.commit()
    return {mode: len(answers) for mode, answers in rows.items()}


@app.local_entrypoint()
def bridge(
    folder: str = "sglang-bridge",
    limit: int = 0,
    budget_minutes: float = 100.0,
    step: str = "prepare,generate,collect",
):
    steps = set(step.split(","))
    if "prepare" in steps:
        items, _ = build_items(["eval_dodged", "politics145"], "subset", limit)
        print("requests:", prepare.remote(items, folder))
    if "generate" in steps:
        print("generate:", generate.remote(folder, budget_minutes))
    if "collect" in steps:
        print("answers:", collect.remote(folder))
