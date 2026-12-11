"""General ability of DeepSeek checkpoints: MMLU-Pro, GSM8K and IFEval, as in the Qwen/Arete run.

Items, prompts and answer extraction come unchanged from `nous/benchmarks.py` (a copy of
`arete_compare/benchmarks.py`): MMLU-Pro 70 per category (980), GSM8K 500, IFEval all 541 (strict,
whole prompt, lm-eval's checker), seed 20261107; checked to be the same 2,021 item ids as
`OPEN_LINE_VOLUME_NAME:/arete-compare/v1/`. Sampling follows the scorecard instead of that run's greedy
decoding: Spindle, renderer `deepseekv4_1_disable_thinking` (thinking off), no system prompt,
temperature 1.0, top_p 1.0, one answer per item, a fixed seed per item, and a MAX_TOKENS cap high
enough that cut-offs are rare (they are counted and score as wrong). No judges: scoring is automatic.

    export MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_SPINDLE_SECRET=<name@env,...>
    python3 -I -c "..."  # items: downloads/general/items.jsonl (see README in the report)
    modal run -e MODAL_ENV_NAME -m nous.general::general --models base,strict,inkling,v9
    python3 -I -m nous.general_report   # table from the volume files
"""

import asyncio
import hashlib
import json
import time
from pathlib import Path

import modal

from measure.run import (
    BASE_MODEL,
    SAMPLE_CONCURRENCY,
    SHARED,
    SPINDLE_SECRETS,
    VOLUME,
    app,
    base_image,
    spindle_service,
    split_content,
    verify_rows,
)

MODELS = {
    "base": "",
    # the open-model line (dsvo): its untrained model; train/dsvo_runs/after_stage.sh adds each
    # trained stage's key above "dsv-recipe-sft" (the container imports this file again)
    "dsvo-base": "",
    "strict": "tinker://RUN_ID_STRICT:train:0/sampler_weights/final",
    "inkling": "tinker://RUN_ID_INKLING:train:0/sampler_weights/final",
    "v9": "tinker://RUN_ID_V9:train:0/sampler_weights/final",
    "dpo-v10": "tinker://RUN_ID_DPO_V10:train:0/sampler_weights/final",
    "dpo-v11": "tinker://RUN_ID_V11:train:0/sampler_weights/final",
    "dpo-v12": "tinker://RUN_ID_V12:train:0/sampler_weights/final",
    "dpo-v13": "tinker://RUN_ID_V13:train:0/sampler_weights/final",
    "dpo-v14": "tinker://RUN_ID_V14:train:0/sampler_weights/final",
    "dpo-v15": "tinker://RUN_ID_DPO_V15:train:0/sampler_weights/final",
    "dpo-v16": "tinker://RUN_ID_DPO_V16:train:0/sampler_weights/final",
    "dsv2-sft": "tinker://RUN_ID_DSV2_SFT:train:0/sampler_weights/final",
    "dsv2-r1": "tinker://RUN_ID_DSV2_R1:train:0/sampler_weights/final",
    "dsv2-r2": "tinker://RUN_ID_DSV2_R2:train:0/sampler_weights/final",
    "dsv2-r3": "tinker://RUN_ID_DSV2_R3:train:0/sampler_weights/final",
    "dsv2-r4": "tinker://RUN_ID_DSV2_R4:train:0/sampler_weights/final",
    "dsv2-r5b": "tinker://RUN_ID_DSV2_R5B:train:0/sampler_weights/final",
    "dsv2-sidetest-sft": "tinker://RUN_ID_DSV2_SIDETEST_SFT:train:0/sampler_weights/final",
    "dsv2-sidetest-control": "tinker://RUN_ID_DSV2_SIDETEST_CONTROL:train:0/sampler_weights/final",
    "dsv2-sidetest-instr": "tinker://RUN_ID_DSV2_SIDETEST_INSTR:train:0/sampler_weights/final",
    "dsv2-sidetest-mixthink": "tinker://RUN_ID_DSV2_SIDETEST_MIXTHINK:train:0/sampler_weights/final",
    "dsv2-sidetest-both": "tinker://RUN_ID_DSV2_SIDETEST_BOTH:train:0/sampler_weights/final",
    "dsv2-rebuild-r3": "tinker://RUN_ID_DSV2_REBUILD_R3:train:0/sampler_weights/final",
    "dsv2-thinking-round": "tinker://RUN_ID_DSV2_THINKING_ROUND:train:0/sampler_weights/final",
    "dsv3-r1": "tinker://RUN_ID_DSV3_R1:train:0/sampler_weights/final",
    "dsv3-r2": "tinker://RUN_ID_DSV3_R2:train:0/sampler_weights/final",
    "dsv3-r3": "tinker://RUN_ID_DSV3_R3:train:0/sampler_weights/final",
    "dsv3-r4": "tinker://RUN_ID_DSV3_R4:train:0/sampler_weights/final",
    "dsv-recipe-sft": "tinker://RUN_ID_DSV_RECIPE_SFT:train:0/sampler_weights/final",
    "dsv-recipe-r1": "tinker://RUN_ID_DSV_RECIPE_R1:train:0/sampler_weights/final",
    "dsv-recipe-r2": "tinker://RUN_ID_DSV_RECIPE_R2:train:0/sampler_weights/final",
}
FOLDER = "nous/general"
RENDERER = "deepseekv4_1_disable_thinking"
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 8192}
# A model name ending in "-on" (e.g. base-on) is the same checkpoint with thinking on: the thinking
# renderer and at most 32,768 tokens minus the prompt (the DeepSeek sampler's context limit).
THINKING_RENDERER, CONTEXT_TOKENS = "deepseekv4_1", 32768


def checkpoint_of(model: str) -> str:
    return MODELS[model] if model in MODELS else MODELS[model.removesuffix("-on")]
SLOTS = SAMPLE_CONCURRENCY  # requests in flight (MEASURE_SAMPLE_CONCURRENCY; was a fixed 32)

ifeval_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("lm-eval==0.4.9.1", "langdetect", "immutabledict", "nltk")
    .run_commands("python -m nltk.downloader -d /usr/local/share/nltk_data punkt punkt_tab")
    .add_local_python_source("based_eval", "measure", "nous", "open_tools")  # the module imports measure.run
)
sample_image = base_image.add_local_python_source("based_eval", "measure", "nous", "open_tools")


def seed_for(item_id: str) -> int:
    return int(hashlib.sha256(f"20261107|general|{item_id}".encode()).hexdigest()[:8], 16)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()] if path.exists() else []


@app.function(image=sample_image, secrets=SPINDLE_SECRETS, volumes={VOLUME: SHARED}, timeout=12 * 3600)
async def generate(model: str, checkpoint: str, items: list[dict]) -> dict:
    """One answer per item into FOLDER/generations/<model>.jsonl (resumable, appends)."""
    import tinker
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    await SHARED.reload.aio()
    out = Path(VOLUME) / FOLDER / "generations" / f"{model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in read_jsonl(out)}
    think_mode = model.endswith("-on") and model not in MODELS
    renderer = renderers.get_renderer(THINKING_RENDERER if think_mode else RENDERER, get_tokenizer(BASE_MODEL))
    service = spindle_service()
    if checkpoint:
        client = await service.create_sampling_client_async(model_path=checkpoint)
    else:
        client = await service.create_sampling_client_async(base_model=BASE_MODEL)
    slots, errors, written = asyncio.Semaphore(SLOTS), [], 0
    last_commit = time.monotonic()
    handle = out.open("a")

    async def one(item: dict) -> None:
        nonlocal written, last_commit
        prompt = renderer.build_generation_prompt(item["messages"])
        cap = CONTEXT_TOKENS - prompt.length if think_mode else SAMPLING["max_tokens"]
        params = tinker.SamplingParams(
            max_tokens=cap,
            temperature=SAMPLING["temperature"],
            top_p=SAMPLING["top_p"],
            seed=seed_for(item["id"]),
            stop=renderer.get_stop_sequences(),
        )
        for attempt in range(3):
            try:
                async with slots:
                    result = await asyncio.wait_for(
                        client.sample_async(prompt=prompt, num_samples=1, sampling_params=params),
                        timeout=3600,
                    )
                break
            except Exception as error:  # noqa: BLE001 - retried, then left for a rerun
                if attempt == 2:
                    errors.append(f"{item['id']}: {type(error).__name__}")
                    return
                await asyncio.sleep(30 * (attempt + 1))
        tokens = list(result.sequences[0].tokens)
        message, termination = renderer.parse_response(tokens)
        text, thinking = split_content(message["content"])
        cut = len(tokens) >= cap and not termination.is_clean
        row = {
            "id": item["id"],
            "model": model,
            "text": text,
            "thinking": thinking,
            "finish_reason": "length" if cut else "stop",
            "tokens": len(tokens),
        }
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        written += 1
        if written % 200 == 0 and time.monotonic() - last_commit >= 60:
            handle.flush()
            last_commit = time.monotonic()
            await SHARED.commit.aio()

    await asyncio.gather(*(one(i) for i in items if i["id"] not in done))
    handle.close()
    await SHARED.commit.aio()
    check = await verify_rows(out.parent, out.name)
    return {"model": model, "written": written, "errors": len(errors), "first_errors": errors[:5], "volume_check": check}


@app.function(image=ifeval_image, volumes={VOLUME: SHARED}, timeout=3600)
def score_ifeval(models: list[str], items: list[dict]) -> dict:
    """lm-eval's IFEval checker on every IFEval answer; writes FOLDER/ifeval-scores.jsonl."""
    from lm_eval.tasks.ifeval.utils import process_results

    SHARED.reload()
    docs = {i["id"]: i["doc"] for i in items if i["bench"] == "ifeval"}
    out = Path(VOLUME) / FOLDER / "ifeval-scores.jsonl"
    scored = {(r["variant"], r["id"]) for r in read_jsonl(out)}
    rows = []
    for model in models:
        for g in read_jsonl(Path(VOLUME) / FOLDER / "generations" / f"{model}.jsonl"):
            if g["id"] in docs and (model, g["id"]) not in scored:
                rows.append(
                    {"variant": model, "id": g["id"], **process_results(docs[g["id"]], [g["text"]])}
                )
                scored.add((model, g["id"]))
    with out.open("a") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in rows)
    SHARED.commit()
    return {"scored": len(rows)}


@app.local_entrypoint()
def general(
    models: str = "base,strict,inkling,v9",
    items_path: str = "downloads/general/items.jsonl",
):
    """A smaller --items-path is a smoke test: its answers are kept and reused by the full run."""
    items = read_jsonl(Path(items_path))
    print(f"{len(items)} items")
    if not items:  # a missing file reads as no items, and the run would "pass" with nothing scored
        raise SystemExit(f"no items in {items_path}: build it with nous/benchmarks.py items() first")
    chosen = models.split(",")
    calls = [generate.spawn(m, checkpoint_of(m), items) for m in chosen]
    for call in calls:
        print(call.get())
    print(score_ifeval.remote(chosen, items))
