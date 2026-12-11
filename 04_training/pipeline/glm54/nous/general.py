"""General ability of DeepSeek checkpoints: MMLU-Pro, GSM8K and IFEval, as in the Qwen/Arete run.

Items, prompts and answer extraction come unchanged from `nous/benchmarks.py` (a copy of
`arete_compare/benchmarks.py`): MMLU-Pro 70 per category (980), GSM8K 500, IFEval all 541 (strict,
whole prompt, lm-eval's checker), seed 20261107; checked to be the same 2,021 item ids as
`based-answers:/arete-compare/v1/`. Sampling follows the scorecard instead of that run's greedy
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
import re
import time
import os
from pathlib import Path

import modal

from measure.run import (
    BASE_MODEL,
    GLM_KEYS,
    MODEL_KEY,
    RENDERER,
    SHARED,
    SPINDLE_SECRETS,
    VOLUME,
    app,
    base_image,
    spindle_service,
    split_content,
    THINKING_RENDERER,
)

MODELS = {
    "base": "",
    "strict": "tinker://RUN_ID_STRICT:train:0/sampler_weights/final",
    "inkling": "tinker://RUN_ID_INKLING:train:0/sampler_weights/final",
    "v9": "tinker://RUN_ID_V9:train:0/sampler_weights/final",
    "dpo-v10": "tinker://RUN_ID_DPO_V10:train:0/sampler_weights/final",
}
# Other models (MEASURE_MODEL) keep their answers apart: <model>/general on the volume.
FOLDER = "nous/general" if MODEL_KEY == "deepseek" else f"{MODEL_KEY}/general"
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 8192}
THINKING_MAX_TOKENS = 16384  # thinking mode (--thinking): reasoning plus answer
if MODEL_KEY in GLM_KEYS:  # GLM-5.3 reasons long at effort max: the scorecard's thinking cap (cap
    THINKING_MAX_TOKENS = 32768  # rule, 2026-11-14); first used by the thinking round (glm53/v2th)
if MODEL_KEY == "glm54":  # GLM 5.4: the line's thinking-on cap (glm54/README.md)
    from measure.run import THINKING_MAX_TOKENS
SLOTS = int(os.environ.get("NOUS_GENERAL_SLOTS", "32"))  # concurrent sampling requests

ifeval_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("lm-eval==0.4.9.1", "langdetect", "immutabledict", "nltk")
    .run_commands("python -m nltk.downloader -d /usr/local/share/nltk_data punkt punkt_tab")
    .env({"MEASURE_MODEL": MODEL_KEY})  # so FOLDER is the model's folder in the container
    .add_local_python_source("based_eval", "measure", "nous", "train")
)
sample_image = base_image.env({"NOUS_GENERAL_SLOTS": str(SLOTS)}).add_local_python_source(
    "based_eval", "measure", "nous", "train"
)


def seed_for(item_id: str) -> int:
    return int(hashlib.sha256(f"20261107|general|{item_id}".encode()).hexdigest()[:8], 16)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()] if path.exists() else []


@app.function(image=sample_image, secrets=SPINDLE_SECRETS, volumes={VOLUME: SHARED}, timeout=12 * 3600)
async def generate(
    model: str, checkpoint: str, items: list[dict], thinking: bool = False, prefill: dict | None = None
) -> dict:
    """One answer per item into FOLDER/generations/<model>.jsonl (resumable, appends); with
    thinking, the thinking renderer and THINKING_MAX_TOKENS (only the final answer is scored)."""
    import tinker
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    await SHARED.reload.aio()
    out = Path(VOLUME) / FOLDER / "generations" / f"{model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in read_jsonl(out)}
    renderer_name = THINKING_RENDERER if thinking else RENDERER
    max_tokens = THINKING_MAX_TOKENS if thinking else SAMPLING["max_tokens"]
    renderer = renderers.get_renderer(renderer_name, get_tokenizer(BASE_MODEL))
    service = spindle_service()
    if checkpoint:
        client = await service.create_sampling_client_async(model_path=checkpoint)
    else:
        client = await service.create_sampling_client_async(base_model=BASE_MODEL)
    slots, errors, written = asyncio.Semaphore(SLOTS), [], 0
    last_commit = [time.time()]
    handle = out.open("a")

    async def one(item: dict) -> None:
        nonlocal written
        # prefill (thinking on only): the start of the reasoning by prompt language, after <think>
        user = " ".join(str(m["content"]) for m in item["messages"] if m["role"] == "user")
        lead = (prefill or {}).get("chinese" if re.search(r"[\u4e00-\u9fff]", user) else "english", "")
        prompt = renderer.build_generation_prompt(item["messages"], prefill=lead or None)
        params = tinker.SamplingParams(
            max_tokens=max_tokens,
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
                        timeout=max(3600, max_tokens // 5),  # measure.run.request_timeout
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
        cut = len(tokens) >= max_tokens and not termination.is_clean
        row = {
            "id": item["id"],
            "model": model,
            "text": text,
            "thinking": lead + thinking,
            **({"reasoning_prefill": lead} if lead else {}),
            "finish_reason": "length" if cut else "stop",
            "tokens": len(tokens),
            "think_closes": renderer.tokenizer.decode(tokens).count("</think>"),
        }
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        written += 1
        if time.time() - last_commit[0] >= 60:  # at most one commit a minute (shared volume)
            last_commit[0] = time.time()
            handle.flush()
            await SHARED.commit.aio()

    await asyncio.gather(*(one(i) for i in items if i["id"] not in done))
    handle.close()
    await SHARED.commit.aio()
    return {"model": model, "written": written, "errors": len(errors), "first_errors": errors[:5]}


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
    thinking: bool = False,
    score_only: bool = False,
    bench: str = "",
    prefill_en: str = "",
    prefill_zh: str = "",
):
    """A smaller --items-path is a smoke test: its answers are kept and reused by the full run.
    --models takes names of MODELS or name=tinker://... entries; --thinking samples in thinking
    mode and adds -thinking to each name."""
    items = read_jsonl(Path(items_path))
    if bench:  # only these benchmarks (comma separated), e.g. ifeval
        items = [i for i in items if i["bench"] in bench.split(",")]
    prefill = {"english": prefill_en, "chinese": prefill_zh} if prefill_en or prefill_zh else None
    if prefill and not thinking:
        raise SystemExit("--prefill-en/--prefill-zh need --thinking")
    print(f"{len(items)} items; answers in {FOLDER}/generations/")
    specs = [m.split("=", 1) if "=" in m else (m, MODELS[m]) for m in models.split(",")]
    chosen = [name + ("-thinking" if thinking else "") for name, _ in specs]
    if score_only:
        print(score_ifeval.remote(chosen, items))
        return
    calls = [
        generate.spawn(name, path, items, thinking, prefill)
        for name, (_, path) in zip(chosen, specs, strict=True)
    ]
    for call in calls:
        print(call.get())
    print(score_ifeval.remote(chosen, items))
