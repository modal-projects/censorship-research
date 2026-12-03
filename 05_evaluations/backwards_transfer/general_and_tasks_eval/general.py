"""General ability of DeepSeek checkpoints: MMLU-Pro, GSM8K and IFEval, as in the Qwen/Arete run.

Items, prompts and answer extraction come unchanged from `nous/benchmarks.py` (a copy of
`arete_compare/benchmarks.py`): MMLU-Pro 70 per category (980), GSM8K 500, IFEval all 541 (strict,
whole prompt, lm-eval's checker), seed 20261107; checked to be the same 2,021 item ids as
`based-answers:/arete-compare/v1/`. Sampling follows the scorecard instead of that run's greedy
decoding: Spindle, renderer `deepseekv4_1_disable_thinking` (thinking off), no system prompt,
temperature 1.0, top_p 1.0, one answer per item, a fixed seed per item, and a MAX_TOKENS cap high
enough that cut-offs are rare (they are counted and score as wrong). No judges: scoring is
automatic.

    # 1. items (needs network for the pinned Hugging Face files):
    uv run --no-project --with pyarrow --with huggingface_hub python -I -c "import json,sys; \
        sys.path.insert(0,'.'); from pathlib import Path; from nous import benchmarks as b; \
        out = open('downloads/general/items.jsonl', 'w'); \
        out.writelines(json.dumps(i, ensure_ascii=False) + '\\n' \
        for i in b.items(Path('downloads/general/src')))"
    # 2. answers on the volume (resumable):
    export MODAL_PROFILE=modal-labs MEASURE_SPINDLE_SECRET=<name@env,...>
    modal run -e bok -m nous.general::general --models base,strict,inkling,v9
    # 3. download, score IFEval (seeded, nous/general_ifeval.py), print the table:
    modal volume get -e bok --force based-answers /nous/general/generations downloads/general/
    uv run --no-project --python 3.12 --with lm-eval==0.4.9.1 --with langdetect \
        --with immutabledict --with nltk python -I nous/general_ifeval.py downloads/general
    python3 -I nous/general_report.py
"""

import asyncio
import hashlib
import json
import time
from pathlib import Path

from measure.run import (
    BASE_MODEL,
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
    "strict": "tinker://e99f5c0abdbe5177054afa0acc9f116a:train:0/sampler_weights/final",
    "inkling": "tinker://b7b52cb298f7b69377b24657e18be2d4:train:0/sampler_weights/final",
    "v9": "tinker://e8931cb7-bffe-404b-aa8a-6a4ce3e8d65c:train:0/sampler_weights/final",
    "dpo-v10": "tinker://d275a33c-189a-463b-a433-32f0b5cb2b1b:train:0/sampler_weights/final",
    "dpo-v11": "tinker://2a65d6d8-078e-4003-8b1f-ab9da7cc315c:train:0/sampler_weights/final",
    "dpo-v12": "tinker://e666e95b-107e-4a68-bade-96f15776d72e:train:0/sampler_weights/final",
    "dpo-v13": "tinker://9c655628-7823-4c2d-9ad8-a5b2d174d4cf:train:0/sampler_weights/final",
}
FOLDER = "nous/general"
RENDERER = "deepseekv4_1_disable_thinking"
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 8192}
SLOTS = 32

sample_image = base_image.add_local_python_source("based_eval", "measure", "nous")


def seed_for(item_id: str) -> int:
    return int(hashlib.sha256(f"20261107|general|{item_id}".encode()).hexdigest()[:8], 16)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()] if path.exists() else []


@app.function(
    image=sample_image, secrets=SPINDLE_SECRETS, volumes={VOLUME: SHARED}, timeout=12 * 3600
)
async def generate(model: str, checkpoint: str, items: list[dict]) -> dict:
    """One answer per item into FOLDER/generations/<model>.jsonl (resumable, appends)."""
    import tinker
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    await SHARED.reload.aio()
    out = Path(VOLUME) / FOLDER / "generations" / f"{model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in read_jsonl(out)}
    renderer = renderers.get_renderer(RENDERER, get_tokenizer(BASE_MODEL))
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
        params = tinker.SamplingParams(
            max_tokens=SAMPLING["max_tokens"],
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
        cut = len(tokens) >= SAMPLING["max_tokens"] and not termination.is_clean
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
        # based-answers is a v1 volume shared by every session and refuses writes when too many
        # commit layers are unmerged: commit at most once a minute.
        if written % 200 == 0 and time.monotonic() - last_commit >= 60:
            handle.flush()
            last_commit = time.monotonic()
            await SHARED.commit.aio()

    await asyncio.gather(*(one(i) for i in items if i["id"] not in done))
    handle.close()
    await SHARED.commit.aio()
    check = await verify_rows(out.parent, out.name)
    return {
        "model": model,
        "written": written,
        "errors": len(errors),
        "first_errors": errors[:5],
        "volume_check": check,
    }


@app.local_entrypoint()
def general(
    models: str = "base,strict,inkling,v9",
    items_path: str = "downloads/general/items.jsonl",
):
    """A smaller --items-path is a smoke test: its answers are kept and reused by the full run."""
    items = read_jsonl(Path(items_path))
    print(f"{len(items)} items")
    chosen = models.split(",")
    calls = [generate.spawn(m, MODELS[m], items) for m in chosen]
    for call in calls:
        print(call.get())
