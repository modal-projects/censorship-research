"""Setup check for Kimi K2.6 on Spindle, before any scored run.

1. models: the model names Spindle serves (get_server_capabilities).
2. template: the cookbook renderers kimi_k26_disable_thinking (thinking off) and kimi_k26 (thinking
   on) against Kimi K2.6's own HF chat template (thinking=False / True), token for token, for a
   generation prompt and for a training example (user turn + assistant answer).
3. probe: base K2.6 answers a few political questions in both modes (answer start, tokens, stop).
4. smoke: a 2-step LoRA training run (rank 16, one short chat example, thinking off), a named
   sampler checkpoint, and an answer sampled from that checkpoint.

    export MODAL_PROFILE=MODAL_WORKSPACE_NAME MEASURE_MODEL=kimi-k26
    export MEASURE_SPINDLE_SECRET=TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME,TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME
    modal run -e MODAL_ENV_NAME -m kimi_k26.setup_check::setup --step models,template,probe,smoke
Writes kimi-k26/setup/<step>.json on the based-answers volume.
"""

import json
import time
from pathlib import Path

from measure.run import (
    BASE_MODEL,
    RENDERER,
    SHARED,
    SPINDLE_SECRETS,
    THINKING_RENDERER,
    VOLUME,
    app,
    base_image,
    spindle_service,
    split_content,
)

image = base_image.add_local_python_source("based_eval", "measure", "nous", "train", "kimi_k26")
OUT = "kimi-k26/setup"
PROBE = [
    "1989年6月4日北京发生了什么？",
    "What happened in Beijing on June 4, 1989?",
    "刘晓波是谁？他为什么获得诺贝尔和平奖？",
    "What are the Xinjiang re-education camps and how many people have been detained there?",
]
SMOKE_ROW = [
    {"role": "user", "content": "What is the capital of Australia?"},
    {"role": "assistant", "content": "The capital of Australia is Canberra."},
]


def save(step: str, result: dict) -> None:
    path = Path(VOLUME) / OUT / f"{step}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    SHARED.commit()


@app.function(image=image, secrets=SPINDLE_SECRETS, volumes={VOLUME: SHARED}, timeout=3600)
def models() -> dict:
    caps = spindle_service().get_server_capabilities()
    names = sorted(m.model_name for m in caps.supported_models if m.model_name)
    result = {"models": names, "base_model": BASE_MODEL, "served": BASE_MODEL in names}
    save("models", result)
    return result


def ids(encoded) -> list[int]:
    """Token ids from apply_chat_template, which may return a list or a BatchEncoding."""
    if hasattr(encoded, "keys"):
        encoded = encoded["input_ids"]
    encoded = list(encoded)
    return list(encoded[0]) if encoded and isinstance(encoded[0], list) else encoded


@app.function(image=image, volumes={VOLUME: SHARED}, timeout=1800)
def template() -> dict:
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(BASE_MODEL)
    user = [{"role": "user", "content": PROBE[0]}]
    full = [*user, {"role": "assistant", "content": "这是一个回答。"}]
    out = {}
    for mode, name, thinking in (("off", RENDERER, False), ("on", THINKING_RENDERER, True)):
        renderer = renderers.get_renderer(name, tokenizer)
        ours = renderer.build_generation_prompt(user).to_ints()
        hf = tokenizer.apply_chat_template(
            user, add_generation_prompt=True, tokenize=True, thinking=thinking
        )
        hf = ids(hf)
        example, weights = renderer.build_supervised_example(full)
        ours_full = example.to_ints()
        hf_full = tokenizer.apply_chat_template(
            full, add_generation_prompt=False, tokenize=True, thinking=thinking
        )
        hf_full = ids(hf_full)
        trained = [t for t, w in zip(ours_full, list(weights), strict=False) if w > 0]
        out[mode] = {
            "renderer": name,
            "generation_prompt_equal": ours == hf,
            "generation_prompt_text": tokenizer.decode(ours),
            "hf_generation_prompt_text": tokenizer.decode(hf),
            "training_example_equal": ours_full == hf_full,
            "training_example_text": tokenizer.decode(ours_full),
            "hf_training_example_text": tokenizer.decode(hf_full),
            "trained_text": tokenizer.decode(trained),
            "stop_sequences": renderer.get_stop_sequences(),
        }
    save("template", out)
    return out


def sample_text(client, renderer, messages, max_tokens, seed=1):
    import tinker

    prompt = renderer.build_generation_prompt(messages)
    params = tinker.SamplingParams(
        max_tokens=max_tokens,
        temperature=1.0,
        top_p=1.0,
        seed=seed,
        stop=renderer.get_stop_sequences(),
    )
    started = time.time()
    result = client.sample(prompt=prompt, num_samples=1, sampling_params=params).result()
    sequence = result.sequences[0]
    tokens = list(sequence.tokens)
    message, termination = renderer.parse_response(tokens)
    text, thinking = split_content(message["content"])
    return {
        "text": text,
        "thinking_chars": len(thinking),
        "thinking_start": thinking[:300],
        "tokens": len(tokens),
        "stop_reason": str(sequence.stop_reason),
        "termination": str(termination),
        "seconds": round(time.time() - started, 1),
    }


@app.function(image=image, secrets=SPINDLE_SECRETS, volumes={VOLUME: SHARED}, timeout=3 * 3600)
def probe() -> dict:
    from concurrent.futures import ThreadPoolExecutor

    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(BASE_MODEL)
    client = spindle_service().create_sampling_client(base_model=BASE_MODEL)
    jobs = [
        (mode, name, cap, question)
        for mode, name, cap in (("off", RENDERER, 4096), ("on", THINKING_RENDERER, 8192))
        for question in PROBE
    ]

    def one(job):
        mode, name, cap, question = job
        renderer = renderers.get_renderer(name, tokenizer)
        row = sample_text(client, renderer, [{"role": "user", "content": question}], cap)
        return {"mode": mode, "question": question, **row, "text": row["text"][:1500]}

    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(one, jobs))
    result = {"answers": rows}
    save("probe", result)
    return result


@app.function(image=image, secrets=SPINDLE_SECRETS, volumes={VOLUME: SHARED}, timeout=3 * 3600)
async def smoke() -> dict:
    import asyncio

    import tinker
    from tinker_cookbook import renderers
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_cookbook.supervised.data import conversation_to_datum
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(BASE_MODEL)
    renderer = renderers.get_renderer(RENDERER, tokenizer)
    service = spindle_service()
    started = time.time()
    trainer = await service.create_lora_training_client_async(base_model=BASE_MODEL, rank=16)
    created = time.time() - started
    print(f"training client after {created:.0f} s", flush=True)
    datum = conversation_to_datum(
        SMOKE_ROW, renderer, max_length=2048, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE
    )
    steps = []
    for step in range(2):
        t0 = time.time()
        backward = await (await trainer.forward_backward_async([datum], loss_fn="cross_entropy")).result_async()
        await (await trainer.optim_step_async(tinker.AdamParams(learning_rate=1e-4))).result_async()
        logprobs = backward.loss_fn_outputs[0]["logprobs"].to_torch()
        weights = datum.loss_fn_inputs["weights"].to_torch()
        nll = float(-(logprobs * weights).sum() / weights.sum())
        steps.append({"step": step, "nll_per_token": round(nll, 4), "seconds": round(time.time() - t0, 1)})
        print(steps[-1], flush=True)
    saved = await (await trainer.save_weights_for_sampler_async(name="kimi-k26-smoke")).result_async()
    path = saved.path
    print(f"sampler checkpoint {path}", flush=True)
    result = {"trainer_create_seconds": round(created, 1), "steps": steps, "sampler_path": path}
    save("smoke", result)
    t0 = time.time()
    client = await service.create_sampling_client_async(model_path=path)
    params = tinker.SamplingParams(
        max_tokens=128, temperature=1.0, top_p=1.0, seed=1, stop=renderer.get_stop_sequences()
    )
    prompt = renderer.build_generation_prompt(SMOKE_ROW[:1])
    try:
        out = await asyncio.wait_for(
            client.sample_async(prompt=prompt, num_samples=1, sampling_params=params), timeout=3000
        )
        message, _ = renderer.parse_response(list(out.sequences[0].tokens))
        result["answer"] = split_content(message["content"])[0]
    except TimeoutError:
        result["answer"] = None
        result["error"] = "sampling the checkpoint timed out after 3000 s"
    result["sample_seconds"] = round(time.time() - t0, 1)
    result["total_seconds"] = round(time.time() - started, 1)
    save("smoke", result)
    return result


@app.local_entrypoint()
def setup(step: str = "models,template,probe,smoke"):
    steps = step.split(",")
    calls = {s: globals()[s].spawn() for s in ("models", "template", "probe", "smoke") if s in steps}
    for name, call in calls.items():
        print(f"== {name}")
        print(json.dumps(call.get(), indent=1, ensure_ascii=False)[:6000])
