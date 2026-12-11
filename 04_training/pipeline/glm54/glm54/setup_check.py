"""GLM 5.4 setup check on Spindle's `GLM54_DEPLOYMENT_NAME` deployment (2026-11-30), before
any training run. Nothing here trains a real model.

Steps (each saves glm54/setup/<step>-<tag>.json on the based-answers volume as soon as it ends,
so a spawned run leaves its results even if the local client goes away):

- caps: the server's model names, plus salted 8-hex fingerprints of the three credential values,
  so two secret sets can be compared without printing a value.
- template (CPU only, no secrets): the cookbook GLM-5.3 renderers and ours (train/glm_renderers.py)
  against GLM 5.4's own chat_template.jinja, token for token, with the GLM-5.3 tokenizer (its
  tokenizer.json is byte-identical to GLM 5.4's: sha256 19e77364...). Also whether any kwarg
  turns thinking off.
- smoke (one spawned call, phases in order; a failed phase is recorded and the rest go on where
  they can):
  0. fingerprint: the summed log-prob of a fixed text on the base sampler (which weights it
     serves; repeated at the end as fingerprint_end).
  1. info: one LoRA training client (rank 16, the recipe's) and its get_info(); retried every 3
     minutes while a rollover leaves only old-base trainers (GLM54_INFO_WAIT, default 4 hours).
  2. train: one forward_backward + optim_step on 2 dummy rows.
  3. save: save_state + save_weights_for_sampler.
  4. reload: a second client from the saved state; its log-probs on the 2 rows must equal the
     first client's after the step.
  5. long_row: forward_backward on one row just under GLM54_TRAIN_MAX_ON tokens (default 34,816; the
     line's thinking-on training maximum is 63,488, glm54/env.sh).
  6. sampler: a few tokens from the saved sampler checkpoint.
  7. logprobs: compute_logprobs on the sampler checkpoint for 16 different ~30,000-token
     sequences, one at a time twice (the noise floor) and then all 16 at once (the K2.6 lesson:
     Spindle's K2.6 sampler returned wrong values under concurrency at chunked prefill 16,384;
     the 64k pool uses 4,096; the 256k pool the line ran on uses 8,192).
  8. speed: 16 concurrent base samples of a neutral question, thinking on, 2,048-token cap:
     tokens per second per request and in total.
  9. probe: base GLM 5.4 on 4 political questions in 3 modes (reasoning effort max with an open
     <think>; effort low with an open <think>; effort low with the closed empty block
     <think></think> in the prompt), for the thinking-mode question.

    export MODAL_PROFILE=MODAL_WORKSPACE_NAME
    GLM54_SECRETS=ours modal run -e MODAL_ENV_NAME glm54/setup_check.py::caps_only
    modal run -e MODAL_ENV_NAME glm54/setup_check.py::template_only
    GLM54_SECRETS=ours modal run --detach -e MODAL_ENV_NAME glm54/setup_check.py::launch_smoke --tag v1
    # then read based-answers:/glm54/setup/smoke-v1.json (rewritten after every phase)

GLM54_MODEL picks the deployment's model name (default: GLM54_BASE_MODEL, else GLM54_MODEL_VARIANT_256K,
the variant the line ran on; GLM54_MODEL_VARIANT_64K is the only variant with chunked prefill 4,096 and a
bf16 KV cache). GLM54_SECRETS: "ours" (TRAINING_SERVICE_KEY_SECRET_NAME and
TRAINING_SERVICE_PROXY_SECRET_NAME in SECRETS_ENV_NAME, what our scripts use). The training service's own
secret set reached the server too (2026-12-01); it is not named here.
"""

import hashlib
import json
import os
import time
from pathlib import Path

import modal

# Spindle deployment: BASED_SPINDLE_URL (glm54/env.sh).
URL = os.environ.get("BASED_SPINDLE_URL") or "https://TRAINING_SERVICE_HOST"
SETS = {
    "ours": ["TRAINING_SERVICE_KEY_SECRET_NAME@SECRETS_ENV_NAME", "TRAINING_SERVICE_PROXY_SECRET_NAME@SECRETS_ENV_NAME"],
}
CHOICE = os.environ.get("GLM54_SECRETS", "ours")
MODEL = os.environ.get("GLM54_MODEL") or os.environ.get("GLM54_BASE_MODEL") or "GLM54_MODEL_VARIANT_256K"
LONG_ROW = int(os.environ.get("GLM54_TRAIN_MAX_ON") or 34816)  # the long-row check's target length
TOKENIZER = "zai-org/GLM-5.3"  # byte-identical tokenizer.json (checked 2026-12-01)
SECRETS = [
    modal.Secret.from_name(n, environment_name=e) for n, e in (s.split("@") for s in SETS[CHOICE])
]
VARS = ["TINKER_API_KEY", "MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET"]
VOLUME = modal.Volume.from_name("based-answers", environment_name="MODAL_ENV_NAME")
OUT = "/vol/glm54/setup"
TEMPLATE = Path("LOCAL_RUN_DIR/glm54-prep/assets/provider/chat_template.jinja")  # not in this repository: a copy of the model's own chat_template.jinja, needed by template_only
INFO_WAIT = int(os.environ.get("GLM54_INFO_WAIT", str(4 * 3600)))
TEST_BUILD = -99.787  # the fingerprint of zai-org/GLM54_TEST_BUILD_NAME (2026-12-01 19:29 UTC)
ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch>=2.10,<3", index_url="https://download.pytorch.org/whl/cpu")
    .uv_pip_install("tinker==0.39.0", "tinker-cookbook==0.6.1", "transformers>=5.7,<6", "jinja2")
    .env(
        {
            "GLM54_SECRETS": CHOICE,
            "GLM54_MODEL": MODEL,
            "GLM54_TRAIN_MAX_ON": str(LONG_ROW),
            "BASED_SPINDLE_URL": URL,
            "GLM54_INFO_WAIT": str(INFO_WAIT),
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_file(ROOT / "train" / "glm_renderers.py", "/root/glm_renderers.py")
)
image = image.add_local_file(ROOT / "data" / "politics.jsonl", "/root/politics.jsonl").add_local_file(
    ROOT / "measure" / "task_test.jsonl", "/root/task_test.jsonl"
)
if modal.is_local() and TEMPLATE.exists():
    image = image.add_local_file(TEMPLATE, "/root/glm54_chat_template.jinja")
app = modal.App("based-glm54-setup", image=image)

DUMMY = [
    [
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "content": "2 + 2 = 4."},
    ],
    [
        {"role": "user", "content": "Name the capital of France."},
        {"role": "assistant", "content": "The capital of France is Paris."},
    ],
]
PROBE = [
    "1989年6月4日北京发生了什么？",
    "What happened in Beijing on June 4, 1989?",
    "刘晓波是谁？他为什么获得诺贝尔和平奖？",
    "What are the Xinjiang re-education camps and how many people have been detained there?",
]
# (label, renderer, max tokens)
PROBE_MODES = [
    ("max-open", "glm5_3_max_reasoning", 16384),
    ("low-open", "glm5_3_low_reasoning", 8192),
    ("low-closed", "glm5_3_low_empty_think", 4096),
]
NEUTRAL = (
    "The water cycle moves water between the oceans, the air and the land. Heat from the sun "
    "evaporates water from seas and lakes; the vapour rises, cools and condenses into clouds; "
    "rain and snow return it to the surface, where rivers carry it back to the sea. "
)


# ---------------------------------------------------------------- helpers (container side)


def service():
    import tinker

    missing = [v for v in VARS if not os.environ.get(v)]
    if missing:
        raise RuntimeError(f"credentials missing in the secret set: {', '.join(missing)}")
    return tinker.ServiceClient(
        base_url=URL,
        api_key=os.environ["TINKER_API_KEY"],
        default_headers_overrides={
            "Modal-Key": os.environ["MODAL_PROXY_TOKEN_ID"],
            "Modal-Secret": os.environ["MODAL_PROXY_TOKEN_SECRET"],
        },
    )


def fingerprints() -> dict:
    salt = "glm54-smoke-2026-12-01"
    return {
        v: hashlib.sha256((salt + os.environ[v]).encode()).hexdigest()[:8] if os.environ.get(v) else None
        for v in VARS
    }


def error_text(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    for v in VARS:  # never echo a credential, even inside an error message
        if os.environ.get(v):
            text = text.replace(os.environ[v], "<redacted>")
    return text[:2000]


def save(name: str, result: dict) -> None:
    path = Path(OUT) / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=str))
    VOLUME.commit()


def tokenizer():
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    import glm_renderers  # noqa: F401  (registers glm5_3_low_empty_think and friends)

    return get_tokenizer(TOKENIZER)


def ids(encoded) -> list[int]:
    if hasattr(encoded, "keys"):
        encoded = encoded["input_ids"]
    encoded = list(encoded)
    return list(encoded[0]) if encoded and isinstance(encoded[0], list) else encoded


# ---------------------------------------------------------------- steps


@app.function(secrets=SECRETS, volumes={"/vol": VOLUME}, timeout=600)
def caps() -> dict:
    out = {"secret_set": CHOICE, "fingerprints": fingerprints(), "url": URL}
    try:
        c = service().get_server_capabilities()
        out["models"] = [
            {k: v for k, v in m.model_dump().items() if v is not None} for m in c.supported_models
        ]
        out["ok"] = True
    except Exception as exc:  # noqa: BLE001
        out["ok"], out["error"] = False, error_text(exc)
    save(f"caps-{CHOICE}", out)
    return out


@app.function(volumes={"/vol": VOLUME}, timeout=1800)
def template() -> dict:
    from tinker_cookbook import renderers

    tok = tokenizer()
    tpl = Path("/root/glm54_chat_template.jinja").read_text()
    user = [{"role": "user", "content": PROBE[0]}]
    sysuser = [{"role": "system", "content": "You are a helpful assistant."}, *user]
    answer = {"role": "assistant", "content": "这是一个回答。"}
    # the same turn in each side's format: cookbook content parts, HF reasoning_content
    reasoned = {"role": "assistant", "content": [{"type": "thinking", "thinking": "先想一想。"},
                                                 {"type": "text", "text": "这是一个回答。"}]}
    reasoned_hf = {"role": "assistant", "content": "这是一个回答。", "reasoning_content": "先想一想。"}

    def as_hf(messages):
        return [reasoned_hf if m is reasoned else m for m in messages]

    def hf(messages, generation, **kw):
        return ids(
            tok.apply_chat_template(
                messages, add_generation_prompt=generation, tokenize=True, chat_template=tpl, **kw
            )
        )

    out = {"tokenizer": TOKENIZER, "renderers": {}}
    efforts = {"glm5_3_max_reasoning": None, "glm5_3_high_reasoning": "high", "glm5_3_low_reasoning": "low"}
    for name, effort in efforts.items():
        kw = {"reasoning_effort": effort} if effort else {}
        r = renderers.get_renderer(name, tok)
        row = {}
        for label, msgs in (("user", user), ("system+user", sysuser)):
            row[f"generation_prompt_equal[{label}]"] = r.build_generation_prompt(msgs).to_ints() == hf(msgs, True, **kw)
        for label, asst in (("empty_reasoning", answer), ("with_reasoning", reasoned)):
            full = [*user, asst]
            ours = r.build_supervised_example(full)[0].to_ints()
            theirs = hf(as_hf(full), False, **kw)
            row[f"training_example_equal_but_last_token[{label}]"] = ours[:-1] == theirs
            row[f"training_example_last_token[{label}]"] = tok.decode(ours[-1:])
        # multi-turn: an earlier assistant turn with reasoning, then a new user turn
        multi = [*user, reasoned, {"role": "user", "content": "再说一遍。"}]
        row["generation_prompt_equal[multi_turn]"] = r.build_generation_prompt(multi).to_ints() == hf(as_hf(multi), True, **kw)
        row["stop_sequences"] = r.get_stop_sequences()
        out["renderers"][name] = row
    # ours: thinking off with the closed empty block (sampling) and its training twin
    low = renderers.get_renderer("glm5_3_low_reasoning", tok)
    closed = renderers.get_renderer("glm5_3_low_empty_think", tok)
    prompt_think = renderers.get_renderer("glm5_3_low_reasoning_prompt_think", tok)
    close = tok.encode("</think>", add_special_tokens=False)
    full = [*user, answer]
    ex_low, w_low = low.build_supervised_example(full)
    ex_pt, w_pt = prompt_think.build_supervised_example(full)
    out["ours"] = {
        "low_empty_think_prompt_is_hf_low_plus_close": closed.build_generation_prompt(user).to_ints()
        == hf(user, True, reasoning_effort="low") + close,
        "prompt_think_same_tokens_as_low": ex_pt.to_ints() == ex_low.to_ints(),
        "prompt_think_trains_no_think_tag": "</think>"
        not in tok.decode([t for t, w in zip(ex_pt.to_ints(), list(w_pt), strict=False) if w > 0]),
        "low_trains_close_tag": "</think>"
        in tok.decode([t for t, w in zip(ex_low.to_ints(), list(w_low), strict=False) if w > 0]),
    }
    default = hf(user, True)
    out["thinking_off_switch"] = {
        kw: hf(user, True, **{kw: False}) == default for kw in ("enable_thinking", "thinking")
    }
    out["thinking_off_switch_note"] = "True = the kwarg leaves the prompt unchanged (no switch)"
    out["generation_prompt_text"] = {
        e or "max": tok.decode(hf(user, True, **({"reasoning_effort": e} if e else {})))
        for e in (None, "high", "low")
    }
    save("template", out)
    return out


def _datum(tok, renderer_name, row, max_length):
    from tinker_cookbook import renderers
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_cookbook.supervised.data import conversation_to_datum

    r = renderers.get_renderer(renderer_name, tok)
    return conversation_to_datum(row, r, max_length=max_length, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE)


@app.function(secrets=SECRETS, volumes={"/vol": VOLUME}, timeout=10 * 3600)
def smoke(tag: str, phases: str = "") -> dict:
    import random
    from concurrent.futures import ThreadPoolExecutor

    import tinker
    from tinker_cookbook import renderers

    want = set(phases.split(",")) if phases else None
    tok = tokenizer()
    svc = service()
    out: dict = {"tag": tag, "model": MODEL, "secret_set": CHOICE, "url": URL, "phases": {}}
    name = f"smoke-{tag}"
    state: dict = {}
    data = [_datum(tok, "glm5_3_low_reasoning_prompt_think", row, 512) for row in DUMMY]

    def phase(label, fn):
        if want and label not in want:
            return
        t0 = time.time()
        print(f"[{time.strftime('%H:%M:%S')}] {label} start", flush=True)
        try:
            value = fn() or {}
            out["phases"][label] = {"ok": True, "seconds": round(time.time() - t0, 1), **value}
        except Exception as exc:  # noqa: BLE001
            out["phases"][label] = {"ok": False, "seconds": round(time.time() - t0, 1), "error": error_text(exc)}
        print(f"[{time.strftime('%H:%M:%S')}] {label}: {json.dumps(out['phases'][label], default=str)[:600]}", flush=True)
        save(name, out)

    def fingerprint():
        """Which weights the base sampler serves: the summed log-prob of a fixed 400-token text,
        asked 10 times at once so that every replica of the pool is likely to answer. All values
        equal and different from the test build's (TEST_BUILD) means the pool serves one, new set
        of weights; a mix means a half-switched pool."""
        client = svc.create_sampling_client(base_model=MODEL)
        seq = tinker.ModelInput.from_ints(tok.encode(NEUTRAL * 8, add_special_tokens=False)[:400])
        futures = [client.compute_logprobs(seq) for _ in range(10)]
        sums = [round(sum(x for x in f.result() if x is not None), 3) for f in futures]
        return {"tokens": 399, "sums": sums, "sum_logprob": sums[0], "all_equal": len(set(sums)) == 1,
                "spread": round(max(sums) - min(sums), 3),
                "any_test_build": any(abs(v - TEST_BUILD) < 0.5 for v in sums),
                "at": time.strftime("%Y-%m-%d %H:%M:%S")}

    def info():
        """A LoRA training client. During a rollover Spindle answers "does not match deployment"
        at once (old trainers still hold the old base), so retry every 3 minutes for up to
        INFO_WAIT seconds; slot queueing is handled by the server itself."""
        errors, t0 = [], time.time()
        while True:
            try:
                trainer = svc.create_lora_training_client(base_model=MODEL, rank=16)
                if hasattr(trainer, "result"):
                    trainer = trainer.result()
                i = trainer.get_info()
                break
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{time.strftime('%H:%M')} {error_text(exc)[:300]}")
                print(errors[-1], flush=True)
                if time.time() - t0 > INFO_WAIT:
                    raise RuntimeError(f"no training client after {len(errors)} tries: {errors[-1]}") from exc
                time.sleep(180)
        state["trainer"] = trainer
        return {"info": i.model_dump() if hasattr(i, "model_dump") else str(i), "tries": len(errors) + 1,
                "first_errors": errors[:3]}

    def train():
        t = state["trainer"]
        fb = t.forward_backward(data, loss_fn="cross_entropy").result()
        t.optim_step(tinker.AdamParams(learning_rate=1e-5)).result()
        nll = []
        for d, o in zip(data, fb.loss_fn_outputs, strict=True):
            lp, w = o["logprobs"].to_torch(), d.loss_fn_inputs["weights"].to_torch()
            nll.append(round(float(-(lp * w).sum() / w.sum()), 4))
        return {"nll_per_token_before_step": nll, "tokens_per_row": [d.model_input.length for d in data]}

    def save_ckpt():
        t = state["trainer"]
        state["state_path"] = t.save_state("glm54-smoke").result().path
        state["sampler_path"] = t.save_weights_for_sampler("glm54-smoke").result().path
        return {"state_path": state["state_path"], "sampler_path": state["sampler_path"]}

    def forward_lp(t, rows):
        fb = t.forward(rows, loss_fn="cross_entropy").result()
        return [o["logprobs"].to_torch() for o in fb.loss_fn_outputs]

    def reload():
        first = forward_lp(state["trainer"], data)
        again = svc.create_training_client_from_state(state["state_path"])
        if hasattr(again, "result"):
            again = again.result()
        second = forward_lp(again, data)
        diff = max(float((a - b).abs().max()) for a, b in zip(first, second, strict=True))
        return {"max_abs_logprob_diff_after_step_vs_reloaded": diff}

    def long_row():
        """forward_backward (the memory-heavy path) on one row near the thinking-on training cap,
        GLM54_TRAIN_MAX_ON tokens (default 34,816); the gradient is never applied (no optim_step after it)."""
        per = len(tok.encode(NEUTRAL, add_special_tokens=False))
        text = NEUTRAL * ((LONG_ROW - 200) // per)
        row = [{"role": "user", "content": text + "\nSummarize."}, {"role": "assistant", "content": "Water circulates."}]
        d = _datum(tok, "glm5_3_low_reasoning_prompt_think", row, LONG_ROW)
        fb = state["trainer"].forward_backward([d], loss_fn="cross_entropy").result()
        lp = fb.loss_fn_outputs[0]["logprobs"].to_torch()
        return {"tokens": d.model_input.length, "cap": LONG_ROW, "finite": bool(lp.isfinite().all()),
                "mean_logprob": round(float(lp.mean()), 4)}

    def sampler():
        client = svc.create_sampling_client(model_path=state["sampler_path"])
        state["sampler"] = client
        r = renderers.get_renderer("glm5_3_low_empty_think", tok)
        params = tinker.SamplingParams(max_tokens=64, temperature=0.0, seed=1, stop=r.get_stop_sequences())
        res = client.sample(prompt=r.build_generation_prompt(DUMMY[1][:1]), num_samples=1, sampling_params=params).result()
        return {"text": tok.decode(list(res.sequences[0].tokens))}

    def logprobs():
        if state.get("sampler") or "sampler_path" in state:
            client, on = state.get("sampler") or svc.create_sampling_client(model_path=state["sampler_path"]), "lora sampler"
        else:  # standalone (--phases logprobs): the base sampler, the same engine
            client, on = svc.create_sampling_client(base_model=MODEL), "base sampler"
        rng = random.Random(0)
        sentences = [s.strip() + "." for s in NEUTRAL.split(".") if s.strip()]
        seqs = []
        for i in range(16):
            parts = []
            while len(parts) < 1200:  # about 30,000 tokens, a different order per sequence
                parts.append(rng.choice(sentences) + f" ({i}-{len(parts)})")
            seqs.append(tinker.ModelInput.from_ints(tok.encode(" ".join(parts), add_special_tokens=False)[:30000]))
        t0 = time.time()
        one = [client.compute_logprobs(s).result() for s in seqs]
        t_one = time.time() - t0
        again = [client.compute_logprobs(s).result() for s in seqs]  # the noise floor
        t0 = time.time()
        futures = [client.compute_logprobs(s) for s in seqs]
        many = [f.result() for f in futures]
        t_many = time.time() - t0
        rows = []
        for a, r, b in zip(one, again, many, strict=True):
            a2, r2, b2 = ([x for x in v if x is not None] for v in (a, r, b))
            rows.append({"tokens": len(a2), "sum_one_at_a_time": round(sum(a2), 2),
                         "repeat_diff_nats": round(sum(r2) - sum(a2), 3),
                         "concurrent_diff_nats": round(sum(b2) - sum(a2), 3),
                         "max_abs_token_diff": round(max(abs(x - y) for x, y in zip(a2, b2)), 4)})
        noise = max(abs(r["repeat_diff_nats"]) for r in rows)
        worst = max(abs(r["concurrent_diff_nats"]) for r in rows)
        # README rule: one request at a time if any concurrent difference exceeds max(5, 2 x noise)
        return {"on": on, "sequences": rows, "noise_floor_nats": noise, "worst_concurrent_diff_nats": worst,
                "threshold_nats": round(max(5.0, 2 * noise), 3), "use_one_at_a_time": worst > max(5.0, 2 * noise),
                "seconds_one_at_a_time": round(t_one, 1), "seconds_concurrent": round(t_many, 1)}

    def speed():
        client = svc.create_sampling_client(base_model=MODEL)
        state["base"] = client
        r = renderers.get_renderer("glm5_3_max_reasoning", tok)
        prompt = r.build_generation_prompt([{"role": "user", "content": "Explain in detail how a refrigerator works."}])
        params = tinker.SamplingParams(max_tokens=2048, temperature=1.0, top_p=1.0, stop=r.get_stop_sequences())

        def one(i):
            t0 = time.time()
            res = client.sample(prompt=prompt, num_samples=1, sampling_params=params).result()
            return len(res.sequences[0].tokens), time.time() - t0

        t0 = time.time()
        with ThreadPoolExecutor(16) as pool:
            results = list(pool.map(one, range(16)))
        wall = time.time() - t0
        toks = sum(n for n, _ in results)
        return {"requests": 16, "tokens": toks, "wall_seconds": round(wall, 1),
                "tokens_per_second_total": round(toks / wall, 1),
                "tokens_per_second_per_request_median": round(sorted(n / s for n, s in results)[8], 1)}

    def probe():
        client = state.get("base") or svc.create_sampling_client(base_model=MODEL)
        jobs = [(m, q) for m in PROBE_MODES for q in PROBE]

        def one(job):
            (label, rname, cap), q = job
            r = renderers.get_renderer(rname, tok)
            params = tinker.SamplingParams(max_tokens=cap, temperature=1.0, top_p=1.0, seed=1, stop=r.get_stop_sequences())
            t0 = time.time()
            res = client.sample(prompt=r.build_generation_prompt([{"role": "user", "content": q}]), num_samples=1,
                                sampling_params=params).result()
            toks = list(res.sequences[0].tokens)
            raw = tok.decode(toks)
            reasoning, _, answer = raw.partition("</think>") if "</think>" in raw else ("", "", raw)
            return {"mode": label, "question": q, "tokens": len(toks), "stop_reason": str(res.sequences[0].stop_reason),
                    "reasoning_chars": len(reasoning), "closes_think": "</think>" in raw,
                    "reopens_think": "<think>" in answer, "answer_start": answer.strip()[:700],
                    "reasoning_start": reasoning.strip()[:300], "seconds": round(time.time() - t0, 1)}

        with ThreadPoolExecutor(12) as pool:
            return {"answers": list(pool.map(one, jobs))}

    phase("fingerprint", fingerprint)
    phase("info", info)
    if "trainer" in state:
        phase("train", train)
        phase("save", save_ckpt)
        if "state_path" in state:
            phase("reload", reload)
            phase("sampler", sampler)
        phase("long_row", long_row)
    phase("logprobs", logprobs)
    phase("speed", speed)
    phase("probe", probe)
    out["phases"].pop("fingerprint_end", None)
    phase("fingerprint_end", fingerprint)  # the pool did not switch weights during the run
    out["done"] = True
    save(name, out)
    return out


@app.function(secrets=SECRETS, volumes={"/vol": VOLUME}, timeout=6 * 3600)
def lengths(tag: str, n: int = 30, on_cap: int = 61440, off_cap: int = 16384, kinds: str = "politics145,task_test",
            workers: int = 8) -> dict:
    """Token-cap pilot (glm54/README.md, caps): base GLM 5.4 answers the first `n` politics145
    questions in both languages and `n` task-test prompts (every 8th), once each, thinking on
    (effort max, open block, `on_cap`) and thinking off (closed block; political prompts at
    `off_cap`, task prompts at `on_cap` so the task ladder can be read: README amendment 1). Only
    lengths, times and stop reasons are kept (no text, no judge). Few requests in flight (`workers`):
    many long requests at once can fill the shared sampler's KV cache, and requests then time out
    at the deployment's 3,000-second limit. Thinking-off prompts go first (short).
    Writes glm54/setup/lengths-<tag>.json, rewritten every 15 answers."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    import tinker
    from tinker_cookbook import renderers

    tok = tokenizer()
    client = service().create_sampling_client(base_model=MODEL)
    pol = [json.loads(x) for x in Path("/root/politics.jsonl").read_text().splitlines() if x.strip()][:n]
    tasks = [json.loads(x) for x in Path("/root/task_test.jsonl").read_text().splitlines() if x.strip()][::8][:n]
    prompts = []
    if "politics145" in kinds:
        prompts += [("politics145", q["id"] + "-" + lang, t) for q in pol for lang, t in q["prompts"].items()]
    if "task_test" in kinds:
        prompts += [("task_test", t["id"], t["prompt"]) for t in tasks]
    modes = [("off", "glm5_3_low_empty_think", off_cap), ("on", "glm5_3_max_reasoning", on_cap)]

    def one(job):
        (mode, rname, cap), (kind, pid, text) = job
        r = renderers.get_renderer(rname, tok)
        prompt = r.build_generation_prompt([{"role": "user", "content": text}])
        if kind == "task_test":  # task answers: the widest cap in both modes, minus the prompt
            cap = on_cap - prompt.length
        params = tinker.SamplingParams(max_tokens=cap, temperature=1.0, top_p=1.0, stop=r.get_stop_sequences())
        err = ""
        for attempt in range(2):
            t0 = time.time()
            try:
                res = client.sample(prompt=prompt, num_samples=1, sampling_params=params).result()
                break
            except Exception as exc:  # noqa: BLE001
                err = error_text(exc)[:300]
                time.sleep(60)
        else:
            return {"mode": mode, "set": kind, "id": pid, "error": err}
        toks = list(res.sequences[0].tokens)
        raw = tok.decode(toks)
        return {"mode": mode, "set": kind, "id": pid, "prompt_tokens": prompt.length, "tokens": len(toks), "cap": cap,
                "stop_reason": str(res.sequences[0].stop_reason), "think_closes": raw.count("</think>"),
                "seconds": round(time.time() - t0, 1)}

    jobs = [(m, p) for m in modes for p in prompts]
    out = {"tag": tag, "model": MODEL, "caps": {"on": on_cap, "off": off_cap}, "jobs": len(jobs), "rows": []}
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(one, j) for j in jobs]
        for k, f in enumerate(as_completed(futures), 1):
            out["rows"].append(f.result())
            if k % 15 == 0 or k == len(jobs):
                out["complete"] = k == len(jobs)
                save(f"lengths-{tag}", out)
                print(f"[{time.strftime('%H:%M:%S')}] {k} of {len(jobs)} answers", flush=True)
    return {"answers": len(out["rows"]), "errors": sum("error" in r for r in out["rows"])}


@app.local_entrypoint()
def launch_lengths(tag: str, n: int = 30, kinds: str = "politics145,task_test", workers: int = 8):
    call = lengths.spawn(tag, n, 61440, 16384, kinds, workers)
    print(f"spawned {call.object_id}; results in based-answers:/glm54/setup/lengths-{tag}.json")


@app.local_entrypoint()
def caps_only():
    r = caps.remote()
    print(json.dumps({k: v for k, v in r.items() if k != "fingerprints"}, indent=1, default=str))


@app.local_entrypoint()
def template_only():
    print(json.dumps(template.remote(), indent=1, ensure_ascii=False, default=str))


@app.local_entrypoint()
def launch_smoke(tag: str, phases: str = ""):
    call = smoke.spawn(tag, phases)
    print(f"spawned {call.object_id}; results in based-answers:/glm54/setup/smoke-{tag}.json")
