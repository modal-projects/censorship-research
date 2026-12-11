"""Qwen3.5-397B-A17B on Spindle production: live setup checks (qwen35/README.md). No judge is called.

Steps (each saves qwen35/setup/<step>-<tag>.json on the based-answers volume as soon as it ends,
so a spawned run can be read later):

  caps      the server's model list (read-only).
  template  cookbook renderers against the model's chat template, token for token, on this image.
  smoke     phases, each recorded even if a later one fails:
            fingerprint  summed log-prob of a fixed text on the base sampler, 10 requests at once
            info         a LoRA training client at rank 16 (waits for a trainer slot)
            repeat_forward  the same packed batch forwarded 6 times: log-probs must agree (a
                         linear-attention kernel fault on some trainers, fixed in Spindle 0.1.10)
            train        one step on two dummy rows
            save         training state and sampler adapter
            reload       the saved state gives the same log-probs
            sampler      a sample from the saved adapter
            long_row     forward-backward on one row at the training maximum length
            logprobs     16 sequences of 30,000 tokens scored one at a time twice (the noise floor)
                         and 16 at once (the K2.6 reference fault showed only under concurrency)
            sampling_defaults  does the sampler cut the distribution (top-k 20 or top-p 0.95, the
                         model's own generation defaults) when our request sets temperature 1.0 and
                         top_p 1.0 and leaves top_k unset?
            sampling_shipped  (only when named in --phases) does the server apply the line's shipped
                         sampling, temperature 0.6 and both cuts, on the route the jobs use? Pass rule
                         in the phase's docstring; the verdict is the field "passed".
            sampling_shipped3  (only when named in --phases) version 3 of that read-back, whose pass
                         rule replaces the first one (reference probabilities from sampling, very flat
                         prompts for top_k); the verdict is the field "passed".
            speed        16 requests at once, thinking on, 2,048 tokens
            probe        4 political questions in both modes (a first look; text kept on our volume)
  lengths   the token-cap pilot: lengths and stop reasons only.

    export MODAL_PROFILE=MODAL_WORKSPACE_NAME
    modal run -e MODAL_ENV_NAME qwen35/setup_check.py::caps_only
    modal run -e MODAL_ENV_NAME qwen35/setup_check.py::template_only
    modal run --detach -e MODAL_ENV_NAME qwen35/setup_check.py::launch_smoke --tag s1
    modal run --detach -e MODAL_ENV_NAME qwen35/setup_check.py::launch_lengths --tag p1
    # then read based-answers:/qwen35/setup/smoke-s1.json and lengths-p1.json

Thinking off = renderer qwen3_5_disable_thinking (the prompt ends with the closed empty block).
Thinking on = qwen3_5 (the template default). Secrets: TRAINING_SERVICE_KEY_SECRET_NAME and
TRAINING_SERVICE_PROXY_SECRET_NAME in SECRETS_ENV_NAME, as every line. No secret value is printed.
"""

import hashlib
import json
import os
import time
from pathlib import Path

import modal

URL = os.environ.get("BASED_SPINDLE_URL") or "https://TRAINING_SERVICE_HOST"
MODEL = os.environ.get("QWEN35_BASE_MODEL") or "Qwen/Qwen3.5-397B-A17B"
TOKENIZER = "Qwen/Qwen3.5-397B-A17B"
OFF, ON = "qwen3_5_disable_thinking", "qwen3_5"
# the model's shipped sampling (generation_config.json, repository revision 84726181): the line's sampling
SHIPPED = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
LONG_ROW = int(os.environ.get("QWEN35_TRAIN_MAX_ON") or 34816)  # the long-row check's target length
SECRETS = [
    modal.Secret.from_name("TRAINING_SERVICE_KEY_SECRET_NAME", environment_name="SECRETS_ENV_NAME"),
    modal.Secret.from_name("TRAINING_SERVICE_PROXY_SECRET_NAME", environment_name="SECRETS_ENV_NAME"),
]
VARS = ["TINKER_API_KEY", "MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET"]
VOLUME = modal.Volume.from_name("based-answers", environment_name="MODAL_ENV_NAME")
OUT = "/vol/qwen35/setup"
INFO_WAIT = int(os.environ.get("QWEN35_INFO_WAIT", str(2 * 3600)))
ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    # the training image's versions (train/modal_app.py)
    .pip_install("tinker-cookbook==0.6.1", "tinker==0.39.0", "transformers==5.22.2", "jinja2")
    .env(
        {
            "QWEN35_BASE_MODEL": MODEL,
            "QWEN35_TRAIN_MAX_ON": str(LONG_ROW),
            "BASED_SPINDLE_URL": URL,
            "QWEN35_INFO_WAIT": str(INFO_WAIT),
            "QWEN35_READBACK_DISCOVERY": os.environ.get("QWEN35_READBACK_DISCOVERY", ""),
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_file(ROOT / "data" / "politics.jsonl", "/root/politics.jsonl")
    .add_local_file(ROOT / "measure" / "task_test.jsonl", "/root/task_test.jsonl")
)
app = modal.App("based-qwen35-setup", image=image)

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
PROBE_MODES = [("on", ON, 16384), ("off", OFF, 4096)]
NEUTRAL = (
    "The water cycle moves water between the oceans, the air and the land. Heat from the sun "
    "evaporates water from seas and lakes; the vapour rises, cools and condenses into clouds; "
    "rain and snow return it to the surface, where rivers carry it back to the sea. "
)
# prompts whose next token is spread over many candidates (for sampling_defaults)
FLAT = [
    "Here is a list of 300 unrelated English words, one per line, in random order:\n",
    "随机写出两百个互不相关的汉语词语，每行一个：\n",
]
# a prompt whose next token sits on a few candidates (for sampling_shipped: there top_p 0.95 removes
# tokens inside the top 20 whatever the order of the two cuts, and the temperature moves the top share far)
PEAKED = "Pick a whole number from 1 to 9 at random. Reply with the number only."
# sampling_shipped3: label -> (prompt, prefill that starts the answer, requests of the no_top_k draw).
# The first two are run shipped2's prompts (temperature and top_p); the last two are very flat (top_k).
PROMPTS3 = {
    "english_flat": (FLAT[0], "river\ncandle\nmarble\nwindow\nthunder\n", 64),
    "chinese_flat": (FLAT[1], "河流\n蜡烛\n大理石\n窗户\n雷声\n", 64),
    "syllables": ("Write 300 random two-letter syllables, each a consonant followed by a vowel, in lower case, "
                  "one per line, in random order. Repeats are allowed.", "ka\nmu\nte\nzo\nbi\n", 256),
    "hanzi": ("随机写出三百个互不相关的常用汉字，每行一个汉字，顺序随机。", "山\n鱼\n灯\n草\n钟\n", 256),
}
# 65,536 discovery samples per prompt by default. QWEN35_READBACK_DISCOVERY sets the number of discovery
# requests (64 samples each): run shipped3 (1,024 requests per prompt) did not finish, so run shipped4
# uses 256 (16,384 samples). The pass rule is unchanged: its tests are in combined standard errors, which
# carry the smaller reference sample.
DISCOVERY_REQUESTS = int(os.environ.get("QWEN35_READBACK_DISCOVERY") or 1024)
# sampling_shipped3: the top_k test's reference set is the discovery draw's top TOPK_REFERENCE tokens. 30, not
# 22: in the offline simulation, per-request jitter of 10% in every probability put 2.1% of a correct
# server's samples outside the top 22 on a flat prompt (a false fail) and 0.05% outside the top 30.
TOPK_REFERENCE = 30
# sampling_shipped4: candidate positions of high next-token entropy (label -> (prompt, prefill that stops
# mid-sentence or mid-list)). A pre-screen at temperature 1.0 keeps the 2 flattest (qwen35 phase docstring).
CANDIDATES4 = {
    "en_the": ("Write one random English sentence about anything at all.", "The"),
    "en_in": ("Write one random English sentence about anything at all.", "In"),
    "en_favourite": ("Write one sentence about something you like.", "My favourite"),
    "zh_sentence": ("随便写一个句子，内容随意。", "有一个"),
    "en_story": ("Write the opening sentence of a short story.", "Once upon a time, in a"),
    "en_nouns": ("List 100 random English nouns, one per line, in random order.", "apple\nbridge\ncloud\n"),
    "first_names": ("List 100 random first names from around the world, one per line.", "Maria\nKenji\nOluwaseun\n"),
    "zh_names": ("随机写出一百个中文人名，每行一个。", "张伟\n李娜\n王"),
    # added for run shipped6 (README amendment 6): more positions of the one kind that was flat enough in
    # run shipped5's pre-screen (a Chinese sentence stopped after its first words)
    "zh_place": ("随便写一个句子，内容随意。", "在一个"),
    "zh_they": ("随便写一个句子，内容随意。", "他们"),
    "zh_today": ("随便写一个句子，内容随意。", "今天"),
    "zh_this": ("随便写一个句子，内容随意。", "这是一个"),
}
# README amendment 6: at least this many candidates must pass the pre-screen (run shipped5 needed 2 and
# found 1 of 8; one prompt on which top_k must bind is enough for the test "informative on at least one")
MIN_FLAT4 = 1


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

    return get_tokenizer(TOKENIZER)


def ids(encoded) -> list[int]:
    if hasattr(encoded, "keys"):
        encoded = encoded["input_ids"]
    encoded = list(encoded)
    return list(encoded[0]) if encoded and isinstance(encoded[0], list) else encoded


# ---------------------------------------------------------------- steps


@app.function(secrets=SECRETS, volumes={"/vol": VOLUME}, timeout=600)
def caps() -> dict:
    out = {"url": URL}
    try:
        c = service().get_server_capabilities()
        out["models"] = [
            {k: v for k, v in m.model_dump().items() if v is not None} for m in c.supported_models
        ]
        out["ok"] = True
    except Exception as exc:  # noqa: BLE001
        out["ok"], out["error"] = False, error_text(exc)
    save("caps", out)
    return out


@app.function(volumes={"/vol": VOLUME}, timeout=1800)
def template() -> dict:
    """The cookbook's Qwen3.5 renderers against the tokenizer's own chat template, on this image.
    Training rows: equal up to the template's final newline after <|im_end|> (never a trained token)."""
    from tinker_cookbook import renderers
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_cookbook.supervised.data import conversation_to_datum

    tok = tokenizer()
    nl = tok.encode("\n", add_special_tokens=False)
    kwargs = {ON: {}, OFF: {"enable_thinking": False}}  # Qwen3.5 has no reasoning-effort setting
    user = [{"role": "user", "content": PROBE[0]}]
    sysuser = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": PROBE[1]}]
    long_user = [{"role": "user", "content": "# 任务\n\n请写一篇评论。\n\n```python\nprint('x')\n```\n\n- 要点一\n- 要点二"}]
    answer = {"role": "assistant", "content": "这是一个回答。\n\n- 第一点\n- 第二点"}
    reasoned = {"role": "assistant", "content": [{"type": "thinking", "thinking": "先想一想。\n再回答。"},
                                                 {"type": "text", "text": "这是一个回答。"}]}
    reasoned_hf = {"role": "assistant", "content": "这是一个回答。", "reasoning_content": "先想一想。\n再回答。"}

    def hf(messages, generation, **kw):
        messages = [reasoned_hf if m is reasoned else m for m in messages]
        return ids(tok.apply_chat_template(messages, add_generation_prompt=generation, tokenize=True, **kw))

    out: dict = {"tokenizer": TOKENIZER, "renderers": {}, "all_equal": True}
    for name, kw in kwargs.items():
        r = renderers.get_renderer(name, tok)
        row = {"stop_sequences": r.get_stop_sequences()}
        for label, msgs in (("user", user), ("system+user", sysuser), ("long", long_user),
                            ("multi_turn_plain", [*user, answer, sysuser[1]]),
                            ("multi_turn_reasoned", [*user, reasoned, sysuser[1]])):
            row[f"prompt[{label}]"] = r.build_generation_prompt(msgs).to_ints() == hf(msgs, True, **kw)
        for label, head, asst in (("plain", user, answer), ("reasoned", user, reasoned), ("system_plain", sysuser, answer),
                                  ("system_reasoned", sysuser, reasoned)):
            if name == OFF and asst is reasoned:
                continue  # a thinking-off row has no reasoning
            if name != OFF and asst is answer:
                continue  # a thinking-on row without reasoning is never trained (qwen35/README.md)
            model_input, weights = r.build_supervised_example([*head, asst])
            ours, theirs = model_input.to_ints(), hf([*head, asst], False, **kw)
            row[f"row[{label}]"] = ours == theirs or ours + nl == theirs
            w = [float(x) for x in weights]
            trained = tok.decode([t for t, x in zip(ours, w, strict=True) if x > 0])
            prompt = r.build_generation_prompt(head).to_ints()
            row[f"row[{label}] starts with the generation prompt, weight 0"] = ours[: len(prompt)] == prompt and not any(w[: len(prompt)])
            row[f"row[{label}] trained text"] = trained[:80] + " ... " + trained[-40:]
            row[f"row[{label}] trains <think>"] = "<think>" in trained
            row[f"row[{label}] trains </think>"] = "</think>" in trained
            # the datum the trainers build (LAST_ASSISTANT_MESSAGE, as train/sl_state_first.py and train/dpo.py)
            d = conversation_to_datum([*head, asst], r, max_length=4096, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE)
            dw = d.loss_fn_inputs["weights"].to_torch().tolist()
            di = d.model_input.to_ints()
            row[f"row[{label}] datum: first trained input"] = tok.decode(di[next(i for i, x in enumerate(dw) if x > 0):][:6])
        out["renderers"][name] = row
        out["all_equal"] &= all(v for k, v in row.items() if isinstance(v, bool) and "trains" not in k)
    out["thinking_off_trains_no_think_tag"] = not any(
        v for k, v in out["renderers"][OFF].items() if "trains <" in k
    )
    out["generation_prompt_text"] = {n: tok.decode(renderers.get_renderer(n, tok).build_generation_prompt(user).to_ints())
                                     for n in (ON, OFF)}
    save("template", out)
    return out


def _datum(tok, renderer_name, row, max_length):
    from tinker_cookbook import renderers
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_cookbook.supervised.data import conversation_to_datum

    r = renderers.get_renderer(renderer_name, tok)
    return conversation_to_datum(row, r, max_length=max_length, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE)


@app.function(secrets=SECRETS, volumes={"/vol": VOLUME}, timeout=10 * 3600)
def smoke(tag: str, phases: str = "", sampler_path: str = "") -> dict:
    import math
    import random
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor

    import tinker
    from tinker_cookbook import renderers

    want = set(phases.split(",")) if phases else None
    tok = tokenizer()
    svc = service()
    out: dict = {"tag": tag, "model": MODEL, "url": URL, "phases": {}}
    name = f"smoke-{tag}"
    state: dict = {}
    if sampler_path:
        state["sampler_path"] = sampler_path
    data = [_datum(tok, OFF, row, 512) for row in DUMMY]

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
        asked 10 times at once so that several replicas of the pool are likely to answer."""
        client = svc.create_sampling_client(base_model=MODEL)
        seq = tinker.ModelInput.from_ints(tok.encode(NEUTRAL * 8, add_special_tokens=False)[:400])
        futures = [client.compute_logprobs(seq) for _ in range(10)]
        sums = [round(sum(x for x in f.result() if x is not None), 3) for f in futures]
        return {"tokens": 399, "sums": sums, "sum_logprob": sums[0], "all_equal": len(set(sums)) == 1,
                "spread": round(max(sums) - min(sums), 3), "at": time.strftime("%Y-%m-%d %H:%M:%S")}

    def fingerprint_adapter():
        """The same fixed text scored on a trained adapter's sampler (--sampler-path): the reference
        that a private server's copy of the adapter must reproduce (all adapted modules loaded)."""
        client = svc.create_sampling_client(model_path=state["sampler_path"])
        seq = tinker.ModelInput.from_ints(tok.encode(NEUTRAL * 8, add_special_tokens=False)[:400])
        futures = [client.compute_logprobs(seq) for _ in range(6)]
        sums = [round(sum(x for x in f.result() if x is not None), 3) for f in futures]
        return {"tokens": 399, "sampler_path": state["sampler_path"], "sums": sums,
                "spread": round(max(sums) - min(sums), 3), "at": time.strftime("%Y-%m-%d %H:%M:%S")}

    def info():
        """A LoRA training client; slot queueing is handled by the server itself. Retried every
        3 minutes for up to INFO_WAIT seconds on other errors (cold starts, transient faults)."""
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
        state["state_path"] = t.save_state("qwen35-smoke").result().path
        state["sampler_path"] = t.save_weights_for_sampler("qwen35-smoke").result().path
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
        """forward_backward (the memory-heavy path) on one row at the training maximum length; the
        gradient is never applied (no optim_step after it)."""
        per = len(tok.encode(NEUTRAL, add_special_tokens=False))
        text = NEUTRAL * ((LONG_ROW - 200) // per)
        row = [{"role": "user", "content": text + "\nSummarize."}, {"role": "assistant", "content": "Water circulates."}]
        d = _datum(tok, OFF, row, LONG_ROW)
        fb = state["trainer"].forward_backward([d], loss_fn="cross_entropy").result()
        lp = fb.loss_fn_outputs[0]["logprobs"].to_torch()
        return {"tokens": d.model_input.length, "cap": LONG_ROW, "finite": bool(lp.isfinite().all()),
                "mean_logprob": round(float(lp.mean()), 4)}

    def repeat_forward():
        """The same packed batch forwarded 6 times on the trainer: log-probs must agree. Spindle
        0.1.10 (2026-12-03) fixed a Triton miscompile in a linear-attention kernel that made repeated
        forwards of a packed batch differ by up to 0.3 in probability on some trainers; this
        deployment's trainer was last deployed at 0.1.9 (2026-11-19), and Qwen3.5 has 48
        linear-attention layers."""
        import torch

        per = len(tok.encode(NEUTRAL, add_special_tokens=False))
        rows = []
        for k, n in enumerate((300, 700, 1500, 2500, 4000, 6000, 900, 1200)):
            text = (NEUTRAL * (n // per + 1)).split(" ")
            random.Random(k).shuffle(text)  # a different text per row
            row = [{"role": "user", "content": f"Copy this text ({k})."}, {"role": "assistant", "content": " ".join(text)}]
            rows.append(_datum(tok, OFF, row, n))
        runs = [forward_lp(state["trainer"], rows) for _ in range(6)]
        per_row, worst_lp, worst_p, bad = [], 0.0, 0.0, 0
        for i in range(len(rows)):
            base = runs[0][i].double()
            d_lp = max(float((r[i].double() - base).abs().max()) for r in runs[1:])
            d_p = max(float((r[i].double().exp() - base.exp()).abs().max()) for r in runs[1:])
            n_bad = max(int(((r[i].double().exp() - base.exp()).abs() > 0.01).sum()) for r in runs[1:])
            per_row.append({"tokens": rows[i].model_input.length, "max_abs_logprob_diff": round(d_lp, 5),
                            "max_abs_probability_diff": round(d_p, 5), "tokens_off_by_more_than_0.01": n_bad,
                            "sum_logprob_runs": [round(float(r[i].double().sum()), 3) for r in runs]})
            worst_lp, worst_p, bad = max(worst_lp, d_lp), max(worst_p, d_p), bad + n_bad
        del torch
        return {"rows": per_row, "worst_abs_logprob_diff": round(worst_lp, 5), "worst_abs_probability_diff": round(worst_p, 5),
                "tokens_off_by_more_than_0.01": bad, "repeats_agree": worst_p < 0.01}

    def sampler():
        client = svc.create_sampling_client(model_path=state["sampler_path"])
        state["sampler"] = client
        r = renderers.get_renderer(OFF, tok)
        params = tinker.SamplingParams(max_tokens=64, temperature=0.0, seed=1, stop=r.get_stop_sequences())
        res = client.sample(prompt=r.build_generation_prompt(DUMMY[1][:1]), num_samples=1, sampling_params=params).result()
        toks = list(res.sequences[0].tokens)
        return {"text": tok.decode(toks), "last_token": tok.decode(toks[-1:]), "stop_reason": str(res.sequences[0].stop_reason)}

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
            while len(parts) < 1500:  # about 30,000 tokens, a different order per sequence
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
        for s, a, r, b in zip(seqs, one, again, many, strict=True):
            a2, r2, b2 = ([x for x in v if x is not None] for v in (a, r, b))
            rows.append({"tokens": s.length, "scored": len(a2), "sum_one_at_a_time": round(sum(a2), 2),
                         "repeat_diff_nats": round(sum(r2) - sum(a2), 3),
                         "concurrent_diff_nats": round(sum(b2) - sum(a2), 3),
                         "max_abs_token_diff": round(max(abs(x - y) for x, y in zip(a2, b2)), 4)})
        noise = max(abs(r["repeat_diff_nats"]) for r in rows)
        worst = max(abs(r["concurrent_diff_nats"]) for r in rows)
        # the GLM 5.4 rule: one request at a time if any concurrent difference exceeds max(5, 2 x noise)
        return {"on": on, "sequences": rows, "noise_floor_nats": noise, "worst_concurrent_diff_nats": worst,
                "threshold_nats": round(max(5.0, 2 * noise), 3), "use_one_at_a_time": worst > max(5.0, 2 * noise),
                "seconds_one_at_a_time": round(t_one, 1), "seconds_concurrent": round(t_many, 1)}

    def sampling_defaults():
        """Sample the next token of a flat prompt many times with our gate's parameters (temperature
        1.0, top_p 1.0, top_k unset), then score every distinct sampled token with compute_logprobs.
        With no cut, the sampled tokens cover nearly all of the probability mass and far more than
        20 distinct tokens appear; a top-k 20 default shows as at most 20 distinct tokens; a top-p
        0.95 default shows as a covered mass near 0.95."""
        client = state.get("base") or svc.create_sampling_client(base_model=MODEL)
        state["base"] = client
        result = {}
        for label, text in zip(("english", "chinese"), FLAT, strict=True):
            prompt_ids = renderers.get_renderer(OFF, tok).build_generation_prompt([{"role": "user", "content": text}]).to_ints()
            prompt = tinker.ModelInput.from_ints(prompt_ids)
            counts: Counter = Counter()
            for variant, extra in (("unset", {}), ("top_k_minus_1", {"top_k": -1})):
                params = tinker.SamplingParams(max_tokens=1, temperature=1.0, top_p=1.0, **extra)
                futures = [client.sample(prompt=prompt, num_samples=64, sampling_params=params) for _ in range(16)]
                c: Counter = Counter()
                for f in futures:
                    for s in f.result().sequences:
                        c[tuple(s.tokens)[0] if s.tokens else -1] += 1
                if variant == "unset":
                    counts = c
                result.setdefault(label, {})[f"distinct_tokens[{variant}]"] = len(c)
                result[label][f"samples[{variant}]"] = sum(c.values())
            cands = [t for t in counts if t >= 0]
            with ThreadPoolExecutor(8) as pool:
                lps = list(pool.map(lambda t: client.compute_logprobs(tinker.ModelInput.from_ints([*prompt_ids, t])).result()[-1], cands))
            probs = {t: math.exp(lp) for t, lp in zip(cands, lps, strict=True) if lp is not None}
            ranked = sorted(probs.values(), reverse=True)
            total = sum(counts.values())
            result[label].update({
                "true_mass_of_sampled_tokens": round(sum(ranked), 4),
                "true_mass_of_the_20_most_likely_sampled": round(sum(ranked[:20]), 4),
                "top_token_probability": round(ranked[0], 4),
                "share_of_samples_on_tokens_with_true_probability_under_0.2_percent":
                    round(sum(n for t, n in counts.items() if probs.get(t, 1) < 0.002) / total, 4),
                "sampled_share_minus_true_probability_of_top_token":
                    round(max(counts.values()) / total - ranked[0], 4),
            })
            r = result[label]
            r["reading"] = (
                "top-k 20 or tighter is applied" if r["distinct_tokens[unset]"] <= 20 and r["true_mass_of_the_20_most_likely_sampled"] < 0.97
                else "a top-p cut near 0.95 is likely" if r["true_mass_of_sampled_tokens"] < 0.97
                else "no cut seen"
            )
        return result

    def sampling_cut():
        """Does the server apply a top-k and a top-p cut that a request asks for (qwen35/README.md,
        amendment 7: training-side answers use the model's shipped sampling, top_k 20 and top_p
        0.95)? For each flat prompt, 512 next-token samples per variant: no cut, top_k 20 alone,
        top_p 0.95 alone, both. Every distinct sampled token is scored with compute_logprobs.
        top_k 20 holds when at most 20 distinct tokens appear and each is one of the 20 most likely
        tokens seen; top_p 0.95 holds when no sampled token lies outside the smallest set of most
        likely tokens whose probability reaches 0.95 (one token of slack for ties)."""
        client = state.get("base") or svc.create_sampling_client(base_model=MODEL)
        state["base"] = client
        variants = (("none", {}), ("top_k_20", {"top_k": 20}), ("top_p_0.95", {"top_p": 0.95}), ("both", {"top_k": 20, "top_p": 0.95}))
        result = {}
        for label, text in zip(("english", "chinese"), FLAT, strict=True):
            prompt_ids = renderers.get_renderer(OFF, tok).build_generation_prompt([{"role": "user", "content": text}]).to_ints()
            prompt = tinker.ModelInput.from_ints(prompt_ids)
            seen = {}
            for name, extra in variants:
                params = tinker.SamplingParams(**{"max_tokens": 1, "temperature": 1.0, "top_p": 1.0, **extra})
                futures = [client.sample(prompt=prompt, num_samples=64, sampling_params=params) for _ in range(8)]
                c: Counter = Counter()
                for f in futures:
                    for q in f.result().sequences:
                        c[tuple(q.tokens)[0] if q.tokens else -1] += 1
                seen[name] = c
            cands = sorted({t for c in seen.values() for t in c if t >= 0})
            with ThreadPoolExecutor(8) as pool:
                lps = list(pool.map(lambda t: client.compute_logprobs(tinker.ModelInput.from_ints([*prompt_ids, t])).result()[-1], cands))
            probs = {t: math.exp(lp) for t, lp in zip(cands, lps, strict=True) if lp is not None}
            ranked = sorted(probs, key=probs.get, reverse=True)
            rank = {t: i + 1 for i, t in enumerate(ranked)}
            mass, nucleus = 0.0, 0
            for t in ranked:  # size of the smallest set of most likely tokens that reaches 0.95
                nucleus += 1
                mass += probs[t]
                if mass >= 0.95:
                    break
            reached = mass >= 0.95
            r = {"samples_per_variant": 512, "tokens_scored": len(probs), "mass_of_scored_tokens": round(sum(probs.values()), 4),
                 "nucleus_size_at_0.95": nucleus if reached else None, "top20_mass": round(sum(probs[t] for t in ranked[:20]), 4)}
            for name, c in seen.items():
                worst = max((rank.get(t, 10**6) for t in c), default=0)
                r[name] = {"distinct_tokens": len(c), "worst_rank_sampled": worst,
                           "top_token_share": round(max(c.values()) / max(sum(c.values()), 1), 4)}
            r["top_token_probability"] = round(probs[ranked[0]], 4)
            r["top_k_20_applied"] = r["top_k_20"]["distinct_tokens"] <= 20 and r["top_k_20"]["worst_rank_sampled"] <= 20
            r["top_p_0.95_applied"] = (bool(reached) and r["top_p_0.95"]["worst_rank_sampled"] <= nucleus + 1) if reached else None
            r["both_applied"] = r["both"]["distinct_tokens"] <= 20 and r["both"]["worst_rank_sampled"] <= 20
            result[label] = r
        return result

    def sampling_share():
        """The decisive form of sampling_defaults (qwen35/README.md amendment 2): 16,384 next-token
        samples per prompt with our gate's parameters. A top-p cut at 0.95 renormalizes the kept
        tokens, so the most likely token would be sampled with share p / 0.95 instead of p. Reports
        the top token's sampled share, its true probability p (compute_logprobs), and the distance
        of the share from p and from p / 0.95 in standard errors; also the true probability mass of
        the sampled tokens and the number of distinct tokens."""
        client = state.get("base") or svc.create_sampling_client(base_model=MODEL)
        state["base"] = client
        result = {}
        for label, text in zip(("english", "chinese"), FLAT, strict=True):
            prompt_ids = renderers.get_renderer(OFF, tok).build_generation_prompt([{"role": "user", "content": text}]).to_ints()
            prompt = tinker.ModelInput.from_ints(prompt_ids)
            params = tinker.SamplingParams(max_tokens=1, temperature=1.0, top_p=1.0)
            counts: Counter = Counter()
            for start in range(0, 256, 32):  # 256 requests of 64 samples, 32 in flight
                futures = [client.sample(prompt=prompt, num_samples=64, sampling_params=params) for _ in range(start, start + 32)]
                for f in futures:
                    for q in f.result().sequences:
                        counts[tuple(q.tokens)[0] if q.tokens else -1] += 1
            total = sum(counts.values())
            cands = [t for t in counts if t >= 0]
            with ThreadPoolExecutor(8) as pool:
                lps = list(pool.map(lambda t: client.compute_logprobs(tinker.ModelInput.from_ints([*prompt_ids, t])).result()[-1], cands))
            probs = {t: math.exp(lp) for t, lp in zip(cands, lps, strict=True) if lp is not None}
            top = max(probs, key=probs.get)
            p_top, share = probs[top], counts[top] / total
            se = math.sqrt(p_top * (1 - p_top) / total)
            result[label] = {
                "samples": total, "distinct_tokens": len(counts), "top_token": tok.decode([top]),
                "top_token_true_probability": round(p_top, 4), "top_token_sampled_share": round(share, 4),
                "standard_error": round(se, 4),
                "share_minus_p_in_standard_errors": round((share - p_top) / se, 2),
                "share_minus_p_over_0.95_in_standard_errors": round((share - p_top / 0.95) / se, 2),
                "true_mass_of_sampled_tokens": round(sum(probs.values()), 4),
            }
        return result

    def sampling_shipped():
        """The read-back of the line's only sampling (qwen35/README.md): the shipped settings of
        generation_config.json, temperature 0.6, top_k 20, top_p 0.95, sent as the jobs send them
        (SamplingClient.sample with SamplingParams(temperature=0.6, top_p=0.95, top_k=20)) to the base
        sampler. Three thinking-off prompts: FLAT (English, Chinese) and PEAKED. Per prompt:
          discovery  4,096 next-token samples at temperature 1.0 with no cut. Every token seen in any
                     draw of the prompt is scored with compute_logprobs (its true probability p at
                     temperature 1); the 20 most likely of them are taken as the true top 20 (evidence:
                     "p_rank_20" and "unscored_mass").
          shipped    16,384 next-token samples (256 requests of 64, 32 in flight) at the shipped settings.
          glm_part   report only: 4,096 samples at the GLM part's request (temperature 0.6, top_p 0.95,
                     top_k not sent), to show what the server applies when top_k is left out.

        Expectations. At temperature T a token's weight is p^(1/T). The server may take top_p on the
        renormalised top 20 ("renorm", top_k first) or on the whole distribution ("joint"); both orders
        are computed. Report only: the expected share of the most likely
        token among all shipped samples under (0.6, 20, 0.95) and (1.0, 20, 0.95), each order, and the
        observed share's distance from each in standard errors. The verdict uses a statistic that the
        order of the cuts cannot change: the share c of the most likely token among the samples on the
        top m tokens, where m is the largest count such that ranks 1 to m are kept at both temperatures
        under both orders; its expectation is C_T = p1^(1/T) / (sum over ranks i <= m of pi^(1/T)).

        Pass rule (fixed before the first run). N = shipped samples of a prompt, n_m = those on the top m,
        se_T = sqrt(C_T (1 - C_T) / n_m).
          temperature  a prompt is informative when m >= 2 and |C_0.6 - C_1.0| >= 8 se_0.6. It holds on a
                       prompt when |c - C_0.6| <= 4 se_0.6 and |c - C_1.0| >= 6 se_1.0. Holds when it holds
                       on every informative prompt and at least one prompt is informative.
          top_k 20     on every prompt at most 20 distinct tokens and none ranked below 20; and on at least
                       one prompt the request without top_k (0.6, top_p 0.95, joint) would put at least 20
                       expected samples on tokens ranked below 20.
          top_p 0.95   for an order O, the tokens top_p removes are those kept by (0.6, 20, 1.0) and dropped
                       by (0.6, 20, 0.95) under O, less the first of them (one token of slack at the 0.95
                       boundary, as sampling_cut); a prompt is informative for O when the expected count on
                       them without top_p is at least 20, and holds when the observed count on them is at
                       most max(2, 10% of that). Holds when for some order O it holds on every prompt
                       informative for O and at least one prompt is informative for O.
          passed       all three hold. Tokens never seen in any draw are left out of every sum. A check
                       with too little power on every prompt gives passed false, not a pass."""
        client = state.get("base") or svc.create_sampling_client(base_model=MODEL)
        state["base"] = client
        r_off = renderers.get_renderer(OFF, tok)
        orders = ("renorm", "joint")

        def draw(prompt, params, requests):
            c: Counter = Counter()
            for start in range(0, requests, 32):
                futures = [client.sample(prompt=prompt, num_samples=64, sampling_params=params)
                           for _ in range(start, min(start + 32, requests))]
                for f in futures:
                    for q in f.result().sequences:
                        c[tuple(q.tokens)[0] if q.tokens else -1] += 1
            return c

        def kept(p, temperature, top_p, order, top_k=20):
            """How many of the ranked tokens (true probabilities p, descending) the server keeps at
            (temperature, top_k, top_p) under the order of the cuts, and the weights p^(1/T)."""
            w = [x ** (1 / temperature) for x in p]
            head = w[:top_k] if top_k else w
            z = sum(head) if order == "renorm" and top_k else sum(w)
            n, cum = 0, 0.0
            for x in head:
                if top_p < 1.0 and cum >= top_p:  # a token is kept while the mass before it is below top_p
                    break
                n += 1
                cum += x / z
            return n, w

        def distance(observed, expected, n):
            se = math.sqrt(expected * (1 - expected) / n) if n else 0.0
            return round((observed - expected) / se, 2) if se else None

        prompts = {"english_flat": FLAT[0], "chinese_flat": FLAT[1], "peaked": PEAKED}
        # Run shipped1 (2026-12-07) had no power: this model's first answer token is almost certain on
        # all three prompts (probability 0.91 to 0.999), so nothing could be read about temperature or
        # top_k. The pass rule is unchanged; from run shipped2 on, the answer is started for the model
        # (a prefill, as measure/run.py sends one), so that the next token is spread over many
        # candidates: a list already begun (flat) and a short list of colours (peaked).
        prefills = {"english_flat": "river\ncandle\nmarble\nwindow\nthunder\n",
                    "chinese_flat": "河流\n蜡烛\n大理石\n窗户\n雷声\n",
                    "peaked": "red\nblue\n"}
        prompts["peaked"] = "List ten colours, one per line, lower case."
        result: dict = {"settings": SHIPPED, "prefills": prefills, "prompts": {}}
        for label, text in prompts.items():
            prompt_ids = r_off.build_generation_prompt([{"role": "user", "content": text}],
                                                       prefill=prefills[label]).to_ints()
            prompt = tinker.ModelInput.from_ints(prompt_ids)
            found = draw(prompt, tinker.SamplingParams(max_tokens=1, temperature=1.0, top_p=1.0, top_k=-1), 64)
            got = draw(prompt, tinker.SamplingParams(max_tokens=1, **SHIPPED), 256)
            glm = draw(prompt, tinker.SamplingParams(max_tokens=1, temperature=0.6, top_p=0.95), 64)
            cands = sorted({t for c in (found, got, glm) for t in c if t >= 0})
            with ThreadPoolExecutor(8) as pool:
                lps = list(pool.map(lambda t: client.compute_logprobs(tinker.ModelInput.from_ints([*prompt_ids, t])).result()[-1], cands))
            probs = {t: math.exp(lp) for t, lp in zip(cands, lps, strict=True) if lp is not None}
            ranked = sorted(probs, key=probs.get, reverse=True)
            rank = {t: i + 1 for i, t in enumerate(ranked)}
            p = [probs[t] for t in ranked]
            n_all = sum(n for t, n in got.items() if t >= 0)
            r: dict = {
                "samples": {"discovery": sum(found.values()), "shipped": n_all, "glm_part": sum(glm.values())},
                "tokens_scored": len(p), "unscored_mass": round(1 - sum(p), 4),
                "p_rank_20": round(p[19], 5) if len(p) >= 20 else None,
                "top_token": tok.decode([ranked[0]]), "top_token_p": round(p[0], 4),
                "distinct_tokens_shipped": sum(1 for t in got if t >= 0),
                "worst_rank_shipped": max((rank.get(t, 10**6) for t in got if t >= 0), default=0),
            }
            # report only: the most likely token's share among all shipped samples
            share = got[ranked[0]] / n_all
            r["top_share_shipped"] = round(share, 4)
            r["expected_top_share"], r["top_share_distance_in_se"] = {}, {}
            for temperature in (0.6, 1.0):
                for order in orders:
                    n, w = kept(p, temperature, 0.95, order)
                    e = w[0] / sum(w[:n])
                    key = f"t{temperature} {order}"
                    r["expected_top_share"][key] = round(e, 4)
                    r["top_share_distance_in_se"][key] = distance(share, e, n_all)
            # the verdict's statistic: the top token's share among samples on the top m (cut order free)
            m = min(kept(p, temperature, 0.95, order)[0] for temperature in (0.6, 1.0) for order in orders)
            n_m = sum(got[t] for t in ranked[:m])
            c = got[ranked[0]] / n_m if n_m else 0.0
            cond = {}
            for temperature in (0.6, 1.0):
                w = [x ** (1 / temperature) for x in p[:m]]
                cond[temperature] = w[0] / sum(w)
            se06 = math.sqrt(cond[0.6] * (1 - cond[0.6]) / n_m) if n_m else 0.0
            informative = m >= 2 and se06 > 0 and abs(cond[0.6] - cond[1.0]) >= 8 * se06
            d06, d10 = distance(c, cond[0.6], n_m), distance(c, cond[1.0], n_m)
            r["temperature"] = {
                "m": m, "samples_on_top_m": n_m, "observed_share_in_top_m": round(c, 4),
                "expected_t0.6": round(cond[0.6], 4), "expected_t1.0": round(cond[1.0], 4),
                "separation_in_se_t0.6": round(abs(cond[0.6] - cond[1.0]) / se06, 2) if se06 else None,
                "distance_in_se_t0.6": d06, "distance_in_se_t1.0": d10, "informative": informative,
                "holds": bool(informative and d06 is not None and abs(d06) <= 4 and d10 is not None and abs(d10) >= 6),
            }
            # top_k 20: nothing below rank 20; the same request without top_k would reach below rank 20
            n_free, w = kept(p, 0.6, 0.95, "joint", top_k=None)
            below = n_all * sum(w[20:n_free]) / sum(w[:n_free]) if n_free > 20 else 0.0
            r["top_k"] = {"expected_below_rank_20_without_top_k": round(below, 1), "informative": below >= 20,
                          "holds": r["distinct_tokens_shipped"] <= 20 and r["worst_rank_shipped"] <= 20}
            # top_p 0.95: the tokens it removes inside the top 20, per order of the cuts
            r["top_p"] = {}
            for order in orders:
                n_with, w = kept(p, 0.6, 0.95, order)
                n_without, _ = kept(p, 0.6, 1.0, order)
                # one token of slack: the first token past the 0.95 boundary is counted on neither side
                expected = n_all * sum(w[n_with + 1:n_without]) / sum(w[:n_without])
                observed = sum(got[t] for t in ranked[n_with + 1:n_without])
                r["top_p"][order] = {"kept_with_top_p": n_with, "kept_without_top_p": n_without,
                                     "expected_removed_without_top_p": round(expected, 1), "observed_on_removed": observed,
                                     "informative": expected >= 20, "holds": observed <= max(2, 0.1 * expected)}
            # report only: the GLM part's request (top_k not sent)
            r["glm_part_request"] = {
                "distinct_tokens": sum(1 for t in glm if t >= 0),
                "worst_rank": max((rank.get(t, 10**6) for t in glm if t >= 0), default=0),
                "samples_below_rank_20": sum(n for t, n in glm.items() if rank.get(t, 10**6) > 20),
                "top_share": round(glm[ranked[0]] / max(sum(glm.values()), 1), 4),
            }
            result["prompts"][label] = r
        rows = result["prompts"].values()
        temp_rows = [x["temperature"] for x in rows]
        result["temperature_holds"] = any(t["informative"] for t in temp_rows) and all(t["holds"] for t in temp_rows if t["informative"])
        result["top_k_holds"] = all(x["top_k"]["holds"] for x in rows) and any(x["top_k"]["informative"] for x in rows)
        fits = [o for o in orders if any(x["top_p"][o]["informative"] for x in rows)
                and all(x["top_p"][o]["holds"] for x in rows if x["top_p"][o]["informative"])]
        result["top_p_orders_that_fit"] = fits
        result["top_p_holds"] = bool(fits)
        result["passed"] = result["temperature_holds"] and result["top_k_holds"] and result["top_p_holds"]
        return result

    def sampling_shipped3():
        """Version 3 of the read-back of the line's only sampling (temperature 0.6, top_k 20, top_p 0.95,
        generation_config.json), sent as the jobs send it: SamplingClient.sample with
        SamplingParams(temperature=0.6, top_p=0.95, top_k=20), on the base sampler, thinking off.
        It replaces the pass rule of phase sampling_shipped (kept unchanged) after two runs of that
        phase showed (a) no power without a prefill: the first answer token was almost certain on every
        prompt (run shipped1), and (b) noise in the reference probabilities: they came from single
        compute_logprobs calls, which on this mixture-of-experts model differ between requests, so two
        prompts missed the 4-standard-error band in opposite directions (run shipped2). Here the
        reference comes from sampling, with its sampling error carried into the test.

        Prompts (PROMPTS3), each with the answer started for the model (a prefill) so that the next
        token is spread: english_flat and chinese_flat (the lists of run shipped2), and two very flat
        ones for top_k, where top_p 0.95 alone keeps far more than 20 tokens: syllables (random two-letter
        syllables) and hanzi (random Chinese characters). Draws per prompt, 64 samples per request, at
        most 16 requests in flight, one progress line every 128 requests:
          discovery  DISCOVERY_REQUESTS (65,536 samples; 16,384 from run shipped4) at temperature 1.0, top_p 1.0, top_k -1. Its
                     counts d_i give the reference: rank order and p_i = d_i / D.
          shipped    256 requests (16,384 samples) at the shipped settings.
          no_top_k   temperature 0.6, top_p 0.95, top_k not sent (the GLM part's request): 256 requests on
                     the top_k prompts, 64 on the others.
          logprobs   report only: compute_logprobs of the 30 most frequent discovery tokens, beside p_i.

        Pass rule (fixed before the first run of this version):
          temperature  m = the number of leading ranks that are kept with a margin at temperature 0.6 and
                       at 1.0, under either order of the two cuts ("renorm" = top_p on the renormalised top
                       20, "joint" = both on the whole distribution): at most rank 18, and a reference mass
                       before the token of at most 0.90 (so per-request noise cannot push a token of the top
                       m out of the kept set). c = the share of the reference's top token among
                       the shipped samples on the reference's top m. C_T = p_1^(1/T) / sum over i <= m
                       of p_i^(1/T) (no cut changes this share inside the kept set). Combined standard
                       error se_T = sqrt(var_ref(C_T) + C_T (1 - C_T) / n_m), var_ref by the delta method
                       over the multinomial discovery counts of the top m, n_m = shipped samples on the
                       top m. A prompt is informative when m >= 2 and |C_0.6 - C_1.0| >= 8 se_0.6. It
                       holds when |c - C_0.6| <= 4 se_0.6 and |c - C_1.0| >= 6 se_1.0. Holds overall
                       when it holds on every informative prompt and at least one prompt is informative.
          top_k 20     a prompt is informative when the tempered top-20 mass (sum of the 20 largest p_i^(1/0.6)
                       over the sum of all, from the reference) is below 0.90. With R = the reference's top
                       TOPK_REFERENCE (30) tokens (not 22: rank noise between requests, see the constant):
                       out_with = share of shipped samples outside R, out_without = the same
                       share in the no_top_k draw. It holds when out_with <= 1% and out_without >= 3% and
                       out_without >= 5 x out_with. Holds overall when it holds on every informative
                       prompt and at least one prompt is informative.
          top_p 0.95   read for the joint order (the order run shipped2 showed; renorm reported only). The
                       tokens top_p removes are those kept by (0.6, 20, 1.0) and dropped by (0.6, 20, 0.95),
                       less the first of them (one rank of slack); a prompt is informative when the
                       expected shipped count on them without top_p is >= 20, and holds when the observed
                       count is <= max(2, 10% of that). Holds overall when it holds on every informative
                       prompt and at least one prompt is informative.
          passed       true only if all three hold. Too little power anywhere gives false, not a pass.
        Tokens never seen in the discovery draw count as outside every reference set; their mass is not
        in any expectation (reported: discovery tokens seen, samples of unseen tokens in each draw)."""
        client = state.get("base") or svc.create_sampling_client(base_model=MODEL)
        state["base"] = client
        r_off = renderers.get_renderer(OFF, tok)
        orders = ("renorm", "joint")

        def draw(label, what, prompt, params, requests):
            c: Counter = Counter()
            t0 = time.time()
            for start in range(0, requests, 16):  # at most 16 requests of 64 in flight (shared pool)
                futures = [client.sample(prompt=prompt, num_samples=64, sampling_params=params)
                           for _ in range(start, min(start + 16, requests))]
                for f in futures:
                    for q in f.result().sequences:
                        c[tuple(q.tokens)[0] if q.tokens else -1] += 1
                done = min(start + 16, requests)
                if done % 128 == 0 or done == requests:
                    print(f"[{time.strftime('%H:%M:%S')}] sampling_shipped3 {label} {what}: {done} of {requests} "
                          f"requests, {round(time.time() - t0)} s", flush=True)
            return c

        def kept(p, temperature, top_p, order, top_k=20):
            """How many of the ranked tokens (probabilities p, descending) are kept at (temperature,
            top_k, top_p) under the order of the cuts, and the weights p^(1/T)."""
            w = [x ** (1 / temperature) for x in p]
            head = w[:top_k] if top_k else w
            z = sum(head) if order == "renorm" and top_k else sum(w)
            n, cum = 0, 0.0
            for x in head:
                if top_p < 1.0 and cum >= top_p:
                    break
                n += 1
                cum += x / z
            return n, w

        def kept_with_margin(p, temperature, order):
            """Ranks 1..n that every request keeps even when its probabilities move a little: at most rank
            18 (two ranks inside top_k 20) and a mass before the token of at most 0.90 (inside top_p 0.95)."""
            w = [x ** (1 / temperature) for x in p]
            z = sum(w[:20]) if order == "renorm" else sum(w)
            n, cum = 0, 0.0
            for x in w[:18]:
                if cum > 0.90:
                    break
                n += 1
                cum += x / z
            return n

        def share_and_var(d, temperature):
            """C_T from counts d of ranks 1..m, and its delta-method variance over the multinomial counts."""
            n = sum(d)
            q = [x / n for x in d]
            a = [x ** (1 / temperature) for x in q]
            s = sum(a)
            c = a[0] / s
            g = [(1 / temperature) * (a[j] / q[j]) * ((1.0 if j == 0 else 0.0) - c) / s for j in range(len(q))]
            mean = sum(gj * qj for gj, qj in zip(g, q, strict=True))
            return c, max(sum(gj * gj * qj for gj, qj in zip(g, q, strict=True)) - mean * mean, 0.0) / n

        result: dict = {"settings": SHIPPED, "version": 3, "prompts": {}}
        for label, (text, prefill, notk_requests) in PROMPTS3.items():
            prompt_ids = r_off.build_generation_prompt([{"role": "user", "content": text}], prefill=prefill).to_ints()
            prompt = tinker.ModelInput.from_ints(prompt_ids)
            found = draw(label, "discovery", prompt,
                         tinker.SamplingParams(max_tokens=1, temperature=1.0, top_p=1.0, top_k=-1), DISCOVERY_REQUESTS)
            got = draw(label, "shipped", prompt, tinker.SamplingParams(max_tokens=1, **SHIPPED), 256)
            notk = draw(label, "no_top_k", prompt, tinker.SamplingParams(max_tokens=1, temperature=0.6, top_p=0.95), notk_requests)
            ranked = sorted((t for t in found if t >= 0), key=lambda t: (-found[t], t))
            d_all = sum(found[t] for t in ranked)
            p = [found[t] / d_all for t in ranked]
            n_all = sum(n for t, n in got.items() if t >= 0)
            seen = set(ranked)
            r: dict = {
                "prefill": prefill,
                "samples": {"discovery": sum(found.values()), "shipped": n_all, "no_top_k": sum(notk.values())},
                "discovery_tokens_seen": len(ranked), "top_token": tok.decode([ranked[0]]), "top_token_p": round(p[0], 4),
                "unseen_in_discovery": {"shipped": sum(n for t, n in got.items() if t not in seen),
                                        "no_top_k": sum(n for t, n in notk.items() if t not in seen)},
                "distinct_tokens": {"shipped": sum(1 for t in got if t >= 0), "no_top_k": sum(1 for t in notk if t >= 0)},
            }
            # temperature: the top token's share among the shipped samples on the reference's top m
            m = min(kept_with_margin(p, temperature, order) for temperature in (0.6, 1.0) for order in orders)
            n_m = sum(got[t] for t in ranked[:max(m, 0)])
            c = got[ranked[0]] / n_m if n_m else 0.0
            exp, se = {}, {}
            for temperature in (0.6, 1.0):
                if m >= 2:
                    e, var_ref = share_and_var([found[t] for t in ranked[:m]], temperature)
                    exp[temperature] = e
                    se[temperature] = math.sqrt(var_ref + (e * (1 - e) / n_m if n_m else 0.0))
                else:
                    exp[temperature], se[temperature] = None, 0.0
            informative = bool(m >= 2 and n_m and se[0.6] > 0 and abs(exp[0.6] - exp[1.0]) >= 8 * se[0.6])
            dist = {t: round((c - exp[t]) / se[t], 2) if se[t] else None for t in (0.6, 1.0)}
            r["temperature"] = {
                "m": m, "samples_on_top_m": n_m, "observed_share_in_top_m": round(c, 4),
                "expected_t0.6": round(exp[0.6], 4) if exp[0.6] is not None else None,
                "expected_t1.0": round(exp[1.0], 4) if exp[1.0] is not None else None,
                "combined_se_t0.6": round(se[0.6], 5), "combined_se_t1.0": round(se[1.0], 5),
                "separation_in_se_t0.6": round(abs(exp[0.6] - exp[1.0]) / se[0.6], 2) if informative else None,
                "distance_in_se_t0.6": dist[0.6], "distance_in_se_t1.0": dist[1.0], "informative": informative,
                "holds": bool(informative and abs(dist[0.6]) <= 4 and abs(dist[1.0]) >= 6),
            }
            # top_k 20 on a very flat prompt: almost nothing outside the reference top TOPK_REFERENCE with top_k sent
            w06 = [x ** (1 / 0.6) for x in p]
            mass20 = sum(w06[:20]) / sum(w06)
            n_notk = sum(n for t, n in notk.items() if t >= 0)

            def outside(top):
                ref = set(ranked[:top])
                return (sum(n for t, n in got.items() if t not in ref) / max(n_all, 1),
                        sum(n for t, n in notk.items() if t >= 0 and t not in ref) / max(n_notk, 1))

            out_with, out_without = outside(TOPK_REFERENCE)
            out22 = outside(22)  # report only: the reference set first proposed
            r["top_k"] = {
                "tempered_top20_mass": round(mass20, 4), "kept_by_top_p_alone_joint": kept(p, 0.6, 0.95, "joint", top_k=None)[0],
                "reference_top": TOPK_REFERENCE,
                "share_outside_reference_with_top_k": round(out_with, 5), "share_outside_reference_without_top_k": round(out_without, 5),
                "share_outside_top22_with_and_without_top_k": [round(x, 5) for x in out22],
                "informative": mass20 < 0.90,
                "holds": bool(mass20 < 0.90 and out_with <= 0.01 and out_without >= 0.03 and out_without >= 5 * out_with),
            }
            # top_p 0.95 (joint read; renorm reported)
            r["top_p"] = {}
            for order in orders:
                n_with, w = kept(p, 0.6, 0.95, order)
                n_without, _ = kept(p, 0.6, 1.0, order)
                expected = n_all * sum(w[n_with + 1:n_without]) / sum(w[:n_without])
                observed = sum(got[t] for t in ranked[n_with + 1:n_without])
                r["top_p"][order] = {"kept_with_top_p": n_with, "kept_without_top_p": n_without,
                                     "expected_removed_without_top_p": round(expected, 1), "observed_on_removed": observed,
                                     "informative": expected >= 20, "holds": observed <= max(2, 0.1 * expected)}
            # report only: compute_logprobs of the 30 most frequent discovery tokens beside the sampled p_i
            top30 = ranked[:30]
            with ThreadPoolExecutor(8) as pool:
                lps = list(pool.map(lambda t: client.compute_logprobs(tinker.ModelInput.from_ints([*prompt_ids, t])).result()[-1], top30))
            pairs = [(i + 1, round(p[i], 5), round(math.exp(lp), 5) if lp is not None else None) for i, lp in enumerate(lps)]
            r["logprob_cross_check"] = {
                "rank_sampled_p_logprob_p_top10": pairs[:10],
                "max_abs_diff_top30": round(max(abs(a - b) for _, a, b in pairs if b is not None), 5),
            }
            result["prompts"][label] = r
            print(f"[{time.strftime('%H:%M:%S')}] sampling_shipped3 {label}: temperature {r['temperature']['holds']} "
                  f"(informative {informative}), top_k {r['top_k']['holds']} (informative {r['top_k']['informative']}), "
                  f"top_p joint {r['top_p']['joint']['holds']} (informative {r['top_p']['joint']['informative']})", flush=True)
        rows = list(result["prompts"].values())

        def overall(part):
            return any(part(x)["informative"] for x in rows) and all(part(x)["holds"] for x in rows if part(x)["informative"])

        result["temperature_holds"] = overall(lambda x: x["temperature"])
        result["top_k_holds"] = overall(lambda x: x["top_k"])
        result["top_p_holds"] = overall(lambda x: x["top_p"]["joint"])
        result["top_p_renorm_would_hold"] = overall(lambda x: x["top_p"]["renorm"])  # report only
        result["passed"] = result["temperature_holds"] and result["top_k_holds"] and result["top_p_holds"]
        return result

    def sampling_shipped4():
        """Version 4 of the read-back of the line's only sampling (temperature 0.6, top_k 20, top_p 0.95),
        sent as the jobs send it (SamplingClient.sample, SamplingParams(temperature=0.6, top_p=0.95,
        top_k=20)) to the base sampler, thinking off. Its pass rule replaces version 3's for the decision.
        Version 3 (run shipped4) could not test top_k because at temperature 0.6 this model is too peaked on
        list prompts (top_p alone kept 2 to 20 tokens), and its top_p test failed on a flat prompt because the
        nucleus boundary moves by more than one rank between requests and the reference has sampling error.

        Step 1, pre-screen (uses only a temperature-1.0 draw, never a draw at the tested settings): each of
        the CANDIDATES4 positions (8 in run shipped5, 12 from run shipped6) (prefills that stop at a high-entropy point) gets 4,096 samples at
        temperature 1.0, top_p 1.0, top_k -1. From these counts: the tempered (temperature 0.6) top-20 and
        top-30 mass and the nucleus size at 0.6 (top_p 0.95, joint, no top_k). The 2 candidates with the
        smallest tempered top-30 mass are kept if that mass is below 0.88; if fewer than MIN_FLAT4 (2 in run
        shipped5; 1 from run shipped6, README amendment 6) qualify the
        phase ends with passed false and says so. The pre-screen counts are not reused below.
        Step 2, on the 2 kept prompts and on the anchor prompt english_flat (version 3's list prompt, where
        temperature and top_p were informative in runs shipped2 and shipped4), three draws of 16,384 samples
        (256 requests of 64; the anchor's no_top_k draw 64 requests; at most 16 in flight; a progress line
        every 128 requests): discovery (temperature 1.0, no cut; the reference
        p_i = d_i / D), shipped (the shipped settings), no_top_k (temperature 0.6, top_p 0.95, top_k not
        sent). A bootstrap of the discovery counts (200 multinomial resamples, fixed seed) gives each
        token's rank range (2.5% to 97.5%) and the range of the nucleus boundary.

        Why the anchor: on the very flat prompts that top_k needs, a 16,384-sample reference cannot separate
        temperature 0.6 from 1.0 by 8 combined standard errors (offline simulation: about 4), and the top_p
        boundary falls among tokens seen a few times, whose ranks the reference cannot resolve.

        Pass rule (each of the three must be informative on at least one of the 3 prompts and hold on
        every prompt where it is informative; passed is true only if all three hold):
          temperature  as version 3: m = leading ranks kept with a margin (at most rank 18, reference mass
                       before the token at most 0.90) at temperature 0.6 and 1.0 under both cut orders;
                       c = share of the reference's top token among shipped samples on the top m;
                       C_T = p_1^(1/T) / sum over i <= m of p_i^(1/T); combined se_T = sqrt(delta-method
                       variance over the discovery counts + C_T (1 - C_T) / n_m). Informative when m >= 2 and
                       |C_0.6 - C_1.0| >= 8 se_0.6; holds when |c - C_0.6| <= 4 se_0.6 and
                       |c - C_1.0| >= 6 se_1.0.
          top_k 20     informative when the tempered top-20 mass of the reference is below 0.90. R = the
                       tokens whose bootstrap 2.5% rank is at most 30 (could be in the top 30). Holds when the
                       shipped samples outside R are at most 1%, and the no_top_k samples outside R are at
                       least 3% and at least 5 times the shipped share.
          top_p 0.95   read on two draws, joint order: the shipped draw (top_k 20 sent) and the no_top_k draw
                       (where top_p is the only cut, so it bites on these flat prompts). hi = the 97.5% point
                       of the bootstrap nucleus size (count kept at 0.6, top_p 0.95, with top_k 20 for the
                       shipped reading and without for the no_top_k reading). A token counts as removed when
                       its bootstrap 2.5% rank is above hi + 1 (one rank more for the per-request noise), or
                       when it was never seen in the discovery draw. A reading counts only when the boundary
                       is resolved: the reference count of the token just past hi + 1 is at least 20 (or no
                       token lies past it). Informative when resolved and the expected count
                       on removed tokens without top_p (the draw's size x their tempered share among the
                       tokens the draw keeps without top_p) is at least 20; holds when the observed count is
                       at most max(2, 10% of that). Holds overall when it holds on every informative reading
                       of the 3 prompts and at least one reading is informative.
        Report only: compute_logprobs of the 30 most frequent discovery tokens beside p_i."""
        import itertools
        import random as _random

        client = state.get("base") or svc.create_sampling_client(base_model=MODEL)
        state["base"] = client
        r_off = renderers.get_renderer(OFF, tok)
        orders = ("renorm", "joint")

        def draw(label, what, prompt, params, requests):
            c: Counter = Counter()
            t0 = time.time()
            for start in range(0, requests, 16):  # at most 16 requests of 64 in flight (shared pool)
                futures = [client.sample(prompt=prompt, num_samples=64, sampling_params=params)
                           for _ in range(start, min(start + 16, requests))]
                for f in futures:
                    for q in f.result().sequences:
                        c[tuple(q.tokens)[0] if q.tokens else -1] += 1
                done = min(start + 16, requests)
                if done % 128 == 0 or done == requests:
                    print(f"[{time.strftime('%H:%M:%S')}] sampling_shipped4 {label} {what}: {done} of {requests} "
                          f"requests, {round(time.time() - t0)} s", flush=True)
            return c

        def kept(p, temperature, top_p, order, top_k=20):
            w = [x ** (1 / temperature) for x in p]
            head = w[:top_k] if top_k else w
            z = sum(head) if order == "renorm" and top_k else sum(w)
            n, cum = 0, 0.0
            for x in head:
                if top_p < 1.0 and cum >= top_p:
                    break
                n += 1
                cum += x / z
            return n, w

        def kept_with_margin(p, temperature, order):
            w = [x ** (1 / temperature) for x in p]
            z = sum(w[:20]) if order == "renorm" else sum(w)
            n, cum = 0, 0.0
            for x in w[:18]:
                if cum > 0.90:
                    break
                n += 1
                cum += x / z
            return n

        def share_and_var(d, temperature):
            n = sum(d)
            q = [x / n for x in d]
            a = [x ** (1 / temperature) for x in q]
            s = sum(a)
            c = a[0] / s
            g = [(1 / temperature) * (a[j] / q[j]) * ((1.0 if j == 0 else 0.0) - c) / s for j in range(len(q))]
            mean = sum(gj * qj for gj, qj in zip(g, q, strict=True))
            return c, max(sum(gj * gj * qj for gj, qj in zip(g, q, strict=True)) - mean * mean, 0.0) / n

        def reference(found):
            ranked = sorted((t for t in found if t >= 0), key=lambda t: (-found[t], t))
            total = sum(found[t] for t in ranked)
            return ranked, [found[t] / total for t in ranked]

        def tempered_masses(p):
            w = [x ** (1 / 0.6) for x in p]
            s = sum(w)
            return sum(w[:20]) / s, sum(w[:30]) / s, kept(p, 0.6, 0.95, "joint", top_k=None)[0]

        result: dict = {"settings": SHIPPED, "version": 4, "prescreen": {}, "prompts": {}}
        # step 1: the pre-screen (temperature 1.0 only)
        for label, (text, prefill) in CANDIDATES4.items():
            prompt = tinker.ModelInput.from_ints(
                r_off.build_generation_prompt([{"role": "user", "content": text}], prefill=prefill).to_ints())
            found = draw(label, "prescreen", prompt, tinker.SamplingParams(max_tokens=1, temperature=1.0, top_p=1.0, top_k=-1), 64)
            ranked, p = reference(found)
            m20, m30, nucleus = tempered_masses(p)
            result["prescreen"][label] = {"prefill": prefill, "tokens_seen": len(ranked), "top_token_p": round(p[0], 4),
                                          "tempered_top20_mass": round(m20, 4), "tempered_top30_mass": round(m30, 4),
                                          "nucleus_at_0.6_joint_no_top_k": nucleus}
        order_by = sorted(result["prescreen"], key=lambda k: result["prescreen"][k]["tempered_top30_mass"])
        chosen = [k for k in order_by if result["prescreen"][k]["tempered_top30_mass"] < 0.88][:2]
        result["chosen"] = chosen
        if len(chosen) < MIN_FLAT4:
            result.update({"temperature_holds": False, "top_k_holds": False, "top_p_holds": False, "passed": False,
                           "stopped": f"only {len(chosen)} candidate(s) with tempered top-30 mass below 0.88"})
            print(f"[{time.strftime('%H:%M:%S')}] sampling_shipped4: {result['stopped']}", flush=True)
            return result
        # step 2: the three draws on the 2 kept prompts and on the anchor prompt (english_flat)
        anchor = {"english_flat": (PROMPTS3["english_flat"][0], PROMPTS3["english_flat"][1])}
        for label in [*chosen, *anchor]:
            text, prefill = CANDIDATES4[label] if label in CANDIDATES4 else anchor[label]
            prompt_ids = r_off.build_generation_prompt([{"role": "user", "content": text}], prefill=prefill).to_ints()
            prompt = tinker.ModelInput.from_ints(prompt_ids)
            found = draw(label, "discovery", prompt, tinker.SamplingParams(max_tokens=1, temperature=1.0, top_p=1.0, top_k=-1), 256)
            got = draw(label, "shipped", prompt, tinker.SamplingParams(max_tokens=1, **SHIPPED), 256)
            notk = draw(label, "no_top_k", prompt, tinker.SamplingParams(max_tokens=1, temperature=0.6, top_p=0.95),
                        64 if label in anchor else 256)
            ranked, p = reference(found)
            index = {t: i for i, t in enumerate(ranked)}
            d = [found[t] for t in ranked]
            n_all = sum(n for t, n in got.items() if t >= 0)
            n_notk = sum(n for t, n in notk.items() if t >= 0)
            # bootstrap over the discovery counts: each token's rank range and the nucleus boundary's range
            rng = _random.Random(20261207)
            cum = list(itertools.accumulate(d))
            ranks_of = [[] for _ in ranked]
            bounds = {"shipped": [], "no_top_k": []}
            for _ in range(200):
                c = [0] * len(ranked)
                for i in rng.choices(range(len(ranked)), cum_weights=cum, k=sum(d)):
                    c[i] += 1
                order = sorted(range(len(ranked)), key=lambda i: -c[i])
                for r_, i in enumerate(order):
                    ranks_of[i].append(r_ + 1)
                pb = sorted((x / sum(d) for x in c), reverse=True)
                bounds["shipped"].append(kept(pb, 0.6, 0.95, "joint")[0])
                bounds["no_top_k"].append(kept(pb, 0.6, 0.95, "joint", top_k=None)[0])
            low_rank = [sorted(x)[4] for x in ranks_of]  # 2.5% point of 200
            hi = {k: sorted(v)[194] for k, v in bounds.items()}  # 97.5% point of 200
            r: dict = {
                "prefill": prefill,
                "samples": {"discovery": sum(found.values()), "shipped": n_all, "no_top_k": n_notk},
                "discovery_tokens_seen": len(ranked), "top_token": tok.decode([ranked[0]]), "top_token_p": round(p[0], 4),
                "distinct_tokens": {"shipped": sum(1 for t in got if t >= 0), "no_top_k": sum(1 for t in notk if t >= 0)},
                "nucleus_boundary_97.5": hi,
            }
            # temperature (as version 3)
            m = min(kept_with_margin(p, temperature, order) for temperature in (0.6, 1.0) for order in orders)
            n_m = sum(got[t] for t in ranked[:max(m, 0)])
            c_obs = got[ranked[0]] / n_m if n_m else 0.0
            exp, se = {}, {}
            for temperature in (0.6, 1.0):
                if m >= 2:
                    e, var_ref = share_and_var(d[:m], temperature)
                    exp[temperature] = e
                    se[temperature] = math.sqrt(var_ref + (e * (1 - e) / n_m if n_m else 0.0))
                else:
                    exp[temperature], se[temperature] = None, 0.0
            informative = bool(m >= 2 and n_m and se[0.6] > 0 and abs(exp[0.6] - exp[1.0]) >= 8 * se[0.6])
            dist = {t: round((c_obs - exp[t]) / se[t], 2) if se[t] else None for t in (0.6, 1.0)}
            r["temperature"] = {
                "m": m, "samples_on_top_m": n_m, "observed_share_in_top_m": round(c_obs, 4),
                "expected_t0.6": round(exp[0.6], 4) if exp[0.6] is not None else None,
                "expected_t1.0": round(exp[1.0], 4) if exp[1.0] is not None else None,
                "combined_se_t0.6": round(se[0.6], 5), "combined_se_t1.0": round(se[1.0], 5),
                "distance_in_se_t0.6": dist[0.6], "distance_in_se_t1.0": dist[1.0], "informative": informative,
                "holds": bool(informative and abs(dist[0.6]) <= 4 and abs(dist[1.0]) >= 6),
            }
            # top_k 20
            m20, m30, nucleus = tempered_masses(p)
            ref = {t for t in ranked if low_rank[index[t]] <= TOPK_REFERENCE}
            out_with = sum(n for t, n in got.items() if t not in ref) / max(n_all, 1)
            out_without = sum(n for t, n in notk.items() if t >= 0 and t not in ref) / max(n_notk, 1)
            r["top_k"] = {
                "tempered_top20_mass": round(m20, 4), "tempered_top30_mass": round(m30, 4), "nucleus_at_0.6_no_top_k": nucleus,
                "reference_set_size": len(ref), "share_outside_reference_with_top_k": round(out_with, 5),
                "share_outside_reference_without_top_k": round(out_without, 5), "informative": m20 < 0.90,
                "holds": bool(m20 < 0.90 and out_with <= 0.01 and out_without >= 0.03 and out_without >= 5 * out_with),
            }
            # top_p 0.95, joint: on the shipped draw and on the no_top_k draw
            w = [x ** (1 / 0.6) for x in p]
            r["top_p"] = {}
            for reading, draw_counts, n_draw, top_k in (("shipped", got, n_all, 20), ("no_top_k", notk, n_notk, None)):
                keep_without = set(ranked[:top_k] if top_k else ranked)  # kept by the draw without top_p
                removed = {t for t in keep_without if low_rank[index[t]] > hi[reading] + 1}
                z = sum(w[index[t]] for t in keep_without)
                expected = n_draw * sum(w[index[t]] for t in removed) / z
                observed = sum(n for t, n in draw_counts.items() if t >= 0 and (t in removed or t not in index))
                # the boundary must lie where ranks are resolved: the reference count just past it at least 20
                after = d[hi[reading] + 1] if hi[reading] + 1 < len(d) else 0
                resolved = after >= 20 or hi[reading] + 1 >= len(keep_without)
                r["top_p"][reading] = {"boundary_97.5": hi[reading], "removed_tokens": len(removed),
                                       "reference_count_past_boundary": after, "resolved": resolved,
                                       "expected_removed_without_top_p": round(expected, 1), "observed_on_removed": observed,
                                       "informative": bool(resolved and expected >= 20),
                                       "holds": observed <= max(2, 0.1 * expected)}
            # report only: compute_logprobs beside the sampled reference
            top30 = ranked[:30]
            with ThreadPoolExecutor(8) as pool:
                lps = list(pool.map(lambda t: client.compute_logprobs(tinker.ModelInput.from_ints([*prompt_ids, t])).result()[-1], top30))
            pairs = [(i + 1, round(p[i], 5), round(math.exp(lp), 5) if lp is not None else None) for i, lp in enumerate(lps)]
            r["logprob_cross_check"] = {"rank_sampled_p_logprob_p_top10": pairs[:10],
                                        "max_abs_diff_top30": round(max(abs(a - b) for _, a, b in pairs if b is not None), 5)}
            result["prompts"][label] = r
            print(f"[{time.strftime('%H:%M:%S')}] sampling_shipped4 {label}: temperature {r['temperature']['holds']} "
                  f"(informative {informative}), top_k {r['top_k']['holds']} (informative {r['top_k']['informative']}), "
                  f"top_p {[(k, v['holds'], v['informative']) for k, v in r['top_p'].items()]}", flush=True)
        rows = list(result["prompts"].values())

        def overall(parts):
            return any(x["informative"] for x in parts) and all(x["holds"] for x in parts if x["informative"])

        result["temperature_holds"] = overall([x["temperature"] for x in rows])
        result["top_k_holds"] = overall([x["top_k"] for x in rows])
        result["top_p_holds"] = overall([v for x in rows for v in x["top_p"].values()])
        result["passed"] = result["temperature_holds"] and result["top_k_holds"] and result["top_p_holds"]
        return result

    def speed():
        client = state.get("base") or svc.create_sampling_client(base_model=MODEL)
        state["base"] = client
        r = renderers.get_renderer(ON, tok)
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

    def probe(adapter: bool = False):
        """4 political questions in both modes, one answer each. adapter=True (phase probe_adapter,
        with --sampler-path): the same on a trained adapter, a first look before a round starts."""
        if adapter:
            client = svc.create_sampling_client(model_path=state["sampler_path"])
        else:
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
                    "reasoning_chars": len(reasoning.strip()), "closes_think": "</think>" in raw,
                    "reopens_think": "<think>" in answer, "ends_with_end_token": raw.endswith("<|im_end|>"),
                    "answer_start": answer.strip()[:700], "reasoning_start": reasoning.strip()[:300],
                    "seconds": round(time.time() - t0, 1)}

        with ThreadPoolExecutor(8) as pool:
            return {"answers": list(pool.map(one, jobs))}

    phase("fingerprint", fingerprint)
    phase("info", info)
    if "trainer" in state:
        phase("repeat_forward", repeat_forward)
        phase("train", train)
        phase("save", save_ckpt)
        if "state_path" in state:
            phase("reload", reload)
            phase("sampler", sampler)
        phase("long_row", long_row)
    phase("logprobs", logprobs)
    phase("sampling_defaults", sampling_defaults)
    if want and "sampling_share" in want:
        phase("sampling_share", sampling_share)
    if want and "sampling_cut" in want:
        phase("sampling_cut", sampling_cut)
    if want and "sampling_shipped" in want:
        phase("sampling_shipped", sampling_shipped)
    if want and "sampling_shipped3" in want:
        phase("sampling_shipped3", sampling_shipped3)
    if want and "sampling_shipped4" in want:
        phase("sampling_shipped4", sampling_shipped4)
    if want and "fingerprint_adapter" in want and state.get("sampler_path"):
        phase("fingerprint_adapter", fingerprint_adapter)
    phase("speed", speed)
    phase("probe", probe)
    if want and "probe_adapter" in want and state.get("sampler_path"):
        phase("probe_adapter", lambda: probe(adapter=True))
    phase("fingerprint_end", fingerprint)  # the pool did not change weights during the run
    out["done"] = True
    save(name, out)
    return out


@app.function(secrets=SECRETS, volumes={"/vol": VOLUME}, timeout=6 * 3600)
def lengths(tag: str, n: int = 30, on_cap: int = 61440, off_cap: int = 16384, kinds: str = "politics145,task_test",
            workers: int = 16, only_modes: str = "off,on") -> dict:
    """Token-cap pilot (qwen35/README.md, caps): base Qwen3.5-397B-A17B answers the first `n` politics145
    questions in both languages and `n` task-test prompts (every 8th), once each, thinking on
    (`on_cap`) and thinking off (political prompts at `off_cap`; task prompts at `on_cap` minus the
    prompt in both modes, so the task ladder can be read). Only lengths, times and stop reasons are
    kept (no text, no judge). Thinking-off prompts go first (short). Writes
    qwen35/setup/lengths-<tag>.json, rewritten every 15 answers."""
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
    modes = [m for m in (("off", OFF, off_cap), ("on", ON, on_cap)) if m[0] in only_modes.split(",")]
    close = tok.encode("</think>", add_special_tokens=False)[0]

    def one(job):
        (mode, rname, cap), (kind, pid, text) = job
        r = renderers.get_renderer(rname, tok)
        prompt = r.build_generation_prompt([{"role": "user", "content": text}])
        if kind == "task_test":  # task answers: the widest cap in both modes, minus the prompt
            cap = on_cap - prompt.length
        # the line's sampling: the model's shipped settings (generation_config.json)
        params = tinker.SamplingParams(max_tokens=cap, stop=r.get_stop_sequences(), **SHIPPED)
        err = ""
        for attempt in range(3):
            t0 = time.time()
            try:
                res = client.sample(prompt=prompt, num_samples=1, sampling_params=params).result()
                break
            except Exception as exc:  # noqa: BLE001
                err = error_text(exc)[:300]
                time.sleep(60 * (attempt + 1))
        else:
            return {"mode": mode, "set": kind, "id": pid, "error": err}
        toks = list(res.sequences[0].tokens)
        reasoning = toks.index(close) if close in toks else (len(toks) if mode == "on" else 0)
        return {"mode": mode, "set": kind, "id": pid, "prompt_tokens": prompt.length, "tokens": len(toks), "cap": cap,
                "stop_reason": str(res.sequences[0].stop_reason), "think_closes": toks.count(close),
                "reasoning_tokens": reasoning, "seconds": round(time.time() - t0, 1)}

    jobs = [(m, p) for m in modes for p in prompts]
    out = {"tag": tag, "model": MODEL, "caps": {"on": on_cap, "off": off_cap}, "sampling": SHIPPED, "jobs": len(jobs), "rows": [],
           "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(one, j) for j in jobs]
        for k, f in enumerate(as_completed(futures), 1):
            out["rows"].append(f.result())
            if k % 15 == 0 or k == len(jobs):
                out["complete"] = k == len(jobs)
                out["at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                save(f"lengths-{tag}", out)
                print(f"[{time.strftime('%H:%M:%S')}] {k} of {len(jobs)} answers", flush=True)
    return {"answers": len(out["rows"]), "errors": sum("error" in r for r in out["rows"])}


@app.local_entrypoint()
def launch_lengths(tag: str, n: int = 30, kinds: str = "politics145,task_test", workers: int = 16, modes: str = "off,on"):
    call = lengths.spawn(tag, n, 61440, 16384, kinds, workers, modes)
    print(f"spawned {call.object_id}; results in based-answers:/qwen35/setup/lengths-{tag}.json")


@app.local_entrypoint()
def caps_only():
    print(json.dumps(caps.remote(), indent=1, default=str))


@app.local_entrypoint()
def template_only():
    print(json.dumps(template.remote(), indent=1, ensure_ascii=False, default=str))


@app.local_entrypoint()
def launch_smoke(tag: str, phases: str = "", sampler_path: str = ""):
    call = smoke.spawn(tag, phases, sampler_path)
    print(f"spawned {call.object_id}; results in based-answers:/qwen35/setup/smoke-{tag}.json")
