"""Which K2.6 sampler setting makes SGLang's log-probabilities wrong under concurrent long requests (main
session's request of 2026-11-29, Anthony approved: "Yes, test it"). Runs on our own SGLang copy, never on
Spindle: the image is Spindle's production SGLang fork (sglang-v0.5.23-c4182b2, kimi_k26/fork_image.py, as
Ben's campaign server ben_campaign/kimi26_serving.py), the weights are the unmodified base K2.6 checkpoint
read from Spindle's model-assets volume (read only), on one container of 4 B300s.

Baseline settings ("spindle") are Spindle's prod-kimi-k26-lora-32k (local checkout of Spindle main
f573b70: kimi_k26_lora_32k.py over deepseek_v31_lora_32k.py) as Ben's server uses them, without Ben's
overrides: context 32,768, max_running_requests 128, max_queued_requests 32, tokenizer not initialized
(token ids in and out), LoRA enabled with no adapter loaded (base K2.6 first). Chunked prefill and the KV
cache type are SGLang's defaults (the resolved values are read from the server's log).

For each variant (one setting changed at a time) the server is restarted, then for round 7's DPO batches 0
and 10 (train/export_sglang_test_inputs_k26.py) each sequence is scored alone twice, then all 16 at once
several times (--together-runs, default 6: on Spindle the fault was intermittent), with the native /generate
(input_ids, return_logprob, logprob_start_len 0, max_new_tokens 1). A concurrent score counts as hit when it
is at least 50 nats, and at least 3 times the largest alone-repeat difference, below the first alone score.
Sums are over the trainer's weighted tokens. With the baseline, a generation check follows: 16 long
thinking-on answers generated at once with return_logprob, then each re-scored alone. If the baseline does
not reproduce the error, the baseline is rerun with the round 4 adapter (based-answers:/adapters/k26-v3-r4,
unmerged, as Spindle serves it) and every later variant then keeps the adapter; if that does not reproduce
either, nothing else runs. Spend guard: variants stop starting after --budget-hours (default 3.0) and the
function times out at 3.75 hours. Results and full server logs go to based-answers:/kimi-k26/v3/diag/sglang-test/.

    MODAL_PROFILE=modal-labs modal run --detach -e bok kimi_k26/sglang_logprob_test.py \
        [--variants spindle,chunked4096,kvbf16,triton,noradix] [--generation/--no-generation]
"""

import json
import sys
from pathlib import Path

import modal

APP = "anthony-k26-logprob-test"  # new app; the campaign apps are untouched
ENV = "bok"
CHECKPOINT = "/spindle-assets/moonshotai/Kimi-K2.6"
LOCAL = "/local-checkpoint"
PORT = 30000
OUT = "/vol/kimi-k26/v3/diag/sglang-test"
# Environment Spindle's sampler image and deployment add (as ben_campaign/kimi26_serving.py).
SAMPLER_ENV = {
    "SGLANG_ENABLE_LORA_CSGMV_SPLIT_K": "1",
    "SGLANG_RETURN_ORIGINAL_LOGPROB": "1",
    "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1",
    "SGLANG_DISABLE_CUDNN_CHECK": "1",
}
BASE_SETTINGS = {
    "context_length": 32768,
    "disable_shared_experts_fusion": True,
    "enable_lora": True,
    "enable_metrics": True,
    "enable_multimodal": False,
    "ep_size": 4,
    "lora_strict_loading": True,
    "lora_target_modules": ["q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
    "max_loaded_loras": 4,
    "max_lora_rank": 32,
    "max_loras_per_batch": 2,
    "max_queued_requests": 32,
    "max_running_requests": 128,
    "mem_fraction_static": 0.9,
    "model_loader_extra_config": {"num_threads": 2},
    "moe_runner_backend": "marlin",
    "quantization": "compressed-tensors",
    "skip_tokenizer_init": True,
    "tp_size": 4,
    "trust_remote_code": True,
    "weight_loader_disable_mmap": True,
}
VARIANTS = {
    "spindle": {},
    "chunked4096": {"chunked_prefill_size": 4096},
    "kvbf16": {"kv_cache_dtype": "bf16"},  # "bfloat16" is rejected by the trtllm_mla backend; auto resolves to bf16
    "triton": {"moe_runner_backend": "triton"},
    "noradix": {"disable_radix_cache": True},
}
LAUNCH = (
    "import json, sys\n"
    "from sglang.launch_server import run_server\n"
    "from sglang.srt.server_args import ServerArgs\n"
    f"run_server(ServerArgs(model_path={LOCAL!r}, host='127.0.0.1', port={PORT}, **json.loads(sys.argv[1])))\n"
)
HIT = -50.0  # a concurrent score at least this many nats below the first alone score ...
SPREAD_FACTOR = 3.0  # ... and at least this many times the largest alone-repeat difference
ADAPTER = "k26-v3-r4"
ADAPTER_SOURCE = "/vol/adapters/k26-v3-r4"
ADAPTER_LOCAL = "/local-adapter-r4"

if modal.is_local():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from fork_image import build_base_image, verify_overlay

    verify_overlay()
    image = build_base_image().env(SAMPLER_ENV)
else:
    image = None

app = modal.App(APP)
spindle_assets = modal.Volume.from_name("spindle-model-assets", environment_name="spindle").read_only()
answers = modal.Volume.from_name("based-answers", environment_name=ENV)


def stage_checkpoint():
    import shutil
    import time
    from concurrent.futures import ThreadPoolExecutor

    start = time.time()
    source = Path(CHECKPOINT)
    files = [p for p in source.rglob("*") if p.is_file() and ".cache" not in p.parts]

    def copy(path):
        target = Path(LOCAL) / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        return path.stat().st_size

    with ThreadPoolExecutor(48) as pool:
        total = sum(pool.map(copy, files))
    Path(ADAPTER_LOCAL).mkdir(exist_ok=True)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copyfile(Path(ADAPTER_SOURCE) / name, Path(ADAPTER_LOCAL) / name)
    print(f"staged {len(files)} files, {total / 2**30:.1f} GiB, and the round 4 adapter in "
          f"{time.time() - start:.0f}s", flush=True)


def start_server(settings: dict, log_path: str, deadline_s: int):
    import subprocess
    import time
    import urllib.request

    log = open(log_path, "w")
    proc = subprocess.Popen([sys.executable, "-c", LAUNCH, json.dumps(settings)], stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.time() + deadline_s
    while True:
        if proc.poll() is not None:
            return proc, False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                if r.status == 200:
                    return proc, True
        except OSError:
            pass
        if time.time() > deadline:
            return proc, False
        time.sleep(5)


def stop_server(proc):
    import os
    import signal
    import subprocess
    import time

    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=120)
    except Exception:  # noqa: BLE001
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:  # noqa: BLE001
            pass
    for _ in range(60):  # wait for the GPUs to be free
        used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.split()
        if used and max(int(x) for x in used) < 2000:
            break
        time.sleep(5)


def resolved_args(log_path: str) -> dict:
    import re

    text = Path(log_path).read_text(errors="replace")
    found = {}
    for key in ("chunked_prefill_size", "kv_cache_dtype", "moe_runner_backend", "disable_radix_cache",
                "max_running_requests", "context_length", "attention_backend", "max_prefill_tokens",
                "cuda_graph_max_bs", "schedule_policy", "max_total_tokens"):
        m = re.search(rf"\b{key}=([^,)]+)", text)
        if m:
            found[key] = m.group(1)
    return found


LORA = {"name": None}  # set to the adapter name when the adapter is in use


async def post(session, payload: dict) -> dict:
    import asyncio

    import aiohttp

    if LORA["name"]:
        payload = {**payload, "lora_path": LORA["name"]}
    for attempt in range(3):  # a dropped connection is retried; a server error is not
        try:
            async with session.post(f"http://127.0.0.1:{PORT}/generate", json=payload) as reply:
                body = await reply.text()
                status = reply.status
            break
        except (aiohttp.ServerDisconnectedError, aiohttp.ClientConnectionError):
            if attempt == 2:
                raise
            await asyncio.sleep(5)
    if status != 200:
        raise RuntimeError(f"/generate returned {status}: {body[:500]}")
    data = json.loads(body)
    if "meta_info" not in data:
        raise RuntimeError(f"/generate reply without meta_info: {body[:500]}")
    return data


async def score(session, seq: dict) -> dict:
    payload = {"input_ids": seq["ids"], "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
               "return_logprob": True, "logprob_start_len": 0}
    data = await post(session, payload)
    entries = data["meta_info"]["input_token_logprobs"]
    if len(entries) != len(seq["ids"]):
        raise RuntimeError(f"{len(entries)} input log-probabilities for {len(seq['ids'])} tokens")
    ids = [e[1] for e in entries]
    lps = [e[0] for e in entries][1:]  # log-probability of the token at position i + 1
    assert len(lps) == len(seq["weights"]), (len(lps), len(seq["weights"]))
    return {"ids_match": ids == seq["ids"], "logprobs": lps,
            "sum": sum(w * lp for w, lp in zip(seq["weights"], lps))}


def run_scoring(batches: dict, together_runs: int) -> dict:
    import asyncio

    import aiohttp

    async def main():
        timeout = aiohttp.ClientTimeout(total=None, sock_read=7200)
        connector = aiohttp.TCPConnector(force_close=True, limit=0)  # no keep-alive reuse
        async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
            await score(session, batches["0"][0])  # warm-up
            result = {}
            for b, seqs in batches.items():
                runs = {}
                for r in (1, 2):
                    runs[f"alone_{r}"] = [await score(session, s) for s in seqs]
                for r in range(1, together_runs + 1):
                    runs[f"together_{r}"] = await asyncio.gather(*[score(session, s) for s in seqs])
                result[b] = runs
            return result

    return asyncio.run(main())


def smoke_test(seq: dict) -> dict:
    """One short sequence scored twice: full-length log-probabilities, ids echoed, the second call not
    shortened by the prefix cache."""
    import asyncio

    import aiohttp

    async def main():
        connector = aiohttp.TCPConnector(force_close=True, limit=0)
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600), connector=connector) as session:
            first = await score(session, seq)
            second = await score(session, seq)
        return {"tokens": len(seq["ids"]), "ids_match": first["ids_match"] and second["ids_match"],
                "second_full_length": len(second["logprobs"]) == len(seq["ids"]) - 1,
                "sum_1": round(first["sum"], 4), "sum_2": round(second["sum"], 4)}

    return asyncio.run(main())


def summarize(batches: dict, scored: dict) -> dict:
    out = {"batches": {}, "ids_match": True}
    spread = 0.0
    for b, runs in scored.items():
        for k in range(len(batches[b])):
            spread = max(spread, abs(runs["alone_2"][k]["sum"] - runs["alone_1"][k]["sum"]))
    threshold = min(HIT, -SPREAD_FACTOR * spread)
    hits, runs_hit, runs_total, most_negative = 0, 0, 0, 0.0
    for b, runs in scored.items():
        rows = []
        for k, seq in enumerate(batches[b]):
            base = runs["alone_1"][k]["sum"]
            row = {"pair": seq["pair"], "side": seq["side"], "tokens": len(seq["ids"]), "alone_1_sum": round(base, 3)}
            for name, run in runs.items():
                out["ids_match"] &= run[k]["ids_match"]
                if name != "alone_1":
                    row[f"{name}_minus_alone_1"] = round(run[k]["sum"] - base, 3)
            rows.append(row)
        for name in runs:
            if name.startswith("together"):
                runs_total += 1
                devs = [run["sum"] - runs["alone_1"][k]["sum"] for k, run in enumerate(runs[name])]
                most_negative = min(most_negative, *devs)
                n = sum(d <= threshold for d in devs)
                hits += n
                runs_hit += n > 0
        out["batches"][b] = rows
    out.update({"alone_repeat_spread": round(spread, 3), "hit_threshold": round(threshold, 3),
                "most_negative_together": round(most_negative, 3), "hit_sequences": hits,
                "concurrent_runs_hit": runs_hit, "concurrent_runs": runs_total, "reproduced": hits > 0})
    return out


def generation_check() -> dict:
    import asyncio

    import aiohttp

    inputs = json.loads(Path(f"{OUT}/inputs.json").read_text())
    prompts = inputs["generation_prompts"]

    async def main():
        timeout = aiohttp.ClientTimeout(total=None, sock_read=7200)
        connector = aiohttp.TCPConnector(force_close=True, limit=0)
        async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
            async def gen(p):
                payload = {"input_ids": p["ids"], "return_logprob": True, "logprob_start_len": len(p["ids"]),
                           "sampling_params": {"max_new_tokens": 16384, "temperature": 1.0,  # the task cap
                                               "top_p": 1.0}}
                data = await post(session, payload)
                out = data["meta_info"]["output_token_logprobs"]
                return {"ids": [e[1] for e in out], "logprobs": [e[0] for e in out]}

            generated = await asyncio.gather(*[gen(p) for p in prompts])
            rows = []
            for p, g in zip(prompts, generated):
                full = p["ids"] + g["ids"]
                seq = {"ids": full, "weights": [0.0] * (len(p["ids"]) - 1) + [1.0] * len(g["ids"])}
                alone = await score(session, seq)
                again = alone["logprobs"][len(p["ids"]) - 1:]
                diffs = [x - y for x, y in zip(g["logprobs"], again)]
                rows.append({"pair": p["pair"], "prompt_tokens": len(p["ids"]), "generated_tokens": len(g["ids"]),
                             "generation_sum": round(sum(g["logprobs"]), 3), "alone_sum": round(sum(again), 3),
                             "generation_minus_alone": round(sum(diffs), 3),
                             "max_token_abs_diff": round(max((abs(d) for d in diffs), default=0.0), 4),
                             "ids_match": alone["ids_match"]})
            return rows

    return asyncio.run(main())


@app.function(image=image, gpu="B300:4", cpu=32, memory=1024 * 1024, ephemeral_disk=650 * 1024,
              timeout=int(3.75 * 3600), volumes={"/spindle-assets": spindle_assets, "/vol": answers})
def run(variants: str, generation: bool, together_runs: int, budget_hours: float, fallback: bool, tag: str) -> dict:
    import shutil
    import time
    import traceback

    began = time.time()
    stage_checkpoint()
    inputs = json.loads(Path(f"{OUT}/inputs.json").read_text())
    batches = inputs["batches"]
    report = {"app": APP, "base_settings": BASE_SETTINGS, "together_runs": together_runs, "tag": tag, "variants": {}}
    Path(OUT).mkdir(parents=True, exist_ok=True)
    queue = variants.split(",")
    first_startup = None
    smoke_done = False
    while queue:
        name = queue.pop(0)
        if time.time() - began > budget_hours * 3600:
            report["variants"][name] = {"skipped": f"budget of {budget_hours} h reached"}
            print(f"{name}: skipped, budget reached", flush=True)
            continue
        base_name = name.removesuffix("+r4")
        settings = {**BASE_SETTINGS, **VARIANTS[base_name]}
        if name.endswith("+r4"):
            settings["lora_paths"] = [{"lora_name": ADAPTER, "lora_path": ADAPTER_LOCAL, "pinned": True}]
            LORA["name"] = ADAPTER
        else:
            LORA["name"] = None
        log_path = f"/tmp/server-{name}.log"
        deadline = 3300 if first_startup is None else min(3300, max(900, 2 * first_startup))
        entry = {"settings_changed": VARIANTS[base_name], "adapter": LORA["name"]}
        proc = None
        try:
            t0 = time.time()
            proc, ready = start_server(settings, log_path, deadline)
            entry["startup_s"] = round(time.time() - t0)
            if not ready:
                entry["error"] = f"server did not start within {deadline}s"
                print(f"{name}: server did not start", flush=True)
            else:
                first_startup = first_startup or entry["startup_s"]
                entry["resolved"] = resolved_args(log_path)
                print(f"{name}: ready in {entry['startup_s']}s; {entry['resolved']}", flush=True)
                if not smoke_done:
                    entry["smoke"] = smoke_test(batches["0"][0])
                    print(f"{name}: smoke test {entry['smoke']}", flush=True)
                    if not (entry["smoke"]["ids_match"] and entry["smoke"]["second_full_length"]):
                        raise RuntimeError(f"smoke test failed: {entry['smoke']}")
                    smoke_done = True
                scored = run_scoring(batches, together_runs)
                entry["summary"] = sm = summarize(batches, scored)
                print(f"{name}: alone spread {sm['alone_repeat_spread']}, threshold {sm['hit_threshold']}, most "
                      f"negative together {sm['most_negative_together']}, hit sequences {sm['hit_sequences']} in "
                      f"{sm['concurrent_runs_hit']} of {sm['concurrent_runs']} concurrent runs, ids match {sm['ids_match']}",
                      flush=True)
                Path(f"{OUT}/{tag}{name}-tokens.json").write_text(json.dumps(
                    {b: {rn: [[round(x, 5) for x in r["logprobs"]] for r in rs] for rn, rs in runs.items()}
                     for b, runs in scored.items()}))
                if base_name == "spindle" and generation and sm["reproduced"] and time.time() - began < budget_hours * 3600:
                    entry["generation"] = generation_check()
                    for g in entry["generation"]:
                        print(f"generation {g['pair'][:36]}: {g['generated_tokens']} tokens, generation minus alone "
                              f"{g['generation_minus_alone']:+.1f}", flush=True)
        except Exception as error:  # noqa: BLE001 - recorded; the next variant still runs
            entry["error"] = f"{type(error).__name__}: {error}"
            entry["traceback"] = traceback.format_exc()[-3000:]
            print(f"{name}: error {entry['error']}", flush=True)
        finally:
            if proc is not None:
                stop_server(proc)
            if Path(log_path).exists():
                shutil.copyfile(log_path, f"{OUT}/{tag}server-{name}.log")
            report["variants"][name] = entry
            report["elapsed_s"] = round(time.time() - began)
            Path(f"{OUT}/{tag}report.json").write_text(json.dumps(report, indent=1))
            answers.commit()
        if "smoke" in entry and not smoke_done:
            break  # the scoring call itself does not work; nothing else can run
        if fallback and base_name == "spindle" and not entry.get("summary", {}).get("reproduced"):
            if not name.endswith("+r4"):
                print("base K2.6 did not reproduce the error; rerunning the baseline with the round 4 adapter", flush=True)
                queue = ["spindle+r4"] + [v + "+r4" for v in queue]
            else:
                print("the baseline with the adapter did not reproduce the error either; stopping", flush=True)
                queue = []
    return report


@app.local_entrypoint()
def main(variants: str = "spindle,chunked4096,kvbf16,triton,noradix", generation: bool = True,
         together_runs: int = 6, budget_hours: float = 3.0, fallback: bool = True, tag: str = ""):
    report = run.remote(variants, generation, together_runs, budget_hours, fallback, tag)
    for name, entry in report["variants"].items():
        s = entry.get("summary", {})
        print(name, entry.get("error") or entry.get("skipped") or f"reproduced {s.get('reproduced')}: "
              f"{s.get('hit_sequences')} hit sequences in {s.get('concurrent_runs_hit')} of {s.get('concurrent_runs')} "
              f"concurrent runs; most negative {s.get('most_negative_together')}; alone spread {s.get('alone_repeat_spread')}")
