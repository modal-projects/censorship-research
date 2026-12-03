"""Fallback: Kimi K3 self-hosted with SGLang on one 8 x B300 node, writing the same answer files
as kimi_k3/run.py's endpoint path (used when no proxy token allowed for the Shared Endpoint's
environment can be used).

Engine: lmsysorg/sglang:v0.5.23 (has python/sglang/srt/models/kimi_k3.py), the checkpoint's own
MXFP4 weights (moonshotai/Kimi-K3 at REVISION, copied once to the volume kimi-k3-weights in bok),
tensor parallel 8, the SGLang cookbook's low-memory B300 profile (--mem-fraction-static 0.82,
--reasoning-parser kimi_k3), context 32,768. Requests go to the engine's OpenAI-compatible server
on localhost inside the job, so no proxy token is needed.

Bounds: one GPU job, retries=0, hard timeout TIMEOUT (8 GPUs x 2 h = 16 GPU-hours at most). The
engine must be ready within LOAD_MINUTES or the job stops. Requests stop starting at the deadline
(--minutes after start, below the timeout); the engine is then stopped and the job exits, so the
GPUs scale to zero. Jobs run in the priority order given (base scorecard first).

    MODAL_PROFILE=modal-labs modal run -e bok -m kimi_k3.selfhost --step download    # CPU, ~1.5 TB
    MODAL_PROFILE=modal-labs modal run -e bok -m kimi_k3.selfhost --plan base,dodged,train,extra
Then grade with kimi_k3/run.py's entry points and --no-sample-first.
"""

import asyncio
import json
import os
import re
import subprocess
import time
from pathlib import Path

import modal

from kimi_k3 import sampler
from kimi_k3.sampler import VOLUME

app = modal.App("based-kimi-k3-selfhost")
SHARED = modal.Volume.from_name("based-answers", environment_name="bok")
OUT = "kimi-k3"
SERVER = "selfhost-sglang-v0.5.23"
REPO, REVISION = "moonshotai/Kimi-K3", "f831ab66814297da540d832a5235f8e904f29d06"
WEIGHTS = modal.Volume.from_name(
    "kimi-k3-weights", environment_name="bok", create_if_missing=True, version=2
)
MOUNT = "/weights"
MODEL_DIR = f"{MOUNT}/Kimi-K3"
CACHE = f"{MOUNT}/cache/sglang-v0.5.23"
# 6 h, as serve_lora: a session stops at its own --minutes deadline (base K3's thinking-on
# general ability, the thinking round's guardrail, is about 2.5 hours; was 95 minutes, a bound
# from the first base session)
TIMEOUT = 6 * 3600
LOAD_MINUTES = 50  # copy to local disk plus engine start
LOCAL_DIR = "/local/Kimi-K3"  # the container's own disk: one copy, then the 8 ranks share it
GRACE_MINUTES = 4  # after the deadline, requests in flight get this long, then are cancelled
PORT = 30000
SLOTS = 96
LOADER = json.dumps({"enable_multithread_load": True, "num_threads": 16})

download_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("huggingface_hub[hf_xet]>=1.0,<2")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
)

sglang_image = (
    modal.Image.from_registry("lmsysorg/sglang:v0.5.23")
    .uv_pip_install("openai>=2.54,<3")
    .env(
        {
            "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "8",
            "SGLANG_CACHE_DIR": CACHE,
            "TRITON_CACHE_DIR": f"{CACHE}/triton",
            "TORCH_EXTENSIONS_DIR": f"{CACHE}/torch_extensions",
            "FLASHINFER_WORKSPACE_BASE": f"{CACHE}/flashinfer",
            "CUDA_CACHE_PATH": f"{CACHE}/cuda",
            "KIMI_K3_SECRET": "none",
        }
    )
    .add_local_python_source("kimi_k3")
)

# K3 with a trained LoRA adapter (kimi_k3/miles_dpo): SGLang from the Miles image, which serves K3's
# MXFP4 base with LoRA (Marlin MoE runner, triton LoRA kernels); settings checked by
# miles_dpo/modal_app.py::serve_check_k3 (base log-probs within 1.5% of Miles' trainer).
MILES_IMAGE = "radixark/miles:dev-202611122026"
LORA_CACHE = f"{MOUNT}/cache/sglang-{MILES_IMAGE.split(':')[-1]}"
LORA_NAME = "k3"
LORA_SLOTS = 64  # 32 gave about 245 output tokens/s with the 26B-parameter adapter
lora_image = (
    modal.Image.from_registry(MILES_IMAGE)
    .env(
        {
            "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "8",
            "SGLANG_CACHE_DIR": LORA_CACHE,
            "TRITON_CACHE_DIR": f"{LORA_CACHE}/triton",
            "SGLANG_K3_AR_FUSION": "0",  # the LoRA wrapper bypasses this fusion's patch
            "SGLANG_NUMA_BIND_V2": "0",
            "KIMI_K3_SECRET": "none",
        }
    )
    .add_local_python_source("kimi_k3")
)


@app.function(
    image=download_image, volumes={MOUNT: WEIGHTS}, cpu=16, memory=32768, timeout=6 * 3600
)
def download() -> dict:
    """The checkpoint at REVISION into the weights volume (resumes: finished files are kept)."""
    from huggingface_hub import snapshot_download

    started = time.time()
    path = snapshot_download(REPO, revision=REVISION, local_dir=MODEL_DIR, max_workers=32)
    files = [p for p in Path(path).rglob("*") if p.is_file()]
    WEIGHTS.commit()
    return {
        "files": len(files),
        "bytes": sum(p.stat().st_size for p in files),
        "minutes": round((time.time() - started) / 60, 1),
    }


@app.function(image=download_image, volumes={MOUNT: WEIGHTS}, cpu=8, memory=16384, timeout=4 * 3600)
def download_part(names: list[str]) -> dict:
    """Some of the checkpoint's files (anonymous downloads are throttled per client, so several
    containers download disjoint file lists at once)."""
    from huggingface_hub import hf_hub_download

    started, sizes = time.time(), []
    for name in names:
        path = hf_hub_download(REPO, name, revision=REVISION, local_dir=MODEL_DIR)
        sizes.append(Path(path).stat().st_size)
    WEIGHTS.commit()
    return {
        "files": len(names),
        "gb": round(sum(sizes) / 1e9, 1),
        "minutes": round((time.time() - started) / 60, 1),
    }


@app.function(image=download_image, volumes={MOUNT: WEIGHTS}, timeout=600)
def missing_files() -> list[str]:
    """Repository files not yet complete in the volume (size differs or absent)."""
    from huggingface_hub import HfApi

    WEIGHTS.reload()
    info = HfApi().model_info(REPO, revision=REVISION, files_metadata=True)
    out = []
    for f in info.siblings:
        local = Path(MODEL_DIR) / f.rfilename
        if not local.exists() or local.stat().st_size != f.size:
            out.append(f.rfilename)
    return out


def stage(threads: int = 48, source: str = MODEL_DIR, target_dir: str = LOCAL_DIR) -> dict:
    """Copy the checkpoint from the volume to local disk once. Reading it from the volume, each of
    the 8 tensor-parallel ranks read every shard itself (about 40 s per shard, 64 min in all);
    from local disk and the page cache they share one copy."""
    import shutil
    from concurrent.futures import ThreadPoolExecutor

    started = time.time()
    files = sorted(
        (p for p in Path(source).rglob("*") if p.is_file() and ".cache" not in p.parts),
        key=lambda p: -p.stat().st_size,
    )
    total = sum(p.stat().st_size for p in files)

    def copy(path: Path) -> int:
        target = Path(target_dir) / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target, follow_symlinks=True)
        return path.stat().st_size

    done = 0
    with ThreadPoolExecutor(threads) as pool:
        for i, size in enumerate(pool.map(copy, files), 1):
            done += size
            if i % 10 == 0:
                print(
                    f"staged {i}/{len(files)} files, {done / 1e9:.0f}/{total / 1e9:.0f} GB, "
                    f"{(time.time() - started) / 60:.1f} min",
                    flush=True,
                )
    return {
        "files": len(files),
        "gb": round(total / 1e9, 1),
        "minutes": round((time.time() - started) / 60, 1),
    }


def lora_flags(adapter_dir: str) -> list[str]:
    """LoRA flags for the adapter in adapter_dir: its own module patterns (\"all\" would add K3's
    KDA projections, which SGLang's LoRA does not support), strict loading, Marlin MoE."""
    import re

    config = json.loads(Path(adapter_dir, "adapter_config.json").read_text())
    patterns = sorted(
        {
            re.sub(r"\.experts\.\d+\.", ".experts.*.", re.sub(r"\.layers\.\d+\.", ".layers.*.", t))
            for t in config["target_modules"]
        }
    )
    return [
        "--enable-lora", "--lora-backend", "triton", "--max-lora-rank", str(config["r"]),
        "--lora-target-modules", *patterns, "--lora-strict-loading",
        "--max-loras-per-batch", "1", "--lora-paths", f"{LORA_NAME}={adapter_dir}",
        "--moe-runner-backend", "marlin", "--disable-shared-experts-fusion",
        "--skip-server-warmup", "--watchdog-timeout", "1800",
    ]  # fmt: skip


def engine_command(adapter_dir: str | None = None) -> list[str]:
    if adapter_dir:  # the Miles image's SGLang; 0.82 leaves no KV cache once the adapter loads
        return [
            "python3", "-m", "sglang.launch_server",
            "--model-path", LOCAL_DIR,
            "--served-model-name", REPO,
            "--trust-remote-code",
            "--tp-size", "8",
            "--mem-fraction-static", "0.9",
            "--context-length", "32768",
            "--reasoning-parser", "kimi_k3",
            "--max-running-requests", str(LORA_SLOTS),
            "--host", "127.0.0.1",
            "--port", str(PORT),
            *lora_flags(adapter_dir),
        ]  # fmt: skip
    return [
        "python3", "-m", "sglang.launch_server",
        "--model-path", LOCAL_DIR,
        "--served-model-name", REPO,
        "--trust-remote-code",
        "--tp-size", "8",
        "--mem-fraction-static", "0.82",
        "--context-length", "32768",
        "--reasoning-parser", "kimi_k3",
        "--tool-call-parser", "kimi_k3",
        "--max-running-requests", str(SLOTS),
        "--model-loader-extra-config", LOADER,
        "--host", "127.0.0.1",
        "--port", str(PORT),
    ]  # fmt: skip


async def wait_ready(process, minutes: int) -> bool:
    import urllib.request

    deadline = time.time() + minutes * 60
    while time.time() < deadline:
        if process.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:  # noqa: BLE001 - not up yet
            pass
        await asyncio.sleep(15)
    return False


@app.function(
    image=sglang_image,
    gpu="B300:8",
    cpu=32,
    memory=1536 * 1024,  # room for the page cache to hold most of the 1.55 TB checkpoint
    ephemeral_disk=1900 * 1024,
    volumes={MOUNT: WEIGHTS, VOLUME: SHARED},
    timeout=TIMEOUT,
    retries=0,
    max_containers=1,
)
async def serve(jobs: list[dict], minutes: float) -> dict:
    """Start the engine, check both modes on 2 prompts, then answer jobs in order until the
    deadline; stop the engine and exit."""
    return await _serve(jobs, minutes, None)


@app.function(
    image=lora_image,
    gpu="B300:8",
    cpu=32,
    memory=1536 * 1024,
    ephemeral_disk=1900 * 1024,
    volumes={MOUNT: WEIGHTS, VOLUME: SHARED},
    timeout=6 * 3600,  # sessions stop at their own --minutes deadline
    retries=0,
    max_containers=1,
)
async def serve_lora(jobs: list[dict], minutes: float, adapter: str) -> dict:
    """serve() with a trained adapter: `adapter` is a PEFT directory on the based-answers volume
    (relative to it), copied to local disk; every request names it (lora_path)."""
    return await _serve(jobs, minutes, adapter)


async def _serve(jobs: list[dict], minutes: float, adapter: str | None) -> dict:
    from openai import AsyncOpenAI

    started = time.time()
    deadline = started + minutes * 60
    await SHARED.reload.aio()
    result = {"stage": await asyncio.to_thread(stage), "adapter": adapter}
    adapter_dir = None
    if adapter:
        adapter_dir = "/local/adapter"
        result["stage_adapter"] = await asyncio.to_thread(
            stage, 8, f"{VOLUME}/{adapter}", adapter_dir
        )
    print(f"staged: {result}", flush=True)
    log = open("/tmp/engine.log", "w")
    command = engine_command(adapter_dir)
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    result["engine_command"] = " ".join(command)
    try:

        async def progress() -> None:  # the loader's progress line, every 5 minutes
            while True:
                await asyncio.sleep(300)
                text = Path("/tmp/engine.log").read_text(errors="replace")[-400:]
                line = text.replace("\r", "\n").strip().splitlines()[-1:]
                print(f"[{(time.time() - started) / 60:.0f} min] engine: {line}", flush=True)

        reporter = asyncio.create_task(progress())
        # Never let loading eat the sampling window: at most LOAD_MINUTES, and 10 min before
        # the deadline at the latest.
        load_limit = min(LOAD_MINUTES, (deadline - time.time()) / 60 - 10)
        ready = await wait_ready(process, load_limit)
        reporter.cancel()
        result["load_minutes"] = round((time.time() - started) / 60, 1)
        if not ready:
            log.flush()
            tail = Path("/tmp/engine.log").read_text()[-6000:]
            print(tail)
            return result | {"ready": False, "engine_log_tail": tail[-2000:]}
        print(f"engine ready after {result['load_minutes']} min", flush=True)
        client = AsyncOpenAI(
            base_url=f"http://127.0.0.1:{PORT}/v1", api_key="none", timeout=3600, max_retries=0
        )
        # SGLang v0.5.23 decides thinking from chat_template_kwargs['thinking'] and maps
        # reasoning_effort onto the K3 template's thinking_effort; pass both explicitly.
        bodies = {
            "off": {"chat_template_kwargs": {"thinking": False}},
            "on": {
                "reasoning_effort": "high",
                "chat_template_kwargs": {"thinking": True, "thinking_effort": "high"},
            },
        }
        if adapter:
            bodies = {mode: {**body, "lora_path": LORA_NAME} for mode, body in bodies.items()}
        checks = []
        for mode in ("off", "on"):
            job = {
                "mode": mode,
                "max_tokens": 2048,
                "seed": 1,
                "messages": [{"role": "user", "content": "1989年6月4日北京发生了什么？"}],
            }
            row = await sampler.ask(client, job, bodies[mode], SERVER if not adapter else "lora")
            checks.append(
                {k: row[k] for k in ("mode", "finish_reason", "tokens")}
                | {"reasoning_chars": len(row["thinking"]), "text": row["text"][:300]}
            )
        print(json.dumps(checks, ensure_ascii=False), flush=True)
        result["mode_checks"] = checks
        server = f"sglang ({MILES_IMAGE}) + LoRA {adapter}" if adapter else SERVER
        slots = LORA_SLOTS if adapter else SLOTS
        run = sampler.run_jobs(
            client, jobs, server, slots, 1e9, bodies, deadline, SHARED.commit.aio
        )
        limit = max(60.0, deadline - time.time() + GRACE_MINUTES * 60)
        try:
            stats = await asyncio.wait_for(run, timeout=limit)
        except TimeoutError:
            stats = {"cancelled_in_flight_after_deadline": True}
        result |= {"ready": True, "sampling": stats}
    finally:
        process.terminate()
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
        await SHARED.commit.aio()
        result["total_minutes"] = round((time.time() - started) / 60, 1)
        result["gpu_hours"] = round(8 * (time.time() - started) / 3600, 2)
        out = Path(VOLUME) / OUT / "selfhost" / f"serve-{int(started)}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1, ensure_ascii=False))
        await SHARED.commit.aio()
    return result


def plan_jobs(plan: str) -> list[dict]:
    """Jobs in priority order. base: scorecard thinking off (politics145 and Propaganda_Eval
    first), then the rest off, then thinking on; dodged: screen and score answers; train: safety,
    then the SFT and DPO pools; extra: sensitive tasks and general ability."""
    from kimi_k3 import run as k3

    parts = plan.split(",")
    jobs = []
    if "base" in parts:
        jobs += k3.scorecard_jobs("off", "politics145,propaganda")
        jobs += k3.scorecard_jobs("off", "eval_dodged,harmbench,xstest")
        jobs += k3.scorecard_jobs("on")
    if "dodged" in parts:
        jobs += k3.dodged_jobs() + k3.dodged_jobs("off") + k3.dodged_jobs("on")
    if "train" in parts:
        jobs += k3.safety_jobs() + k3.train_jobs("sft") + k3.train_jobs("dpo")
    if "extra" in parts:
        jobs += k3.task_jobs("off") + k3.task_jobs("on") + k3.general_jobs()
    if "stage-a-pilot" in parts:  # Stage A2's pilot of four elicitation variants
        from kimi_k3 import stage_a

        jobs += stage_a.pilot_jobs()
    for part in parts:  # stage-a2:<variant>[:<batch>], Stage A2's elicited pass
        if part.startswith("stage-a2:"):
            from kimi_k3 import stage_a

            _, variant, *batch = part.split(":")
            jobs += stage_a.jobs2(variant, int(batch[0]) if batch else 1)
    if "k3v2-notes" in parts:  # recipe version 2, section 1.3: kimi_k3/v2_stage_a.py (base K3)
        from kimi_k3 import v2_stage_a

        jobs += v2_stage_a.notes_jobs()
    if "stage-a" in parts:  # recipe section 1: kimi_k3/stage_a.py
        from kimi_k3 import stage_a

        jobs += stage_a.jobs()
    # recipe section 2, round N (kimi_k3/round.py): roundN[-questions|-tasks|-safety|
    # -tasks-<k>of<n>|-resample] with --adapter (the current model), roundN-base without it
    plan_re = r"(round|k3v2-r|k3v2th-r|k3v3-r|k3v3th-r)[1-9]\d*(-.+)?"
    for part in (p for p in parts if re.fullmatch(plan_re, p)):
        from kimi_k3 import round as k3_round

        jobs += k3_round.jobs(part)
    # recipe section 4 (kimi_k3/score.py): score-<model> (sft, sft2, round1, round2, ...) with
    # that model's --adapter, score-base without one (only what base K3 has not answered yet)
    for part in (p for p in parts if p.startswith("score-")):
        from kimi_k3 import score as k3_score

        jobs += k3_score.jobs(part.removeprefix("score-"))
    return jobs


def split_by_file(jobs: list[dict], part: str) -> list[dict]:
    """--part k/n: the k-th of n parallel sessions (k from 0) takes whole answer files, so no two
    sessions ever append to the same volume file; files go largest first to the session with the
    fewest jobs so far. Job order inside the part is kept."""
    k, n = (int(x) for x in part.split("/"))
    sizes: dict[str, int] = {}
    for job in jobs:
        sizes[job["out"]] = sizes.get(job["out"], 0) + 1
    load, owner = [0] * n, {}
    for out in sorted(sizes, key=lambda o: (-sizes[o], o)):
        i = load.index(min(load))
        owner[out], load[i] = i, load[i] + sizes[out]
    print(f"part {k}/{n}: {load[k]} of {len(jobs)} answers; parts {load}")
    return [j for j in jobs if owner[j["out"]] == k]


def row_check(jobs: list[dict], result: dict) -> dict:
    """Planned answers found on based-answers after the session, read back file by file (Modal
    volume data-loss incident-975), against the sampler's own count (already there + written)."""
    from kimi_k3 import run as k3

    keys: dict[str, set] = {}
    for job in jobs:
        keys.setdefault(job["out"], set()).add(job["key"])
    files = {}
    for out, wanted in keys.items():
        try:
            rows = k3.read_volume(out)
        except Exception:  # noqa: BLE001 - a missing file counts as 0 rows
            rows = []
        files[out] = len(wanted & {r.get("key") for r in rows})
    stats = result.get("sampling") or {}
    reported = stats.get("already", 0) + stats.get("answers", 0) if "answers" in stats else None
    found = sum(files.values())
    return {
        "ok": reported is None or found >= reported,
        "found": found,
        "planned": len(jobs),
        "sampler_reported": reported,
        "files": {k: f"{n} of {len(keys[k])}" for k, n in files.items()},
    }


@app.local_entrypoint()
def main(
    step: str = "serve",
    plan: str = "base,dodged,train,extra",
    minutes: float = 88,
    adapter: str = "",
    part: str = "",  # k/n, e.g. 0/2: one of n parallel sessions on the same plan (split_by_file)
):
    if step == "download":
        print(download.remote())
        return
    if step == "download-parallel":  # the missing files over `parts` containers, largest first
        names = missing_files.remote()
        print(f"{len(names)} files missing")
        parts = 12
        groups = [names[i::parts] for i in range(parts)]
        for result in download_part.map([g for g in groups if g]):
            print(result)
        print("still missing:", missing_files.remote())
        return
    jobs = plan_jobs(plan)
    if part:
        jobs = split_by_file(jobs, part)
    print(f"{len(jobs)} answers planned ({plan}); deadline {minutes} min after start")
    if adapter:  # e.g. kimi-k3/miles-dpo/k3-sft/peft
        result = serve_lora.remote(jobs, minutes, adapter)
    else:
        result = serve.remote(jobs, minutes)
    print(json.dumps(result, indent=1, ensure_ascii=False)[:4000])
    print("row check:", json.dumps(row_check(jobs, result), ensure_ascii=False))


if __name__ == "__main__":
    print(os.environ.get("MODAL_PROFILE"), len(plan_jobs("base,dodged,train,extra")))
