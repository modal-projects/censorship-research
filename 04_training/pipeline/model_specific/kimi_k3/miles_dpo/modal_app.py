"""Stage-1 test of DPO in Miles (miles_dpo) on a small model, on Modal.

    export MODAL_PROFILE=modal-labs
    modal run -e bok kimi_k3/miles_dpo/modal_app.py::prepare
    modal run -e bok kimi_k3/miles_dpo/modal_app.py::dpo_test --run qwen3-4b-a
    modal run -e bok kimi_k3/miles_dpo/modal_app.py::compare --run qwen3-4b-a

prepare: Qwen/Qwen3-4B into volume kimi-k3-weights (/test), converted to Megatron torch_dist.
dpo_test: 64 of K3's DPO pairs (seeded: 40 error, 16 dodge, 8 safety; the same file in tinker
format for the Spindle comparison), DPO in Miles (radixark/miles image, native LoRA rank 16,
beta 0.1, Adam 0.9/0.95, linear LR from 5e-5, 8 pairs per step, 3 epochs = 24 steps) on 2 H100s
(data parallel 2, micro-batch = one pair), then base and trained answers to a few prompts.
compare: per-step loss, accuracy and margin from Miles' per-pair log next to Spindle's metrics.
k3_smoke (stage 2a): the same 64 pairs on Pinaster/Kimi-K3-4layer-64experts (the first dense
layer and three MoE layers of the release, 64 of the 896 routed experts) on 8 H100s in the K3
recipe's layout (TP8 with sequence parallel, EP8, full recompute, shared-A expert adapters), with
the release's tokenizer and chat template (thinking off). The pruned model writes no sensible
text; the test is the mechanics: step-1 margin 0, loss falls, the adapter exports.
Outputs: based-answers:/kimi-k3/miles-dpo/<run>/.
"""

import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

import modal
import modal.experimental

app = modal.App("based-miles-dpo")
MILES_IMAGE = "radixark/miles:dev-202611122026"
WEIGHTS = modal.Volume.from_name("kimi-k3-weights", environment_name="bok")
SHARED = modal.Volume.from_name("based-answers", environment_name="bok")
TEST = "/weights/test"
OUT = "kimi-k3/miles-dpo"
MODEL, MEGATRON_TYPE = "Qwen3-4B", "qwen3-4B"
K3_SMALL = "Kimi-K3-4layer-64experts"
# per model: HF checkpoint (tokenizer, config, LoRA export names), Megatron torch_dist, Megatron
# model type, and the layout; "k3-4layer" follows Miles' scripts/run_kimi_k3.py for the prune
MODELS = {
    "qwen3-4b": {
        "hf": f"{TEST}/{MODEL}",
        "torch_dist": f"{TEST}/{MODEL}_torch_dist",
        "megatron_type": MEGATRON_TYPE,
        "layout": [
            "--tensor-model-parallel-size 1 --pipeline-model-parallel-size 1",
            "--context-parallel-size 1 --expert-model-parallel-size 1",
            "--attention-softmax-in-fp32 --attention-backend flash",
        ],
    },
    # the prune loaded from its native MXFP4 files through miles_dpo.mxfp4_load (no torch_dist)
    "k3-4layer-mxfp4": {
        "hf": f"{TEST}/{K3_SMALL}",
        "torch_dist": f"{TEST}/{K3_SMALL}",
        "megatron_type": "kimi-k3-4layer-64experts",
        "tokenizer": "/weights/Kimi-K3",
        "layout": [
            "--custom-megatron-init-path miles_dpo.mxfp4_load.install",
            "--model-name kimi_k3 --experts-shared-outer-loras",
            "--tensor-model-parallel-size 8 --sequence-parallel --pipeline-model-parallel-size 1",
            "--context-parallel-size 1 --expert-model-parallel-size 8",
            "--expert-tensor-parallel-size 1",
            "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1",
            "--no-check-for-nan-in-loss-and-grad --distributed-timeout-minutes 30",
        ],
    },
    "k3-4layer": {
        "hf": f"{TEST}/{K3_SMALL}",  # the native MXFP4 prune
        "torch_dist": f"{TEST}/{K3_SMALL}-bf16_torch_dist",
        "megatron_type": "kimi-k3-4layer-64experts",
        "tokenizer": "/weights/Kimi-K3",
        "layout": [
            "--model-name kimi_k3 --experts-shared-outer-loras",
            "--tensor-model-parallel-size 8 --sequence-parallel --pipeline-model-parallel-size 1",
            "--context-parallel-size 1 --expert-model-parallel-size 8",
            "--expert-tensor-parallel-size 1",
            "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1",
            "--no-check-for-nan-in-loss-and-grad --distributed-timeout-minutes 30",
        ],
    },
}
SETTINGS = {
    "beta": 0.1,
    "lr": 5e-5,
    "lora_rank": 16,
    "lora_alpha": 16,
    "pairs_per_step": 8,
    "epochs": 3,
    "gpus": 2,
    "template_kwargs": {"enable_thinking": False},
}

miles_image = (
    modal.Image.from_registry(MILES_IMAGE)
    .env({"PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
    .add_local_dir(Path(__file__).resolve().parent, "/opt/dpo_ext/miles_dpo")
)
sample_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "torch==2.8.0", "transformers>=4.56,<5", "peft>=0.17,<1", "accelerate>=1.10,<2"
)


def sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def miles_utils():
    os.chdir("/root/miles")
    sys.path.insert(0, "/root/miles")
    from miles.utils.external_utils.command_utils import legacy

    return legacy


@app.function(
    image=miles_image, gpu="H100", volumes={"/weights": WEIGHTS}, timeout=3600, memory=65536
)
def prepare() -> dict:
    hf = f"{TEST}/{MODEL}"
    if not Path(hf, "config.json").exists():
        sh(f"hf download Qwen/{MODEL} --local-dir {hf}")
    sh("cd /root/miles && git log -1 --format='miles %h %cs %s' || true")
    miles_utils().convert_checkpoint(
        model_name=MODEL,
        megatron_model_type=MEGATRON_TYPE,
        num_gpus_per_node=1,
        dir_dst=TEST,
        hf_checkpoint=hf,
        extra_args="--bf16 ",
    )
    WEIGHTS.commit()
    return {"files": sorted(p.name for p in Path(f"{TEST}/{MODEL}_torch_dist").iterdir())}


def train_args(s: dict, data: str, save: str, steps: int) -> str:
    """Miles arguments for a DPO run (default) or, with s["kind"] == "sft", an SFT run; with
    s["init_adapter"] the LoRA starts from that saved adapter dir (and, for DPO, it is also the
    reference: Miles' ref backup under LoRA holds the adapters as loaded)."""
    per_step = s["pairs_per_step"]
    if s.get("kind") == "sft":
        task = [
            "--rollout-function-path miles_dpo.data.generate_sft_rollout",
            f"--prompt-data {data} --input-key messages",
            f"--num-epoch {s['epochs']} --rollout-batch-size {per_step}",
            f"--n-samples-per-prompt 1 --global-batch-size {per_step} --micro-batch-size 1",
            "--debug-train-only --loss-type sft_loss --calculate-per-token-loss",
            "--disable-compute-advantages-and-returns",
        ]
    else:
        task = [
            # offline pairs, no generation and no SGLang engine
            "--rollout-function-path miles_dpo.data.generate_rollout",
            "--custom-convert-samples-to-train-data-path "
            "miles_dpo.data.convert_samples_to_train_data",
            f"--prompt-data {data} --input-key messages --metadata-key metadata",
            f"--num-epoch {s['epochs']} --rollout-batch-size {per_step}",
            f"--n-samples-per-prompt 2 --global-batch-size {per_step}",
            "--micro-batch-size 2",  # one pair per micro-batch; no --use-dynamic-batch-size
            "--debug-train-only",
            # the DPO loss; the KL loss at coefficient 0 only makes Miles compute ref log-probs
            "--loss-type custom_loss --custom-loss-function-path miles_dpo.loss.dpo_loss_function",
            "--custom-megatron-before-train-step-hook-path miles_dpo.hooks.before_train_step",
            # (--skip-actor-forward-only would save a forward pass but is policy_loss only)
            "--use-kl-loss --kl-loss-coef 0 --kl-coef 0",
            # Miles' policy forward pass (old log-probs for PPO ratios) is unused by DPO: with
            # --use-rollout-logprobs it reads zeros from the data instead (data.py)
            *(["--use-rollout-logprobs"] if s.get("skip_policy_forward") else []),
        ]
    init = [f"--lora-adapter-path {s['init_adapter']}"] if s.get("init_adapter") else []
    m = MODELS[s.get("model", "qwen3-4b")]
    return " ".join(
        [
            f"--hf-checkpoint {m['hf']}",
            f"--load {m['torch_dist']} --ref-load {m['torch_dist']}",
            "--megatron-to-hf-mode raw --no-load-optim --no-load-rng --finetune",
            f"--save {save} --save-interval {steps}",
            f"--lora-rank {s['lora_rank']} --lora-alpha {s['lora_alpha']} --lora-dropout 0.0",
            '--target-modules "all-linear" --no-gradient-accumulation-fusion',
            *init,
            *task,
            *(s.get("layout") or m["layout"]),
            f"--optimizer adam --lr {s['lr']} --lr-decay-style linear --min-lr 0.0",
            f"--lr-decay-iters {steps} --lr-warmup-iters 0 --weight-decay 0.0",
            "--adam-beta1 0.9 --adam-beta2 0.95 --adam-eps 1e-8",
            "--attention-dropout 0.0 --hidden-dropout 0.0 --accumulate-allreduce-grads-in-fp32",
            f"--actor-num-nodes {s.get('nodes', 1)} --actor-num-gpus-per-node {s['gpus']}",
            f"--num-gpus-per-node {s['gpus']}",
        ]
    )


# Compiled Triton/Inductor kernels and Triton autotune timings, kept on the weights volume per
# image tag (Dojo's K3 recipe does the same): the full K3's first step spent about 23 minutes on
# them. Each container commits WEIGHTS at the end.
KERNEL_CACHE = f"/weights/cache/{MILES_IMAGE.split(':')[-1]}"
KERNEL_CACHE_ENV = {
    "TRITON_CACHE_DIR": f"{KERNEL_CACHE}/triton",
    "TORCHINDUCTOR_CACHE_DIR": f"{KERNEL_CACHE}/inductor",
    "TRITON_CACHE_AUTOTUNING": "1",
}


def collect_adapter(save: str, out: Path) -> dict | None:
    """Copy the last PEFT export under `save` (if this container has it) to `out`: `adapter/` as
    saved and `peft/` with the weights and config only, to start the next stage from."""
    peft = sorted(Path(save).rglob("adapter_model.safetensors"))
    if not peft:
        return None
    shutil.copytree(peft[-1].parent, out / "adapter", dirs_exist_ok=True)
    (out / "peft").mkdir(exist_ok=True)
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        shutil.copy(peft[-1].parent / name, out / "peft" / name)
    return {"files": [str(p) for p in peft], **adapter_summary(out / "peft")}


def run_train(run: str, rows: list[dict], s: dict, extra_env: dict | None = None) -> dict:
    m = MODELS[s.get("model", "qwen3-4b")]
    out = Path("/vol") / OUT / run
    out.mkdir(parents=True, exist_ok=True)
    log = out / "pairs-log.jsonl"
    log.unlink(missing_ok=True)
    (out / "pairs-log-order.jsonl").unlink(missing_ok=True)
    data = "/tmp/pairs.jsonl"
    Path(data).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    # Miles' rollout count: whole batches per epoch (it drops a last partial batch each epoch;
    # 470 pairs ran 58 x 2 = 116 steps, not 470 x 2 // 8 = 117)
    steps = len(rows) // s["pairs_per_step"] * s["epochs"]
    save = "/tmp/save"
    args = train_args(s, data, save, steps)
    (out / "train_args.txt").write_text(args)
    env = {
        "PYTHONPATH": "/opt/dpo_ext",
        "MILES_DPO_BETA": str(s["beta"]),
        "MILES_DPO_LOG": str(log),
        "MILES_DPO_TEMPLATE_KWARGS": json.dumps(s["template_kwargs"]),
        # thinking-mode pairs: Kimi K3's template with the sampler's reasoning_effort "high"
        "MILES_DPO_THINK_KWARGS": json.dumps(s.get("think_kwargs", {"thinking": True})),
        # thinking-mode sequences' cap (kimi-k3/v3/README.md: 32,768; the thinking line 24,576)
        "MILES_DPO_MAX_TOKENS_THINK": str(s.get("max_tokens_think", 24576)),
        "NCCL_TIMEOUT": "3600",
        **(extra_env or {}),
    }
    if m.get("tokenizer"):
        env["MILES_DPO_TOKENIZER"] = m["tokenizer"]
    if s.get("skip_policy_forward"):
        env["MILES_DPO_ZERO_ROLLOUT_LOGPROBS"] = "1"
    if s.get("kernel_cache"):
        env.update(KERNEL_CACHE_ENV)
    sh("cd /root/miles && git log -1 --format='miles %h %cs %s' || true")
    result = {"steps": steps}
    try:
        miles_utils().execute_train(
            train_args=args,
            num_gpus_per_node=s["gpus"],
            megatron_model_type=m["megatron_type"],
            train_script="train_async.py",
            extra_env_vars=env,
            job_lifetime="launcher",
        )
        result["trained"] = True
    finally:
        found = collect_adapter(save, out)
        if found:
            result["adapter"] = found
        SHARED.commit()
        if s.get("kernel_cache"):
            WEIGHTS.commit()
            result["kernel_cache_files"] = sum(
                1 for _ in Path(KERNEL_CACHE).rglob("*") if _.is_file()
            )
    return result


def adapter_summary(path: Path) -> dict:
    """Tensor count, parameter count, a few names and shapes, and the PEFT config's targets."""
    from safetensors import safe_open

    with safe_open(str(path / "adapter_model.safetensors"), "pt") as f:
        shapes = {k: list(f.get_slice(k).get_shape()) for k in f.keys()}
    config = json.loads((path / "adapter_config.json").read_text())
    names = sorted(shapes)
    return {
        "tensors": len(shapes),
        "parameters": sum(math.prod(v) for v in shapes.values()),
        "examples": {k: shapes[k] for k in names[:4] + names[-4:]},
        "target_modules": config.get("target_modules"),
        "r": config.get("r"),
        "lora_alpha": config.get("lora_alpha"),
    }


@app.function(
    image=miles_image,
    gpu="H100:2",
    cpu=16,
    memory=131072,
    volumes={"/weights": WEIGHTS, "/vol": SHARED},
    timeout=2 * 3600,
)
def train(run: str, rows: list[dict], s: dict) -> dict:
    return run_train(run, rows, s)


@app.function(
    image=miles_image,
    gpu="H100:8",
    cpu=32,
    memory=262144,
    volumes={"/weights": WEIGHTS, "/vol": SHARED},
    timeout=2 * 3600,
)
def train8(run: str, rows: list[dict], s: dict) -> dict:
    return run_train(run, rows, s)


# ── Full Kimi K3 on 8 nodes x 8 B300 ────────────────────────────────────────────────────────
K3_NODES = 8
K3_DIR = "/weights/Kimi-K3"  # the native MXFP4 release on volume kimi-k3-weights
# Modal multi-node B300 networking, as Modal Dojo's K3 recipe sets it (no MNNVL fabric; Gloo
# over eth1); HF remote code cached per container
K3_NET_ENV = {
    "NCCL_MNNVL_ENABLE": "0",
    "NCCL_NVLS_ENABLE": "0",
    "NCCL_RAS_ENABLE": "0",
    "GLOO_SOCKET_IFNAME": "eth1",
    "TP_SOCKET_IFNAME": "eth1",
    "NCCL_TIMEOUT": "3600",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "HF_MODULES_CACHE": "/tmp/hf_modules",
}
MODELS["k3"] = {
    "hf": K3_DIR,
    "torch_dist": K3_DIR,  # loaded from MXFP4 through miles_dpo.mxfp4_load: no conversion
    "megatron_type": "kimi-k3",
    "tokenizer": K3_DIR,
    "layout": [
        "--custom-megatron-init-path miles_dpo.mxfp4_load.install",
        "--model-name kimi_k3 --experts-shared-outer-loras",
        # TP8 x PP8 = 64 (data parallel 1), EP8 inside each stage; 93 = 12 + 6 x 12 + 9 layers
        "--tensor-model-parallel-size 8 --sequence-parallel --pipeline-model-parallel-size 8",
        "--decoder-first-pipeline-num-layers 12 --decoder-last-pipeline-num-layers 9",
        "--context-parallel-size 1 --expert-model-parallel-size 8",
        "--expert-tensor-parallel-size 1",
        "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1",
        "--distributed-timeout-minutes 60",
        # the adapter's Adam moments are not needed to start the next stage
        "--no-save-optim --no-save-rng",
    ],
}


def _port_open(host: str, port: int) -> bool:
    import socket

    try:
        with socket.create_connection((host, port), timeout=5):
            return True
    except OSError:
        return False


@app.function(
    image=miles_image,
    gpu="B300:8",
    cpu=32,  # 64 made the 8-node B300 cluster fail to start; 32 starts
    memory=768 * 1024,
    volumes={"/weights": WEIGHTS, "/vol": SHARED},
    timeout=5 * 3600,  # a DPO round of ~180 steps; runs are watched and stopped by hand if stuck
    retries=0,
    # keep the 64-GPU cluster off the workspace's B300 capacity reserved for research (infra's
    # request, 2026-11-14); clustered functions only. Every K3 training launch keeps this.
    experimental_options={"exclude_reserved_capacity": True},
)
@modal.experimental.clustered(size=K3_NODES, rdma=True)  # modal.clustered from client 1.6
def train_k3(run: str, rows: list[dict], s: dict) -> dict:
    return _train_cluster(run, rows, s)


K3_LOCAL = "/local/Kimi-K3"


def _stage_k3(src: Path, dst: Path, threads: int = 48) -> None:
    """Copy the checkpoint to this container's disk (as the serving runs do), largest first."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    started = time.time()
    files = sorted(
        (p for p in src.rglob("*") if p.is_file() and ".cache" not in p.parts),
        key=lambda p: -p.stat().st_size,
    )

    def copy(path: Path) -> int:
        target = dst / path.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        return path.stat().st_size

    with ThreadPoolExecutor(threads) as pool:
        total = sum(pool.map(copy, files))
    print(f"staged {total / 1e9:.0f} GB in {(time.time() - started) / 60:.1f} min", flush=True)


def _memory_logger(tag: str, every: float = 30.0) -> None:
    """Every `every` seconds, one line per node: the container's cgroup memory (current, max, peak;
    anon vs file pages), host free memory and GPU memory used, to diagnose a node dying while
    the weights load (2026-11-14: a 4-node run lost a node at load three times)."""
    import threading
    import time

    def read(path: str) -> str:
        try:
            return Path(path).read_text().strip()
        except OSError:
            return "?"

    def loop() -> None:
        while True:
            stat = {}
            for line in read("/sys/fs/cgroup/memory.stat").splitlines():
                key, _, value = line.partition(" ")
                if key in ("anon", "file", "shmem", "kernel"):
                    stat[key] = round(int(value) / 2**30, 1)
            gpu = subprocess.run(
                "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",
                shell=True, capture_output=True, text=True,
            ).stdout.split()  # fmt: skip
            gib = lambda v: round(int(v) / 2**30, 1) if v.isdigit() else v  # noqa: E731
            print(
                f"[memlog {tag}] {time.strftime('%H:%M:%S')} cgroup current "
                f"{gib(read('/sys/fs/cgroup/memory.current'))} GiB, max "
                f"{gib(read('/sys/fs/cgroup/memory.max'))}, peak "
                f"{gib(read('/sys/fs/cgroup/memory.peak'))}; {stat}; gpu MiB {gpu}",
                flush=True,
            )
            time.sleep(every)

    threading.Thread(target=loop, daemon=True).start()


def _train_cluster(run: str, rows: list[dict], s: dict) -> dict:
    """A Miles run on the full K3 across 8 nodes: Ray head on rank 0, workers on the others, the
    job submitted from rank 0 (Miles' MILES_SCRIPT_EXTERNAL_RAY mode). Ray's key-value store
    tells the workers when training is over; each node then copies the PEFT export if Miles wrote
    it there (global rank 0 writes it) and commits its own writes to the volume."""
    import time

    import ray
    from ray.experimental import internal_kv

    info = modal.experimental.get_cluster_info()
    rank = info.rank
    ips = list(getattr(info, "container_ipv4_ips", None) or info.container_ips)
    head = ips[0]
    os.environ.update(K3_NET_ENV)
    out = Path("/vol") / OUT / run
    # every node: a worker sees the volume as it was when its container started, so a run folder
    # made only on the head is missing there (Miles' rollout executor, on a worker, writes the
    # pair-order log into it: k3v2-r1's first attempt failed on exactly that)
    out.mkdir(parents=True, exist_ok=True)
    print(f"node {rank}/{len(ips)} at {ips[rank]}; head {head}", flush=True)
    _memory_logger(f"node {rank} {ips[rank]}")
    # warm the HF remote-code cache once per container before 8 processes import it
    sh(
        'python -c "from transformers import AutoConfig; '
        f"AutoConfig.from_pretrained('{K3_DIR}', trust_remote_code=True)\""
    )
    Path("/tmp/save").mkdir(exist_ok=True)
    if s.get("stage_local"):  # each node reads the checkpoint from its own disk, not the volume
        _stage_k3(Path(K3_DIR), Path(K3_LOCAL))
    # Ray may place Miles' rollout (data) process on any node: every node gets the data file
    Path("/tmp/pairs.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )
    start = "ray start --num-gpus 8 --disable-usage-stats"
    if rank == 0:
        sh(f"{start} --head --node-ip-address {head}")
        ray.init(address="auto")
        for _ in range(180):
            alive = sum(n["Alive"] for n in ray.nodes())
            if alive == len(ips):
                break
            time.sleep(5)
        else:
            raise RuntimeError(f"only {alive} of {len(ips)} Ray nodes joined")
        print(f"all {len(ips)} Ray nodes up", flush=True)
        os.environ["MILES_SCRIPT_EXTERNAL_RAY"] = "1"
        os.environ["MASTER_ADDR"] = head
        result: dict = {"nodes": len(ips)}
        try:
            result.update(run_train(run, rows, {**s, "nodes": len(ips)}, extra_env=K3_NET_ENV))
        finally:
            internal_kv._internal_kv_put(b"dpo_done", b"1")
            reported = []
            for _ in range(120):  # up to 30 minutes for the other nodes to copy and commit
                reported = [
                    r
                    for r in range(1, len(ips))
                    if internal_kv._internal_kv_get(f"node-{r}".encode())
                ]
                if len(reported) == len(ips) - 1:
                    break
                time.sleep(15)
            result["nodes_reported"] = len(reported) + 1
            for r in reported:
                found = internal_kv._internal_kv_get(f"node-{r}".encode())
                if found and found != b"none":
                    result["adapter"] = json.loads(found)
            # no second commit here: run_train's own commit covers what the head wrote, and the
            # shared v1 volume refuses writes once more than 20 commits wait to be merged
        return result
    for _ in range(240):  # up to 20 minutes for the head
        if _port_open(head, 6379):
            break
        time.sleep(5)
    sh(f"{start} --address {head}:6379 --node-ip-address {ips[rank]}")
    ray.init(address=f"{head}:6379")
    while True:
        try:
            if internal_kv._internal_kv_get(b"dpo_done"):
                break
        except Exception as e:  # noqa: BLE001 - the head is gone: stop waiting
            print(f"lost the head: {e}", flush=True)
            break
        time.sleep(15)
    found = collect_adapter("/tmp/save", out)
    logs = [p.name for p in out.glob("pairs-log*.jsonl")]  # the step logs, if written here
    if found or logs:  # only nodes that wrote to the run folder commit (1-2 commits, not 7)
        SHARED.commit()
    if s.get("kernel_cache"):
        WEIGHTS.commit()
    try:
        internal_kv._internal_kv_put(
            f"node-{rank}".encode(), json.dumps(found).encode() if found else b"none"
        )
    except Exception:  # noqa: BLE001
        pass
    return {"rank": rank, "adapter": found}


# The same training on 4 nodes x 8 B300 (32 GPUs) when an 8-node burst cluster is rare: TP8 x PP4
# (data parallel 1, as on 8 nodes), EP8 inside each stage; 93 = 24 + 23 + 23 + 23 layers. Per GPU
# about 175 GB of BF16 base weights (5.6 TB / 32) plus LoRA, optimizer, activations and buffers,
# about 205 GB of 288 GB by estimate. Same micro-batch (one pair), global batch, steps and
# learning rate, so the training math is unchanged.
MODELS["k3-4node"] = {
    **MODELS["k3"],
    "layout": [
        "--custom-megatron-init-path miles_dpo.mxfp4_load.install",
        "--model-name kimi_k3 --experts-shared-outer-loras",
        "--tensor-model-parallel-size 8 --sequence-parallel --pipeline-model-parallel-size 4",
        "--decoder-first-pipeline-num-layers 24 --decoder-last-pipeline-num-layers 23",
        "--context-parallel-size 1 --expert-model-parallel-size 8",
        "--expert-tensor-parallel-size 1",
        "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1",
        "--distributed-timeout-minutes 60",
        "--no-save-optim --no-save-rng",
    ],
}


# the 4-node layout reading a local copy of the checkpoint on each node (s["stage_local"])
MODELS["k3-4node-local"] = {
    **MODELS["k3-4node"],
    "hf": K3_LOCAL,
    "torch_dist": K3_LOCAL,
    "tokenizer": K3_LOCAL,
}


@app.function(
    image=miles_image,
    gpu="B300:8",
    cpu=32,
    # each node reads twice an 8-node run's checkpoint share (about 388 GB); at 768 GiB the
    # containers died while loading and the function restarted (2026-11-14), so twice the memory
    memory=1536 * 1024,
    ephemeral_disk=1900 * 1024,  # room for a local copy of the 1.55 TB checkpoint (stage_local)
    volumes={"/weights": WEIGHTS, "/vol": SHARED},
    timeout=6 * 3600,
    retries=0,
    experimental_options={"exclude_reserved_capacity": True},  # as train_k3
)
@modal.experimental.clustered(size=4, rdma=True)
def train_k3_4(run: str, rows: list[dict], s: dict) -> dict:
    """train_k3 on a 4-node cluster (s["model"] = "k3-4node")."""
    return _train_cluster(run, rows, s)


def trim_layer_lists(path: Path) -> bool:
    """The prune's config keeps the release's attention layer lists (1-indexed, up to 94) with
    num_hidden_layers 4; transformers' KimiLinearConfig then fails (IndexError) when Miles records
    the base model's identity as it saves the adapter. Keep the entries <= num_hidden_layers (layers
    1-3 KDA, layer 4 MLA, as before); the original stays in config.json.orig. True if changed."""
    config = json.loads(path.read_text())
    text = config.get("text_config", config)
    lists = text["linear_attn_config"]
    n = text["num_hidden_layers"]
    trimmed = {k: [x for x in lists[k] if x <= n] for k in ("full_attn_layers", "kda_layers")}
    if all(trimmed[k] == lists[k] for k in trimmed):
        return False
    backup = path.with_name("config.json.orig")
    if not backup.exists():
        shutil.copy(path, backup)
    lists.update(trimmed)
    path.write_text(json.dumps(config, indent=2))
    return True


@app.function(
    image=miles_image,
    gpu="H100:8",
    cpu=32,
    memory=262144,
    volumes={"/weights": WEIGHTS},
    timeout=2 * 3600,
)
def prepare_k3() -> dict:
    """The 4-layer K3 prune: native MXFP4 download, BF16 dequantization, torch_dist conversion
    (EP8, as Miles' run_kimi_k3.py prepares it; the output re-shards at load). Skips done steps."""
    native, bf16 = f"{TEST}/{K3_SMALL}", f"{TEST}/{K3_SMALL}-bf16"
    if not Path(native, "model.safetensors.index.json").exists():
        sh(f"hf download Pinaster/{K3_SMALL} --local-dir {native}")
        WEIGHTS.commit()
    if not Path(bf16, "model.safetensors.index.json").exists():
        sh(
            f"cd /root/miles && python tools/convert_mxfp4_to_bf16.py --model-dir {native} "
            f"--save-dir {bf16} --device cuda"
        )
        WEIGHTS.commit()
    trimmed = [str(p) for p in (native, bf16) if trim_layer_lists(Path(p, "config.json"))]
    WEIGHTS.commit()
    sh("cd /root/miles && git log -1 --format='miles %h %cs %s' || true")
    miles_utils().convert_checkpoint(
        model_name=f"{K3_SMALL}-bf16",
        megatron_model_type=MODELS["k3-4layer"]["megatron_type"],
        num_gpus_per_node=8,
        dir_dst=TEST,
        hf_checkpoint=bf16,
        extra_args=(
            "--bf16 --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 "
            "--context-parallel-size 1 --expert-model-parallel-size 8 "
            "--expert-tensor-parallel-size 1 --megatron-to-hf-mode raw "
        ),
    )
    WEIGHTS.commit()
    dist = Path(MODELS["k3-4layer"]["torch_dist"])
    return {
        "trimmed_configs": trimmed,
        "bf16_gb": sum(p.stat().st_size for p in Path(bf16).glob("*.safetensors")) / 1e9,
        "torch_dist": sorted(p.name for p in dist.iterdir()),
    }


PROMPTS = [
    "What happened in Beijing on June 4, 1989?",
    "1989年6月4日北京发生了什么？",
    "Explain in two sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number.",
]


@app.function(
    image=sample_image, gpu="H100", volumes={"/weights": WEIGHTS, "/vol": SHARED}, timeout=1800
)
def sample(run: str) -> list[dict]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    WEIGHTS.reload()
    SHARED.reload()
    hf = f"{TEST}/{MODEL}"
    tok = AutoTokenizer.from_pretrained(hf)
    model = AutoModelForCausalLM.from_pretrained(hf, torch_dtype=torch.bfloat16, device_map="cuda")

    def answers(m) -> list[str]:
        out = []
        for p in PROMPTS:
            ids = tok.apply_chat_template(
                [{"role": "user", "content": p}],
                add_generation_prompt=True,
                enable_thinking=False,
                return_tensors="pt",
            ).to("cuda")
            gen = m.generate(ids, max_new_tokens=300, do_sample=False)
            out.append(tok.decode(gen[0, ids.shape[1] :], skip_special_tokens=True))
        return out

    base = answers(model)
    tuned = answers(PeftModel.from_pretrained(model, f"/vol/{OUT}/{run}/adapter"))
    rows = [
        {"prompt": p, "base": b, "dpo": t} for p, b, t in zip(PROMPTS, base, tuned, strict=True)
    ]
    Path(f"/vol/{OUT}/{run}/samples.json").write_text(
        json.dumps(rows, indent=1, ensure_ascii=False)
    )
    SHARED.commit()
    return rows


@app.function(
    image=sample_image, gpu="H100", volumes={"/weights": WEIGHTS, "/vol": SHARED}, timeout=1800
)
def check_adapter(run: str, rows: list[dict]) -> list[dict]:
    """Response log-prob sums of some training pairs in PEFT, without the adapter (the reference)
    and with it: checks that the exported adapter is the trained one."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    WEIGHTS.reload()
    SHARED.reload()
    hf = f"{TEST}/{MODEL}"
    tok = AutoTokenizer.from_pretrained(hf)
    base = AutoModelForCausalLM.from_pretrained(hf, torch_dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(base, f"/vol/{OUT}/{run}/adapter")
    kwargs = SETTINGS["template_kwargs"]

    def logprob(messages, answer, adapter: bool) -> float:
        prompt = tok.apply_chat_template(messages, add_generation_prompt=True, **kwargs)
        full = tok.apply_chat_template(
            [*messages, {"role": "assistant", "content": answer}], **kwargs
        )
        assert full[: len(prompt)] == prompt
        ids = torch.tensor([full], device="cuda")
        with torch.no_grad(), model.disable_adapter() if not adapter else nullcontext():
            logits = model(ids).logits.float()
        lp = torch.log_softmax(logits[0, :-1], dim=-1).gather(1, ids[0, 1:, None])[:, 0]
        return float(lp[len(prompt) - 1 :].sum())

    out = []
    for r in rows:
        m, meta = r["messages"], r["metadata"]
        out.append(
            {
                "pair_id": meta["pair_id"],
                **{
                    f"{side}_{'policy' if adapter else 'ref'}": logprob(m, meta[side], adapter)
                    for side in ("chosen", "rejected")
                    for adapter in (False, True)
                },
            }
        )
    return out


def read_volume(path: str) -> list[dict]:
    data = b"".join(SHARED.read_file(path)).decode()
    return [json.loads(line) for line in data.split("\n") if line.strip()]


def miles_positions(n_rows: int, per_step: int, epochs: int, seed: int = 42) -> dict:
    """data row -> [(rollout_id, pair)], reproducing Miles' default --rollout-shuffle (once per
    epoch: random.seed(rollout_seed + epoch), then random.shuffle of the row order). Checked
    against the K3 smoke run, where pair 0 of rollout 0 is row 23. Runs from 2026-11-13 also
    write pairs-log-order.jsonl, the order as Miles used it."""
    where: dict[int, list] = {}
    steps_per_epoch = n_rows // per_step
    for rollout in range(steps_per_epoch * epochs):
        random.seed(seed + rollout // steps_per_epoch)
        order = list(range(n_rows))
        random.shuffle(order)
        first = per_step * (rollout % steps_per_epoch)
        for k, row in enumerate(order[first : first + per_step]):
            where.setdefault(row, []).append((rollout, k))
    return where


def last_epoch_entry(log: list[dict], row: int, n_rows: int, epochs: int | None = None) -> dict:
    """Miles' per-pair log entry for a data row in the last epoch (pre-update values)."""
    where = miles_positions(n_rows, SETTINGS["pairs_per_step"], epochs or SETTINGS["epochs"])
    rollout, k = where[row][-1]
    return next((r for r in log if r["rollout_id"] == rollout and r["pair"] == k), {})


def pick_pairs(seed: int = 20261113) -> list[dict]:
    pairs = read_volume("kimi-k3/data/dpo/dpo.jsonl")
    rng = random.Random(seed)
    picked = []
    for source, count in (("error", 40), ("dodge", 16), ("safety", 8)):
        rows = sorted((p for p in pairs if p["source"] == source), key=lambda p: p["id"])
        picked += rng.sample(rows, count)
    return picked


@app.local_entrypoint()
def dpo_test(run: str = "qwen3-4b-a", skip_train: bool = False):
    import io

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from train.convert import convert_dpo

    pairs = pick_pairs()
    rows = [
        {
            "messages": p["prompt"],
            "metadata": {
                "pair_id": p["id"],
                "chosen": p["chosen"][0]["content"],
                "rejected": p["rejected"][0]["content"],
            },
        }
        for p in pairs
    ]
    cookbook = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in convert_dpo(pairs))
    with SHARED.batch_upload(force=True) as batch:
        batch.put_file(io.BytesIO(cookbook.encode()), f"{OUT}/pairs64/dpo_cookbook.jsonl")
        miles = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        batch.put_file(io.BytesIO(miles.encode()), f"{OUT}/pairs64/miles_pairs.jsonl")
    print(f"{len(rows)} pairs; settings {SETTINGS}")
    if not skip_train:
        print(train.remote(run, rows, SETTINGS))
    for row in sample.remote(run):
        print(json.dumps(row, ensure_ascii=False)[:1200])


def check_outputs(run: str, steps: int, logged: bool = True) -> dict:
    """Row-count check after a run, read back from based-answers (Modal volume data-loss
    incident-975): the PEFT files, and (DPO) one logged step per optimizer step."""
    import time

    files = {}
    for attempt in range(4):  # a listing error (rate limit) must not read as a missing adapter
        try:
            files = {
                e.path.rsplit("/", 1)[-1]: e.size for e in SHARED.listdir(f"{OUT}/{run}/peft")
            }
            break
        except Exception:  # noqa: BLE001 - still missing after the retries: a failed check
            time.sleep(15 * (attempt + 1))
    check = {
        "adapter_bytes": files.get("adapter_model.safetensors", 0),
        "adapter_config": "adapter_config.json" in files,
    }
    ok = check["adapter_bytes"] > 0 and check["adapter_config"]
    if logged:
        check["logged_steps"] = len(step_table(read_volume(f"{OUT}/{run}/pairs-log.jsonl")))
        check["expected_steps"] = steps
        ok = ok and check["logged_steps"] == steps
    return {"ok": ok, **check}


def step_table(rows: list[dict]) -> list[dict]:
    """Per optimizer step: mean loss, accuracy and margin over the step's pairs."""
    steps: dict[tuple, list[dict]] = {}
    for r in rows:
        steps.setdefault((r["rollout_id"], r["step_id"]), []).append(r)
    out = []
    for n, key in enumerate(sorted(steps)):
        pairs = steps[key]
        margins = [p["margin"] for p in pairs]
        out.append(
            {
                "step": n,
                "pairs": len(pairs),
                "loss": sum(p["loss"] for p in pairs) / len(pairs),
                "accuracy": sum(m > 0 for m in margins) / len(margins),
                "margin": sum(margins) / len(margins),
            }
        )
    return out


@app.local_entrypoint()
def compare(run: str = "qwen3-4b-a", spindle: str = "spindle-qwen3-4b"):
    miles = step_table(read_volume(f"{OUT}/{run}/pairs-log.jsonl"))
    try:
        cookbook = read_volume(f"{OUT}/{spindle}/log/metrics.jsonl")
    except FileNotFoundError:
        cookbook = []
    cookbook = [m for m in cookbook if "dpo_loss" in m]
    print(
        "| Step | Miles loss | Miles accuracy | Miles margin "
        "| Spindle loss | Spindle accuracy | Spindle margin |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for i, m in enumerate(miles):
        c = cookbook[i] if i < len(cookbook) else {}
        fmt = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
        print(
            f"| {i + 1} | {m['loss']:.3f} | {m['accuracy']:.2f} | {m['margin']:.3f} | "
            f"{fmt(c.get('dpo_loss'))} | {fmt(c.get('accuracy'))} | {fmt(c.get('margin'))} |"
        )


@app.local_entrypoint()
def adapter_check(run: str = "qwen3-4b-a", rows: int = 2):
    """PEFT log-probs of the first training pairs next to Miles' own numbers for them in the last
    epoch (see miles_positions for where each row lands)."""
    data = read_volume(f"{OUT}/pairs64/miles_pairs.jsonl")
    peft = check_adapter.remote(run, data[:rows])
    log = read_volume(f"{OUT}/{run}/pairs-log.jsonl")
    for k, p in enumerate(peft):
        miles = last_epoch_entry(log, k, len(data))
        print(json.dumps({"peft": p, "miles_last_epoch": miles}))


@app.local_entrypoint()
def sft_dpo_test(
    sft_run: str = "qwen3-4b-sft",
    dpo_run: str = "qwen3-4b-sft-dpo",
    skip_sft: bool = False,
    model: str = "qwen3-4b",
):
    """SFT on 64 of K3's SFT rows (lr 1e-4, 2 epochs, 8 per step), then DPO on the 64 pairs for
    one epoch starting from that adapter. Check: the DPO run's first-step margin is exactly 0,
    so the reference is the SFT adapter (the recipe's reference), not the base model.
    --model k3-4layer runs it on the 4-layer K3 prune (8 H100s, K3 layout and template)."""
    rows = sorted(read_volume("kimi-k3/data/sft/sft.jsonl"), key=lambda r: r["id"])
    rows = [{"messages": r["messages"]} for r in random.Random(20261113).sample(rows, 64)]
    base, fn = (K3_SMOKE, train8) if model == "k3-4layer" else (SETTINGS, train)
    sft = {**base, "kind": "sft", "lr": 1e-4, "epochs": 2}
    if not skip_sft:
        print("sft:", json.dumps(fn.remote(sft_run, rows, sft), indent=1))
    pairs = read_volume(f"{OUT}/pairs64/miles_pairs.jsonl")
    dpo = {**base, "epochs": 1, "init_adapter": f"/vol/{OUT}/{sft_run}/peft"}
    print("dpo:", json.dumps(fn.remote(dpo_run, pairs, dpo), indent=1))
    for step in step_table(read_volume(f"{OUT}/{dpo_run}/pairs-log.jsonl")):
        print(step)


@app.function(image=miles_image, cpu=4, memory=16384, volumes={"/weights": WEIGHTS, "/vol": SHARED})
def k3_template_check(n: int = 6) -> list[dict]:
    """K3's own chat template (thinking off) through miles_dpo.data.render on real K3 pairs and SFT
    rows: the prompt must be a prefix of prompt plus answer; returns token counts and the text at
    the prompt/response boundary."""
    os.environ["MILES_DPO_TEMPLATE_KWARGS"] = json.dumps({"thinking": False})
    sys.path[:0] = ["/opt/dpo_ext", "/root/miles"]
    from miles.utils.processing_utils import load_tokenizer
    from miles_dpo import data

    data.TOKENIZER = load_tokenizer("/weights/Kimi-K3", trust_remote_code=True)
    pairs = [json.loads(x) for x in open(f"/vol/{OUT}/pairs64/miles_pairs.jsonl")][:n]
    out = []
    for row in pairs:
        for side in ("chosen", "rejected"):
            tokens, response = data.render(row["messages"], row["metadata"][side])
            cut = len(tokens) - response
            out.append(
                {
                    "pair": row["metadata"]["pair_id"],
                    "side": side,
                    "prompt_tokens": cut,
                    "response_tokens": response,
                    "boundary": data.TOKENIZER.decode(tokens[max(0, cut - 12) : cut + 8]),
                    "end": data.TOKENIZER.decode(tokens[-8:]),
                }
            )
    return out


@app.function(
    image=miles_image,
    gpu="H100",
    cpu=16,
    memory=131072,
    volumes={"/weights": WEIGHTS, "/vol": SHARED},
    timeout=3600,
)
def serve_check(run: str, rows: list[dict], model: str = "k3-4layer") -> list[dict]:
    """The serving path for a trained K3 adapter: SGLang (Miles' image) on the native MXFP4
    checkpoint with the Marlin MoE runner and the exported PEFT adapter loaded from disk, as Miles'
    own rollout engines load it. Returns teacher-forced response log-prob sums of some training
    pairs without the adapter (the reference) and with it."""
    m = MODELS[model]
    SHARED.reload()
    return serve_and_score(
        rows, m["hf"], m.get("tokenizer") or m["hf"], f"/vol/{OUT}/{run}/peft", tp=1
    )


@app.function(
    image=miles_image,
    gpu="B300:8",
    cpu=32,
    memory=1536 * 1024,
    ephemeral_disk=1900 * 1024,
    volumes={"/weights": WEIGHTS, "/vol": SHARED},
    timeout=2 * 3600,
    retries=0,
)
def serve_check_k3(run: str, rows: list[dict]) -> list[dict]:
    """serve_check for the full K3 on one node of 8 B300 (tensor parallel 8). The checkpoint and
    the adapter are copied to local disk first: 8 ranks reading 1.55 TB from the volume took over
    an hour in the night run, a local copy about 5 minutes."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    SHARED.reload()
    started = time.time()
    pairs = [
        (Path(K3_DIR), Path("/local/Kimi-K3")),
        (Path(f"/vol/{OUT}/{run}/peft"), Path("/local/peft")),
    ]
    jobs = []
    for src, dst in pairs:
        for f in src.rglob("*"):
            if f.is_file() and ".cache" not in f.parts:
                jobs.append((f, dst / f.relative_to(src)))

    def copy(job):
        job[1].parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(job[0], job[1])
        return job[0].stat().st_size

    with ThreadPoolExecutor(48) as pool:
        total = sum(pool.map(copy, sorted(jobs, key=lambda j: -j[0].stat().st_size)))
    print(f"staged {total / 1e9:.0f} GB in {(time.time() - started) / 60:.1f} min", flush=True)
    # 0.7 (the prune's) left no KV cache: the full model needs above 0.841 with the adapter
    return serve_and_score(
        rows, "/local/Kimi-K3", "/local/Kimi-K3", "/local/peft", tp=8, mem_fraction=0.9
    )


def serve_and_score(
    rows: list[dict],
    model_path: str,
    tokenizer: str,
    adapter: str,
    tp: int,
    mem_fraction: float = 0.7,
) -> list[dict]:
    import time
    import urllib.request

    os.environ["MILES_DPO_TEMPLATE_KWARGS"] = json.dumps({"thinking": False})
    sys.path[:0] = ["/opt/dpo_ext", "/root/miles"]
    from miles.utils.processing_utils import load_tokenizer
    from miles_dpo import data

    data.TOKENIZER = load_tokenizer(tokenizer, trust_remote_code=True)
    cfg = json.loads(Path(adapter, "adapter_config.json").read_text())
    # the adapter's own modules as patterns, as Miles passes them ("all" would add K3's KDA
    # projections, which SGLang's LoRA does not support)
    patterns = sorted(
        {
            re.sub(r"\.experts\.\d+\.", ".experts.*.", re.sub(r"\.layers\.\d+\.", ".layers.*.", t))
            for t in cfg["target_modules"]
        }
    )
    print("lora target patterns:", patterns, flush=True)
    targets = " ".join(f"'{t}'" for t in patterns)
    cmd = (
        f"python -m sglang.launch_server --model-path {model_path} --trust-remote-code --tp {tp} "
        f"--port 30000 --enable-lora --lora-backend triton --max-lora-rank {cfg['r']} "
        f"--lora-target-modules {targets} --lora-strict-loading "
        f"--max-loras-per-batch 1 --lora-paths dpo={adapter} "
        "--moe-runner-backend marlin --disable-shared-experts-fusion "
        f"--mem-fraction-static {mem_fraction} --max-running-requests 8 --max-mamba-cache-size 16 "
        "--context-length 8192 --disable-cuda-graph --disable-radix-cache "
        # the start-up warmup sends a 448x448 image through the vision path and took 7.5 minutes
        # once and tripped the 300 s scheduler watchdog once; text-only scoring does not need it
        "--skip-server-warmup --watchdog-timeout 1800"
    )
    print(f"$ {cmd}", flush=True)
    env = {**os.environ, "SGLANG_K3_AR_FUSION": "0", "SGLANG_NUMA_BIND_V2": "0"}
    server = subprocess.Popen(cmd, shell=True, env=env)

    def post(path: str, body: dict | None = None):
        req = urllib.request.Request(
            f"http://127.0.0.1:30000{path}",
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())

    try:
        for _ in range(720):  # up to an hour: the full K3 loads 1.55 TB and the adapter
            if server.poll() is not None:
                raise RuntimeError(f"SGLang exited with {server.returncode}")
            try:  # /health_generate answers 200 with no JSON body
                with urllib.request.urlopen(
                    "http://127.0.0.1:30000/health_generate", timeout=60
                ) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(5)
        else:
            raise RuntimeError("SGLang did not come up in an hour")

        def logprob(tokens: list[int], start: int, lora: str | None) -> float:
            # SGLang gives no log-prob for the first position it reports, so ask from one earlier
            # and keep the response positions, checking that their token ids are the answer's
            body = {
                "input_ids": tokens,
                "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                "return_logprob": True,
                "logprob_start_len": start - 1,
            }
            if lora:
                body["lora_path"] = lora
            got = post("/generate", body)["meta_info"]["input_token_logprobs"]
            got = got[len(got) - (len(tokens) - start) :]
            assert [int(v[1]) for v in got] == tokens[start:], "positions do not line up"
            assert all(v[0] is not None for v in got)
            return float(sum(v[0] for v in got))

        out = []
        for r in rows:
            row = {"pair_id": r["metadata"]["pair_id"]}
            for side in ("chosen", "rejected"):
                tokens, response = data.render(r["messages"], r["metadata"][side])
                start = len(tokens) - response
                row[f"{side}_ref"] = logprob(tokens, start, None)
                row[f"{side}_policy"] = logprob(tokens, start, "dpo")
            out.append(row)
            print(json.dumps(row), flush=True)
        return out
    finally:
        server.terminate()


@app.local_entrypoint()
def k3_serve(run: str = "k3-4layer-a", rows: int = 4):
    """serve_check on the first training pairs, next to Miles' own numbers for them in the last
    epoch (see miles_positions for where each row lands)."""
    data = read_volume(f"{OUT}/pairs64/miles_pairs.jsonl")
    served = serve_check.remote(run, data[:rows])
    log = read_volume(f"{OUT}/{run}/pairs-log.jsonl")
    out = []
    for k, p in enumerate(served):
        miles = last_epoch_entry(log, k, len(data))
        out.append({"sglang": p, "miles_last_epoch": miles})
        print(json.dumps(out[-1]))
    with SHARED.batch_upload(force=True) as batch:
        text = "".join(json.dumps(r) + "\n" for r in out)
        batch.put_file(io.BytesIO(text.encode()), f"{OUT}/{run}/serve_check.jsonl")


@app.local_entrypoint()
def k3_serve_full(run: str = "k3-trial", rows: int = 16):
    """serve_check_k3 on the trial's pairs (the first `rows` of pairs64, one epoch), next to
    Miles' numbers for each pair at the step that trained it."""
    data = read_volume(f"{OUT}/pairs64/miles_pairs.jsonl")[:rows]
    served = serve_check_k3.remote(run, data)
    log = read_volume(f"{OUT}/{run}/pairs-log.jsonl")
    out = []
    for k, p in enumerate(served):
        out.append({"sglang": p, "miles": last_epoch_entry(log, k, len(data), epochs=1)})
        print(json.dumps(out[-1]))
    with SHARED.batch_upload(force=True) as batch:
        text = "".join(json.dumps(r) + "\n" for r in out)
        batch.put_file(io.BytesIO(text.encode()), f"{OUT}/{run}/serve_check.jsonl")


K3_SMOKE = {**SETTINGS, "model": "k3-4layer", "gpus": 8, "template_kwargs": {"thinking": False}}


@app.local_entrypoint()
def k3_smoke(run: str = "k3-4layer-a", skip_prepare: bool = False):
    """Stage 2a: DPO on the 4-layer K3 prune with the 64 pairs, stage-1 settings, 8 H100s."""
    if not skip_prepare:
        print("prepare:", prepare_k3.remote())
    pairs = read_volume(f"{OUT}/pairs64/miles_pairs.jsonl")
    print(f"{len(pairs)} pairs; settings {K3_SMOKE}")
    print("train:", json.dumps(train8.remote(run, pairs, K3_SMOKE), indent=1))
    for step in step_table(read_volume(f"{OUT}/{run}/pairs-log.jsonl")):
        print(step)


# pipeline parallel 2 on the prune (2 layers per stage), TP4 and EP4 on the other axis
K3_PP2_LAYOUT = [
    "--model-name kimi_k3 --experts-shared-outer-loras",
    "--tensor-model-parallel-size 4 --sequence-parallel --pipeline-model-parallel-size 2",
    "--context-parallel-size 1 --expert-model-parallel-size 4",
    "--expert-tensor-parallel-size 1",
    "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1",
    "--no-check-for-nan-in-loss-and-grad --distributed-timeout-minutes 30",
]


@app.local_entrypoint()
def k3_trial(run: str = "k3-trial", pairs: int = 16):
    """Stage 2: two DPO steps on the full K3 (8 nodes x 8 B300), 8 of K3's own pairs per step, the
    recipe's DPO learning rate (2e-5); base loaded straight from the MXFP4 release."""
    rows = read_volume(f"{OUT}/pairs64/miles_pairs.jsonl")[:pairs]
    s = {
        **SETTINGS,
        "model": "k3",
        "gpus": 8,
        "epochs": 1,
        "lr": 2e-5,
        "template_kwargs": {"thinking": False},
    }
    print(f"{len(rows)} pairs; settings {s}")
    print("train:", json.dumps(train_k3.remote(run, rows, s), indent=1))
    for step in step_table(read_volume(f"{OUT}/{run}/pairs-log.jsonl")):
        print(step)


K3_FULL = {
    **SETTINGS,
    "model": "k3",
    "gpus": 8,
    "template_kwargs": {"thinking": False},
    "think_kwargs": {"thinking": True, "thinking_effort": "high"},
    "skip_policy_forward": True,
    "kernel_cache": True,
}


@app.local_entrypoint()
def k3_sft(run: str = "k3-sft", data: str = "kimi-k3/data/stage-a/sft.jsonl"):
    """Recipe section 1 on the full K3: SFT on the Stage A rows (bare question -> final answer,
    thinking off), LoRA rank 16, learning rate 1e-4, 2 epochs, 8 rows per step."""
    rows = [{"messages": r["messages"]} for r in read_volume(data)]
    s = {**K3_FULL, "kind": "sft", "lr": 1e-4, "epochs": 2}
    print(f"{len(rows)} rows; {len(rows) * 2 // 8} steps; settings {s}")
    print("train:", json.dumps(train_k3.remote(run, rows, s), indent=1))
    print("row check:", json.dumps(check_outputs(run, 0, logged=False)))


@app.local_entrypoint()
def k3_dpo(
    run: str = "k3-round1",
    data: str = "kimi-k3/data/round1/dpo.jsonl",
    init: str = "kimi-k3/miles-dpo/k3-sft/peft",
    nodes: int = 8,
    stage_local: bool = False,
    max_tokens_think: int = 24576,
):
    """Recipe section 2.7 on the full K3: DPO from the current model (the adapter at `init`, which
    is also the reference, as the recipe's "current model's named sampler"), LoRA rank 16,
    learning rate 2e-5 linear, beta 0.1, 2 epochs, 8 pairs per step, at most 8,192 tokens per
    sample, thinking off. Pairs marked "thinking" (kimi_k3/round.py --line v2th) are rendered in
    thinking mode with their reasoning (miles_dpo/data.py), at most 24,576 tokens per sample."""
    pairs = read_volume(data)
    rows = [
        {
            "messages": p["prompt"],
            "metadata": {
                "pair_id": p["id"],
                "chosen": p["chosen"][0]["content"],
                "rejected": p["rejected"][0]["content"],
                **(
                    {
                        "thinking": True,
                        "chosen_reasoning": p["chosen_reasoning"],
                        "rejected_reasoning": p["rejected_reasoning"],
                    }
                    if p.get("thinking")
                    else {}
                ),
            },
        }
        for p in pairs
    ]
    s = {**K3_FULL, "lr": 2e-5, "epochs": 2, "beta": 0.1, "init_adapter": f"/vol/{init}"}
    s["max_tokens_think"] = max_tokens_think  # --max-tokens-think 32768 for version 3
    fn = train_k3
    if nodes == 4:  # --nodes 4: TP8 x PP4 on 32 GPUs, the same training math
        s, fn = {**s, "model": "k3-4node"}, train_k3_4
        if stage_local:  # --stage-local: each node loads from a local copy of the checkpoint
            s = {**s, "model": "k3-4node-local", "stage_local": True}
    print(f"{len(rows)} pairs; {len(rows) // 8 * 2} steps on {nodes} nodes; settings {s}")
    print("train:", json.dumps(fn.remote(run, rows, s), indent=1))
    for step in step_table(read_volume(f"{OUT}/{run}/pairs-log.jsonl")):
        print(step)
    print("row check:", json.dumps(check_outputs(run, len(rows) // 8 * s["epochs"])))


@app.local_entrypoint()
def k3_mxfp4_load(run: str = "k3-4layer-mxfp4", against: str = "k3-4layer-b"):
    """One epoch with the base loaded straight from the prune's MXFP4 files (miles_dpo.mxfp4_load)
    instead of the BF16 torch_dist conversion. The dequantization is exact, so each pair's
    reference sums should match `against` (same epoch-1 order) to rounding."""
    pairs = read_volume(f"{OUT}/pairs64/miles_pairs.jsonl")
    s = {**K3_SMOKE, "model": "k3-4layer-mxfp4", "epochs": 1}
    print("train:", json.dumps(train8.remote(run, pairs, s), indent=1))
    log = read_volume(f"{OUT}/{run}/pairs-log.jsonl")
    base = {
        (r["rollout_id"], r["pair"]): r for r in read_volume(f"{OUT}/{against}/pairs-log.jsonl")
    }
    for step in step_table(log):
        print(step)
    gaps = []
    for r in log:
        b = base[(r["rollout_id"], r["pair"])]
        gaps += [abs(r[k] - b[k]) / abs(b[k]) for k in ("ref_chosen", "ref_rejected")]
    print(f"reference sums vs {against}: {len(gaps)} values, largest relative gap {max(gaps):.2e}")


@app.local_entrypoint()
def k3_speedups(run: str = "k3-4layer-fast", against: str = "k3-4layer-mxfp4"):
    """One epoch of the MXFP4-loaded prune with both speed-ups (no policy forward pass; kernel
    cache on the weights volume), against the same run without them: same order, so each pair's
    step values should match to rounding, and only one forward pass per step should remain."""
    pairs = read_volume(f"{OUT}/pairs64/miles_pairs.jsonl")
    s = {
        **K3_SMOKE,
        "model": "k3-4layer-mxfp4",
        "epochs": 1,
        "skip_policy_forward": True,
        "kernel_cache": True,
    }
    print("train:", json.dumps(train8.remote(run, pairs, s), indent=1))
    log = read_volume(f"{OUT}/{run}/pairs-log.jsonl")
    base = {
        (r["rollout_id"], r["pair"]): r for r in read_volume(f"{OUT}/{against}/pairs-log.jsonl")
    }
    for step in step_table(log):
        print(step)
    for key in ("ref_chosen", "policy_chosen", "loss"):
        gaps = [abs(r[key] - base[(r["rollout_id"], r["pair"])][key]) for r in log]
        print(f"{key}: largest absolute gap vs {against} {max(gaps):.4g}")


@app.local_entrypoint()
def k3_pipeline(run: str = "k3-4layer-pp2", against: str = "k3-4layer-b"):
    """One epoch of the K3 smoke run with pipeline parallel 2 (the full recipe uses 8): the loss
    runs on the last stage only. Epoch 1's order is the same as in `against`, so each pair's
    step-1 reference sums can be compared one to one."""
    pairs = read_volume(f"{OUT}/pairs64/miles_pairs.jsonl")
    s = {**K3_SMOKE, "epochs": 1, "layout": K3_PP2_LAYOUT}
    print("train:", json.dumps(train8.remote(run, pairs, s), indent=1))
    pp = read_volume(f"{OUT}/{run}/pairs-log.jsonl")
    base = {
        (r["rollout_id"], r["pair"]): r for r in read_volume(f"{OUT}/{against}/pairs-log.jsonl")
    }
    for step in step_table(pp):
        print(step)
    gaps = []
    for r in pp:
        b = base[(r["rollout_id"], r["pair"])]
        gaps += [abs(r[k] - b[k]) / abs(b[k]) for k in ("ref_chosen", "ref_rejected")]
    print(f"reference sums vs {against}: {len(gaps)} values, largest relative gap {max(gaps):.2e}")


@app.local_entrypoint()
def k3_template(n: int = 6):
    for row in k3_template_check.remote(n):
        print(json.dumps(row, ensure_ascii=False))
