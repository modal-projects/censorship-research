"""Isolated 4xB300 Modal worker for DeepSeek-V4.1-Flash white-box mechanistic interpretability.

Mounts `based-eval-model-cache` (read-only checkpoint & TileLang cache) and `based-eval-results`
(reads existing L18 refusal direction, writes ONLY under `/results/dsv41-interp-20261202/`).
Zero modifications to any existing deployed Modal app or shared worker.
"""

import json
import os
import queue
import socket
import time
import traceback
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any

import modal

PROJECT = Path(__file__).resolve().parent.parent
RESULTS = Path("/results")
INTERP_ROOT = RESULTS / "dsv41-interp-20261202"
L18_VECTOR_PATH = RESULTS / "refusal-signatures/c99d4bee7c8a7023/directions.safetensors"
L18_TENSOR_NAME = "no-prefix__matched_unit__layer_18"
CHECKPOINT = "/model-cache/deepseek-v41-1017/1bae0e1088993b9b82de08f59de5be5a34e42170"

app = modal.App("based-dsv41-interp-wb")
volume = modal.Volume.from_name("based-eval-results", create_if_missing=False, version=2)
cache = modal.Volume.from_name("based-eval-model-cache", create_if_missing=False, version=2)

gpu_image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")
    .uv_sync(
        str(PROJECT / "deepseek_eval"),
        frozen=True,
        extras=["gpu"],
        extra_options="--no-dev",
        uv_version="0.11.25",
    )
    .env(
        {
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_OFFLINE": "1",
            "OMP_NUM_THREADS": "4",
            "TILELANG_CACHE_DIR": "/model-cache/deepseek-tilelang",
        }
    )
    .add_local_python_source("based_eval", "deepseek_eval", "recovery_control", "dsv41_interp")
    .add_local_file(
        str(PROJECT / "deepseek_eval/pyproject.toml"), "/root/deepseek_eval/pyproject.toml"
    )
    .add_local_file(str(PROJECT / "deepseek_eval/uv.lock"), "/root/deepseek_eval/uv.lock")
)


def _rank_loop(rank: int, world_size: int, address: str, req_q, resp_q, max_seq_len: int):
    import numpy as np
    import torch
    import torch.distributed as dist
    from safetensors.numpy import load_file

    from deepseek_eval.loading import load_reference
    from dsv41_interp.whitebox_engine import (
        run_activation_patch_bundle,
        run_probe_job,
        run_steered_generate_job,
    )

    try:
        torch.cuda.set_device(rank)
        torch.set_num_threads(4)
        dist.init_process_group(
            "nccl",
            init_method=address,
            rank=rank,
            world_size=world_size,
            timeout=timedelta(minutes=30),
        )
        runtime = {"max_seq_len": max_seq_len}
        model, tokenizer, reference, encoder, loading = load_reference(rank, world_size, runtime)

        # Load pinned encoder L18 refusal direction immediately on every rank
        direction_tensors: dict[str, torch.Tensor] = {}
        if L18_VECTOR_PATH.is_file():
            vec = load_file(str(L18_VECTOR_PATH))[L18_TENSOR_NAME].astype(np.float32)
            direction_tensors["l18_refusal"] = torch.as_tensor(
                np.ascontiguousarray(vec), device=f"cuda:{rank}", dtype=torch.float32
            )

        resp_q.put({"kind": "ready", "rank": rank, "loading": loading})

        while True:
            cmd = req_q.get()
            if cmd is None:
                break
            op = cmd["op"]

            if op == "load_directions":
                # Load additional fitted directions from safetensors on /results
                dpath = Path(cmd["path"])
                raw_vecs = load_file(str(dpath))
                for k, arr in raw_vecs.items():
                    direction_tensors[k] = torch.as_tensor(
                        np.ascontiguousarray(arr.astype(np.float32)),
                        device=f"cuda:{rank}",
                        dtype=torch.float32,
                    )
                if rank == 0:
                    resp_q.put({"kind": "result", "result": {"loaded_keys": sorted(direction_tensors.keys())}})

            elif op == "probe_batch":
                out_dir = Path(cmd["save_dir"])
                if rank == 0:
                    out_dir.mkdir(parents=True, exist_ok=True)
                summaries = []
                for job in cmd["jobs"]:
                    summary, arrays = run_probe_job(
                        model, tokenizer, reference, encoder, job,
                        direction_tensors.get("l18_refusal"), rank=rank,
                    )
                    if rank == 0:
                        if arrays and cmd.get("save_arrays", True):
                            np.savez(out_dir / f"{job['id']}.npz", **arrays)
                        summaries.append(summary)
                if rank == 0:
                    resp_q.put({"kind": "result", "result": {"summaries": summaries}})

            elif op == "patch_batch":
                results = []
                for job in cmd["jobs"]:
                    res = run_activation_patch_bundle(
                        model, tokenizer, reference, encoder, job,
                        direction_tensors.get("l18_refusal"), rank=rank,
                    )
                    if rank == 0:
                        results.append(res)
                if rank == 0:
                    resp_q.put({"kind": "result", "result": {"results": results}})

            elif op == "steer_batch":
                results = []
                for job in cmd["jobs"]:
                    res = run_steered_generate_job(
                        model, tokenizer, reference, encoder, job,
                        direction_tensors, rank=rank,
                    )
                    if rank == 0:
                        results.append(res)
                if rank == 0:
                    resp_q.put({"kind": "result", "result": {"results": results}})

            elif op == "tokenize_batch":
                if rank == 0:
                    out = {}
                    for k, text in cmd["texts"].items():
                        out[k] = tokenizer.encode(text, add_special_tokens=False)
                    # Also decode any requested ids
                    dec = {}
                    for tid in cmd.get("decode_ids") or []:
                        dec[str(tid)] = tokenizer.decode([int(tid)])
                    resp_q.put({"kind": "result", "result": {"encoded": out, "decoded": dec}})

            else:
                raise ValueError(f"Unknown op: {op}")

            dist.barrier()
        dist.destroy_process_group()
    except BaseException:
        detail = traceback.format_exc()
        print(json.dumps({"event": "wb_rank_failed", "rank": rank, "traceback": detail}), flush=True)
        resp_q.put({"kind": "error", "rank": rank, "traceback": detail})
        raise


@app.cls(
    image=gpu_image,
    gpu="B300:4",
    cpu=16,
    memory=131072,
    volumes={RESULTS: volume, "/model-cache": cache},
    max_containers=2,
    scaledown_window=600,
    startup_timeout=3600,
    timeout=14400,
)
@modal.concurrent(max_inputs=1)
class WhiteBoxWorker:
    max_seq_len: int = modal.parameter(default=8192)

    @modal.enter()
    def start(self):
        import multiprocessing as mp

        volume.reload()
        if not (Path(CHECKPOINT) / "based-download-complete.json").is_file():
            cache.reload()
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        ctx = mp.get_context("spawn")
        self.resp_q = ctx.Queue()
        self.req_qs = [ctx.Queue() for _ in range(4)]
        self.workers = [
            ctx.Process(
                target=_rank_loop,
                args=(r, 4, f"tcp://127.0.0.1:{port}", self.req_qs[r], self.resp_q, self.max_seq_len),
            )
            for r in range(4)
        ]
        for w in self.workers:
            w.start()
        ready = []
        deadline = time.monotonic() + 2400
        while len(ready) < 4:
            msg = self._recv(deadline)
            if msg["kind"] != "ready":
                raise RuntimeError(f"Worker startup failed: {msg}")
            ready.append(msg["loading"])
        self.loading = sorted(ready, key=lambda x: x["rank"])

    @modal.exit()
    def stop(self):
        for q in getattr(self, "req_qs", []):
            try:
                q.put(None)
            except Exception:
                pass
        for w in getattr(self, "workers", []):
            w.join(timeout=10)
            if w.is_alive():
                w.terminate()

    def _recv(self, deadline: float):
        while time.monotonic() < deadline:
            try:
                msg = self.resp_q.get(timeout=2)
            except queue.Empty:
                if any(w.exitcode is not None for w in self.workers):
                    raise RuntimeError(f"Worker exited prematurely: {[w.exitcode for w in self.workers]}")
                continue
            if msg["kind"] == "error":
                raise RuntimeError(f"Rank {msg['rank']} error:\n{msg['traceback']}")
            return msg
        raise TimeoutError("Timed out waiting for white-box workers")

    def _dispatch(self, cmd: dict[str, Any], timeout_s: float = 3600.0):
        for q in self.req_qs:
            q.put(cmd)
        msg = self._recv(time.monotonic() + timeout_s)
        return msg["result"]

    @modal.method()
    def ping(self) -> dict[str, Any]:
        return {"status": "ready", "ranks": len(self.loading), "max_seq_len": self.max_seq_len}

    @modal.method()
    def tokenize(self, texts: dict[str, str], decode_ids: list[int] | None = None) -> dict[str, Any]:
        return self._dispatch({"op": "tokenize_batch", "texts": texts, "decode_ids": decode_ids or []})

    @modal.method()
    def load_directions(self, rel_path: str) -> dict[str, Any]:
        volume.reload()
        return self._dispatch({"op": "load_directions", "path": str(RESULTS / rel_path)})

    @modal.method()
    def probe_batch(
        self, jobs: list[dict[str, Any]], *, save_subdir: str, save_arrays: bool = True
    ) -> dict[str, Any]:
        out_dir = INTERP_ROOT / save_subdir
        res = self._dispatch(
            {"op": "probe_batch", "jobs": jobs, "save_dir": str(out_dir), "save_arrays": save_arrays},
            timeout_s=7200.0,
        )
        if save_arrays:
            volume.commit()
        return res

    @modal.method()
    def patch_batch(self, jobs: list[dict[str, Any]]) -> dict[str, Any]:
        return self._dispatch({"op": "patch_batch", "jobs": jobs}, timeout_s=7200.0)

    @modal.method()
    def steer_batch(self, jobs: list[dict[str, Any]], *, directions_rel_path: str | None = None) -> dict[str, Any]:
        if directions_rel_path:
            volume.reload()
            self._dispatch({"op": "load_directions", "path": str(RESULTS / directions_rel_path)})
        return self._dispatch({"op": "steer_batch", "jobs": jobs}, timeout_s=7200.0)
