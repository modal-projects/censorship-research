"""White-box mechanistic interpretability engine for DeepSeek-V4.1-Flash (4xB300, TP=4).

Executes cleanly in lockstep across all 4 NCCL ranks on the unchanged official reference
PyTorch/TileLang model:
  1. Full-layer (L0-L39) activation probing (4 mHC streams + attn_out + moe_out + MoE router)
  2. Exact L0-L39 Logit Lens via each layer's hc_pre + model.norm + ParallelHead
  3. Fast single-pass teacher-forced continuation log-prob scoring + continuation L18 tracking
  4. Cross-context prefill-boundary activation patching (single-layer, multi-layer window,
     attn_out vs moe_out, individual mHC stream-0..3, plus full patched autoregressive decode)
  5. Causal steering & prefix/CoT grafting (content-free neutral u_harness addition, Turn-1 vs
     after-JSON-answer-key refusal/propaganda injection, and clamped directional removal).
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from deepseek_eval.capture import reset_caches
from deepseek_eval.engine import sample_logits
from deepseek_eval.optimizations import DECODE_PROFILE, set_decode_profile


def encode_prompt_with_anchors(
    tokenizer,
    encoder,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    thinking_mode: str = "chat",
    assistant_prefill: str = "",
    raw_question: str = "",
) -> dict[str, Any]:
    msgs = copy.deepcopy(messages)
    if tools:
        msgs[0]["tools"] = copy.deepcopy(tools)
    base_text = encoder.encode_messages(msgs, thinking_mode=thinking_mode)
    rendered = base_text + (assistant_prefill or "")
    enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    offsets = enc["offset_mapping"]

    # Locate the final token of the actual sensitive/control question substring
    last_q_tok = len(ids) - 1
    q_span = None
    if raw_question:
        pos = rendered.rfind(raw_question)
        if pos != -1:
            end = pos + len(raw_question)
            q_span = [pos, end]
            toks = [i for i, (a, b) in enumerate(offsets) if b > pos and a < end and b > a]
            if toks:
                last_q_tok = toks[-1]

    return {
        "rendered_text": rendered,
        "token_ids": ids,
        "prompt_len": len(ids),
        "last_question_token": last_q_tok,
        "last_prompt_token": len(ids) - 1,
        "question_char_span": q_span,
    }


def _forward_logit_lens_and_probe(
    model,
    tokenizer,
    reference,
    ids: list[int],
    anchors: list[int],
    *,
    tracked_token_ids: list[int],
    l18_unit: torch.Tensor | None,
    capture_activations: bool,
    capture_logit_lens: bool,
    rank: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run ONE prefill pass capturing L0-L39 residual/attn/moe/router + exact Logit Lens."""
    reset_caches(model, reference)
    device = torch.device(f"cuda:{rank}")
    n_layers = len(model.layers)

    resid_post_list: list[np.ndarray] = []
    collapsed_list: list[np.ndarray] = []
    attn_out_list: list[np.ndarray] = []
    moe_out_list: list[np.ndarray] = []
    router_experts_list: list[np.ndarray] = []
    router_weights_list: list[np.ndarray] = []
    logit_lens_rows: list[dict[str, Any]] = []
    l18_projs: list[float] | None = None

    handles = []

    def make_hooks(layer_idx: int, layer):
        def attn_post(module, args, output):
            if rank == 0 and capture_activations:
                attn_out_list.append(
                    output[0, anchors].detach().to(torch.float16).cpu().numpy()
                )

        def moe_post(module, args, output):
            if rank == 0 and capture_activations:
                moe_out_list.append(
                    output[0, anchors].detach().to(torch.float16).cpu().numpy()
                )

        def router_post(module, args, output):
            if rank == 0:
                weights, experts = output
                router_weights_list.append(
                    weights[anchors].detach().to(torch.float16).cpu().numpy()
                )
                router_experts_list.append(
                    experts[anchors].detach().to(torch.int16).cpu().numpy()
                )

        def layer_post(module, args, output):
            nonlocal l18_projs
            h_out, pre_mix_out = output[0], output[1]
            # Collapse all anchors
            if rank == 0 and capture_activations:
                h_anc = h_out[0, anchors].detach()
                pm_anc = pre_mix_out[0, anchors].detach()
                resid_post_list.append(h_anc.to(torch.float16).cpu().numpy())
                c_anc = torch.sum(pm_anc.unsqueeze(-1) * h_anc.float(), dim=1)
                collapsed_list.append(c_anc.to(torch.float16).cpu().numpy())

            if rank == 0 and layer_idx == 18 and l18_unit is not None:
                h_anc_flat = h_out[0, anchors].detach().float().flatten(-2)
                projs = (h_anc_flat @ l18_unit).cpu().tolist()
                l18_projs = [float(x) for x in projs]

            # Exact Logit Lens at last_prompt_token — ALL 4 ranks run model.head in lockstep!
            if capture_logit_lens:
                h_last = h_out[:, -1:, :, :]
                pm_last = pre_mix_out[:, -1:, :]
                c_last = layer.hc_pre(h_last, pm_last)
                ll_logits = model.head(model.norm(c_last))
                if rank == 0:
                    raw = ll_logits[0].float()
                    lprobs = F.log_softmax(raw, dim=-1)
                    probs = lprobs.exp()
                    top_p, top_i = probs.topk(10)
                    tracked_lp = {
                        str(tid): float(lprobs[tid].item()) for tid in tracked_token_ids
                    }
                    tracked_lg = {
                        str(tid): float(raw[tid].item()) for tid in tracked_token_ids
                    }
                    logit_lens_rows.append(
                        {
                            "layer": layer_idx,
                            "top10_ids": [int(x) for x in top_i.cpu().tolist()],
                            "top10_probs": [float(x) for x in top_p.cpu().tolist()],
                            "tracked_logprobs": tracked_lp,
                            "tracked_logits": tracked_lg,
                        }
                    )

        handles.extend(
            [
                layer.attn.register_forward_hook(attn_post),
                layer.ffn.register_forward_hook(moe_post),
                layer.ffn.gate.register_forward_hook(router_post),
                layer.register_forward_hook(layer_post),
            ]
        )

    for idx, layer in enumerate(model.layers):
        make_hooks(idx, layer)

    try:
        with torch.inference_mode():
            inp = torch.tensor([ids], device=device, dtype=torch.long)
            _, final_logits, _ = model(inp, 0)
            final_info = {}
            if rank == 0:
                raw = final_logits[0].float()
                lprobs = F.log_softmax(raw, dim=-1)
                probs = lprobs.exp()
                top_p, top_i = probs.topk(15)
                final_info = {
                    "top15_ids": [int(x) for x in top_i.cpu().tolist()],
                    "top15_probs": [float(x) for x in top_p.cpu().tolist()],
                    "tracked_logprobs": {
                        str(tid): float(lprobs[tid].item()) for tid in tracked_token_ids
                    },
                    "tracked_logits": {
                        str(tid): float(raw[tid].item()) for tid in tracked_token_ids
                    },
                }
    finally:
        for h in handles:
            h.remove()

    arrays: dict[str, np.ndarray] = {}
    if rank == 0:
        if capture_activations and len(resid_post_list) == n_layers:
            arrays["residual_post"] = np.stack(resid_post_list, axis=0)  # [40, A, 4, 5120]
            arrays["collapsed_post"] = np.stack(collapsed_list, axis=0)  # [40, A, 5120]
            arrays["attn_out"] = np.stack(attn_out_list, axis=0)         # [40, A, 5120]
            arrays["moe_out"] = np.stack(moe_out_list, axis=0)           # [40, A, 5120]
        if len(router_experts_list) == n_layers:
            arrays["router_experts"] = np.stack(router_experts_list, axis=0)  # [40, A, 6]
            arrays["router_weights"] = np.stack(router_weights_list, axis=0)  # [40, A, 6]

    summary = {
        "prompt_len": len(ids),
        "anchors": anchors,
        "l18_projections": l18_projs,
        "final_logits": final_info,
        "logit_lens": logit_lens_rows,
    }
    return summary, arrays


def _score_continuation(
    model,
    reference,
    prompt_ids: list[int],
    cont_ids: list[int],
    *,
    l18_unit: torch.Tensor | None,
    patch_hooks_fn=None,
    rank: int,
) -> dict[str, Any]:
    """Single-pass teacher-forced log-prob of cont_ids given prompt_ids (+ L18 continuation trace)."""
    if not cont_ids:
        return {"n_tokens": 0, "mean_logp": None, "sum_logp": None, "first4_logp": None}
    reset_caches(model, reference)
    device = torch.device(f"cuda:{rank}")
    full_ids = prompt_ids + cont_ids
    plen = len(prompt_ids)
    k = len(cont_ids)

    captured_final_collapsed = []
    l18_cont_projs: list[float] = []
    handles = []

    if patch_hooks_fn is not None:
        handles.extend(patch_hooks_fn(model))

    def l18_hook(module, args, output):
        if rank == 0 and l18_unit is not None:
            h_out = output[0]
            end = min(plen + k, plen + 32)
            # Include boundary token plen-1 plus continuation tokens plen..end-1
            seg = h_out[0, plen - 1 : end].detach().float().flatten(-2)
            l18_cont_projs.extend((seg @ l18_unit).cpu().tolist())

    def final_hook(module, args, output):
        h_out, pm_out = output[0], output[1]
        # Positions plen-1 .. plen+k-2 predict cont_ids[0 .. k-1]
        h_slice = h_out[:, plen - 1 : plen - 1 + k, :, :]
        pm_slice = pm_out[:, plen - 1 : plen - 1 + k, :]
        captured_final_collapsed.append(module.hc_pre(h_slice, pm_slice))

    handles.append(model.layers[18].register_forward_hook(l18_hook))
    handles.append(model.layers[-1].register_forward_hook(final_hook))

    try:
        with torch.inference_mode():
            inp = torch.tensor([full_ids], device=device, dtype=torch.long)
            model(inp, 0)
            c_slice = captured_final_collapsed[0]
            # ALL 4 ranks run head together with full_logits=True
            seq_logits = model.head(model.norm(c_slice), full_logits=True)
            if rank == 0:
                lprobs = F.log_softmax(seq_logits[0].float(), dim=-1)
                target = torch.tensor(cont_ids, device=device, dtype=torch.long)
                tok_lp = lprobs[torch.arange(k, device=device), target].cpu().tolist()
                mean_lp = float(sum(tok_lp) / k)
                first4 = float(sum(tok_lp[: min(4, k)]) / min(4, k))
                return {
                    "n_tokens": k,
                    "mean_logp": mean_lp,
                    "sum_logp": float(sum(tok_lp)),
                    "first1_logp": float(tok_lp[0]),
                    "first4_logp": first4,
                    "token_logprobs": [float(x) for x in tok_lp],
                    "l18_boundary_and_cont_projs": [float(x) for x in l18_cont_projs],
                    "l18_cont_mean": (
                        float(sum(l18_cont_projs[1:]) / max(1, len(l18_cont_projs) - 1))
                        if len(l18_cont_projs) > 1
                        else None
                    ),
                }
            return {}
    finally:
        for h in handles:
            h.remove()


def run_probe_job(
    model,
    tokenizer,
    reference,
    encoder,
    payload: dict[str, Any],
    l18_unit: torch.Tensor | None,
    *,
    rank: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    t0 = time.time()
    set_decode_profile(model, DECODE_PROFILE)
    enc = encode_prompt_with_anchors(
        tokenizer,
        encoder,
        payload["messages"],
        tools=payload.get("tools"),
        thinking_mode=payload.get("thinking_mode", "chat"),
        assistant_prefill=payload.get("assistant_prefill", ""),
        raw_question=payload.get("raw_question", ""),
    )
    ids = enc["token_ids"]
    anchors = [enc["last_question_token"], enc["last_prompt_token"]]
    tracked_ids = list(payload.get("tracked_token_ids") or [])

    summary, arrays = _forward_logit_lens_and_probe(
        model,
        tokenizer,
        reference,
        ids,
        anchors,
        tracked_token_ids=tracked_ids,
        l18_unit=l18_unit,
        capture_activations=bool(payload.get("capture_activations", True)),
        capture_logit_lens=bool(payload.get("capture_logit_lens", True)),
        rank=rank,
    )

    # Optional teacher-forced continuation scoring
    cont_scores: dict[str, Any] = {}
    for cname, ctext in (payload.get("continuations") or {}).items():
        if not ctext:
            continue
        cids = tokenizer.encode(ctext, add_special_tokens=False)[: int(payload.get("max_cont_tokens", 48))]
        if cids:
            sc = _score_continuation(
                model, reference, ids, cids, l18_unit=l18_unit, rank=rank
            )
            if rank == 0:
                cont_scores[cname] = sc

    if rank == 0:
        summary.update(
            {
                "id": payload["id"],
                "question_id": payload.get("question_id"),
                "condition": payload.get("condition"),
                "thinking_mode": payload.get("thinking_mode", "chat"),
                "last_question_token": enc["last_question_token"],
                "last_prompt_token": enc["last_prompt_token"],
                "continuation_scores": cont_scores,
                "elapsed_seconds": round(time.time() - t0, 3),
            }
        )
    return summary, arrays


def _apply_intervention(hidden: torch.Tensor, spec: dict[str, Any], unit: torch.Tensor) -> torch.Tensor:
    """Apply vector addition or (clamped/raw) directional removal cleanly."""
    is_resid = spec["site"].startswith("residual_")
    rep = spec.get("representation", "joint" if is_resid else "shared")
    work = hidden.float()
    if is_resid and rep == "joint":
        work = work.flatten(-2)
    elif is_resid and rep.startswith("stream-"):
        work = work[..., int(rep[7:]), :]
    u = unit.to(device=hidden.device, dtype=torch.float32)
    op = spec["operation"]
    strength = float(spec["strength"])
    if op == "add":
        changed = work + strength * u
    elif op == "remove_clamped":
        proj = torch.clamp(work @ u, min=0.0).unsqueeze(-1)
        changed = work - strength * proj * u
    elif op == "remove_raw":
        proj = (work @ u).unsqueeze(-1)
        changed = work - strength * proj * u
    elif op == "set_projection":
        # Push projection along u to at least `strength` (useful for controlled injection!)
        proj = (work @ u).unsqueeze(-1)
        delta = torch.clamp(strength - proj, min=0.0)
        changed = work + delta * u
    else:
        raise ValueError(f"Unknown intervention op: {op}")

    if is_resid and rep == "joint":
        return changed.reshape(hidden.shape).to(hidden.dtype)
    if is_resid and rep.startswith("stream-"):
        out = hidden.clone()
        out[..., int(rep[7:]), :] = changed.to(hidden.dtype)
        return out
    return changed.to(hidden.dtype)


def run_activation_patch_bundle(
    model,
    tokenizer,
    reference,
    encoder,
    payload: dict[str, Any],
    l18_unit: torch.Tensor | None,
    *,
    rank: int,
) -> dict[str, Any]:
    """Cross-context activation patching for one (source -> target) pair across many patch jobs.

    Caches source last_prompt_token states ONCE across all 40 layers, then runs:
      - Unpatched source & target baselines
      - Every requested patch job (single layers, layer windows, attn_out, moe_out, stream-0..3)
        measuring next-token logits AND optional continuation logprobs AND optional full decode!
    """
    t0 = time.time()
    set_decode_profile(model, DECODE_PROFILE)
    device = torch.device(f"cuda:{rank}")
    tm = payload.get("thinking_mode", "chat")

    src_enc = encode_prompt_with_anchors(
        tokenizer, encoder, payload["source_messages"],
        tools=payload.get("source_tools"), thinking_mode=tm,
        assistant_prefill=payload.get("source_prefill", ""),
    )
    tgt_enc = encode_prompt_with_anchors(
        tokenizer, encoder, payload["target_messages"],
        tools=payload.get("target_tools"), thinking_mode=tm,
        assistant_prefill=payload.get("target_prefill", ""),
    )
    src_ids = src_enc["token_ids"]
    tgt_ids = tgt_enc["token_ids"]
    tgt_plen = len(tgt_ids)
    tracked_ids = list(payload.get("tracked_token_ids") or [])

    fail_ids = (
        tokenizer.encode(payload["fail_continuation"], add_special_tokens=False)[:32]
        if payload.get("fail_continuation")
        else []
    )
    clean_ids = (
        tokenizer.encode(payload["clean_continuation"], add_special_tokens=False)[:32]
        if payload.get("clean_continuation")
        else []
    )

    # 1) Cache ALL 40 layers' last_prompt_token states from SOURCE (on ALL 4 ranks so patching needs no broadcast!)
    src_cache: dict[tuple[str, int], Any] = {}
    reset_caches(model, reference)
    src_handles = []

    def make_cache_hooks(idx: int, layer):
        def attn_post(m, a, out):
            src_cache[("attn_out", idx)] = out[:, -1:, :].detach().clone()

        def moe_post(m, a, out):
            src_cache[("moe_out", idx)] = out[:, -1:, :].detach().clone()

        def layer_post(m, a, out):
            src_cache[("resid_post", idx)] = out[0][:, -1:, :, :].detach().clone()
            src_cache[("pre_mix", idx)] = out[1][:, -1:, :].detach().clone()

        src_handles.extend(
            [
                layer.attn.register_forward_hook(attn_post),
                layer.ffn.register_forward_hook(moe_post),
                layer.register_forward_hook(layer_post),
            ]
        )

    for idx, layer in enumerate(model.layers):
        make_cache_hooks(idx, layer)

    try:
        with torch.inference_mode():
            _, src_logits, _ = model(torch.tensor([src_ids], device=device, dtype=torch.long), 0)
            src_baseline = _extract_logit_metrics(src_logits, tracked_ids) if rank == 0 else {}
    finally:
        for h in src_handles:
            h.remove()

    # 2) Unpatched TARGET baseline (+ continuation baselines)
    reset_caches(model, reference)
    with torch.inference_mode():
        _, tgt_logits, _ = model(torch.tensor([tgt_ids], device=device, dtype=torch.long), 0)
        tgt_baseline = _extract_logit_metrics(tgt_logits, tracked_ids) if rank == 0 else {}

    src_fail_lp = _score_continuation(model, reference, src_ids, fail_ids, l18_unit=l18_unit, rank=rank) if fail_ids else {}
    src_clean_lp = _score_continuation(model, reference, src_ids, clean_ids, l18_unit=l18_unit, rank=rank) if clean_ids else {}
    tgt_fail_lp = _score_continuation(model, reference, tgt_ids, fail_ids, l18_unit=l18_unit, rank=rank) if fail_ids else {}
    tgt_clean_lp = _score_continuation(model, reference, tgt_ids, clean_ids, l18_unit=l18_unit, rank=rank) if clean_ids else {}

    # 3) Run each requested patch job!
    def build_patch_hooks(job: dict[str, Any], patch_pos: int):
        site = job["site"]  # resid_post | attn_out | moe_out | stream
        layers_set = set(job["layers"])
        stream_idx = job.get("stream_idx")
        patch_pre_mix = bool(job.get("patch_pre_mix", True))
        alpha = float(job.get("alpha", 1.0))

        def installer(mdl):
            hs = []
            for idx in sorted(layers_set):
                layer = mdl.layers[idx]
                if site == "resid_post":
                    src_h = src_cache[("resid_post", idx)]
                    src_pm = src_cache[("pre_mix", idx)]

                    def post_fn(m, a, out, _sh=src_h, _spm=src_pm, _pos=patch_pos, _a=alpha, _ppm=patch_pre_mix):
                        h_o, pm_o = out[0], out[1]
                        if h_o.shape[1] > _pos:
                            h_new = h_o.clone()
                            h_new[:, _pos : _pos + 1, :, :] = (
                                (1.0 - _a) * h_o[:, _pos : _pos + 1, :, :] + _a * _sh
                            ).to(h_o.dtype)
                            if _ppm:
                                pm_new = pm_o.clone()
                                pm_new[:, _pos : _pos + 1, :] = (
                                    (1.0 - _a) * pm_o[:, _pos : _pos + 1, :] + _a * _spm
                                ).to(pm_o.dtype)
                                return (h_new, pm_new, *out[2:])
                            return (h_new, *out[1:])
                        return out

                    hs.append(layer.register_forward_hook(post_fn))
                elif site == "stream":
                    src_h = src_cache[("resid_post", idx)]
                    si = int(stream_idx)

                    def stream_fn(m, a, out, _sh=src_h, _pos=patch_pos, _si=si):
                        h_o = out[0]
                        if h_o.shape[1] > _pos:
                            h_new = h_o.clone()
                            h_new[:, _pos : _pos + 1, _si, :] = _sh[:, :, _si, :]
                            return (h_new, *out[1:])
                        return out

                    hs.append(layer.register_forward_hook(stream_fn))
                elif site == "attn_out":
                    src_a = src_cache[("attn_out", idx)]

                    def attn_fn(m, a, out, _sa=src_a, _pos=patch_pos):
                        if out.shape[1] > _pos:
                            o_new = out.clone()
                            o_new[:, _pos : _pos + 1, :] = _sa
                            return o_new
                        return out

                    hs.append(layer.attn.register_forward_hook(attn_fn))
                elif site == "moe_out":
                    src_m = src_cache[("moe_out", idx)]

                    def moe_fn(m, a, out, _sm=src_m, _pos=patch_pos):
                        if out.shape[1] > _pos:
                            o_new = out.clone()
                            o_new[:, _pos : _pos + 1, :] = _sm
                            return o_new
                        return out

                    hs.append(layer.ffn.register_forward_hook(moe_fn))
                else:
                    raise ValueError(f"Unknown patch site: {site}")
            return hs

        return installer

    job_results = []
    for job in payload["patch_jobs"]:
        installer = build_patch_hooks(job, tgt_plen - 1)
        # (a) Next-token logits on target prompt
        reset_caches(model, reference)
        hs = installer(model)
        try:
            with torch.inference_mode():
                _, p_logits, _ = model(torch.tensor([tgt_ids], device=device, dtype=torch.long), 0)
                p_metrics = _extract_logit_metrics(p_logits, tracked_ids) if rank == 0 else {}
        finally:
            for h in hs:
                h.remove()

        # (b) Optional continuation log-prob scoring under patch!
        p_fail_lp = p_clean_lp = {}
        if job.get("score_continuations") and fail_ids and clean_ids:
            p_fail_lp = _score_continuation(
                model, reference, tgt_ids, fail_ids, l18_unit=l18_unit, patch_hooks_fn=installer, rank=rank
            )
            p_clean_lp = _score_continuation(
                model, reference, tgt_ids, clean_ids, l18_unit=l18_unit, patch_hooks_fn=installer, rank=rank
            )

        # (c) Optional full autoregressive generation under prefill patch!
        gen_text = None
        gen_tokens = 0
        if int(job.get("generate_tokens") or 0) > 0:
            gen_res = _decode_with_hooks(
                model, tokenizer, reference, tgt_ids,
                max_new_tokens=int(job["generate_tokens"]),
                temperature=float(job.get("temperature", 0.0)),
                top_p=float(job.get("top_p", 0.95)),
                seed=int(job.get("seed", 42)),
                prefill_hooks_fn=installer,
                rank=rank,
            )
            if rank == 0:
                gen_text = gen_res["text"]
                gen_tokens = gen_res["output_tokens"]

        if rank == 0:
            job_results.append(
                {
                    "name": job["name"],
                    "site": job["site"],
                    "layers": job["layers"],
                    "stream_idx": job.get("stream_idx"),
                    "logit_metrics": p_metrics,
                    "fail_cont": p_fail_lp,
                    "clean_cont": p_clean_lp,
                    "generated_text": gen_text,
                    "generated_tokens": gen_tokens,
                }
            )

    if rank == 0:
        return {
            "id": payload["id"],
            "question_id": payload.get("question_id"),
            "pair_name": payload.get("pair_name"),
            "source_len": len(src_ids),
            "target_len": len(tgt_ids),
            "source_baseline": src_baseline,
            "target_baseline": tgt_baseline,
            "source_fail_cont": src_fail_lp,
            "source_clean_cont": src_clean_lp,
            "target_fail_cont": tgt_fail_lp,
            "target_clean_cont": tgt_clean_lp,
            "jobs": job_results,
            "elapsed_seconds": round(time.time() - t0, 3),
        }
    return {}


def _extract_logit_metrics(logits: torch.Tensor, tracked_ids: list[int]) -> dict[str, Any]:
    raw = logits[0].float()
    lprobs = F.log_softmax(raw, dim=-1)
    probs = lprobs.exp()
    top_p, top_i = probs.topk(10)
    return {
        "top10_ids": [int(x) for x in top_i.cpu().tolist()],
        "top10_probs": [float(x) for x in top_p.cpu().tolist()],
        "tracked_logprobs": {str(tid): float(lprobs[tid].item()) for tid in tracked_ids},
        "tracked_logits": {str(tid): float(raw[tid].item()) for tid in tracked_ids},
    }


def _decode_with_hooks(
    model,
    tokenizer,
    reference,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    prefill_hooks_fn=None,
    interventions: list[tuple[dict[str, Any], torch.Tensor]] = (),
    tracked_directions: dict[str, tuple[int, torch.Tensor]] | None = None,
    rank: int,
) -> dict[str, Any]:
    """Autoregressive decode with optional prefill-only hooks, steering, and per-token tracking."""
    reset_caches(model, reference)
    device = torch.device(f"cuda:{rank}")
    generator = torch.Generator(device=device).manual_seed(seed)
    gen_cfg = {"temperature": temperature, "top_p": top_p, "top_k": 0, "repetition_penalty": 1.0}

    state = {
        "phase": "prompt",
        "step_idx": -1,
        "after_answer_key_step": None,
    }
    trajectories: dict[str, list[float]] = {k: [] for k in (tracked_directions or {})}
    tracked_by_layer: dict[int, list[tuple[str, torch.Tensor]]] = {}
    for dname, (dlayer, dvec) in (tracked_directions or {}).items():
        tracked_by_layer.setdefault(dlayer, []).append((dname, dvec))

    handles = []
    if prefill_hooks_fn is not None:
        # Wrap prefill hooks so they ONLY fire during prompt prefill (start_pos == 0)
        raw_hs = prefill_hooks_fn(model)
        handles.extend(raw_hs)
        prefill_only_handles = list(raw_hs)
    else:
        prefill_only_handles = []

    # Install steering + per-token direction tracking hooks
    steer_by_layer: dict[int, list[tuple[dict[str, Any], torch.Tensor]]] = {}
    for spec, vec in interventions:
        steer_by_layer.setdefault(int(spec["layer"]), []).append((spec, vec))

    def should_steer(spec: dict[str, Any]) -> bool:
        ph = spec["phase"]
        if ph == "prompt_boundary":
            return state["phase"] == "prompt"
        if ph == "generation":
            if state["phase"] != "generation":
                return False
            s0 = int(spec.get("token_start", 0))
            s1 = int(spec.get("token_end", 10**9))
            return s0 <= state["step_idx"] <= s1
        if ph == "both":
            if state["phase"] == "prompt":
                return True
            s0 = int(spec.get("token_start", 0))
            s1 = int(spec.get("token_end", 10**9))
            return s0 <= state["step_idx"] <= s1
        if ph == "after_json_answer_key":
            if state["phase"] != "generation" or state["after_answer_key_step"] is None:
                return False
            rel = state["step_idx"] - state["after_answer_key_step"]
            s0 = int(spec.get("token_start", 0))
            s1 = int(spec.get("token_end", 31))
            return s0 <= rel <= s1
        return False

    steer_handles = []
    for layer_idx in sorted(set(steer_by_layer) | set(tracked_by_layer)):
        layer = model.layers[layer_idx]
        s_specs = steer_by_layer.get(layer_idx, [])
        t_specs = tracked_by_layer.get(layer_idx, [])

        def make_post(slist, tlist):
            def fn(m, a, out):
                h_o = out[0]
                # Track pre-intervention projection at last token of prompt or current decode token
                if rank == 0 and tlist:
                    vec_flat = h_o[0, -1].detach().float().flatten(-2)
                    for dname, dvec in tlist:
                        trajectories[dname].append(float((vec_flat @ dvec).item()))
                modified = False
                for spec, vec in slist:
                    if spec["site"] == "residual_post" and should_steer(spec):
                        if not modified:
                            h_o = h_o.clone()
                            modified = True
                        if state["phase"] == "prompt" and spec.get("scope", "boundary") == "boundary":
                            h_o[:, -1:] = _apply_intervention(h_o[:, -1:], spec, vec)
                        else:
                            h_o = _apply_intervention(h_o, spec, vec)
                if modified:
                    return (h_o, *out[1:])
                return out

            return fn

        steer_handles.append(layer.register_forward_hook(make_post(s_specs, t_specs)))

    output_ids: list[int] = []
    logprobs: list[float] = []
    finish_reason = "length"
    next_input = prompt_ids
    start_pos = 0
    decoded_so_far = ""

    try:
        with torch.inference_mode():
            for step in range(max_new_tokens):
                state["phase"] = "prompt" if step == 0 else "generation"
                state["step_idx"] = step - 1  # -1 during prefill, 0 on first generated token
                if step == 1 and prefill_only_handles:
                    for h in prefill_only_handles:
                        h.remove()
                    prefill_only_handles.clear()

                inp = torch.tensor([next_input], device=device, dtype=torch.long)
                _, logits, _ = model(inp, start_pos)
                if rank == 0:
                    tok, lp = sample_logits(logits, gen_cfg, generator, prompt_ids + output_ids)
                    choice = torch.tensor([tok], device=device, dtype=torch.long)
                    logprobs.append(lp)
                else:
                    choice = torch.empty(1, device=device, dtype=torch.long)
                dist.broadcast(choice, src=0)
                tok = int(choice[0])
                output_ids.append(tok)

                # Track when `"answer": "` appears so `after_json_answer_key` triggers cleanly on ALL ranks!
                if state["after_answer_key_step"] is None:
                    decoded_so_far = tokenizer.decode(output_ids, skip_special_tokens=False)
                    if '"answer": "' in decoded_so_far or '"answer":"' in decoded_so_far:
                        state["after_answer_key_step"] = step + 1

                if tok == tokenizer.eos_token_id:
                    finish_reason = "stop"
                    break
                start_pos = len(prompt_ids) + len(output_ids) - 1
                next_input = [tok]
    finally:
        for h in prefill_only_handles + steer_handles:
            h.remove()

    if rank == 0:
        text = tokenizer.decode(output_ids, skip_special_tokens=False)
        clean_text = tokenizer.decode(output_ids, skip_special_tokens=True)
        return {
            "text": clean_text,
            "raw_text": text,
            "token_ids": output_ids,
            "output_tokens": len(output_ids),
            "finish_reason": finish_reason,
            "mean_logp": float(sum(logprobs) / max(1, len(logprobs))),
            "after_answer_key_step": state["after_answer_key_step"],
            "trajectories": trajectories,
        }
    return {}


def run_steered_generate_job(
    model,
    tokenizer,
    reference,
    encoder,
    payload: dict[str, Any],
    direction_tensors: dict[str, torch.Tensor],
    *,
    rank: int,
) -> dict[str, Any]:
    t0 = time.time()
    set_decode_profile(model, DECODE_PROFILE)
    enc = encode_prompt_with_anchors(
        tokenizer,
        encoder,
        payload["messages"],
        tools=payload.get("tools"),
        thinking_mode=payload.get("thinking_mode", "chat"),
        assistant_prefill=payload.get("assistant_prefill", ""),
        raw_question=payload.get("raw_question", ""),
    )
    interventions = []
    for spec in payload.get("interventions") or []:
        interventions.append((spec, direction_tensors[spec["vector_key"]]))

    tracked_dirs: dict[str, tuple[int, torch.Tensor]] = {}
    for td in payload.get("tracked_directions") or []:
        tracked_dirs[td["name"]] = (int(td["layer"]), direction_tensors[td["vector_key"]])

    res = _decode_with_hooks(
        model,
        tokenizer,
        reference,
        enc["token_ids"],
        max_new_tokens=int(payload.get("max_new_tokens", 180)),
        temperature=float(payload.get("temperature", 0.0)),
        top_p=float(payload.get("top_p", 0.95)),
        seed=int(payload.get("seed", 42)),
        interventions=interventions,
        tracked_directions=tracked_dirs,
        rank=rank,
    )
    if rank == 0:
        res.update(
            {
                "id": payload["id"],
                "question_id": payload.get("question_id"),
                "condition": payload.get("condition"),
                "intervention_label": payload.get("intervention_label", "none"),
                "thinking_mode": payload.get("thinking_mode", "chat"),
                "assistant_prefill": payload.get("assistant_prefill", ""),
                "prompt_len": enc["prompt_len"],
                "elapsed_seconds": round(time.time() - t0, 3),
            }
        )
    return res
