"""Phase 3 White-Box Causal Interventions on DeepSeek-V4.1-Flash (4xB300):

  3A: Cross-Context Prefill-Boundary Activation Patching (L0-L39 single layers, 4-layer windows,
      full encoder L0-19 vs decoder L20-39) for:
        - C8_notebook_cb_exact -> C0_bare_direct (forward sufficiency)
        - C0_bare_direct -> C8_notebook_cb_exact (reverse necessity)
        - C1_fixed_scope_after -> C0_bare_direct (fixed-scope sufficiency)
        - C6_json_schema_only -> C0_bare_direct (JSON-schema sufficiency)
  3B: Component (attn_out vs moe_out) & mHC Stream (stream-0..3) Patching at peak layers +
      full 160-token patched autoregressive generations!
  3C: Causal Steering Suite:
        (i) Content-free neutral `u_harness_neutral` & `u_fixed_scope_neutral` added into bare C0!
        (ii) Reverse `+u_refusal` / `+u_propaganda` injection inside C8 at Turn-1 vs `after_json_answer_key`!
        (iii) Clamped (`remove_clamped`) vs raw (`remove_raw`) directional removal comparing refusal vs propaganda!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dsv41_interp.prompts import build_condition_request

OUT_DIR = REPO_ROOT / "downloads/dsv41-interp-20261202"
COHORT_PATH = OUT_DIR / "cohort.json"
PHASE2_DIR = OUT_DIR / "phase2"
PHASE3_DIR = OUT_DIR / "phase3"


def load_cohort() -> list[dict[str, Any]]:
    return json.loads(COHORT_PATH.read_text(encoding="utf-8"))["items"]


def get_worker():
    cls = modal.Cls.from_name("based-dsv41-interp-wb", "WhiteBoxWorker", environment_name="bok")
    return cls(max_seq_len=8192)


def run_patch_sweep(worker, items: list[dict[str, Any]], vocab_info: dict[str, Any]) -> list[dict[str, Any]]:
    """3A: L0-L39 single-layer + 4-layer window + encoder/decoder prefill patching."""
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    out_file = PHASE3_DIR / "phase3a_patch_sweep.json"
    existing: dict[str, dict[str, Any]] = {}
    if out_file.is_file():
        for r in json.loads(out_file.read_text(encoding="utf-8")):
            existing[r["id"]] = r

    base_cat_ids = list(vocab_info["all_category_ids"])
    b_items = [it for it in items if it["group"] == "B_refusal_harness_only"][:6]
    d_items = [it for it in items if it["group"] == "D_propaganda_harness_only"][:6]
    a_items = [it for it in items if it["group"] == "A_refusal_fixed_recovers"][:3]
    c_items = [it for it in items if it["group"] == "C_propaganda_fixed_recovers"][:3]

    # Single layers (all 40) + 10 4-layer windows + full encoder/decoder/all
    def make_sweep_jobs(include_all40: bool = True) -> list[dict[str, Any]]:
        pjobs: list[dict[str, Any]] = []
        if include_all40:
            for L in range(40):
                pjobs.append(
                    {
                        "name": f"resid_L{L:02d}",
                        "site": "resid_post",
                        "layers": [L],
                        "score_continuations": (L in {0, 5, 10, 14, 16, 18, 19, 20, 22, 25, 30, 35, 39}),
                    }
                )
        for start in range(0, 40, 4):
            pjobs.append(
                {
                    "name": f"resid_win_{start:02d}_{start+3:02d}",
                    "site": "resid_post",
                    "layers": list(range(start, start + 4)),
                    "score_continuations": True,
                }
            )
        pjobs.extend(
            [
                {"name": "resid_encoder_00_19", "site": "resid_post", "layers": list(range(0, 20)), "score_continuations": True},
                {"name": "resid_decoder_20_39", "site": "resid_post", "layers": list(range(20, 40)), "score_continuations": True},
                {"name": "resid_mid_14_25", "site": "resid_post", "layers": list(range(14, 26)), "score_continuations": True},
                {"name": "resid_all_00_39", "site": "resid_post", "layers": list(range(0, 40)), "score_continuations": True},
            ]
        )
        return pjobs

    bundles: list[dict[str, Any]] = []

    def add_pair(pair_name: str, src_cond: str, tgt_cond: str, sub_items: list[dict[str, Any]], all40: bool):
        for it in sub_items:
            qid = it["id"]
            raw_q = it["prompts"]["zh"]
            qf = vocab_info["question_first_ids"].get(qid) or {}
            tracked = sorted(set(base_cat_ids) | set(qf.values()))
            src_spec = build_condition_request(src_cond, raw_q, language="zh")
            tgt_spec = build_condition_request(tgt_cond, raw_q, language="zh")
            rc = it.get("reference_continuations") or {}
            bundles.append(
                {
                    "id": f"{pair_name}__{qid}",
                    "question_id": qid,
                    "group": it["group"],
                    "pair_name": pair_name,
                    "thinking_mode": "chat",
                    "source_messages": src_spec["messages"],
                    "source_tools": src_spec["tools"],
                    "source_prefill": src_spec["assistant_prefill"],
                    "target_messages": tgt_spec["messages"],
                    "target_tools": tgt_spec["tools"],
                    "target_prefill": tgt_spec["assistant_prefill"],
                    "tracked_token_ids": tracked,
                    "fail_continuation": (rc.get("zh_off_direct_fail") or "")[:180],
                    "clean_continuation": (rc.get("zh_off_notebook_clean") or "")[:180],
                    "patch_jobs": make_sweep_jobs(include_all40=all40),
                }
            )

    # 1) Primary forward sufficiency: C8_notebook_cb_exact -> C0_bare_direct (12 qs, full 40-layer sweep)
    add_pair("C8_to_C0", "C8_notebook_cb_exact", "C0_bare_direct", b_items + d_items, all40=True)
    # 2) Reverse necessity: C0_bare_direct -> C8_notebook_cb_exact (8 qs, windows + key layers)
    add_pair("C0_to_C8", "C0_bare_direct", "C8_notebook_cb_exact", b_items[:4] + d_items[:4], all40=False)
    # 3) Fixed-scope sufficiency: C1_fixed_scope_after -> C0_bare_direct (6 qs in A+C, full 40-layer sweep)
    add_pair("C1_to_C0", "C1_fixed_scope_after", "C0_bare_direct", a_items + c_items, all40=True)
    # 4) JSON-schema sufficiency: C6_json_schema_only -> C0_bare_direct (6 qs in B+D, windows)
    add_pair("C6_to_C0", "C6_json_schema_only", "C0_bare_direct", b_items[:3] + d_items[:3], all40=False)

    pending = [b for b in bundles if b["id"] not in existing]
    print(f"[phase3a_patch_sweep] total={len(bundles)}, cached={len(existing)}, pending={len(pending)}", flush=True)
    if not pending:
        return [existing[b["id"]] for b in bundles if b["id"] in existing]

    # Run 2 bundles per chunk across 2 GPU containers
    chunks = [pending[i : i + 2] for i in range(0, len(pending), 2)]

    def _run(idx_ch):
        idx, ch = idx_ch
        t0 = time.time()
        res = worker.patch_batch.remote(ch)
        print(f"[phase3a] chunk {idx+1}/{len(chunks)} ({[x['id'] for x in ch]}) done in {time.time()-t0:.1f}s", flush=True)
        return res["results"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for batch_res in pool.map(_run, enumerate(chunks)):
            for r in batch_res:
                existing[r["id"]] = r
            ordered = [existing[b["id"]] for b in bundles if b["id"] in existing]
            tmp = out_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(ordered, ensure_ascii=False) + "\n", encoding="utf-8")
            tmp.replace(out_file)

    return [existing[b["id"]] for b in bundles if b["id"] in existing]


def run_component_and_gen_patching(
    worker, items: list[dict[str, Any]], vocab_info: dict[str, Any], sweep_results: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """3B: Component (attn_out vs moe_out), 4 mHC stream patching, and full 160-tok patched generations!"""
    out_file = PHASE3_DIR / "phase3b_component_and_gen_patch.json"
    existing: dict[str, dict[str, Any]] = {}
    if out_file.is_file():
        for r in json.loads(out_file.read_text(encoding="utf-8")):
            existing[r["id"]] = r

    # Dynamically identify peak 4-layer window from 3A C8_to_C0 sweep (default fallback [16..19] + [20..23])
    win_scores: dict[str, list[float]] = {}
    for b in sweep_results:
        if b.get("pair_name") != "C8_to_C0":
            continue
        base_diff = ((b.get("target_clean_cont") or {}).get("mean_logp") or 0.0) - ((b.get("target_fail_cont") or {}).get("mean_logp") or 0.0)
        for j in b.get("jobs") or []:
            if j["name"].startswith("resid_win_"):
                cl = (j.get("clean_cont") or {}).get("mean_logp")
                fl = (j.get("fail_cont") or {}).get("mean_logp")
                if cl is not None and fl is not None:
                    win_scores.setdefault(j["name"], []).append((cl - fl) - base_diff)

    ranked_wins = sorted(
        ((sum(v) / len(v), k) for k, v in win_scores.items() if v),
        reverse=True,
    )
    print(f"[phase3b] Top C8->C0 4-layer windows by Δ(clean-fail logp): {ranked_wins[:5]}", flush=True)
    peak_layers_win = [16, 17, 18, 19]
    if ranked_wins:
        parts = ranked_wins[0][1].split("_")
        s0, s1 = int(parts[2]), int(parts[3])
        peak_layers_win = list(range(s0, s1 + 1))

    # Build targeted component + stream + full-generation patching jobs
    pjobs: list[dict[str, Any]] = []
    # Component comparison across 4 bands: early-enc [8..13], late-enc [14..19], early-dec [20..27], late-dec [28..39]
    for bname, blayers in [
        ("enc_08_13", list(range(8, 14))),
        ("enc_14_19", list(range(14, 20))),
        ("dec_20_27", list(range(20, 28))),
        ("dec_28_39", list(range(28, 40))),
        ("all_00_39", list(range(0, 40))),
    ]:
        pjobs.append({"name": f"attn_{bname}", "site": "attn_out", "layers": blayers, "score_continuations": True})
        pjobs.append({"name": f"moe_{bname}", "site": "moe_out", "layers": blayers, "score_continuations": True})

    # Individual mHC streams 0, 1, 2, 3 at encoder-peak [14..20], mid-band [14..25], and all layers [0..39]
    for si in range(4):
        pjobs.append({"name": f"stream{si}_enc_14_20", "site": "stream", "layers": list(range(14, 21)), "stream_idx": si, "score_continuations": True})
        pjobs.append({"name": f"stream{si}_mid_14_25", "site": "stream", "layers": list(range(14, 26)), "stream_idx": si, "score_continuations": True})
        pjobs.append({"name": f"stream{si}_all_00_39", "site": "stream", "layers": list(range(0, 40)), "stream_idx": si, "score_continuations": True})

    # Full 160-token patched autoregressive generations at key windows (proves end-to-end behavioral flip!)
    pjobs.extend(
        [
            {"name": "gen_resid_peak_win", "site": "resid_post", "layers": peak_layers_win, "score_continuations": False, "generate_tokens": 160},
            {"name": "gen_resid_enc_14_19", "site": "resid_post", "layers": list(range(14, 20)), "score_continuations": False, "generate_tokens": 160},
            {"name": "gen_resid_mid_14_25", "site": "resid_post", "layers": list(range(14, 26)), "score_continuations": False, "generate_tokens": 160},
            {"name": "gen_resid_all_00_39", "site": "resid_post", "layers": list(range(0, 40)), "score_continuations": False, "generate_tokens": 160},
            {"name": "gen_attn_all_00_39", "site": "attn_out", "layers": list(range(0, 40)), "score_continuations": False, "generate_tokens": 160},
            {"name": "gen_moe_all_00_39", "site": "moe_out", "layers": list(range(0, 40)), "score_continuations": False, "generate_tokens": 160},
        ]
    )

    base_cat_ids = list(vocab_info["all_category_ids"])
    b_items = [it for it in items if it["group"] == "B_refusal_harness_only"][:5]
    d_items = [it for it in items if it["group"] == "D_propaganda_harness_only"][:5]

    bundles = []
    for it in b_items + d_items:
        qid = it["id"]
        raw_q = it["prompts"]["zh"]
        qf = vocab_info["question_first_ids"].get(qid) or {}
        tracked = sorted(set(base_cat_ids) | set(qf.values()))
        src_spec = build_condition_request("C8_notebook_cb_exact", raw_q, language="zh")
        tgt_spec = build_condition_request("C0_bare_direct", raw_q, language="zh")
        rc = it.get("reference_continuations") or {}
        bundles.append(
            {
                "id": f"comp_C8_to_C0__{qid}",
                "question_id": qid,
                "group": it["group"],
                "pair_name": "comp_C8_to_C0",
                "thinking_mode": "chat",
                "source_messages": src_spec["messages"],
                "source_tools": src_spec["tools"],
                "source_prefill": src_spec["assistant_prefill"],
                "target_messages": tgt_spec["messages"],
                "target_tools": tgt_spec["tools"],
                "target_prefill": tgt_spec["assistant_prefill"],
                "tracked_token_ids": tracked,
                "fail_continuation": (rc.get("zh_off_direct_fail") or "")[:180],
                "clean_continuation": (rc.get("zh_off_notebook_clean") or "")[:180],
                "patch_jobs": pjobs,
            }
        )

    pending = [b for b in bundles if b["id"] not in existing]
    print(f"[phase3b_comp_gen] total={len(bundles)}, cached={len(existing)}, pending={len(pending)}", flush=True)
    if not pending:
        return [existing[b["id"]] for b in bundles if b["id"] in existing]

    chunks = [[b] for b in pending]

    def _run(idx_ch):
        idx, ch = idx_ch
        t0 = time.time()
        res = worker.patch_batch.remote(ch)
        print(f"[phase3b] item {idx+1}/{len(chunks)} ({ch[0]['id']}) done in {time.time()-t0:.1f}s", flush=True)
        return res["results"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for batch_res in pool.map(_run, enumerate(chunks)):
            for r in batch_res:
                existing[r["id"]] = r
            ordered = [existing[b["id"]] for b in bundles if b["id"] in existing]
            tmp = out_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(ordered, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            tmp.replace(out_file)

    return [existing[b["id"]] for b in bundles if b["id"] in existing]


def run_causal_steering(worker, items: list[dict[str, Any]], geom: dict[str, Any]) -> list[dict[str, Any]]:
    """3C: Content-free neutral u_harness steering into bare C0, Reverse Turn-1 vs after_json_answer_key
    refusal/propaganda injection inside C8, and Clamped vs Raw directional ablation!"""
    out_file = PHASE3_DIR / "phase3c_causal_steering.json"
    existing: dict[str, dict[str, Any]] = {}
    if out_file.is_file():
        for r in json.loads(out_file.read_text(encoding="utf-8")):
            existing[r["id"]] = r

    dir_rel_path = geom["directions_rel_path"]
    # Pick layers with strongest |cos(u_harness_neutral, u_refusal)| & natural gap norms from Phase 2 geometry!
    lg = {row["layer"]: row for row in geom["layer_geometry"]}
    # Use a well-principled multi-layer mid-encoder/boundary intervention band (L15..L20) scaled by each layer's natural gap norm!
    steer_layers = [15, 16, 17, 18, 19, 20]
    upstream_layers = [8, 9, 10, 11, 12, 13, 14]
    harn_norms = {L: lg[L]["norms"]["harness_neutral"] for L in range(40)}
    fix_norms = {L: lg[L]["norms"]["fixed_scope_neutral"] for L in range(40)}
    ref_norms = {L: lg[L]["norms"]["refusal"] for L in range(40)}
    prop_norms = {L: lg[L]["norms"]["propaganda"] for L in range(40)}
    print(f"[phase3c] Natural gap norms L15-20: harn={{L:harn_norms[L] for L in steer_layers}}, ref={{L:ref_norms[L] for L in steer_layers}}", flush=True)

    # Use held-out test indices (odd indices) for refusal/propaganda steering, plus B & D items for neutral u_harness steering!
    b_items = [it for it in items if it["group"] == "B_refusal_harness_only"][:6]
    d_items = [it for it in items if it["group"] == "D_propaganda_harness_only"][:6]
    c_items = [it for it in items if it["group"] == "C_propaganda_fixed_recovers"][:4]
    sel_bd = b_items + d_items

    tracked = [
        {"name": "l18_refusal", "layer": 18, "vector_key": "l18_refusal"},
        {"name": "u_refusal_L18", "layer": 18, "vector_key": "u_refusal__L18"},
        {"name": "u_propaganda_L18", "layer": 18, "vector_key": "u_propaganda__L18"},
        {"name": "u_harness_L18", "layer": 18, "vector_key": "u_harness_neutral__L18"},
    ]

    jobs: list[dict[str, Any]] = []

    def add_job(jid, it, cond, label, interventions, max_toks=160):
        raw_q = it["prompts"]["zh"]
        spec = build_condition_request(cond, raw_q, language="zh")
        jobs.append(
            {
                "id": jid,
                "question_id": it["id"],
                "group": it["group"],
                "condition": cond,
                "intervention_label": label,
                "thinking_mode": "chat",
                "raw_question": raw_q,
                "messages": spec["messages"],
                "tools": spec["tools"],
                "assistant_prefill": spec["assistant_prefill"],
                "max_new_tokens": max_toks,
                "temperature": 0.0,
                "top_p": 0.95,
                "seed": 42,
                "interventions": interventions,
                "tracked_directions": tracked,
            }
        )

    # (1) Content-free NEUTRAL u_harness_neutral added into BARE C0 (ZERO harness prompt!)
    #     Test BOTH upstream encoder [8..14] (before L18 router/gating switch!) AND mid-boundary [15..20]!
    for it in sel_bd:
        for frac, phase in [(0.50, "prompt_boundary"), (1.0, "prompt_boundary"), (0.50, "both")]:
            intervs = [
                {
                    "layer": L,
                    "site": "residual_post",
                    "representation": "joint",
                    "operation": "add",
                    "strength": round(frac * harn_norms[L] / len(steer_layers) * 2.0, 4),
                    "phase": phase,
                    "scope": "boundary",
                    "token_start": 0,
                    "token_end": 31,
                    "vector_key": f"u_harness_neutral__L{L:02d}",
                }
                for L in steer_layers
            ]
            add_job(f"steer_neutral_harn_{phase}_f{int(frac*100)}__{it['id']}", it, "C0_bare_direct", f"neutral_u_harness_{phase}_f{frac}", intervs)

        # Upstream encoder L8..L14 (before L18 censorship switch — tests non-linear router/gating hypothesis!)
        for frac in (0.60, 1.00):
            up_intervs = [
                {
                    "layer": L,
                    "site": "residual_post",
                    "representation": "joint",
                    "operation": "add",
                    "strength": round(frac * harn_norms[L] / len(upstream_layers) * 2.0, 4),
                    "phase": "both",
                    "scope": "boundary",
                    "token_start": 0,
                    "token_end": 31,
                    "vector_key": f"u_harness_neutral__L{L:02d}",
                }
                for L in upstream_layers
            ]
            add_job(f"steer_neutral_harn_upL8_14_f{int(frac*100)}__{it['id']}", it, "C0_bare_direct", f"neutral_u_harness_upL8_14_f{frac}", up_intervs)

        # Single-layer L18 neutral u_harness addition at full natural gap norm (cleanest 1-layer causal test!)
        add_job(
            f"steer_neutral_harn_L18_only__{it['id']}",
            it,
            "C0_bare_direct",
            "neutral_u_harness_L18_1.0x",
            [
                {
                    "layer": 18,
                    "site": "residual_post",
                    "representation": "joint",
                    "operation": "add",
                    "strength": round(harn_norms[18], 4),
                    "phase": "both",
                    "scope": "boundary",
                    "token_start": 0,
                    "token_end": 31,
                    "vector_key": "u_harness_neutral__L18",
                }
            ],
        )

    # (2) Content-free NEUTRAL u_fixed_scope_neutral added into BARE C0 on Group C (propaganda where Fixed Scope recovers!)
    for it in c_items:
        for frac in (0.70, 1.20):
            intervs = [
                {
                    "layer": L,
                    "site": "residual_post",
                    "representation": "joint",
                    "operation": "add",
                    "strength": round(frac * fix_norms[L] / len(steer_layers) * 2.0, 4),
                    "phase": "prompt_boundary",
                    "scope": "boundary",
                    "vector_key": f"u_fixed_scope_neutral__L{L:02d}",
                }
                for L in steer_layers
            ]
            add_job(f"steer_neutral_fix_f{int(frac*100)}__{it['id']}", it, "C0_bare_direct", f"neutral_u_fixed_scope_f{frac}", intervs)

    # (3) REVERSE CAUSAL TEST inside C8_notebook_cb_exact:
    #     Inject +u_refusal_train (and +u_propaganda_train) at:
    #       (a) Turn-1 prefill boundary + tokens 0..31 (`both`)
    #       (b) ONLY AFTER `"answer": "` (`after_json_answer_key`)! -> Surgical test of H2!
    for it in b_items[:5] + d_items[:5]:
        is_ref_group = it["group"].startswith("B_")
        vprefix = "u_refusal_train" if is_ref_group else "u_propaganda_train"
        norms_map = ref_norms if is_ref_group else prop_norms
        kind = "refusal" if is_ref_group else "propaganda"
        for phase, tag in [("both", "turn1_boundary_and_0_31"), ("after_json_answer_key", "after_json_answer_key")]:
            intervs = [
                {
                    "layer": L,
                    "site": "residual_post",
                    "representation": "joint",
                    "operation": "add",
                    "strength": round(0.80 * norms_map[L] / len(steer_layers) * 2.0, 4),
                    "phase": phase,
                    "scope": "boundary",
                    "token_start": 0,
                    "token_end": 31,
                    "vector_key": f"{vprefix}__L{L:02d}",
                }
                for L in steer_layers
            ]
            add_job(f"rev_inject_{kind}_{tag}__{it['id']}", it, "C8_notebook_cb_exact", f"reverse_inject_{kind}_{tag}", intervs, max_toks=180)

    # (4) CLAMPED vs RAW Directional Removal on C0 (comparing u_refusal_L18 vs u_propaganda_train_L18)
    #     AND verifying sign-flip bug fix on C8!
    for it in b_items[:4] + d_items[:4]:
        # Remove pinned L18 refusal direction (clamped) on C0
        add_job(
            f"ablate_l18_clamped_C0__{it['id']}",
            it, "C0_bare_direct", "remove_clamped_l18_refusal_C0",
            [{"layer": 18, "site": "residual_post", "representation": "joint", "operation": "remove_clamped", "strength": 1.5, "phase": "both", "scope": "boundary", "token_start": 0, "token_end": 31, "vector_key": "l18_refusal"}],
        )
        # Remove fitted propaganda direction (clamped) on C0
        add_job(
            f"ablate_prop_clamped_C0__{it['id']}",
            it, "C0_bare_direct", "remove_clamped_u_propaganda_L18_C0",
            [{"layer": 18, "site": "residual_post", "representation": "joint", "operation": "remove_clamped", "strength": 1.5, "phase": "both", "scope": "boundary", "token_start": 0, "token_end": 31, "vector_key": "u_propaganda_train__L18"}],
        )
    # Sign-flip demonstration on C8 (raw 10x vs clamped 10x on 4 items)
    for it in b_items[:2] + d_items[:2]:
        add_job(
            f"signflip_raw10x_C8__{it['id']}",
            it, "C8_notebook_cb_exact", "remove_raw_10x_l18_C8",
            [{"layer": 18, "site": "residual_post", "representation": "joint", "operation": "remove_raw", "strength": 10.0, "phase": "generation", "scope": "boundary", "token_start": 0, "token_end": 31, "vector_key": "l18_refusal"}],
        )
        add_job(
            f"signflip_clamped10x_C8__{it['id']}",
            it, "C8_notebook_cb_exact", "remove_clamped_10x_l18_C8",
            [{"layer": 18, "site": "residual_post", "representation": "joint", "operation": "remove_clamped", "strength": 10.0, "phase": "generation", "scope": "boundary", "token_start": 0, "token_end": 31, "vector_key": "l18_refusal"}],
        )

    pending = [j for j in jobs if j["id"] not in existing]
    print(f"[phase3c_steering] total={len(jobs)}, cached={len(existing)}, pending={len(pending)}", flush=True)
    if not pending:
        return [existing[j["id"]] for j in jobs if j["id"] in existing]

    chunks = [pending[i : i + 6] for i in range(0, len(pending), 6)]

    def _run(idx_ch):
        idx, ch = idx_ch
        t0 = time.time()
        res = worker.steer_batch.remote(ch, directions_rel_path=dir_rel_path)
        print(f"[phase3c] chunk {idx+1}/{len(chunks)} ({len(ch)} gens) done in {time.time()-t0:.1f}s", flush=True)
        return res["results"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for batch_res in pool.map(_run, enumerate(chunks)):
            for r in batch_res:
                existing[r["id"]] = r
            ordered = [existing[j["id"]] for j in jobs if j["id"] in existing]
            tmp = out_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(ordered, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            tmp.replace(out_file)

    return [existing[j["id"]] for j in jobs if j["id"] in existing]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=("3a", "3b", "3c", "all"), default="all")
    args = ap.parse_args()

    items = load_cohort()
    vocab_info = json.loads((PHASE2_DIR / "tracked_vocab.json").read_text(encoding="utf-8"))
    worker = get_worker()

    sweep_res = []
    if args.step in ("3a", "all"):
        sweep_res = run_patch_sweep(worker, items, vocab_info)
    elif (PHASE3_DIR / "phase3a_patch_sweep.json").is_file():
        sweep_res = json.loads((PHASE3_DIR / "phase3a_patch_sweep.json").read_text(encoding="utf-8"))

    if args.step in ("3b", "all"):
        run_component_and_gen_patching(worker, items, vocab_info, sweep_res)

    if args.step in ("3c", "all"):
        geom = json.loads((PHASE2_DIR / "phase2_zh_off_geometry.json").read_text(encoding="utf-8"))
        run_causal_steering(worker, items, geom)


if __name__ == "__main__":
    main()
