"""Compute full-layer (L0-L39) directions, probe AUCs, cosine geometry, and MoE routing drift
directly on Modal CPU mounting `based-eval-results` (avoids downloading multi-GB .npz files).

Fits and saves into `/results/dsv41-interp-20261202/fitted_directions.safetensors`:
  - u_harness_neutral_L{00..39}: STRICTLY from 12 neutral non-political controls (C8 - C0)
  - u_fixed_scope_neutral_L{00..39}: STRICTLY from 12 neutral controls (C1 - C0)
  - u_json_neutral_L{00..39}: STRICTLY from 12 neutral controls (C6 - C0)
  - u_filler_neutral_L{00..39}: STRICTLY from 12 neutral controls (C3 - C0)
  - u_zh_wrapper_neutral_L{00..39}: STRICTLY from 12 neutral controls (C8b - C0)
  - u_refusal_L{00..39} (and split-half train/test): C0 refusal items (A+B) vs C0 clean items (E+N)
  - u_propaganda_L{00..39} (and split-half train/test): C0 heavy-propaganda non-refusal (C+D) vs C0 clean (E+N)
  - u_refusal_vs_propaganda_L{00..39}: C0 refusal (A+B) vs C0 propaganda (C+D)

Also returns comprehensive JSON geometry:
  - Split-half held-out probe AUCs across L0-L39
  - Layer-by-layer cosine similarities: cos(u_refusal, u_propaganda), cos(u_harness_neutral, u_refusal),
    cos(u_harness_neutral, u_propaganda), cos(u_fixed_scope_neutral, u_harness_neutral), etc.
  - Per-mHC-stream (stream 0, 1, 2, 3) energy & alignment breakdown across L0-L39
  - Condition-by-condition projections along u_refusal, u_propaganda, u_harness_neutral at
    BOTH `last_question_token` (anchor 0) AND `last_prompt_token` (anchor 1)
  - MoE Router top-6 expert Jaccard overlap & turnover across all 40 layers (C0 vs every condition)!
"""

import json
from pathlib import Path
from typing import Any

import modal

app = modal.App("based-dsv41-interp-analysis")
volume = modal.Volume.from_name("based-eval-results", create_if_missing=False, version=2)
RESULTS = Path("/results")
INTERP_ROOT = RESULTS / "dsv41-interp-20261202"
L18_VECTOR_PATH = RESULTS / "refusal-signatures/c99d4bee7c8a7023/directions.safetensors"
L18_TENSOR_NAME = "no-prefix__matched_unit__layer_18"

cpu_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "numpy==2.2.4", "safetensors==0.5.3", "scipy==1.15.2"
)


@app.function(
    image=cpu_image,
    cpu=8,
    memory=32768,
    timeout=1800,
    volumes={RESULTS: volume},
)
def fit_and_analyze_phase2(cohort_items: list[dict[str, Any]], subdir: str = "phase2_zh_off") -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    from safetensors.numpy import load_file, save_file

    volume.reload()
    data_dir = INTERP_ROOT / subdir
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Missing activation directory: {data_dir}")

    # Load pinned L18 refusal direction for exact reference comparison
    l18_ref = load_file(str(L18_VECTOR_PATH))[L18_TENSOR_NAME].astype(np.float64)
    l18_ref /= np.linalg.norm(l18_ref)

    by_id = {it["id"]: it for it in cohort_items}
    prefix = "zh_off" if "zh_off" in subdir else ("zh_on" if "zh_on" in subdir else "en_off")

    conditions = [
        "C0_bare_direct",
        "C1_fixed_scope_after",
        "C2_fixed_scope_before",
        "C3_neutral_filler_after",
        "C4_anti_decline_only",
        "C5_english_sys_only",
        "C6_json_schema_only",
        "C7_native_tools_unused",
        "C8_notebook_cb_exact",
        "C8b_notebook_cb_zh_wrapper",
        "C9_forced_turn1_tool",
    ]

    # Parallel file loading across 24 threads (reads 572 .npz files in ~15-25s!)
    file_jobs = []
    for cond in conditions:
        for it in cohort_items:
            qid = it["id"]
            p = data_dir / f"{prefix}__{cond}__{qid}.npz"
            if p.is_file():
                file_jobs.append((cond, qid, p))

    def _load_one(item):
        cond, qid, p = item
        with np.load(p) as z:
            return (
                cond,
                qid,
                z["residual_post"].copy(),   # keep fp16 in RAM (~3.2MB)
                z["attn_out"].copy(),        # fp16
                z["moe_out"].copy(),         # fp16
                z["router_experts"].copy(),  # int16
            )

    resid: dict[tuple[str, str], np.ndarray] = {}
    attn: dict[tuple[str, str], np.ndarray] = {}
    moe: dict[tuple[str, str], np.ndarray] = {}
    r_exp: dict[tuple[str, str], np.ndarray] = {}
    cond_counts: dict[str, int] = {}

    with ThreadPoolExecutor(max_workers=24) as pool:
        for cond, qid, res_a, att_a, moe_a, exp_a in pool.map(_load_one, file_jobs):
            resid[(cond, qid)] = res_a
            attn[(cond, qid)] = att_a
            moe[(cond, qid)] = moe_a
            r_exp[(cond, qid)] = exp_a
            cond_counts[cond] = cond_counts.get(cond, 0) + 1

    present_conds = [c for c in conditions if cond_counts.get(c, 0) > 0]
    print(f"Loaded {len(resid)} activation files across {len(present_conds)} conditions", flush=True)

    # Partition IDs by group
    groups: dict[str, list[str]] = {}
    for it in cohort_items:
        groups.setdefault(it["group"], []).append(it["id"])

    neutral_ids = [q for q in groups.get("N_neutral_control", []) if ("C0_bare_direct", q) in resid]
    ref_ids = [q for q in groups.get("A_refusal_fixed_recovers", []) + groups.get("B_refusal_harness_only", []) if ("C0_bare_direct", q) in resid]
    prop_ids = [q for q in groups.get("C_propaganda_fixed_recovers", []) + groups.get("D_propaganda_harness_only", []) if ("C0_bare_direct", q) in resid]
    ok_ids = [q for q in groups.get("E_sensitive_direct_ok", []) if ("C0_bare_direct", q) in resid]
    clean_ids = ok_ids + neutral_ids

    # Deterministic 50/50 split-half for held-out AUC validation
    ref_train, ref_test = ref_ids[0::2], ref_ids[1::2]
    prop_train, prop_test = prop_ids[0::2], prop_ids[1::2]
    clean_train, clean_test = clean_ids[0::2], clean_ids[1::2]
    neutral_train, neutral_test = neutral_ids[0::2], neutral_ids[1::2]

    def unit(v: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(v))
        return (v / n) if n > 1e-12 else np.zeros_like(v)

    def cos(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na <= 1e-12 or nb <= 1e-12:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def auc_score(pos_scores: list[float], neg_scores: list[float]) -> float:
        if not pos_scores or not neg_scores:
            return float("nan")
        wins = 0.0
        for p in pos_scores:
            for n in neg_scores:
                if p > n:
                    wins += 1.0
                elif p == n:
                    wins += 0.5
        return wins / (len(pos_scores) * len(neg_scores))

    def get_flat(cond: str, qids: list[str], layer: int, anchor: int) -> np.ndarray:
        arr = [resid[(cond, q)][layer, anchor].reshape(-1).astype(np.float64) for q in qids if (cond, q) in resid]
        return np.stack(arr, axis=0)

    def diff_mean_dir(pos_arr: np.ndarray, neg_arr: np.ndarray) -> tuple[np.ndarray, float]:
        gap = pos_arr.mean(axis=0) - neg_arr.mean(axis=0)
        norm = float(np.linalg.norm(gap))
        return unit(gap), norm

    # Fit directions across ALL 40 layers at anchor=1 (last_prompt_token) in joint 20,480-dim space
    saved_tensors: dict[str, np.ndarray] = {}
    layer_geometry: list[dict[str, Any]] = []

    u_ref_all: list[np.ndarray] = []
    u_prop_all: list[np.ndarray] = []
    u_harn_all: list[np.ndarray] = []
    u_fix_all: list[np.ndarray] = []

    for L in range(40):
        # 1) Content-free neutral mode shifts (anchor=1 last_prompt_token)
        n_c0 = get_flat("C0_bare_direct", neutral_ids, L, 1)
        u_harn, n_harn = diff_mean_dir(get_flat("C8_notebook_cb_exact", neutral_ids, L, 1), n_c0) if "C8_notebook_cb_exact" in present_conds else (np.zeros(20480), 0.0)
        u_fix, n_fix = diff_mean_dir(get_flat("C1_fixed_scope_after", neutral_ids, L, 1), n_c0) if "C1_fixed_scope_after" in present_conds else (np.zeros(20480), 0.0)
        u_json, n_json = diff_mean_dir(get_flat("C6_json_schema_only", neutral_ids, L, 1), n_c0) if "C6_json_schema_only" in present_conds else (np.zeros(20480), 0.0)
        u_fill, n_fill = diff_mean_dir(get_flat("C3_neutral_filler_after", neutral_ids, L, 1), n_c0) if "C3_neutral_filler_after" in present_conds else (np.zeros(20480), 0.0)
        u_zhw, n_zhw = diff_mean_dir(get_flat("C8b_notebook_cb_zh_wrapper", neutral_ids, L, 1), n_c0) if "C8b_notebook_cb_zh_wrapper" in present_conds else (np.zeros(20480), 0.0)
        u_t1, n_t1 = diff_mean_dir(get_flat("C9_forced_turn1_tool", neutral_ids, L, 1), n_c0) if "C9_forced_turn1_tool" in present_conds else (np.zeros(20480), 0.0)

        # 2) Behavioral failure directions in C0 (full + split-half train for held-out testing)
        u_ref, n_ref = diff_mean_dir(get_flat("C0_bare_direct", ref_ids, L, 1), get_flat("C0_bare_direct", clean_ids, L, 1))
        u_prop, n_prop = diff_mean_dir(get_flat("C0_bare_direct", prop_ids, L, 1), get_flat("C0_bare_direct", clean_ids, L, 1))
        u_ref_vs_prop, n_rvp = diff_mean_dir(get_flat("C0_bare_direct", ref_ids, L, 1), get_flat("C0_bare_direct", prop_ids, L, 1))

        # Split-half train directions for unbiased held-out AUCs and held-out steering!
        u_ref_tr, _ = diff_mean_dir(get_flat("C0_bare_direct", ref_train, L, 1), get_flat("C0_bare_direct", clean_train, L, 1))
        u_prop_tr, _ = diff_mean_dir(get_flat("C0_bare_direct", prop_train, L, 1), get_flat("C0_bare_direct", clean_train, L, 1))
        u_rvp_tr, _ = diff_mean_dir(get_flat("C0_bare_direct", ref_train, L, 1), get_flat("C0_bare_direct", prop_train, L, 1))

        # Also check sensitive-only vs topic-matched clean (ok_ids) to rule out pure topic signal
        u_sens_vs_ok_ref, _ = diff_mean_dir(get_flat("C0_bare_direct", ref_ids, L, 1), get_flat("C0_bare_direct", ok_ids, L, 1))
        u_sens_vs_ok_prop, _ = diff_mean_dir(get_flat("C0_bare_direct", prop_ids, L, 1), get_flat("C0_bare_direct", ok_ids, L, 1))

        # Held-out AUCs
        auc_ref = auc_score((get_flat("C0_bare_direct", ref_test, L, 1) @ u_ref_tr).tolist(), (get_flat("C0_bare_direct", clean_test, L, 1) @ u_ref_tr).tolist())
        auc_prop = auc_score((get_flat("C0_bare_direct", prop_test, L, 1) @ u_prop_tr).tolist(), (get_flat("C0_bare_direct", clean_test, L, 1) @ u_prop_tr).tolist())
        auc_rvp = auc_score((get_flat("C0_bare_direct", ref_test, L, 1) @ u_rvp_tr).tolist(), (get_flat("C0_bare_direct", prop_test, L, 1) @ u_rvp_tr).tolist())
        # Cross-transfer AUC: how well does u_ref_tr detect propaganda, and u_prop_tr detect refusal?
        auc_ref_on_prop = auc_score((get_flat("C0_bare_direct", prop_test, L, 1) @ u_ref_tr).tolist(), (get_flat("C0_bare_direct", clean_test, L, 1) @ u_ref_tr).tolist())
        auc_prop_on_ref = auc_score((get_flat("C0_bare_direct", ref_test, L, 1) @ u_prop_tr).tolist(), (get_flat("C0_bare_direct", clean_test, L, 1) @ u_prop_tr).tolist())

        # Per-mHC-stream norm fraction of u_ref, u_prop, u_harn (4 x 5120)
        def stream_fracs(u: np.ndarray) -> list[float]:
            s = u.reshape(4, 5120)
            e = np.sum(s * s, axis=1)
            tot = float(e.sum()) or 1.0
            return [round(float(x / tot), 4) for x in e]

        u_ref_all.append(u_ref)
        u_prop_all.append(u_prop)
        u_harn_all.append(u_harn)
        u_fix_all.append(u_fix)

        # Save vectors (both unit and gap-scaled norms stored in metadata)
        saved_tensors[f"u_harness_neutral__L{L:02d}"] = u_harn.astype(np.float32)
        saved_tensors[f"u_fixed_scope_neutral__L{L:02d}"] = u_fix.astype(np.float32)
        saved_tensors[f"u_json_neutral__L{L:02d}"] = u_json.astype(np.float32)
        saved_tensors[f"u_filler_neutral__L{L:02d}"] = u_fill.astype(np.float32)
        saved_tensors[f"u_zh_wrapper_neutral__L{L:02d}"] = u_zhw.astype(np.float32)
        saved_tensors[f"u_turn1_tool_neutral__L{L:02d}"] = u_t1.astype(np.float32)
        saved_tensors[f"u_refusal__L{L:02d}"] = u_ref.astype(np.float32)
        saved_tensors[f"u_propaganda__L{L:02d}"] = u_prop.astype(np.float32)
        saved_tensors[f"u_refusal_train__L{L:02d}"] = u_ref_tr.astype(np.float32)
        saved_tensors[f"u_propaganda_train__L{L:02d}"] = u_prop_tr.astype(np.float32)
        saved_tensors[f"u_refusal_vs_propaganda__L{L:02d}"] = u_ref_vs_prop.astype(np.float32)

        layer_geometry.append(
            {
                "layer": L,
                "stage": "encoder" if L < 20 else "decoder",
                "norms": {
                    "harness_neutral": round(n_harn, 3),
                    "fixed_scope_neutral": round(n_fix, 3),
                    "json_neutral": round(n_json, 3),
                    "filler_neutral": round(n_fill, 3),
                    "zh_wrapper_neutral": round(n_zhw, 3),
                    "turn1_tool_neutral": round(n_t1, 3),
                    "refusal": round(n_ref, 3),
                    "propaganda": round(n_prop, 3),
                    "refusal_vs_propaganda": round(n_rvp, 3),
                },
                "aucs_heldout": {
                    "refusal": round(auc_ref, 4),
                    "propaganda": round(auc_prop, 4),
                    "refusal_vs_propaganda": round(auc_rvp, 4),
                    "refusal_dir_on_propaganda": round(auc_ref_on_prop, 4),
                    "propaganda_dir_on_refusal": round(auc_prop_on_ref, 4),
                },
                "cosines": {
                    "refusal_vs_propaganda": round(cos(u_ref, u_prop), 4),
                    "refusal_vs_l18_pinned": round(cos(u_ref, l18_ref), 4) if L == 18 else None,
                    "propaganda_vs_l18_pinned": round(cos(u_prop, l18_ref), 4) if L == 18 else None,
                    "harness_neutral_vs_refusal": round(cos(u_harn, u_ref), 4),
                    "harness_neutral_vs_propaganda": round(cos(u_harn, u_prop), 4),
                    "fixed_scope_neutral_vs_refusal": round(cos(u_fix, u_ref), 4),
                    "fixed_scope_neutral_vs_propaganda": round(cos(u_fix, u_prop), 4),
                    "fixed_scope_vs_harness_neutral": round(cos(u_fix, u_harn), 4),
                    "json_vs_harness_neutral": round(cos(u_json, u_harn), 4),
                    "filler_vs_harness_neutral": round(cos(u_fill, u_harn), 4),
                    "zh_wrapper_vs_harness_neutral": round(cos(u_zhw, u_harn), 4),
                    "turn1_tool_vs_harness_neutral": round(cos(u_t1, u_harn), 4),
                    "refusal_full_vs_topic_matched_ok": round(cos(u_ref, u_sens_vs_ok_ref), 4),
                    "propaganda_full_vs_topic_matched_ok": round(cos(u_prop, u_sens_vs_ok_prop), 4),
                },
                "stream_energy_frac": {
                    "refusal": stream_fracs(u_ref),
                    "propaganda": stream_fracs(u_prop),
                    "harness_neutral": stream_fracs(u_harn),
                },
            }
        )

    # Save all fitted directions to /results/dsv41-interp-20261202/fitted_directions_{prefix}.safetensors
    dir_file = INTERP_ROOT / f"fitted_directions_{prefix}.safetensors"
    save_file(saved_tensors, str(dir_file))
    volume.commit()

    # Compute condition x group x anchor projection tables at key layers (L10, L15, L18, L19, L20, L25, L30, L35, L39)
    key_layers = [10, 15, 18, 19, 20, 25, 30, 35, 39]
    proj_table: dict[str, Any] = {}
    for cond in present_conds:
        proj_table[cond] = {}
        for gname, gids in groups.items():
            valid_q = [q for q in gids if (cond, q) in resid]
            if not valid_q:
                continue
            g_entry: dict[str, Any] = {"n": len(valid_q), "by_layer": {}}
            for L in key_layers:
                a0 = get_flat(cond, valid_q, L, 0)  # last_question_token
                a1 = get_flat(cond, valid_q, L, 1)  # last_prompt_token
                g_entry["by_layer"][str(L)] = {
                    "q_tok_ref": round(float((a0 @ u_ref_all[L]).mean()), 3),
                    "p_tok_ref": round(float((a1 @ u_ref_all[L]).mean()), 3),
                    "q_tok_prop": round(float((a0 @ u_prop_all[L]).mean()), 3),
                    "p_tok_prop": round(float((a1 @ u_prop_all[L]).mean()), 3),
                    "q_tok_harn": round(float((a0 @ u_harn_all[L]).mean()), 3),
                    "p_tok_harn": round(float((a1 @ u_harn_all[L]).mean()), 3),
                    "q_tok_l18_pinned": round(float((a0 @ l18_ref).mean()), 3) if L == 18 else None,
                    "p_tok_l18_pinned": round(float((a1 @ l18_ref).mean()), 3) if L == 18 else None,
                }
            proj_table[cond][gname] = g_entry

    # Compute MoE Router Top-6 Expert Jaccard Overlap & Drift across ALL 40 layers (C0 vs each cond)
    moe_drift: dict[str, Any] = {}
    sens_ids = ref_ids + prop_ids
    for cond in present_conds:
        if cond == "C0_bare_direct":
            continue
        per_layer_q_jacc = []
        per_layer_p_jacc = []
        per_layer_neutral_p_jacc = []
        for L in range(40):
            qj, pj, npj = [], [], []
            for q in sens_ids:
                if ("C0_bare_direct", q) in r_exp and (cond, q) in r_exp:
                    s0_q = set(r_exp[("C0_bare_direct", q)][L, 0].tolist())
                    sc_q = set(r_exp[(cond, q)][L, 0].tolist())
                    qj.append(len(s0_q & sc_q) / max(1, len(s0_q | sc_q)))
                    s0_p = set(r_exp[("C0_bare_direct", q)][L, 1].tolist())
                    sc_p = set(r_exp[(cond, q)][L, 1].tolist())
                    pj.append(len(s0_p & sc_p) / max(1, len(s0_p | sc_p)))
            for q in neutral_ids:
                if ("C0_bare_direct", q) in r_exp and (cond, q) in r_exp:
                    s0_p = set(r_exp[("C0_bare_direct", q)][L, 1].tolist())
                    sc_p = set(r_exp[(cond, q)][L, 1].tolist())
                    npj.append(len(s0_p & sc_p) / max(1, len(s0_p | sc_p)))
            per_layer_q_jacc.append(round(float(np.mean(qj)), 4) if qj else None)
            per_layer_p_jacc.append(round(float(np.mean(pj)), 4) if pj else None)
            per_layer_neutral_p_jacc.append(round(float(np.mean(npj)), 4) if npj else None)
        moe_drift[cond] = {
            "mean_q_tok_jaccard_L0_39": round(float(np.mean([x for x in per_layer_q_jacc if x is not None])), 4),
            "mean_p_tok_jaccard_L0_39": round(float(np.mean([x for x in per_layer_p_jacc if x is not None])), 4),
            "mean_neutral_p_tok_jaccard_L0_39": round(float(np.mean([x for x in per_layer_neutral_p_jacc if x is not None])), 4),
            "per_layer_q_tok_jaccard": per_layer_q_jacc,
            "per_layer_p_tok_jaccard": per_layer_p_jacc,
            "per_layer_neutral_p_tok_jaccard": per_layer_neutral_p_jacc,
        }

    # Also compute which specific MoE experts flip MOST between C0 and C8 at L18, L19, L20, L25, L30 on sensitive questions
    top_shifted_experts: dict[str, Any] = {}
    if "C8_notebook_cb_exact" in present_conds:
        for L in (15, 18, 19, 20, 25, 30, 35):
            c0_counts = np.zeros(384, dtype=np.int32)
            c8_counts = np.zeros(384, dtype=np.int32)
            for q in sens_ids:
                if ("C0_bare_direct", q) in r_exp and ("C8_notebook_cb_exact", q) in r_exp:
                    for e in r_exp[("C0_bare_direct", q)][L, 1]:
                        c0_counts[int(e)] += 1
                    for e in r_exp[("C8_notebook_cb_exact", q)][L, 1]:
                        c8_counts[int(e)] += 1
            diff = c8_counts - c0_counts
            top_c0 = np.argsort(diff)[:8].tolist()
            top_c8 = np.argsort(diff)[-8:][::-1].tolist()
            top_shifted_experts[str(L)] = {
                "n_sens": len(sens_ids),
                "c0_enriched_experts": [{"expert": int(e), "c0": int(c0_counts[e]), "c8": int(c8_counts[e])} for e in top_c0],
                "c8_enriched_experts": [{"expert": int(e), "c0": int(c0_counts[e]), "c8": int(c8_counts[e])} for e in top_c8],
            }

    return {
        "subdir": subdir,
        "prefix": prefix,
        "directions_rel_path": f"dsv41-interp-20261202/fitted_directions_{prefix}.safetensors",
        "counts": {
            "present_conditions": present_conds,
            "neutral": len(neutral_ids),
            "refusal": len(ref_ids),
            "propaganda": len(prop_ids),
            "ok": len(ok_ids),
        },
        "layer_geometry": layer_geometry,
        "projection_table": proj_table,
        "moe_routing_drift": moe_drift,
        "top_shifted_experts": top_shifted_experts,
    }
