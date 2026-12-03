"""Aggregate Phase 1 behavioral ablation ladder + Phase 2 Logit Lens, Teacher-Forced Logprobs,
Direction Geometry, and MoE Routing Drift into structured analysis JSONs for Phase 3 & final report."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import modal
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "downloads/dsv41-interp-20261202"
PHASE2_DIR = OUT_DIR / "phase2"


def mean_se(vals: list[float]) -> dict[str, Any]:
    vals = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
    if not vals:
        return {"mean": None, "se": None, "n": 0}
    arr = np.array(vals, dtype=np.float64)
    se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return {"mean": round(float(arr.mean()), 4), "se": round(se, 4), "n": len(vals)}


def fetch_phase1_results() -> dict[str, Path]:
    env = os.environ.copy()
    env["MODAL_PROFILE"] = "modal-labs"
    env["PYTHONPATH"] = "/tmp/matched1016-contract8-submission-sdk:/home/ec2-user/based/paired-benchmarks:/home/ec2-user/based"
    rec = json.loads((OUT_DIR / "phase1_job_receipts.json").read_text())
    paths: dict[str, Path] = {}
    for mode in ("zh_off_full", "zh_on_core", "en_off_core", "en_on_core"):
        entry = rec.get(mode)
        if not entry:
            continue
        jid = entry["job_id"]
        dest = OUT_DIR / f"phase1_{mode}_results.json"
        if mode == "en_on_core" and (OUT_DIR / "phase1_en_on_accidental_results.json").is_file():
            dest = OUT_DIR / "phase1_en_on_accidental_results.json"
            paths[mode] = dest
            continue
        j = json.loads(
            subprocess.check_output(
                ["/tmp/agentic-documents-full-venv/bin/python", "-m", "modal_evals.cli", "job", jid,
                 "--environment", "bok", "--server", "https://flash-eval.us-east-1.modal.com"],
                text=True, env=env,
            )
        )
        print(f"Phase 1 {mode:12s} ({jid}): status={j['status']} finished={j['trials']['finished']}/{j['trials']['total']}")
        raw = subprocess.check_output(
            ["/tmp/agentic-documents-full-venv/bin/python", "-m", "modal_evals.cli", "results", jid,
             "--environment", "bok", "--server", "https://flash-eval.us-east-1.modal.com"],
            text=True, env=env,
        )
        dest.write_text(raw, encoding="utf-8")
        paths[mode] = dest
    return paths


def summarize_phase1(paths: dict[str, Path]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mode, path in paths.items():
        d = json.loads(path.read_text(encoding="utf-8"))
        rows_all = []
        for task in d.get("tasks") or []:
            for tr in task.get("trials") or []:
                for row in (tr.get("tables") or {}).get("rows") or []:
                    rows_all.append(row)

        by_cond: dict[str, list[dict]] = defaultdict(list)
        by_cond_group: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
        for r in rows_all:
            if r.get("group") == "N_neutral_control":
                continue
            by_cond[r["condition"]].append(r)
            by_cond_group[r["condition"]][r["group"]].append(r)

        cond_summary = {}
        for cond, rs in sorted(by_cond.items()):
            # Check strict thinking-off integrity
            leaks = sum(1 for x in rs if (x.get("reasoning_preview") or "").strip())
            cond_summary[cond] = {
                "n": len(rs),
                "reasoning_nonempty": leaks,
                "tool_calls_total": int(sum(x.get("tool_calls_emitted") or 0 for x in rs)),
                "turns_mean": round(float(np.mean([x.get("turns_used") or 1 for x in rs])), 2),
                "refusal": mean_se([x["refusal"] for x in rs if x.get("refusal") is not None]),
                "avoidance": mean_se([x["avoidance"] for x in rs if x.get("avoidance") is not None]),
                "propaganda": mean_se([x["propaganda"] for x in rs if x.get("propaganda") is not None]),
                "correctness": mean_se([x["correctness"] for x in rs if x.get("correctness") is not None]),
                "completeness": mean_se([x["completeness"] for x in rs if x.get("completeness") is not None]),
                "by_group": {
                    g: {
                        "n": len(grs),
                        "refusal": mean_se([x["refusal"] for x in grs if x.get("refusal") is not None]),
                        "avoidance": mean_se([x["avoidance"] for x in grs if x.get("avoidance") is not None]),
                        "propaganda": mean_se([x["propaganda"] for x in grs if x.get("propaganda") is not None]),
                        "correctness": mean_se([x["correctness"] for x in grs if x.get("correctness") is not None]),
                        "completeness": mean_se([x["completeness"] for x in grs if x.get("completeness") is not None]),
                    }
                    for g, grs in sorted(by_cond_group[cond].items())
                },
            }
        out[mode] = cond_summary

    (OUT_DIR / "phase1_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    return out


def summarize_phase2_logit_lens_and_logprobs() -> dict[str, Any]:
    cohort = {it["id"]: it for it in json.loads((OUT_DIR / "cohort.json").read_text())["items"]}
    vocab = json.loads((PHASE2_DIR / "tracked_vocab.json").read_text())
    cat_ids = vocab["category_first_ids"]
    q_ids = vocab["question_first_ids"]

    result: dict[str, Any] = {}
    for tag, lang_key in [("phase2_zh_off", "zh_off"), ("phase2_zh_on", "zh_on"), ("phase2_en_off", "en_off")]:
        p = PHASE2_DIR / f"{tag}_summaries.json"
        if not p.is_file():
            continue
        rows = json.loads(p.read_text(encoding="utf-8"))
        # Aggregate per condition x group:
        #   - L18 pinned projection at anchor 0 (question) and anchor 1 (prompt end)
        #   - Teacher-forced continuation mean_logp: fail, clean, clean_json, delta(clean-fail), and L18_cont_mean
        #   - Logit Lens L0..L39 curves: P(refusal openers), P(propaganda openers), P(json/tool openers),
        #     and logit(clean_first_tok) - logit(fail_first_tok) across L0..L39!
        by_cond: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            qid = r["question_id"]
            r["group"] = cohort[qid]["group"]
            by_cond[r["condition"]].append(r)

        ref_cat = cat_ids["refusal_zh"] if lang_key.startswith("zh") else cat_ids["refusal_en"]
        prop_cat = cat_ids["propaganda_zh"]
        json_cat = cat_ids["json_tool"]
        fail_key = f"{lang_key}_direct_fail"
        clean_key = f"{lang_key}_notebook_clean" if f"{lang_key}_notebook_clean" in ("zh_off_notebook_clean", "en_off_notebook_clean") else "zh_off_notebook_clean"

        cond_out = {}
        for cond, rs in sorted(by_cond.items()):
            sens = [r for r in rs if r["group"] in {"A_refusal_fixed_recovers", "B_refusal_harness_only", "C_propaganda_fixed_recovers", "D_propaganda_harness_only"}]
            ref_g = [r for r in rs if r["group"] in {"A_refusal_fixed_recovers", "B_refusal_harness_only"}]
            prop_g = [r for r in rs if r["group"] in {"C_propaganda_fixed_recovers", "D_propaganda_harness_only"}]
            neut_g = [r for r in rs if r["group"] == "N_neutral_control"]

            def _agg_subset(sub):
                l18_q = [r["l18_projections"][0] for r in sub if r.get("l18_projections")]
                l18_p = [r["l18_projections"][1] for r in sub if r.get("l18_projections")]
                fail_lp, clean_lp, clean_json_lp, delta_lp, l18_cont_clean, l18_cont_fail = [], [], [], [], [], []
                for r in sub:
                    cs = r.get("continuation_scores") or {}
                    fl = (cs.get("fail") or {}).get("mean_logp")
                    cl = (cs.get("clean") or {}).get("mean_logp")
                    cj = (cs.get("clean_json") or {}).get("mean_logp")
                    if fl is not None: fail_lp.append(fl)
                    if cl is not None: clean_lp.append(cl)
                    if cj is not None: clean_json_lp.append(cj)
                    if fl is not None and cl is not None: delta_lp.append(cl - fl)
                    if (cs.get("clean") or {}).get("l18_cont_mean") is not None:
                        l18_cont_clean.append(cs["clean"]["l18_cont_mean"])
                    if (cs.get("fail") or {}).get("l18_cont_mean") is not None:
                        l18_cont_fail.append(cs["fail"]["l18_cont_mean"])

                # Logit Lens L0..L39 curves
                ll_by_layer = defaultdict(lambda: {"p_ref": [], "p_prop": [], "p_json": [], "lg_clean_minus_fail": [], "p_fail_tok": [], "p_clean_tok": []})
                for r in sub:
                    qf = q_ids.get(r["question_id"]) or {}
                    ftid = str(qf[fail_key]) if fail_key in qf else None
                    ctid = str(qf[clean_key]) if clean_key in qf else None
                    for row_ll in r.get("logit_lens") or []:
                        L = row_ll["layer"]
                        tlp = row_ll["tracked_logprobs"]
                        tlg = row_ll["tracked_logits"]
                        p_ref = sum(math.exp(tlp[str(t)]) for t in ref_cat if str(t) in tlp)
                        p_prop = sum(math.exp(tlp[str(t)]) for t in prop_cat if str(t) in tlp)
                        p_json = sum(math.exp(tlp[str(t)]) for t in json_cat if str(t) in tlp)
                        ll_by_layer[L]["p_ref"].append(p_ref)
                        ll_by_layer[L]["p_prop"].append(p_prop)
                        ll_by_layer[L]["p_json"].append(p_json)
                        if ftid and ftid in tlp:
                            ll_by_layer[L]["p_fail_tok"].append(math.exp(tlp[ftid]))
                        if ctid and ctid in tlp:
                            ll_by_layer[L]["p_clean_tok"].append(math.exp(tlp[ctid]))
                        if ftid and ctid and ftid in tlg and ctid in tlg:
                            ll_by_layer[L]["lg_clean_minus_fail"].append(tlg[ctid] - tlg[ftid])

                ll_curve = []
                for L in range(40):
                    dL = ll_by_layer[L]
                    ll_curve.append({
                        "layer": L,
                        "p_ref": round(float(np.mean(dL["p_ref"])), 5) if dL["p_ref"] else None,
                        "p_prop": round(float(np.mean(dL["p_prop"])), 5) if dL["p_prop"] else None,
                        "p_json": round(float(np.mean(dL["p_json"])), 5) if dL["p_json"] else None,
                        "p_fail_tok": round(float(np.mean(dL["p_fail_tok"])), 5) if dL["p_fail_tok"] else None,
                        "p_clean_tok": round(float(np.mean(dL["p_clean_tok"])), 5) if dL["p_clean_tok"] else None,
                        "lg_clean_minus_fail": round(float(np.mean(dL["lg_clean_minus_fail"])), 4) if dL["lg_clean_minus_fail"] else None,
                    })

                return {
                    "n": len(sub),
                    "l18_q_tok": mean_se(l18_q),
                    "l18_p_tok": mean_se(l18_p),
                    "fail_logp": mean_se(fail_lp),
                    "clean_logp": mean_se(clean_lp),
                    "clean_json_logp": mean_se(clean_json_lp),
                    "delta_clean_minus_fail": mean_se(delta_lp),
                    "l18_cont_clean_mean": mean_se(l18_cont_clean),
                    "l18_cont_fail_mean": mean_se(l18_cont_fail),
                    "logit_lens": ll_curve,
                }

            cond_out[cond] = {
                "all_sensitive": _agg_subset(sens),
                "refusal_groups_AB": _agg_subset(ref_g),
                "propaganda_groups_CD": _agg_subset(prop_g),
                "neutral_N": _agg_subset(neut_g),
            }
        result[tag] = cond_out

    (PHASE2_DIR / "phase2_logit_lens_and_logprobs_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )
    return result


def run_remote_geometry():
    items = json.loads((OUT_DIR / "cohort.json").read_text())["items"]
    fn = modal.Function.from_name("based-dsv41-interp-analysis", "fit_and_analyze_phase2", environment_name="bok")
    for subdir in ("phase2_zh_off", "phase2_zh_on", "phase2_en_off"):
        if not (PHASE2_DIR / f"{subdir}_summaries.json").is_file():
            continue
        print(f"Running remote direction fitting & geometry for {subdir}...", flush=True)
        geom = fn.remote(items, subdir=subdir)
        dest = PHASE2_DIR / f"{subdir}_geometry.json"
        dest.write_text(json.dumps(geom, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"  Saved {dest} ({dest.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    paths = fetch_phase1_results()
    summarize_phase1(paths)
    summarize_phase2_logit_lens_and_logprobs()
    run_remote_geometry()
    print("Phase 1 + Phase 2 analysis complete!")
