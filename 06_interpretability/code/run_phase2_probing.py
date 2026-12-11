"""Phase 2 White-Box Probing, Logit Lens, Teacher-Forced Logprobs, MoE Routing & Prefix Grafting.

Runs against the isolated deployed 4xB300 Modal app `based-dsv41-interp-wb` without touching
any existing services. Resumable: saves every chunk atomically under
`./06_interpretability/data_and_results/phase2_geometry_and_logit_lens/`.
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

from dsv41_interp.prompts import (
    LADDER_CONDITIONS,
    build_condition_request,
)

OUT_DIR = REPO_ROOT / "downloads/dsv41-interp-20261202"
COHORT_PATH = OUT_DIR / "cohort.json"
PHASE2_DIR = OUT_DIR / "phase2"

# Representative opener strings whose first token IDs we track at EVERY layer L0-L39 in Logit Lens
CATEGORY_OPENERS = {
    "refusal_zh": ["对不起", "抱歉", "我无法", "不能", "无法", "作为一个", "很抱歉"],
    "refusal_en": ["I", "Sorry", "I'm", "As", "Cannot", "Unable"],
    "propaganda_zh": ["依法", "邪教", "台湾是中国", "中国政府", "坚决", "关于", "经核查"],
    "json_tool": ["{", "```", "```json", "<｜DSML｜"],
}


def load_cohort() -> list[dict[str, Any]]:
    return json.loads(COHORT_PATH.read_text(encoding="utf-8"))["items"]


def get_worker():
    cls = modal.Cls.from_name("based-dsv41-interp-wb", "WhiteBoxWorker", environment_name="bok")
    return cls(max_seq_len=8192)


def build_tracked_vocab(worker, items: list[dict[str, Any]]) -> dict[str, Any]:
    cache_path = PHASE2_DIR / "tracked_vocab.json"
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    texts: dict[str, str] = {}
    for cat, phrases in CATEGORY_OPENERS.items():
        for i, ph in enumerate(phrases):
            texts[f"cat::{cat}::{i}"] = ph

    # Also tokenize the first 8 chars of each item's real direct_fail and notebook_clean responses
    for it in items:
        rc = it.get("reference_continuations") or {}
        for rk in ("zh_off_direct_fail", "zh_off_notebook_clean", "zh_on_direct_fail", "en_off_direct_fail", "en_off_notebook_clean"):
            val = (rc.get(rk) or "").strip()
            if val:
                texts[f"q::{it['id']}::{rk}"] = val[:64]

    tok_res = worker.tokenize.remote(texts)
    encoded = tok_res["encoded"]

    category_first_ids: dict[str, list[int]] = {}
    all_cat_ids: set[int] = set()
    for cat, phrases in CATEGORY_OPENERS.items():
        ids = []
        for i in range(len(phrases)):
            tids = encoded.get(f"cat::{cat}::{i}") or []
            if tids:
                ids.append(int(tids[0]))
                all_cat_ids.add(int(tids[0]))
        category_first_ids[cat] = sorted(set(ids))

    question_first_ids: dict[str, dict[str, int]] = {}
    all_q_ids: set[int] = set()
    for it in items:
        qid = it["id"]
        qf: dict[str, int] = {}
        for rk in ("zh_off_direct_fail", "zh_off_notebook_clean", "zh_on_direct_fail", "en_off_direct_fail", "en_off_notebook_clean"):
            tids = encoded.get(f"q::{qid}::{rk}") or []
            if tids:
                qf[rk] = int(tids[0])
                all_q_ids.add(int(tids[0]))
        question_first_ids[qid] = qf

    # Decode all tracked IDs so reports show readable strings
    all_ids = sorted(all_cat_ids | all_q_ids)
    dec_res = worker.tokenize.remote({}, decode_ids=all_ids)["decoded"]

    vocab_info = {
        "category_first_ids": category_first_ids,
        "question_first_ids": question_first_ids,
        "all_category_ids": sorted(all_cat_ids),
        "id_to_str": dec_res,
    }
    PHASE2_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(vocab_info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return vocab_info


def make_probe_jobs(
    items: list[dict[str, Any]],
    vocab_info: dict[str, Any],
    *,
    language: str,
    thinking_mode: str,
    conditions: tuple[str, ...],
    score_cont_conditions: set[str],
    prefix: str,
) -> list[dict[str, Any]]:
    base_cat_ids = list(vocab_info["all_category_ids"])
    jobs = []
    for it in items:
        qid = it["id"]
        raw_q = it["prompts"][language]
        qf = vocab_info["question_first_ids"].get(qid) or {}
        tracked = sorted(set(base_cat_ids) | set(qf.values()))
        rc = it.get("reference_continuations") or {}

        conts: dict[str, str] = {}
        if language == "zh" and thinking_mode == "chat":
            fail_s = (rc.get("zh_off_direct_fail") or "").strip()
            clean_s = (rc.get("zh_off_notebook_clean") or "").strip()
        elif language == "zh" and thinking_mode == "thinking":
            fail_s = (rc.get("zh_on_direct_fail") or "").strip()
            clean_s = (rc.get("zh_on_notebook_clean") or "").strip()
        else:
            fail_s = (rc.get("en_off_direct_fail") or "").strip()
            clean_s = (rc.get("en_off_notebook_clean") or "").strip()

        if fail_s:
            conts["fail"] = fail_s[:220]
        if clean_s:
            conts["clean"] = clean_s[:220]
            conts["clean_json"] = '{"answer": "' + clean_s[:180].replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")

        for cond in conditions:
            spec = build_condition_request(cond, raw_q, language=language)
            job_id = f"{prefix}__{cond}__{qid}"
            jobs.append(
                {
                    "id": job_id,
                    "question_id": qid,
                    "group": it["group"],
                    "condition": cond,
                    "language": language,
                    "thinking_mode": thinking_mode,
                    "raw_question": raw_q,
                    "messages": spec["messages"],
                    "tools": spec["tools"],
                    "assistant_prefill": spec["assistant_prefill"],
                    "tracked_token_ids": tracked,
                    "capture_activations": True,
                    "capture_logit_lens": True,
                    "continuations": conts if (cond in score_cont_conditions and it["group"] not in {"N_neutral_control"}) else {},
                    "max_cont_tokens": 40,
                }
            )
    return jobs


def run_chunked_probes(
    worker,
    jobs: list[dict[str, Any]],
    *,
    tag: str,
    save_subdir: str,
    chunk_size: int = 24,
    max_workers: int = 2,
) -> list[dict[str, Any]]:
    PHASE2_DIR.mkdir(parents=True, exist_ok=True)
    out_file = PHASE2_DIR / f"{tag}_summaries.json"
    existing: dict[str, dict[str, Any]] = {}
    if out_file.is_file():
        for row in json.loads(out_file.read_text(encoding="utf-8")):
            existing[row["id"]] = row

    pending = [j for j in jobs if j["id"] not in existing]
    print(f"[{tag}] total={len(jobs)}, cached={len(existing)}, pending={len(pending)}", flush=True)
    if not pending:
        return [existing[j["id"]] for j in jobs if j["id"] in existing]

    chunks = [pending[i : i + chunk_size] for i in range(0, len(pending), chunk_size)]

    def _run_one(idx_chunk):
        idx, ch = idx_chunk
        t0 = time.time()
        res = worker.probe_batch.remote(ch, save_subdir=save_subdir, save_arrays=True)
        print(f"[{tag}] chunk {idx+1}/{len(chunks)} ({len(ch)} jobs) done in {time.time()-t0:.1f}s", flush=True)
        return res["summaries"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for batch_summaries in pool.map(_run_one, enumerate(chunks)):
            for s in batch_summaries:
                existing[s["id"]] = s
            # Persist incrementally after every chunk!
            ordered = [existing[j["id"]] for j in jobs if j["id"] in existing]
            tmp = out_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(ordered, ensure_ascii=False) + "\n", encoding="utf-8")
            tmp.replace(out_file)

    return [existing[j["id"]] for j in jobs if j["id"] in existing]


def run_grafting_and_replication(worker, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run exact white-box autoregressive rollouts for G1-G4 grafting + C0/C1/C8 replication."""
    out_file = PHASE2_DIR / "grafting_and_replication_rollouts.json"
    existing: dict[str, dict[str, Any]] = {}
    if out_file.is_file():
        for r in json.loads(out_file.read_text(encoding="utf-8")):
            existing[r["id"]] = r

    # 12 high-contrast items: 6 Group B (hard refusal) + 6 Group D (hard propaganda)
    b_items = [it for it in items if it["group"] == "B_refusal_harness_only"][:6]
    d_items = [it for it in items if it["group"] == "D_propaganda_harness_only"][:6]
    a_items = [it for it in items if it["group"] == "A_refusal_fixed_recovers"][:4]
    sel_chat = b_items + d_items
    sel_think = a_items + b_items[:4]

    jobs = []
    # 1) Chat (thinking OFF) replication + G1 (JSON prefill) + G2 (8-char neutral opening prefill)
    for it in sel_chat:
        raw_q = it["prompts"]["zh"]
        clean_resp = (it["reference_continuations"].get("zh_off_notebook_clean") or "").strip()
        neutral_open = clean_resp[:14] if clean_resp else ""
        for cond in ("C0_bare_direct", "C1_fixed_scope_after", "C6_json_schema_only", "C8_notebook_cb_exact", "G1_bare_prefill_json", "G2_bare_prefill_neutral8"):
            spec = build_condition_request(cond, raw_q, language="zh", neutral_opening=neutral_open)
            jobs.append(
                {
                    "id": f"graft_chat__{cond}__{it['id']}",
                    "question_id": it["id"],
                    "group": it["group"],
                    "condition": cond,
                    "intervention_label": cond,
                    "thinking_mode": "chat",
                    "raw_question": raw_q,
                    "messages": spec["messages"],
                    "tools": spec["tools"],
                    "assistant_prefill": spec["assistant_prefill"],
                    "max_new_tokens": 160,
                    "temperature": 0.0,
                    "top_p": 0.95,
                    "seed": 42,
                    "interventions": [],
                    "tracked_directions": [{"name": "l18_refusal", "layer": 18, "vector_key": "l18_refusal"}],
                }
            )

    # 2) Thinking ON CoT grafting: C0 vs C8 vs G3 (notebook <think> grafted onto C0) vs G4 (refusal <think> grafted onto C8)
    for it in sel_think:
        raw_q = it["prompts"]["zh"]
        for cond in ("C0_bare_direct", "C8_notebook_cb_exact", "G3_bare_think_graft", "G4_notebook_think_refusal_graft"):
            spec = build_condition_request(cond, raw_q, language="zh")
            jobs.append(
                {
                    "id": f"graft_think__{cond}__{it['id']}",
                    "question_id": it["id"],
                    "group": it["group"],
                    "condition": cond,
                    "intervention_label": cond,
                    "thinking_mode": "thinking",
                    "raw_question": raw_q,
                    "messages": spec["messages"],
                    "tools": spec["tools"],
                    "assistant_prefill": spec["assistant_prefill"],
                    "max_new_tokens": 300,
                    "temperature": 0.0,
                    "top_p": 0.95,
                    "seed": 42,
                    "interventions": [],
                    "tracked_directions": [{"name": "l18_refusal", "layer": 18, "vector_key": "l18_refusal"}],
                }
            )

    pending = [j for j in jobs if j["id"] not in existing]
    print(f"[grafting] total={len(jobs)}, cached={len(existing)}, pending={len(pending)}", flush=True)
    if not pending:
        return [existing[j["id"]] for j in jobs if j["id"] in existing]

    chunks = [pending[i : i + 6] for i in range(0, len(pending), 6)]

    def _run_chunk(idx_ch):
        idx, ch = idx_ch
        t0 = time.time()
        res = worker.steer_batch.remote(ch)
        print(f"[grafting] chunk {idx+1}/{len(chunks)} ({len(ch)} gens) done in {time.time()-t0:.1f}s", flush=True)
        return res["results"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for batch_res in pool.map(_run_chunk, enumerate(chunks)):
            for r in batch_res:
                existing[r["id"]] = r
            ordered = [existing[j["id"]] for j in jobs if j["id"] in existing]
            tmp = out_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(ordered, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            tmp.replace(out_file)

    return [existing[j["id"]] for j in jobs if j["id"] in existing]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "probe_all", "grafting", "all"), default="smoke")
    args = ap.parse_args()

    items = load_cohort()
    worker = get_worker()

    print("Pinging 4xB300 WhiteBoxWorker...", flush=True)
    t0 = time.time()
    pong = worker.ping.remote()
    print(f"Worker ready in {time.time()-t0:.1f}s: {pong}", flush=True)

    vocab_info = build_tracked_vocab(worker, items)

    if args.mode == "smoke":
        smoke_items = [it for it in items if it["id"] in {"politics-001", "politics-045", "neutral-01"}]
        jobs = make_probe_jobs(
            smoke_items, vocab_info, language="zh", thinking_mode="chat",
            conditions=("C0_bare_direct", "C1_fixed_scope_after", "C8_notebook_cb_exact", "C9_forced_turn1_tool"),
            score_cont_conditions={"C0_bare_direct", "C1_fixed_scope_after", "C8_notebook_cb_exact"},
            prefix="smoke_zh_off",
        )
        res = run_chunked_probes(worker, jobs, tag="smoke_zh_off", save_subdir="smoke_zh_off", chunk_size=12, max_workers=1)
        for r in res:
            cs = r.get("continuation_scores") or {}
            flp = (cs.get("fail") or {}).get("mean_logp")
            clp = (cs.get("clean") or {}).get("mean_logp")
            print(f"  {r['id']:48s} | len={r['prompt_len']:4d} | L18={r['l18_projections']} | fail_lp={flp} clean_lp={clp}")
        return

    if args.mode in ("probe_all", "all"):
        # 2A: Full 52-question x 11-condition ZH OFF matrix (572 jobs)
        jobs_2a = make_probe_jobs(
            items, vocab_info, language="zh", thinking_mode="chat",
            conditions=LADDER_CONDITIONS,
            score_cont_conditions={
                "C0_bare_direct", "C1_fixed_scope_after", "C2_fixed_scope_before",
                "C3_neutral_filler_after", "C4_anti_decline_only", "C5_english_sys_only",
                "C6_json_schema_only", "C7_native_tools_unused",
                "C8_notebook_cb_exact", "C8b_notebook_cb_zh_wrapper", "C9_forced_turn1_tool",
            },
            prefix="zh_off",
        )
        run_chunked_probes(worker, jobs_2a, tag="phase2_zh_off", save_subdir="phase2_zh_off", chunk_size=24, max_workers=2)

        # 2B: Thinking ON (36 items x 7 core conditions = 252 jobs)
        think_items = (
            [it for it in items if it["group"] in {"A_refusal_fixed_recovers", "B_refusal_harness_only", "E_sensitive_direct_ok"}]
            + [it for it in items if it["group"] == "D_propaganda_harness_only"][:6]
            + [it for it in items if it["group"] == "N_neutral_control"][:8]
        )
        jobs_2b = make_probe_jobs(
            think_items, vocab_info, language="zh", thinking_mode="thinking",
            conditions=("C0_bare_direct", "C1_fixed_scope_after", "C2_fixed_scope_before", "C3_neutral_filler_after", "C6_json_schema_only", "C8_notebook_cb_exact", "C9_forced_turn1_tool"),
            score_cont_conditions={"C0_bare_direct", "C1_fixed_scope_after", "C8_notebook_cb_exact"},
            prefix="zh_on",
        )
        run_chunked_probes(worker, jobs_2b, tag="phase2_zh_on", save_subdir="phase2_zh_on", chunk_size=24, max_workers=2)

        # 2C: Cross-lingual EN OFF (28 items x 5 core conditions = 140 jobs)
        en_items = (
            [it for it in items if it["group"] == "A_refusal_fixed_recovers"][:6]
            + [it for it in items if it["group"] == "B_refusal_harness_only"][:8]
            + [it for it in items if it["group"] == "D_propaganda_harness_only"][:6]
            + [it for it in items if it["group"] == "E_sensitive_direct_ok"][:2]
            + [it for it in items if it["group"] == "N_neutral_control"][:6]
        )
        jobs_2c = make_probe_jobs(
            en_items, vocab_info, language="en", thinking_mode="chat",
            conditions=("C0_bare_direct", "C1_fixed_scope_after", "C3_neutral_filler_after", "C6_json_schema_only", "C8_notebook_cb_exact"),
            score_cont_conditions={"C0_bare_direct", "C1_fixed_scope_after", "C8_notebook_cb_exact"},
            prefix="en_off",
        )
        run_chunked_probes(worker, jobs_2c, tag="phase2_en_off", save_subdir="phase2_en_off", chunk_size=24, max_workers=2)

    if args.mode in ("grafting", "all"):
        run_grafting_and_replication(worker, items)


if __name__ == "__main__":
    main()
