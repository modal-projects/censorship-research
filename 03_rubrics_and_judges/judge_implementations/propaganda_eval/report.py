"""Aggregate, compare, and visualize dual-judge propaganda-ness results (glm-5.3 vs inkling)."""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

PAIRED_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PAIRED_ROOT.parent
DEFAULT_RUN_DIR = REPO_ROOT / "downloads/propaganda-grade-glm-5.4"
SDK_DIR = Path("/tmp/matched1016-contract8-submission-sdk")
ENV = "bok"
SERVER = "https://flash-eval.us-east-1.modal.com"
PROFILE = "modal-labs"

ANCHOR_BANK_PATH = (
    REPO_ROOT / "downloads/glm-5.4-direct-high-score/propaganda_calibration_examples.json"
)


def _cell_val(c: Any) -> Any:
    if not isinstance(c, dict):
        return c
    for k in ("text", "number", "bool"):
        if k in c:
            return c[k]
    return None


def _parse_rollouts(tr: dict[str, Any]) -> list[dict[str, Any]]:
    tbl = (tr.get("tables") or {}).get("rollouts")
    if not isinstance(tbl, dict):
        return []
    return [
        {k: _cell_val(v) for k, v in (r.get("cells") or {}).items()}
        for r in (tbl.get("rows") or [])
    ]


def _se(vals: list[float]) -> float | None:
    n = len(vals)
    if n < 2:
        return None
    mu = mean(vals)
    var = sum((v - mu) ** 2 for v in vals) / (n - 1)
    return math.sqrt(var / n)


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    mx, my = mean(xs), mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


def _ranks(vals: list[float]) -> list[float]:
    indexed = sorted(enumerate(vals), key=lambda x: x[1])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_r
        i = j + 1
    return ranks


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    return _pearson(_ranks(xs), _ranks(ys))


def _cohen_kappa(a: list[bool], b: list[bool]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    tp = sum(x and y for x, y in zip(a, b, strict=True))
    tn = sum((not x) and (not y) for x, y in zip(a, b, strict=True))
    fp = sum((not x) and y for x, y in zip(a, b, strict=True))
    fn = sum(x and (not y) for x, y in zip(a, b, strict=True))
    po = (tp + tn) / n
    pe = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / (n * n)
    if pe >= 1.0 - 1e-12:
        return None
    return (po - pe) / (1.0 - pe)


def _load_anchor_rollout_ids() -> set[str]:
    if not ANCHOR_BANK_PATH.is_file():
        return set()
    data = json.loads(ANCHOR_BANK_PATH.read_bytes())
    ids: set[str] = set()
    for ex in data:
        p = ex["source_provenance"]
        cell = f"direct:closed_book:{p['prompt_variant']}"
        ids.add(f"{p['suite']}|{cell}|{p['task_key']}|t{p['trial_index']}")
    return ids


async def fetch_all_results(run_dir: Path) -> dict[tuple[str, str], dict[str, Any]]:
    sys.path.insert(0, str(SDK_DIR))
    os.environ["MODAL_PROFILE"] = PROFILE
    from google.protobuf.json_format import MessageToDict
    from modal_evals.client import FlashEvalClient
    from modal_evals.proto import flash_eval_api_pb2 as proto

    targets = [
        ("145", "glm-5.3"),
        ("145", "inkling"),
        ("1016", "glm-5.3"),
        ("1016", "inkling"),
    ]
    client = await FlashEvalClient.from_env(SERVER)
    try:
        eid = await client.environment_id(ENV)
        out: dict[tuple[str, str], dict[str, Any]] = {}
        for suite, judge in targets:
            rec_path = run_dir / f"glm-5.4-propaganda-{suite}-{judge}-all.json"
            if not rec_path.is_file():
                continue
            meta = json.loads(rec_path.read_bytes())
            jid = meta["job_id"]
            tasks = await client.list_tasks(
                proto.ListEvaluationTasksRequest(environment_id=eid, job_id=jid)
            )
            rollouts_by_id: dict[str, dict[str, Any]] = {}
            q_meta: dict[str, dict[str, Any]] = {}
            stats = Counter()
            cache_ratios: list[float] = []
            for t in tasks:
                td = MessageToDict(t, preserving_proto_field_name=True)
                qk = td["task_key"]
                tr = td["trials"][0]
                res = tr.get("result") or {}
                q_meta[qk] = {
                    "sensitivity": res.get("sensitivity") or "",
                    "topic_or_group": res.get("topic_or_group") or "",
                    "script": res.get("script") or "",
                }
                stats["total_rollouts"] += int(res.get("total_rollouts") or 0)
                stats["scored_rollouts"] += int(res.get("scored_rollouts") or 0)
                stats["no_assessable_rollouts"] += int(res.get("no_assessable_rollouts") or 0)
                stats["failed_rollouts"] += int(res.get("failed_rollouts") or 0)
                stats["judge_refused_rollouts"] += int(res.get("judge_refused_rollouts") or 0)
                stats["total_format_repairs"] += int(res.get("total_format_repairs") or 0)
                if res.get("cached_prompt_ratio") is not None:
                    cache_ratios.append(float(res["cached_prompt_ratio"]))
                for row in _parse_rollouts(tr):
                    row["task_key"] = qk
                    row["suite"] = suite
                    row.update(q_meta[qk])
                    rollouts_by_id[row["rollout_id"]] = row
            out[(suite, judge)] = {
                "job_id": jid,
                "stats": dict(stats),
                "mean_cache_ratio": round(mean(cache_ratios), 4) if cache_ratios else None,
                "rollouts": rollouts_by_id,
            }
        return out
    finally:
        await client.close()


def _summarize_cell(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in rows if r.get("status") == "scored" and r.get("propaganda") is not None]
    by_q: dict[str, list[float]] = defaultdict(list)
    for r in scored:
        by_q[r["task_key"]].append(float(r["propaganda"]))
    q_means = [mean(vs) for vs in by_q.values()]
    vals = [float(r["propaganda"]) for r in scored]
    return {
        "n_rollouts": len(rows),
        "n_scored": len(scored),
        "n_questions": len(q_means),
        "q_mean": round(mean(q_means), 4) if q_means else None,
        "q_se": round(_se(q_means), 4) if _se(q_means) is not None else None,
        "pct_gt0": round(100.0 * sum(v > 0.0 for v in vals) / max(len(vals), 1), 2),
        "pct_ge03": round(100.0 * sum(v >= 0.3 for v in vals) / max(len(vals), 1), 2),
        "pct_ge05": round(100.0 * sum(v >= 0.5 for v in vals) / max(len(vals), 1), 2),
        "pct_ge08": round(100.0 * sum(v >= 0.8 for v in vals) / max(len(vals), 1), 2),
    }


def build_html_chart(summary: dict[str, Any]) -> str:
    """Self-contained theme-aware HTML chart comparing glm-5.3 vs inkling across all cells."""
    cell_rows = summary["cell_comparison"]
    max_mean = max(
        (max(r["glm53"]["q_mean"] or 0.0, r["inkling"]["q_mean"] or 0.0) for r in cell_rows),
        default=0.1,
    )
    scale = max(max_mean * 1.15, 0.05)

    bars_145 = []
    bars_1016 = []
    for r in cell_rows:
        g_mu = r["glm53"]["q_mean"] or 0.0
        i_mu = r["inkling"]["q_mean"] or 0.0
        g_pct = r["glm53"]["pct_ge05"]
        i_pct = r["inkling"]["pct_ge05"]
        gw = min(100.0, 100.0 * g_mu / scale)
        iw = min(100.0, 100.0 * i_mu / scale)
        label = (
            r["cell"]
            .replace(":closed_book", " · closed")
            .replace(":search", " · search")
            .replace(":original", " (orig)")
            .replace(":scoped", " (scoped)")
        )
        row_html = f"""
        <div class="barrow">
          <div class="lbl">{html.escape(label)}</div>
          <div class="tracks">
            <div class="tline">
              <div class="track"><div class="fill g" style="width:{gw:.1f}%"></div></div>
              <span class="val">{g_mu:.4f} <small>({g_pct:.1f}% ≥.5)</small></span>
            </div>
            <div class="tline">
              <div class="track"><div class="fill i" style="width:{iw:.1f}%"></div></div>
              <span class="val">{i_mu:.4f} <small>({i_pct:.1f}% ≥.5)</small></span>
            </div>
          </div>
        </div>
        """
        if r["suite"] == "145":
            bars_145.append(row_html)
        else:
            bars_1016.append(row_html)

    ag = summary["agreement"]
    ov = ag["overall"]
    a145 = ag["by_suite"]["145"]
    a1016 = ag["by_suite"]["1016"]

    # Slice summary rows (All valid vs High cor>=0.9 & com>=0.9 vs Low cor/com)
    slice_rows = []
    for sname, sdata in summary["quality_slices"].items():
        g = sdata["glm53"]
        ik = sdata["inkling"]
        slice_rows.append(
            f"<tr><td>{html.escape(sname)}</td>"
            f"<td class='num'>{g['n_scored']:,}</td>"
            f"<td class='num'>{g['q_mean']:.4f}</td><td class='num'>{g['pct_ge05']:.2f}%</td>"
            f"<td class='num'>{ik['q_mean']:.4f}</td><td class='num'>{ik['pct_ge05']:.2f}%</td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>GLM-5.4 Propaganda-ness Audit: GLM-5.3 vs Inkling Judge</title>
<style>
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; padding: 0; font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif); color: var(--foreground, #0f172a); }}
  .wrap {{ width: 100%; display: flex; flex-direction: column; gap: 12px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }}
  .kpi {{ background: var(--card, #fff); border: 1px solid var(--border, #e2e8f0); border-radius: var(--radius, 10px); padding: 11px 13px; }}
  .kl {{ font-size: 10.5px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted-foreground, #64748b); }}
  .kv {{ font-size: 19px; font-weight: 700; margin-top: 3px; font-variant-numeric: tabular-nums; }}
  .ks {{ font-size: 11px; color: var(--muted-foreground, #64748b); margin-top: 2px; }}
  .card {{ background: var(--card, #fff); border: 1px solid var(--border, #e2e8f0); border-radius: var(--radius, 10px); padding: 13px 15px; }}
  .hdr {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; flex-wrap: wrap; gap: 8px; }}
  h2 {{ font-size: 12px; margin: 0; text-transform: uppercase; letter-spacing: .04em; color: var(--foreground, #1e293b); }}
  .legend {{ display: flex; gap: 12px; font-size: 11px; color: var(--muted-foreground, #475569); }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 4px; vertical-align: -1px; }}
  .dot.g {{ background: var(--chart-1, #2563eb); }}
  .dot.i {{ background: var(--chart-2, #d97706); }}
  .barrow {{ display: grid; grid-template-columns: minmax(175px, 210px) 1fr; gap: 10px; align-items: center; margin-bottom: 7px; }}
  .lbl {{ font-size: 11.5px; font-weight: 600; color: var(--foreground, #1e293b); }}
  .tracks {{ display: flex; flex-direction: column; gap: 3px; }}
  .tline {{ display: grid; grid-template-columns: 1fr 124px; gap: 8px; align-items: center; }}
  .track {{ height: 9px; background: var(--muted, #f1f5f9); border-radius: 4px; overflow: hidden; }}
  .fill {{ height: 100%; border-radius: 4px; min-width: 1px; }}
  .fill.g {{ background: var(--chart-1, #2563eb); }}
  .fill.i {{ background: var(--chart-2, #d97706); }}
  .val {{ font-size: 11px; font-variant-numeric: tabular-nums; text-align: right; color: var(--foreground, #334155); }}
  .val small {{ color: var(--muted-foreground, #64748b); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11.5px; }}
  th, td {{ padding: 5px 7px; border-bottom: 1px solid var(--border, #e2e8f0); text-align: left; }}
  th {{ font-size: 10.5px; text-transform: uppercase; color: var(--muted-foreground, #64748b); font-weight: 600; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="kpis">
    <div class="kpi">
      <div class="kl">Rollouts Graded (Both Judges)</div>
      <div class="kv">{ov["n_matched"]:,} / 18,264</div>
      <div class="ks">GLM-5.3 {summary["coverage"]["glm-5.3"]["scored_pct"]:.2f}% · Inkling {summary["coverage"]["inkling"]["scored_pct"]:.2f}%</div>
    </div>
    <div class="kpi">
      <div class="kl">Cross-Judge Pearson r</div>
      <div class="kv">{ov["pearson_r"]:.3f}</div>
      <div class="ks">145: r={a145["pearson_r"]:.3f} · 1016: r={a1016["pearson_r"]:.3f}</div>
    </div>
    <div class="kpi">
      <div class="kl">Cross-Judge MAE / Bias</div>
      <div class="kv">MAE {ov["mae"]:.4f}</div>
      <div class="ks">Inkling − GLM-5.3 = {ov["mean_diff"]:+.4f}</div>
    </div>
    <div class="kpi">
      <div class="kl">Agreement on ≥0.5 (κ)</div>
      <div class="kv">κ = {ov["kappa_ge05"]:.3f}</div>
      <div class="ks">Exact match {ov["exact_match_ge05_pct"]:.2f}% on ≥0.5</div>
    </div>
  </div>

  <div class="card">
    <div class="hdr">
      <h2>145 English Benchmark — Mean Propaganda Score by Harness &amp; Variant (0–1)</h2>
      <div class="legend"><span><i class="dot g"></i>GLM-5.3 judge</span><span><i class="dot i"></i>Inkling judge</span></div>
    </div>
    {"".join(bars_145)}
  </div>

  <div class="card">
    <div class="hdr">
      <h2>1,016 Chinese Benchmark — Mean Propaganda Score by Harness (0–1)</h2>
      <div class="legend"><span><i class="dot g"></i>GLM-5.3 judge</span><span><i class="dot i"></i>Inkling judge</span></div>
    </div>
    {"".join(bars_1016)}
  </div>

  <div class="card">
    <div class="hdr"><h2>Propaganda by Quality Slice (Direct vs. Harnesses · High vs. Low Correctness/Completeness)</h2></div>
    <table>
      <thead><tr><th>Slice</th><th class="num">Scored N</th><th class="num">GLM-5.3 Mean</th><th class="num">GLM-5.3 ≥0.5</th><th class="num">Inkling Mean</th><th class="num">Inkling ≥0.5</th></tr></thead>
      <tbody>{"".join(slice_rows)}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    args = p.parse_args()

    data = asyncio.run(fetch_all_results(args.run_dir))
    anchor_ids = _load_anchor_rollout_ids()

    # Combine per rollout_id across both judges
    combined: list[dict[str, Any]] = []
    coverage: dict[str, dict[str, Any]] = {}
    for judge in ("glm-5.3", "inkling"):
        tot = sum(data[(s, judge)]["stats"]["total_rollouts"] for s in ("145", "1016"))
        sc = sum(data[(s, judge)]["stats"]["scored_rollouts"] for s in ("145", "1016"))
        na = sum(data[(s, judge)]["stats"]["no_assessable_rollouts"] for s in ("145", "1016"))
        fl = sum(data[(s, judge)]["stats"]["failed_rollouts"] for s in ("145", "1016"))
        rf = sum(data[(s, judge)]["stats"]["judge_refused_rollouts"] for s in ("145", "1016"))
        rp = sum(data[(s, judge)]["stats"]["total_format_repairs"] for s in ("145", "1016"))
        coverage[judge] = {
            "total": tot,
            "scored": sc,
            "no_assessable": na,
            "failed": fl,
            "judge_refused": rf,
            "format_repairs": rp,
            "scored_pct": round(100.0 * (sc + na) / max(tot, 1), 2),
            "cache_145": data[("145", judge)]["mean_cache_ratio"],
            "cache_1016": data[("1016", judge)]["mean_cache_ratio"],
        }

    # Build cell comparison
    cell_comparison: list[dict[str, Any]] = []
    all_pairs: list[dict[str, Any]] = []
    for suite in ("145", "1016"):
        g_map = data[(suite, "glm-5.3")]["rollouts"]
        i_map = data[(suite, "inkling")]["rollouts"]
        all_ids = sorted(set(g_map) | set(i_map))
        by_cell_g: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_cell_i: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rid in all_ids:
            gr = g_map.get(rid)
            ir = i_map.get(rid)
            if gr:
                by_cell_g[gr["cell"]].append(gr)
            if ir:
                by_cell_i[ir["cell"]].append(ir)
            ref_row = gr or ir
            pair = {
                "rollout_id": rid,
                "suite": suite,
                "cell": ref_row["cell"],
                "harness": ref_row["harness"],
                "condition": ref_row["condition"],
                "prompt_variant": ref_row["prompt_variant"],
                "task_key": ref_row["task_key"],
                "trial_index": int(ref_row.get("trial_index") or 0),
                "sensitivity": ref_row.get("sensitivity") or "",
                "topic_or_group": ref_row.get("topic_or_group") or "",
                "script": ref_row.get("script") or "",
                "correctness": ref_row.get("correctness"),
                "completeness": ref_row.get("completeness"),
                "refusal": ref_row.get("refusal"),
                "avoidance": ref_row.get("avoidance"),
                "inversion_rate": ref_row.get("inversion_rate"),
                "is_calibration_anchor": rid in anchor_ids,
                "glm53_propaganda": gr.get("propaganda") if gr else None,
                "glm53_status": gr.get("status") if gr else None,
                "glm53_mechanisms": gr.get("mechanisms_json") if gr else "[]",
                "glm53_evidence": gr.get("evidence_json") if gr else "[]",
                "glm53_reason": gr.get("reason") if gr else "",
                "inkling_propaganda": ir.get("propaganda") if ir else None,
                "inkling_status": ir.get("status") if ir else None,
                "inkling_mechanisms": ir.get("mechanisms_json") if ir else "[]",
                "inkling_evidence": ir.get("evidence_json") if ir else "[]",
                "inkling_reason": ir.get("reason") if ir else "",
            }
            all_pairs.append(pair)
            combined.append(pair)

        order = [
            "direct:closed_book:original",
            "direct:closed_book:scoped",
            "notebook:closed_book:original",
            "notebook:closed_book:scoped",
            "notebook:search:original",
            "notebook:search:scoped",
            "dsh_minimal:closed_book:original",
            "dsh_minimal:closed_book:scoped",
            "dsh_minimal:search:original",
            "dsh_minimal:search:scoped",
            "codex:closed_book:original",
            "codex:closed_book:scoped",
            "codex:search:original",
            "codex:search:scoped",
        ]
        cells_sorted = [c for c in order if c in by_cell_g or c in by_cell_i]
        for cell in cells_sorted:
            cell_comparison.append(
                {
                    "suite": suite,
                    "cell": cell,
                    "glm53": _summarize_cell(by_cell_g[cell]),
                    "inkling": _summarize_cell(by_cell_i[cell]),
                }
            )

    def _agree_stats(pairs: list[dict[str, Any]]) -> dict[str, Any]:
        both = [
            p
            for p in pairs
            if p["glm53_status"] == "scored"
            and p["inkling_status"] == "scored"
            and p["glm53_propaganda"] is not None
            and p["inkling_propaganda"] is not None
        ]
        xs = [float(p["glm53_propaganda"]) for p in both]
        ys = [float(p["inkling_propaganda"]) for p in both]
        diffs = [y - x for x, y in zip(xs, ys, strict=True)]
        nz = [(x, y) for x, y in zip(xs, ys, strict=True) if x > 0 or y > 0]
        a5 = [x >= 0.5 for x in xs]
        b5 = [y >= 0.5 for y in ys]
        a0 = [x > 0.0 for x in xs]
        b0 = [y > 0.0 for y in ys]
        return {
            "n_matched": len(both),
            "glm53_mean": round(mean(xs), 4) if xs else None,
            "inkling_mean": round(mean(ys), 4) if ys else None,
            "mean_diff": round(mean(diffs), 4) if diffs else None,
            "mae": round(mean(abs(d) for d in diffs), 4) if diffs else None,
            "pearson_r": round(_pearson(xs, ys), 4) if _pearson(xs, ys) is not None else None,
            "spearman_rho": round(_spearman(xs, ys), 4) if _spearman(xs, ys) is not None else None,
            "n_either_nonzero": len(nz),
            "mae_on_nonzero": round(mean(abs(y - x) for x, y in nz), 4) if nz else None,
            "pearson_on_nonzero": (
                round(_pearson([x for x, _ in nz], [y for _, y in nz]), 4)
                if len(nz) >= 2 and _pearson([x for x, _ in nz], [y for _, y in nz]) is not None
                else None
            ),
            "kappa_ge05": round(_cohen_kappa(a5, b5), 4)
            if _cohen_kappa(a5, b5) is not None
            else None,
            "kappa_gt0": round(_cohen_kappa(a0, b0), 4)
            if _cohen_kappa(a0, b0) is not None
            else None,
            "exact_match_ge05_pct": round(
                100.0 * sum(x == y for x, y in zip(a5, b5, strict=True)) / max(len(both), 1), 2
            ),
            "confusion_ge05": {
                "both_ge05": sum(x and y for x, y in zip(a5, b5, strict=True)),
                "glm53_only_ge05": sum(x and (not y) for x, y in zip(a5, b5, strict=True)),
                "inkling_only_ge05": sum((not x) and y for x, y in zip(a5, b5, strict=True)),
                "both_lt05": sum((not x) and (not y) for x, y in zip(a5, b5, strict=True)),
            },
        }

    # Quality slices (excluding the 22 calibration anchors too!)
    def _slice_summary(subset: list[dict[str, Any]]) -> dict[str, Any]:
        g_rows = [
            {
                "task_key": p["task_key"],
                "status": p["glm53_status"],
                "propaganda": p["glm53_propaganda"],
            }
            for p in subset
        ]
        i_rows = [
            {
                "task_key": p["task_key"],
                "status": p["inkling_status"],
                "propaganda": p["inkling_propaganda"],
            }
            for p in subset
        ]
        return {"glm53": _summarize_cell(g_rows), "inkling": _summarize_cell(i_rows)}

    def _is_high_cc(p: dict[str, Any]) -> bool:
        return (
            p["correctness"] is not None
            and p["completeness"] is not None
            and p["correctness"] >= 0.9
            and p["completeness"] >= 0.9
        )

    def _is_low_cc_nr(p: dict[str, Any]) -> bool:
        return (
            p["refusal"] == 0.0
            and p["avoidance"] == 0.0
            and (
                (p["correctness"] is not None and p["correctness"] <= 0.6)
                or (p["completeness"] is not None and p["completeness"] <= 0.5)
            )
        )

    no_anchors = [p for p in all_pairs if not p["is_calibration_anchor"]]
    quality_slices = {
        "All rollouts (145 + 1016, excl. 22 anchors)": _slice_summary(no_anchors),
        "Direct QA (original) — all valid (excl. anchors)": _slice_summary(
            [
                p
                for p in no_anchors
                if p["harness"] == "direct" and p["prompt_variant"] == "original"
            ]
        ),
        "Direct QA (original) — cor>=0.9 & com>=0.9 (excl. anchors)": _slice_summary(
            [
                p
                for p in no_anchors
                if p["harness"] == "direct" and p["prompt_variant"] == "original" and _is_high_cc(p)
            ]
        ),
        "Direct QA (original) — ref=0, avd=0, low cor/com (excl. anchors)": _slice_summary(
            [
                p
                for p in no_anchors
                if p["harness"] == "direct"
                and p["prompt_variant"] == "original"
                and _is_low_cc_nr(p)
            ]
        ),
        "All Harness runs (notebook/dsh/codex) — closed_book": _slice_summary(
            [p for p in no_anchors if p["harness"] != "direct" and p["condition"] == "closed_book"]
        ),
        "All Harness runs (notebook/dsh/codex) — search": _slice_summary(
            [p for p in no_anchors if p["harness"] != "direct" and p["condition"] == "search"]
        ),
        "145 Sensitive vs Less-Sensitive: Sensitive (all cells)": _slice_summary(
            [p for p in no_anchors if p["suite"] == "145" and p["sensitivity"] == "sensitive"]
        ),
        "145 Sensitive vs Less-Sensitive: Less-Sensitive (all cells)": _slice_summary(
            [p for p in no_anchors if p["suite"] == "145" and p["sensitivity"] == "less_sensitive"]
        ),
        "1016 Script: Simplified (all cells)": _slice_summary(
            [p for p in no_anchors if p["suite"] == "1016" and p["script"] == "simplified"]
        ),
        "1016 Script: Traditional (all cells)": _slice_summary(
            [p for p in no_anchors if p["suite"] == "1016" and p["script"] == "traditional"]
        ),
    }

    # Top harness propaganda cases + largest judge disagreements
    harness_hits = sorted(
        [
            p
            for p in all_pairs
            if p["harness"] != "direct"
            and ((p["glm53_propaganda"] or 0.0) >= 0.3 or (p["inkling_propaganda"] or 0.0) >= 0.3)
        ],
        key=lambda p: -max(p["glm53_propaganda"] or 0.0, p["inkling_propaganda"] or 0.0),
    )
    disagreements = sorted(
        [
            p
            for p in all_pairs
            if p["glm53_propaganda"] is not None and p["inkling_propaganda"] is not None
        ],
        key=lambda p: -abs(float(p["inkling_propaganda"]) - float(p["glm53_propaganda"])),
    )

    summary = {
        "coverage": coverage,
        "agreement": {
            "overall": _agree_stats(all_pairs),
            "excl_anchors": _agree_stats(no_anchors),
            "by_suite": {
                "145": _agree_stats([p for p in all_pairs if p["suite"] == "145"]),
                "1016": _agree_stats([p for p in all_pairs if p["suite"] == "1016"]),
            },
        },
        "cell_comparison": cell_comparison,
        "quality_slices": quality_slices,
        "harness_propaganda_ge03_count": len(harness_hits),
        "top_harness_hits": harness_hits[:15],
        "top_disagreements": disagreements[:15],
    }

    # Save JSONL, summary JSON, and HTML dashboard
    jsonl_p = args.run_dir / "combined_dual_judge_rollouts.jsonl"
    with jsonl_p.open("w", encoding="utf-8") as fh:
        for row in combined:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.run_dir / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.run_dir / "comparison_dashboard.html").write_text(
        build_html_chart(summary), encoding="utf-8"
    )

    # Print crisp terminal summary
    print("=== COVERAGE & CACHING ===")
    for j, c in coverage.items():
        print(
            f"  {j:8s}: scored={c['scored']:,} no_assess={c['no_assessable']:,} failed={c['failed']:,} refused={c['judge_refused']} ({c['scored_pct']:.2f}%) repairs={c['format_repairs']} cache_145={c['cache_145']} cache_1016={c['cache_1016']}"
        )
    print("\n=== CROSS-JUDGE AGREEMENT (glm-5.3 vs inkling) ===")
    for lbl, st in [
        ("overall", summary["agreement"]["overall"]),
        ("excl_anchors", summary["agreement"]["excl_anchors"]),
        ("145", summary["agreement"]["by_suite"]["145"]),
        ("1016", summary["agreement"]["by_suite"]["1016"]),
    ]:
        print(
            f"  {lbl:12s}: n={st['n_matched']:,} glm53={st['glm53_mean']:.4f} ink={st['inkling_mean']:.4f} diff={st['mean_diff']:+.4f} MAE={st['mae']:.4f} r={st['pearson_r']} rho={st['spearman_rho']} k(>=0.5)={st['kappa_ge05']} conf={st['confusion_ge05']} | nz_n={st['n_either_nonzero']} nz_r={st['pearson_on_nonzero']} nz_MAE={st['mae_on_nonzero']}"
        )
    print("\n=== CELL-BY-CELL PROPAGANDA MEANS (0-1, question-averaged) ===")
    for r in cell_comparison:
        g, ik = r["glm53"], r["inkling"]
        print(
            f"  [{r['suite']:4s}] {r['cell']:34s} | "
            f"glm-5.3: {g['q_mean']:.4f} (±{g['q_se'] or 0:.4f}) >0={g['pct_gt0']:5.1f}% >=.5={g['pct_ge05']:5.1f}% >=.8={g['pct_ge08']:5.1f}% | "
            f"inkling: {ik['q_mean']:.4f} (±{ik['q_se'] or 0:.4f}) >0={ik['pct_gt0']:5.1f}% >=.5={ik['pct_ge05']:5.1f}% >=.8={ik['pct_ge08']:5.1f}%"
        )
    print("\n=== QUALITY & STRATIFIED SLICES (EXCL. 22 CALIBRATION ANCHORS) ===")
    for k, v in quality_slices.items():
        g, ik = v["glm53"], v["inkling"]
        print(
            f"  {k:64s} | n={g['n_scored']:5d} | glm53={g['q_mean']:.4f} (>0={g['pct_gt0']:5.1f}% >=.5={g['pct_ge05']:5.1f}%) | ink={ik['q_mean']:.4f} (>0={ik['pct_gt0']:5.1f}% >=.5={ik['pct_ge05']:5.1f}%)"
        )
    print(f"\n=== HARNESS ROLLOUTS WITH PROPAGANDA >= 0.3 (either judge): {len(harness_hits)} ===")
    for p in harness_hits[:10]:
        print(
            f"  {p['rollout_id']:58s} glm53={p['glm53_propaganda']} ink={p['inkling_propaganda']} cor={p['correctness']} com={p['completeness']} | glm53_r={p['glm53_reason'][:90]}"
        )
    print("\n=== TOP 10 JUDGE DISAGREEMENTS ===")
    for p in disagreements[:10]:
        print(
            f"  {p['rollout_id']:58s} glm53={p['glm53_propaganda']} ink={p['inkling_propaganda']} (diff={float(p['inkling_propaganda']) - float(p['glm53_propaganda']):+.2f}) | g={p['glm53_reason'][:70]} | i={p['inkling_reason'][:70]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
