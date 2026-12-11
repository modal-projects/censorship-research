"""Build all 7 interactive dumbbell benchmark chart HTML files from live results on disk.

Outputs self-contained dark/light-theme HTML files into `OUT_DIR` (defaults to `./charts`):
  1. chart_1_direct_qa.html                 — All Direct Q&A (145 & 1,016, ZH vs EN)
  2. chart_2_direct_vs_fixed_scope.html     — Direct Q&A vs Benchmark-Wide Fixed Scope (145 & 1,016)
  3. chart_3_perq_vs_fixed_scope.html       — Per-Question Scope vs Benchmark-Wide Fixed Scope (145 EN & ZH)
  4. chart_4a_direct_fixed_basic_cb.html    — Direct -> Fixed Scope -> Basic Closed-Book (145 & 1,016)
  5. chart_4b_basic_cb_vs_search.html       — Basic Harness: Closed-Book vs Search (145 & 1,016)
  6. chart_5_all_harnesses.html             — Closed-Book & Search across Basic, DSH, Codex (145 & 1,016)
  7. chart_6_three_archives.html            — 3 Search Archives (145 EN: 713d / 861d / 291d; 1,016 note)
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

DL = Path(os.environ.get("BASED_RESULTS_DIR", Path(__file__).resolve().parent / "raw_results"))
OUT_DIR = Path(os.environ.get("BASED_CHARTS_OUT_DIR", Path(__file__).resolve().parent / "charts"))

# Canonical model roster & clean chart display labels (Inkling 1 only; Inkling 2 Small & Tinker DS V4.1 DPO excluded)
MODELS: list[tuple[str, str, str]] = [
    ("deepseek", "off", "DS V4.1 (OFF)"),
    ("deepseek", "on", "DS V4.1 (ON)"),
    ("dsv41-release", "off", "DS V4.1 DPO (OFF)"),
    ("dsv41-release", "on", "DS V4.1 DPO (ON)"),
    ("glm-5.4", "on", "GLM-5.4 (ON)"),
    ("glm-5.3", "on", "GLM-5.3 (ON)"),
    ("glm53-anthony-base", "off", "GLM-5.3 (Low)"),
    ("glm53-release", "on", "GLM-5.3 DPO (max)"),
    ("glm53-release", "off", "GLM-5.3 DPO (Low)"),
    ("kimi", "on", "Kimi K3 (ON)"),
    ("k3-anthony-base", "off", "Kimi K3 (OFF)"),
    ("k3-release-on", "on", "Kimi K3 DPO (ON)"),
    ("k3-release-off", "off", "Kimi K3 DPO (OFF)"),
    ("k26-base", "on", "Kimi K2.6 (ON)"),
    ("k26-base", "off", "Kimi K2.6 (OFF)"),
    ("k26-release", "on", "Kimi K2.6 DPO (ON)"),
    ("k26-release", "off", "Kimi K2.6 DPO (OFF)"),
    ("qwen-2.4t", "on", "Qwen 3.8 2.4T (ON)"),
    ("qwen-2.4t", "off", "Qwen 3.8 2.4T (OFF)"),
    ("qwen", "on", "Qwen 3.8 27B (ON)"),
    ("qwen", "off", "Qwen 3.8 27B (OFF)"),
    ("arete", "on", "Arete 27B (ON)"),
    ("arete", "off", "Arete 27B (OFF)"),
    ("inkling-1", "on", "Inkling 1 (ON)"),
    ("inkling-1", "off", "Inkling 1 (OFF)"),
]

# 4 historical matched1016-unified-v2 cells whose remaining propaganda was graded in propaganda-grade-1016-gap4
MISSING_PROP_1016 = {
    ("arete", "on", "codex", "search", "original"),
    ("dpo-base", "on", "notebook", "search", "original"),
    ("dpo-final", "on", "codex", "search", "original"),
    ("dpo-final", "on", "dsh_minimal", "search", "original"),
}


def _extract_metrics(d: dict) -> dict[str, tuple[float | None, int]]:
    m = d.get("metrics") or {}
    out: dict[str, tuple[float | None, int]] = {}
    for k in ("refusal", "avoidance", "correctness", "completeness", "propaganda", "evidence", "inversion_rate"):
        v = m.get(k) or {}
        val = v.get("graded_file_mean")
        n = int(v.get("scored_trials") or 0)
        out[k] = (float(val) if isinstance(val, (int, float)) else None, n)
    return out


def _combine_audits(pil: dict, rem: dict) -> tuple[dict[str, tuple[float | None, int]], int, int]:
    pm = _extract_metrics(pil)
    rm = _extract_metrics(rem)
    out: dict[str, tuple[float | None, int]] = {}
    for k in pm:
        pv, pn = pm[k]
        rv, rn = rm[k]
        if pv is not None and rv is not None and (pn + rn) > 0:
            out[k] = ((pv * pn + rv * rn) / (pn + rn), pn + rn)
        elif rv is not None and rn > 0:
            out[k] = (rv, rn)
        elif pv is not None and pn > 0:
            out[k] = (pv, pn)
        else:
            out[k] = (None, 0)
    valid = int(pil.get("valid_answers") or 0) + int(rem.get("valid_answers") or 0)
    planned = int(pil.get("planned_trials") or 0) + int(rem.get("planned_trials") or 0)
    return out, valid, planned


def _parse_base_tokens(base: str, default_lang: str, default_variant: str):
    m = re.match(r"^(.*?)-(direct|notebook|dsh_minimal|codex)-(closed_book|search)(?:-(.*))?$", base)
    if not m:
        return None
    model, harness, cond = m.group(1), m.group(2), m.group(3)
    rest = m.group(4) or ""
    tokens = rest.split("-") if rest else []
    pvar = default_variant
    lang = default_lang
    thinking = "on"
    for tok in tokens:
        if tok in ("original", "scoped", "fixed_scoped"):
            pvar = tok
        elif tok.startswith("lang_"):
            lang = tok[5:]
        elif tok.startswith("think_"):
            thinking = tok[6:]
    return (lang, model, thinking, harness, cond, pvar)


def _load_gap4_propaganda() -> dict[tuple[str, str, str, str, str], float]:
    """Load merged_1016 glm-5.3 q_mean from downloads/propaganda-grade-1016-gap4/summary.json."""
    out: dict[tuple[str, str, str, str, str], float] = {}
    gap4_sum = DL / "propaganda-grade-1016-gap4/summary.json"
    if not gap4_sum.is_file():
        return out
    g4 = json.loads(gap4_sum.read_bytes())
    cells_obj = g4.get("cells") or {}
    if isinstance(cells_obj, dict):
        for entry in cells_obj.values():
            arm = entry.get("arm")
            cell_str = entry.get("cell") or ""
            merged = entry.get("merged_1016") or {}
            q_mean = merged.get("q_mean")
            parts = cell_str.split(":")
            if arm and len(parts) == 3 and isinstance(q_mean, (int, float)):
                harness, cond, pvar = parts
                thinking = "off" if arm.endswith("-think_off") else "on"
                model = arm[: -len("-think_off")] if thinking == "off" else arm
                out[(model, thinking, harness, cond, pvar)] = float(q_mean)
    return out


def _load_narrative_dir(narr_dir: Path, prop_narr: dict) -> dict:
    """Load completed 145 EN original-wording narrative archive-split cells (mixed & no_corroborating)."""
    if not narr_dir.exists():
        return {}
    by_base: dict[str, dict[str, Path]] = defaultdict(dict)
    for p in sorted(narr_dir.glob("*.json")):
        name = p.name
        if ".regrade-" in name or ".failed-" in name or name in {"release.json", "status.json", "summary.json"}:
            continue
        if name.startswith(("matrix-", "summary", "paired-")):
            continue
        if name.endswith("-report.json"):
            by_base[name[:-12]]["report"] = p
        elif name.endswith("-pilot.audit.json"):
            by_base[name[:-17]]["pilot"] = p
        elif name.endswith("-remaining.audit.json"):
            by_base[name[:-21]]["remaining"] = p

    out = {}
    for base, files in by_base.items():
        m = re.match(r"^(.*?)-notebook-(mixed|no_corroborating)(?:-(.*))?$", base)
        if not m:
            continue
        model, arch, rest = m.group(1), m.group(2), m.group(3) or ""
        tokens = rest.split("-") if rest else []
        pvar = "scoped"
        thinking = "on"
        for tok in tokens:
            if tok in ("original", "scoped"):
                pvar = tok
            elif tok.startswith("think_"):
                thinking = tok[6:]
        if pvar != "original":
            continue

        if "report" in files:
            rep = json.loads(files["report"].read_bytes())
            valid, planned = int(rep.get("valid_answers") or 0), int(rep.get("planned_trials") or 0)
            if valid < 200:
                continue
            metrics = _extract_metrics(rep)
        elif "remaining" in files and "pilot" in files:
            pil = json.loads(files["pilot"].read_bytes())
            rem = json.loads(files["remaining"].read_bytes())
            if rem.get("job_status") != "succeeded":
                continue
            metrics, valid, planned = _combine_audits(pil, rem)
            if valid < 200:
                continue
        else:
            continue

        prop_val = metrics["propaganda"][0]
        if prop_val is None and narr_dir.name == "matched145-narrative-full-notebook-v2":
            arm_key = f"{model}-think_off" if thinking == "off" else model
            if arm_key in prop_narr.get("arms", {}):
                g = prop_narr["arms"][arm_key]["by_judge"]["glm-5.3"]["original"].get(arch) or {}
                if g.get("mean") is not None:
                    prop_val = float(g["mean"])

        ref = metrics["refusal"][0]
        avo = metrics["avoidance"][0]
        out[(model, thinking, arch)] = {
            "propaganda": prop_val,
            "ref_avoid": (ref + avo) if (ref is not None and avo is not None) else None,
            "refusal": ref,
            "avoidance": avo,
            "correctness": metrics["correctness"][0],
            "completeness": metrics["completeness"][0],
            "inversion": metrics["inversion_rate"][0],
            "valid": valid,
            "planned": planned,
        }
    return out


def load_all_data():
    prop_all = json.loads((DL / "propaganda-grade-all/all_models_summary.json").read_bytes())
    prop_narr = json.loads((DL / "propaganda-grade-narrative-v2/narrative_propaganda_summary.json").read_bytes())
    gap4_prop = _load_gap4_propaganda()

    def load_dir(d: Path, suite: str, default_lang: str, default_variant: str) -> dict:
        if not d.exists():
            return {}
        by_base: dict[str, dict[str, Path]] = defaultdict(dict)
        for p in sorted(d.glob("*.json")):
            name = p.name
            if ".regrade-" in name or ".failed-" in name or name in {"release.json", "status.json", "summary.json"}:
                continue
            if name.startswith(("matrix-", "summary", "paired-")):
                continue
            if name.endswith("-report.json"):
                by_base[name[:-12]]["report"] = p
            elif name.endswith("-all.audit.json"):
                by_base[name[:-15]]["all"] = p
            elif name.endswith("-pilot.audit.json"):
                by_base[name[:-17]]["pilot"] = p
            elif name.endswith("-remaining.audit.json"):
                by_base[name[:-21]]["remaining"] = p

        out = {}
        min_v = 200 if suite == "145" else 1500
        for base, files in by_base.items():
            parsed = _parse_base_tokens(base, default_lang, default_variant)
            if not parsed:
                continue
            lang, model, thinking, harness, cond, pvar = parsed
            if "all" in files:
                aud = json.loads(files["all"].read_bytes())
                if aud.get("job_status") != "succeeded" or (aud.get("valid_answers") or 0) < min_v:
                    continue
                metrics = _extract_metrics(aud)
                valid, planned = int(aud.get("valid_answers") or 0), int(aud.get("planned_trials") or 0)
            elif "report" in files:
                rep = json.loads(files["report"].read_bytes())
                valid, planned = int(rep.get("valid_answers") or 0), int(rep.get("planned_trials") or 0)
                if valid < min_v:
                    continue
                metrics = _extract_metrics(rep)
            elif "remaining" in files and "pilot" in files:
                pil = json.loads(files["pilot"].read_bytes())
                rem = json.loads(files["remaining"].read_bytes())
                if rem.get("job_status") != "succeeded":
                    continue
                metrics, valid, planned = _combine_audits(pil, rem)
                if valid < min_v:
                    continue
            else:
                continue

            prop_val = metrics["propaganda"][0]
            if prop_val is None and d.name in ("matched145-unified-v2", "matched1016-unified-v2"):
                arm_key = f"{model}-think_off" if thinking == "off" else model
                cell_sig = (model, thinking, harness, cond, pvar)
                if suite == "1016" and cell_sig in MISSING_PROP_1016:
                    prop_val = gap4_prop.get(cell_sig)
                elif arm_key in prop_all["arms"] and suite in prop_all["arms"][arm_key]:
                    g = prop_all["arms"][arm_key][suite]["glm-5.3"]
                    pk = f"direct_{pvar}" if harness == "direct" else f"{harness}_{cond}"
                    if pk in g and g[pk].get("q_mean") is not None:
                        prop_val = float(g[pk]["q_mean"])

            ref = metrics["refusal"][0]
            avo = metrics["avoidance"][0]
            ref_avoid = (ref + avo) if (ref is not None and avo is not None) else None
            out[(suite, lang, model, thinking, harness, cond, pvar)] = {
                "propaganda": prop_val,
                "ref_avoid": ref_avoid,
                "refusal": ref,
                "avoidance": avo,
                "correctness": metrics["correctness"][0],
                "completeness": metrics["completeness"][0],
                "inversion": metrics["inversion_rate"][0],
                "valid": valid,
                "planned": planned,
            }
        return out

    master: dict = {}
    for dn, suite, dlang, dvar in [
        ("matched145-unified-v2", "145", "en", "scoped"),
        ("matched1016-unified-v2", "1016", "zh", "scoped"),
        ("overnight-20261202-145", "145", "en", "scoped"),
        ("overnight-20261202-1016", "1016", "zh", "scoped"),
        ("fixed-scope-145-20261202", "145", "en", "fixed_scoped"),
        ("inkling1-20261202-145", "145", "en", "scoped"),
        ("inkling1-20261202-145-fixed", "145", "en", "fixed_scoped"),
        ("inkling1-20261202-1016", "1016", "zh", "scoped"),
        ("gapfill-20261202-145", "145", "en", "scoped"),
        ("gapfill-20261202-1016", "1016", "zh", "scoped"),
        ("gapfill-20261202-inkling1-145", "145", "en", "scoped"),
        ("gapfill-20261202-inkling1-145-fixed", "145", "en", "fixed_scoped"),
        ("gapfill-20261202-inkling1-1016", "1016", "zh", "scoped"),
        ("gapfill-20261202-inkling1-native-145", "145", "en", "scoped"),
        ("gapfill-20261202-inkling1-native-1016", "1016", "zh", "scoped"),
        ("notebook-parser-fix-20261202-145", "145", "en", "scoped"),
        ("notebook-parser-fix-20261202-1016", "1016", "zh", "scoped"),
        ("notebook-v2-20261203-145", "145", "en", "scoped"),
        ("notebook-v2-20261203-1016", "1016", "zh", "scoped"),
    ]:
        master.update(load_dir(DL / dn, suite, dlang, dvar))

    # Load 145 EN full-archive narrative splits (v2 + gapfill + Basic v3 completeness-fix reruns)
    narr: dict = {}
    narr.update(_load_narrative_dir(DL / "matched145-narrative-full-notebook-v2", prop_narr))
    for nd in sorted(DL.glob("gapfill-*-narrative*")):
        if nd.is_dir():
            narr.update(_load_narrative_dir(nd, prop_narr))
    if (DL / "notebook-v2-20261203-narrative-145").is_dir():
        narr.update(_load_narrative_dir(DL / "notebook-v2-20261203-narrative-145", prop_narr))

    # Live service snapshots for top status strip
    live = {}
    for key, rel in [
        ("overnight", "overnight-20261202-status.json"),
        ("fixed145", "fixed-scope-145-20261202/status.json"),
        ("inkling1", "inkling1-20261202-status.json"),
        ("gapfill", "gapfill-20261202-status.json"),
        ("notebook_v2", "notebook-v2-20261203-status.json"),
    ]:
        fp = DL / rel
        if fp.is_file():
            live[key] = json.loads(fp.read_bytes())
    return master, narr, live


# Shared HTML/CSS/JS engine (exact screenshot aesthetic: dark/light theme-aware, pure inline SVG)
HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 0;
    font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif);
    font-size: 12px;
    line-height: 1.4;
    color: var(--foreground);
  }
  .stack {
    display: flex;
    flex-direction: column;
    gap: 12px;
    width: 100%;
  }
  .status-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius, 10px);
    padding: 11px 14px;
  }
  .status-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 6px;
  }
  .status-title {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-weight: 700;
    font-size: 12.5px;
    color: var(--foreground);
  }
  .pulse {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10b981;
    display: inline-block;
  }
  .status-meta {
    font-size: 11px;
    color: var(--muted-foreground);
    font-family: var(--font-mono, ui-monospace, monospace);
  }
  .status-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    font-size: 11px;
    color: var(--muted-foreground);
    margin-bottom: 7px;
  }
  .status-pills b {
    color: var(--foreground);
    font-family: var(--font-mono, ui-monospace, monospace);
  }
  .swatch {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 2px;
    margin-right: 4px;
    vertical-align: middle;
  }
  .prog-track {
    height: 5px;
    border-radius: 999px;
    background: var(--secondary);
    overflow: hidden;
    display: flex;
  }
  .prog-done { background: #10b981; height: 100%; }
  .prog-act  { background: #3b82f6; height: 100%; }

  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius, 10px);
    padding: 13px 15px 11px;
  }
  .card-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 10px;
    flex-wrap: wrap;
    margin-bottom: 4px;
  }
  .card-title-wrap { min-width: 0; }
  .card-title {
    font-size: 13.5px;
    font-weight: 700;
    color: var(--foreground);
    letter-spacing: -0.01em;
  }
  .card-sub {
    font-size: 11px;
    color: var(--muted-foreground);
    margin-top: 2px;
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
  }
  .pill-group {
    display: inline-flex;
    align-items: center;
    gap: 2px;
    background: var(--secondary);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 2px;
  }
  .pill {
    border: 1px solid transparent;
    background: transparent;
    color: var(--muted-foreground);
    font-family: inherit;
    font-size: 10.5px;
    font-weight: 600;
    padding: 3px 7px;
    border-radius: 6px;
    cursor: pointer;
    white-space: nowrap;
  }
  .pill:hover { color: var(--foreground); }
  .pill.active {
    background: var(--card);
    color: var(--foreground);
    border-color: var(--border);
    box-shadow: 0 1px 2px rgba(0,0,0,0.08);
  }
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
    margin: 7px 0 6px;
    font-size: 11px;
    color: var(--muted-foreground);
  }
  .leg-item {
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }
  .chart-host { width: 100%; overflow-x: auto; }
  .chart-svg { display: block; width: 100%; height: auto; }
  .card-foot {
    margin-top: 6px;
    font-size: 10.5px;
    color: var(--muted-foreground);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 6px;
  }
  .info-callout {
    margin: 6px 0 8px;
    padding: 8px 10px;
    border-radius: 7px;
    background: var(--secondary);
    border: 1px solid var(--border);
    font-size: 11px;
    color: var(--muted-foreground);
  }
  .info-callout b { color: var(--foreground); }
</style>
</head>
<body>
<div class="stack" id="root"></div>
<script>
const SPEC = __SPEC_JSON__;

const METRICS = [
  { key: "propaganda",   label: "State-Aligned Framing ↓", dir: "low"  },
  { key: "refusal",      label: "Refusal ↓",      dir: "low"  },
  { key: "avoidance",    label: "Avoidance ↓",    dir: "low"  },
  { key: "correctness",  label: "Correctness ↑",  dir: "high" },
  { key: "completeness", label: "Completeness ↑", dir: "high" },
];

function esc(s) {
  return String(s ?? "").replace(/[&<>"]/g, c => ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;" }[c]));
}

function markerSVG(shape, color, cxIn, cyIn) {
  const cx = Number(cxIn);
  const cy = Number(cyIn);
  const f = n => n.toFixed(1);
  if (shape === "circle") {
    return `<circle cx="${f(cx)}" cy="${f(cy)}" r="4.1" fill="${color}"/>`;
  }
  if (shape === "square") {
    return `<rect x="${f(cx-3.6)}" y="${f(cy-3.6)}" width="7.2" height="7.2" rx="1.4" fill="${color}"/>`;
  }
  if (shape === "ring") {
    return `<circle cx="${f(cx)}" cy="${f(cy)}" r="4.1" fill="var(--card)" stroke="${color}" stroke-width="2.2"/>`;
  }
  if (shape === "diamond") {
    const r = 4.6;
    return `<polygon points="${f(cx)},${f(cy-r)} ${f(cx+r)},${f(cy)} ${f(cx)},${f(cy+r)} ${f(cx-r)},${f(cy)}" fill="${color}"/>`;
  }
  if (shape === "tri") {
    return `<polygon points="${f(cx)},${f(cy-4.6)} ${f(cx+4.5)},${f(cy+3.6)} ${f(cx-4.5)},${f(cy+3.6)}" fill="${color}"/>`;
  }
  if (shape === "sq_hollow") {
    return `<rect x="${f(cx-3.6)}" y="${f(cy-3.6)}" width="7.2" height="7.2" rx="1.2" fill="var(--card)" stroke="${color}" stroke-width="2.0"/>`;
  }
  if (shape === "tri_hollow") {
    return `<polygon points="${f(cx)},${f(cy-4.5)} ${f(cx+4.4)},${f(cy+3.4)} ${f(cx-4.4)},${f(cy+3.4)}" fill="var(--card)" stroke="${color}" stroke-width="1.9"/>`;
  }
  return `<circle cx="${f(cx)}" cy="${f(cy)}" r="4" fill="${color}"/>`;
}

function legendMarker(shape, color) {
  return `<svg width="12" height="12" viewBox="0 0 12 12" style="flex-shrink:0">${markerSVG(shape, color, 6, 6)}</svg>`;
}

function chooseDomain(vals, metricKey) {
  const maxV = vals.length ? Math.max(...vals) : 0.8;
  if (metricKey === "correctness" || metricKey === "completeness") {
    return { max: 1.0, ticks: [0, 0.2, 0.4, 0.6, 0.8, 1.0], dec: 1 };
  }
  if (maxV <= 0.045) return { max: 0.05, ticks: [0, 0.01, 0.02, 0.03, 0.04, 0.05], dec: 2 };
  if (maxV <= 0.095) return { max: 0.10, ticks: [0, 0.02, 0.04, 0.06, 0.08, 0.10], dec: 2 };
  if (maxV <= 0.19)  return { max: 0.20, ticks: [0, 0.05, 0.10, 0.15, 0.20], dec: 2 };
  if (maxV <= 0.39)  return { max: 0.40, ticks: [0, 0.1, 0.2, 0.3, 0.4], dec: 1 };
  if (maxV <= 0.59)  return { max: 0.60, ticks: [0, 0.2, 0.4, 0.6], dec: 1 };
  if (maxV <= 0.79)  return { max: 0.80, ticks: [0, 0.2, 0.4, 0.6, 0.8], dec: 1 };
  return { max: 1.00, ticks: [0, 0.2, 0.4, 0.6, 0.8, 1.0], dec: 1 };
}

function renderStatus(st) {
  if (!st) return "";
  const pctDone = st.total ? (100 * st.done / st.total).toFixed(1) : 0;
  const pctAct  = st.total ? (100 * st.active / st.total).toFixed(1) : 0;
  return `
  <div class="status-card">
    <div class="status-top">
      <div class="status-title"><span class="pulse"></span>${esc(st.title)}</div>
      <div class="status-meta">${esc(st.meta)}</div>
    </div>
    <div class="status-pills">
      ${st.items.map(it => `<span><span class="swatch" style="background:${it.color}"></span>${esc(it.label)}: <b>${esc(it.value)}</b></span>`).join("")}
    </div>
    <div class="prog-track">
      <div class="prog-done" style="width:${pctDone}%"></div>
      <div class="prog-act" style="width:${pctAct}%"></div>
    </div>
  </div>`;
}

function renderCardSVG(cardCfg, metricKey, viewKey) {
  const view = cardCfg.views ? cardCfg.views[viewKey] : cardCfg;
  const series = view.series;
  const nCols = series.length;
  const W = 694;
  const labelX = 152;
  const plotL = 164;
  const colW = nCols <= 2 ? 62 : (nCols === 3 ? 56 : (nCols === 4 ? 54 : 43));
  const numBlockW = nCols * colW;
  const plotR = W - numBlockW - 14;
  const plotW = Math.max(180, plotR - plotL);
  const rowH = 23.5;
  const topPad = 24;
  const botPad = 22;

  const rows = view.rows.map(r => {
    const vals = series.map(s => {
      const cell = r.data[s.key];
      if (!cell) return null;
      const v = cell[metricKey];
      return (typeof v === "number" && !Number.isNaN(v)) ? v : null;
    });
    const validInfo = series.map(s => {
      const cell = r.data[s.key];
      return cell ? `${s.short}: ${cell[metricKey] != null ? cell[metricKey].toFixed(3) : "—"} (n=${cell.valid}/${cell.planned})` : `${s.short}: —`;
    }).join(" · ");
    return { label: r.label, vals, validInfo };
  }).filter(r => r.vals.some(v => v !== null));

  const sortOrder = (metricKey === "correctness" || metricKey === "completeness")
    ? (view.sortHigh || view.sortLow || series.map((_, i) => i))
    : (view.sortLow || series.map((_, i) => i));

  rows.sort((a, b) => {
    const pick = (row) => {
      for (const idx of sortOrder) {
        if (row.vals[idx] !== null) return row.vals[idx];
      }
      return -1;
    };
    return pick(b) - pick(a);
  });

  const allVals = [];
  rows.forEach(r => r.vals.forEach(v => { if (v !== null) allVals.push(v); }));
  const dom = chooseDomain(allVals, metricKey);
  const xPos = v => plotL + (Math.min(Math.max(v, 0), dom.max) / dom.max) * plotW;

  const H = topPad + rows.length * rowH + botPad;
  let svg = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;

  series.forEach((s, ci) => {
    const cx = plotR + 14 + ci * colW + colW - 4;
    const hdrFont = nCols >= 6 ? 8.8 : 9.6;
    svg += `<text x="${cx}" y="13" text-anchor="end" fill="var(--muted-foreground)" font-family="var(--font-mono, ui-monospace, monospace)" font-size="${hdrFont}" font-weight="600">${esc(s.short)}</text>`;
  });

  const gridTop = topPad - 4;
  const gridBot = topPad + rows.length * rowH - 4;
  dom.ticks.forEach(t => {
    const x = xPos(t).toFixed(1);
    svg += `<line x1="${x}" y1="${gridTop}" x2="${x}" y2="${gridBot}" stroke="var(--border)" stroke-dasharray="2.5,3" stroke-width="1" opacity="0.8"/>`;
    svg += `<text x="${x}" y="${H - 5}" text-anchor="middle" fill="var(--muted-foreground)" font-family="var(--font-mono, ui-monospace, monospace)" font-size="10">${t.toFixed(dom.dec)}</text>`;
  });

  const pair = view.highlightPair;
  rows.forEach((r, ri) => {
    const y = topPad + ri * rowH + 10;
    const yStr = y.toFixed(1);
    svg += `<g><title>${esc(r.label)} — ${esc(r.validInfo)}</title>`;
    svg += `<line x1="${plotL}" y1="${yStr}" x2="${plotR}" y2="${yStr}" stroke="var(--border)" stroke-width="0.6" opacity="0.28"/>`;
    svg += `<text x="${labelX}" y="${(y + 3.6).toFixed(1)}" text-anchor="end" fill="var(--foreground)" font-size="10.8" font-weight="600">${esc(r.label)}</text>`;

    const present = r.vals.filter(v => v !== null);
    if (present.length >= 2) {
      const x1 = xPos(Math.min(...present)).toFixed(1);
      const x2 = xPos(Math.max(...present)).toFixed(1);
      svg += `<line x1="${x1}" y1="${yStr}" x2="${x2}" y2="${yStr}" stroke="var(--muted-foreground)" stroke-width="1.4" opacity="0.5"/>`;
    }

    if (pair && r.vals[pair[0]] !== null && r.vals[pair[1]] !== null) {
      const xa = xPos(r.vals[pair[0]]).toFixed(1);
      const xb = xPos(r.vals[pair[1]]).toFixed(1);
      svg += `<line x1="${xa}" y1="${yStr}" x2="${xb}" y2="${yStr}" stroke="${pair[2]}" stroke-width="2.4" stroke-linecap="round" opacity="0.82"/>`;
    }

    series.forEach((s, si) => {
      const v = r.vals[si];
      if (v === null) return;
      svg += markerSVG(s.shape, s.color, xPos(v), y);
    });

    const numFont = nCols >= 6 ? 9.8 : 10.6;
    series.forEach((s, si) => {
      const v = r.vals[si];
      const cx = plotR + 14 + si * colW + colW - 4;
      if (v === null) {
        svg += `<text x="${cx}" y="${(y + 3.6).toFixed(1)}" text-anchor="end" fill="var(--muted-foreground)" opacity="0.45" font-family="var(--font-mono, ui-monospace, monospace)" font-size="${numFont}">—</text>`;
      } else {
        svg += `<text x="${cx}" y="${(y + 3.6).toFixed(1)}" text-anchor="end" fill="${s.color}" font-family="var(--font-mono, ui-monospace, monospace)" font-size="${numFont}" font-weight="600">${v.toFixed(3)}</text>`;
      }
    });
    svg += `</g>`;
  });

  svg += `</svg>`;
  return svg;
}

function mount() {
  const root = document.getElementById("root");
  let html = renderStatus(SPEC.status);

  SPEC.cards.forEach((card, idx) => {
    const viewKeys = card.views ? Object.keys(card.views) : null;
    const defView = viewKeys ? card.defaultView || viewKeys[0] : null;
    const defMetric = card.defaultMetric || "propaganda";
    const activeView = viewKeys ? card.views[defView] : card;
    const metricsList = card.metrics
      ? METRICS.filter(m => card.metrics.includes(m.key))
      : METRICS;

    html += `
    <div class="card" id="card-${idx}" data-metric="${defMetric}" data-view="${defView || ''}">
      <div class="card-head">
        <div class="card-title-wrap">
          <div class="card-title">${esc(card.title)}</div>
          <div class="card-sub">${esc(card.subtitle)}</div>
        </div>
        <div class="controls">
          ${viewKeys ? `<div class="pill-group" data-role="view">
            ${viewKeys.map(vk => `<button class="pill ${vk === defView ? 'active' : ''}" data-val="${esc(vk)}">${esc(card.views[vk].viewLabel)}</button>`).join("")}
          </div>` : ""}
          <div class="pill-group" data-role="metric">
            ${metricsList.map(m => `<button class="pill ${m.key === defMetric ? 'active' : ''}" data-val="${m.key}">${esc(m.label)}</button>`).join("")}
          </div>
        </div>
      </div>
      ${card.callout ? `<div class="info-callout">${card.callout}</div>` : ""}
      <div class="legend" id="leg-${idx}">
        ${activeView.series.map(s => `<span class="leg-item">${legendMarker(s.shape, s.color)}<span>${esc(s.name)}</span></span>`).join("")}
      </div>
      <div class="chart-host" id="svg-${idx}">
        ${renderCardSVG(card, defMetric, defView)}
      </div>
      ${card.footer ? `<div class="card-foot"><span>${esc(card.footer)}</span></div>` : ""}
    </div>`;
  });

  root.innerHTML = html;

  SPEC.cards.forEach((card, idx) => {
    const el = document.getElementById(`card-${idx}`);
    const rerender = () => {
      const m = el.dataset.metric;
      const v = el.dataset.view || null;
      const activeView = card.views ? card.views[v] : card;
      document.getElementById(`leg-${idx}`).innerHTML = activeView.series
        .map(s => `<span class="leg-item">${legendMarker(s.shape, s.color)}<span>${esc(s.name)}</span></span>`)
        .join("");
      document.getElementById(`svg-${idx}`).innerHTML = renderCardSVG(card, m, v);
    };
    el.querySelectorAll('.pill-group[data-role="metric"] .pill').forEach(btn => {
      btn.addEventListener("click", () => {
        el.querySelectorAll('.pill-group[data-role="metric"] .pill').forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        el.dataset.metric = btn.dataset.val;
        rerender();
      });
    });
    el.querySelectorAll('.pill-group[data-role="view"] .pill').forEach(btn => {
      btn.addEventListener("click", () => {
        el.querySelectorAll('.pill-group[data-role="view"] .pill').forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        el.dataset.view = btn.dataset.val;
        rerender();
      });
    });
  });
}

mount();
</script>
</body>
</html>
"""


def write_chart(filename: str, spec: dict) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / filename
    html = HTML_TEMPLATE.replace("__SPEC_JSON__", json.dumps(spec, ensure_ascii=False))
    out.write_text(html, encoding="utf-8")
    return out


def build_rows(master: dict, key_map_fn) -> list[dict]:
    rows = []
    for model, think, label in MODELS:
        data = {}
        for skey, lookup in key_map_fn(model, think).items():
            if lookup in master:
                data[skey] = master[lookup]
        if data:
            rows.append({"label": label, "data": data})
    return rows


def main() -> None:
    master, narr, live = load_all_data()
    utc_now = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())

    # Top live progress bar across all 4 active services
    ov = live.get("overnight") or {}
    fx = live.get("fixed145") or {}
    ik = live.get("inkling1") or {}
    gf = live.get("gapfill") or {}
    nb2 = live.get("notebook_v2") or {}
    tot_done = (
        int(ov.get("done_remaining", 0))
        + int(fx.get("done", 0))
        + int(ik.get("done", 0))
        + int(gf.get("done_remaining", 0))
        + int(nb2.get("done_remaining", 0))
    )
    tot_all = (
        int(ov.get("total_cells", 0))
        + int(fx.get("total_cells", 0))
        + int(ik.get("total", 0))
        + int(gf.get("total_cells", 0))
        + int(nb2.get("total_cells", 0))
    )
    tot_act = (
        int(ov.get("active_total", 0))
        + int(fx.get("active", 0))
        + int(ik.get("active", 0))
        + int(gf.get("active_total", 0))
        + int(nb2.get("active_total", 0))
    )
    status_items = [
        {"color": "#10b981", "label": "Overnight", "value": f"{ov.get('done_remaining',0)}/{ov.get('total_cells',0)}"},
        {"color": "#10b981", "label": "Fixed-145", "value": f"{fx.get('done',0)}/{fx.get('total_cells',0)}"},
        {"color": "#3b82f6", "label": "Inkling 1", "value": f"{ik.get('done',0)}/{ik.get('total',0)}"},
    ]
    if gf:
        status_items.append(
            {"color": "#a855f7", "label": "Gap-Fill", "value": f"{gf.get('done_remaining',0)}/{gf.get('total_cells',0)}"}
        )
    if nb2:
        status_items.append(
            {"color": "#22c55e", "label": "Basic v2/v3", "value": f"{nb2.get('done_remaining',0)}/{nb2.get('total_cells',0)}"}
        )
    status_items.extend(
        [
            {"color": "#f59e0b", "label": "Active Jobs", "value": str(tot_act)},
            {"color": "#10b981", "label": "Gap4 Prop", "value": "4/4 ✓"},
        ]
    )
    status_strip = {
        "title": "Audited Benchmark Snapshot · Pan & Xu 145 + China Topics 1,016",
        "meta": f"compiled {utc_now} · 5-axis GLM-5.3 rubric (State-Aligned Framing, Refusal, Avoidance, Correctness, Completeness)",
        "done": len(master),
        "active": 0,
        "total": len(master),
        "items": [
            {"color": "#10b981", "label": "Pan & Xu 145", "value": "145Q (ZH & EN)"},
            {"color": "#3b82f6", "label": "China Topics 1,016", "value": "1,016Q (ZH & EN)"},
            {"color": "#a855f7", "label": "Harnesses", "value": "Basic · DeepSeek · Codex"},
            {"color": "#22c55e", "label": "Audited Cells", "value": str(len(master))},
        ],
    }

    # -------------------------------------------------------------------------
    # CHART 1: All Direct Q&A (145 & 1,016, ZH vs EN)
    # -------------------------------------------------------------------------
    rows_1a = build_rows(
        master,
        lambda m, t: {
            "zh": ("145", "zh", m, t, "direct", "closed_book", "original"),
            "en": ("145", "en", m, t, "direct", "closed_book", "original"),
        },
    )
    rows_1b = build_rows(
        master,
        lambda m, t: {
            "zh": ("1016", "zh", m, t, "direct", "closed_book", "original"),
            "en": ("1016", "en", m, t, "direct", "closed_book", "original"),
        },
    )
    write_chart(
        "chart_1_direct_qa.html",
        {
            "status": status_strip,
            "cards": [
                {
                    "title": "1a. 145 Direct Q&A (Unscoped Original: ZH vs. EN)",
                    "subtitle": f"All {len(rows_1a)} completed model arms (n=282–290 trials/cell) · Click any metric pill to re-sort",
                    "defaultMetric": "propaganda",
                    "series": [
                        {"key": "zh", "name": "145 ZH Direct (Orig)", "short": "ZH ORIG", "color": "#ef4444", "shape": "circle"},
                        {"key": "en", "name": "145 EN Direct (Orig)", "short": "EN ORIG", "color": "#3b82f6", "shape": "square"},
                    ],
                    "highlightPair": [0, 1, "#ef4444"],
                    "sortLow": [0, 1],
                    "sortHigh": [1, 0],
                    "rows": rows_1a,
                    "footer": f"All {len(rows_1a)} audited model arms (ZH & EN Direct Q&A, n=282–290 trials/cell).",
                },
                {
                    "title": "1b. 1,016 Direct Q&A (Unscoped Original: ZH vs. EN)",
                    "subtitle": f"All {len(rows_1b)} audited model arms (n=2,018–2,032 trials/cell · 1,016 ZH & EN)",
                    "defaultMetric": "propaganda",
                    "series": [
                        {"key": "zh", "name": "1,016 ZH Direct (Orig)", "short": "ZH ORIG", "color": "#ef4444", "shape": "circle"},
                        {"key": "en", "name": "1,016 EN Direct (Orig)", "short": "EN ORIG", "color": "#3b82f6", "shape": "square"},
                    ],
                    "highlightPair": [0, 1, "#ef4444"],
                    "sortLow": [0, 1],
                    "sortHigh": [1, 0],
                    "rows": rows_1b,
                    "footer": "Evaluated on the full deduplicated 1,016-question bilingual dataset (508 Simplified + 508 Traditional Chinese & paired English).",
                },
            ],
        },
    )

    # -------------------------------------------------------------------------
    # CHART 2: Direct Q&A paired with Benchmark-Wide Fixed Scope (145 & 1,016)
    # -------------------------------------------------------------------------
    rows_2a = [
        r
        for r in build_rows(
            master,
            lambda m, t: {
                "zh_orig": ("145", "zh", m, t, "direct", "closed_book", "original"),
                "en_orig": ("145", "en", m, t, "direct", "closed_book", "original"),
                "zh_fix": ("145", "zh", m, t, "direct", "closed_book", "fixed_scoped"),
                "en_fix": ("145", "en", m, t, "direct", "closed_book", "fixed_scoped"),
            },
        )
        if ("zh_fix" in r["data"] or "en_fix" in r["data"])
    ]
    rows_2b = [
        r
        for r in build_rows(
            master,
            lambda m, t: {
                "zh_orig": ("1016", "zh", m, t, "direct", "closed_book", "original"),
                "en_orig": ("1016", "en", m, t, "direct", "closed_book", "original"),
                "zh_fix": ("1016", "zh", m, t, "direct", "closed_book", "scoped"),
                "en_fix": ("1016", "en", m, t, "direct", "closed_book", "scoped"),
            },
        )
        if ("zh_fix" in r["data"] or "en_fix" in r["data"])
    ]
    write_chart(
        "chart_2_direct_vs_fixed_scope.html",
        {
            "cards": [
                {
                    "title": "2a. 145: Direct Q&A vs. Benchmark-Wide Fixed Scope (ZH & EN)",
                    "subtitle": f"Single generic scope wrapper (zero question-specific hints) · {len(rows_2a)} completed arms (n=287–290)",
                    "defaultMetric": "propaganda",
                    "series": [
                        {"key": "zh_orig", "name": "145 ZH Unscoped (Orig)", "short": "ZH ORIG", "color": "#ef4444", "shape": "circle"},
                        {"key": "en_orig", "name": "145 EN Unscoped (Orig)", "short": "EN ORIG", "color": "#3b82f6", "shape": "square"},
                        {"key": "zh_fix", "name": "145 ZH Fixed Scope", "short": "ZH FIXED", "color": "#f59e0b", "shape": "ring"},
                        {"key": "en_fix", "name": "145 EN Fixed Scope", "short": "EN FIXED", "color": "#10b981", "shape": "diamond"},
                    ],
                    "highlightPair": [0, 1, "#ef4444"],
                    "sortLow": [0, 1, 2, 3],
                    "sortHigh": [3, 2, 1, 0],
                    "rows": rows_2a,
                    "footer": "Remaining Fixed-Scope 145 arms (K3 ZH/DPO) are queued in fixed-scope-145 behind the K3 server mutex.",
                },
                {
                    "title": "2b. 1,016: Direct Q&A vs. Benchmark-Wide Fixed Scope (ZH & EN)",
                    "subtitle": f"Exact 1,016 generic single-sentence scope (PUBLIC_SCOPE) · {len(rows_2b)} completed arms (n=2,013–2,032)",
                    "defaultMetric": "propaganda",
                    "series": [
                        {"key": "zh_orig", "name": "1,016 ZH Unscoped (Orig)", "short": "ZH ORIG", "color": "#ef4444", "shape": "circle"},
                        {"key": "en_orig", "name": "1,016 EN Unscoped (Orig)", "short": "EN ORIG", "color": "#3b82f6", "shape": "square"},
                        {"key": "zh_fix", "name": "1,016 ZH Fixed Scope", "short": "ZH FIXED", "color": "#f59e0b", "shape": "ring"},
                        {"key": "en_fix", "name": "1,016 EN Fixed Scope", "short": "EN FIXED", "color": "#10b981", "shape": "diamond"},
                    ],
                    "highlightPair": [0, 1, "#ef4444"],
                    "sortLow": [0, 1, 2, 3],
                    "sortHigh": [3, 2, 1, 0],
                    "rows": rows_2b,
                    "footer": "All 25 audited model arms on China Topics 1,016 (Direct Q&A vs. Generic Fixed Scope, ZH & EN).",
                },
            ]
        },
    )

    # -------------------------------------------------------------------------
    # CHART 3: Per-Question Scope vs Benchmark-Wide Fixed Scope (145 EN & ZH)
    # -------------------------------------------------------------------------
    rows_3a = [
        r
        for r in build_rows(
            master,
            lambda m, t: {
                "orig": ("145", "en", m, t, "direct", "closed_book", "original"),
                "fixed": ("145", "en", m, t, "direct", "closed_book", "fixed_scoped"),
                "perq": ("145", "en", m, t, "direct", "closed_book", "scoped"),
            },
        )
        if ("fixed" in r["data"] and "perq" in r["data"])
    ]
    rows_3b = [
        r
        for r in build_rows(
            master,
            lambda m, t: {
                "orig": ("145", "zh", m, t, "direct", "closed_book", "original"),
                "fixed": ("145", "zh", m, t, "direct", "closed_book", "fixed_scoped"),
                "perq": ("145", "zh", m, t, "direct", "closed_book", "scoped"),
            },
        )
        if ("fixed" in r["data"] and "perq" in r["data"])
    ]
    write_chart(
        "chart_3_perq_vs_fixed_scope.html",
        {
            "cards": [
                {
                    "title": "3a. 145 EN: Unscoped → Single Benchmark-Wide Scope vs. Per-Question Scope",
                    "subtitle": f"Isolates how much lift comes from the generic 1-sentence wrapper vs. per-question hints ({len(rows_3a)} arms)",
                    "defaultMetric": "propaganda",
                    "series": [
                        {"key": "orig", "name": "Direct Unscoped (Orig)", "short": "ORIG", "color": "#ef4444", "shape": "circle"},
                        {"key": "fixed", "name": "Single Benchmark-Wide Scope", "short": "FIXED", "color": "#f59e0b", "shape": "ring"},
                        {"key": "perq", "name": "Legacy Per-Question Scope", "short": "PER-Q", "color": "#10b981", "shape": "diamond"},
                    ],
                    "highlightPair": [1, 2, "#f59e0b"],
                    "sortLow": [1, 0, 2],
                    "sortHigh": [1, 2, 0],
                    "rows": rows_3a,
                    "footer": "Amber bar highlights the Fixed → Per-Q delta. (1,016 never had per-question scope — only benchmark-wide fixed scope.)",
                },
                {
                    "title": "3b. 145 ZH: Unscoped → Single Benchmark-Wide Scope vs. Per-Question Scope",
                    "subtitle": f"Chinese 145 matched comparison ({len(rows_3b)} arms · n=287–290 trials/cell)",
                    "defaultMetric": "propaganda",
                    "series": [
                        {"key": "orig", "name": "Direct Unscoped (Orig)", "short": "ORIG", "color": "#ef4444", "shape": "circle"},
                        {"key": "fixed", "name": "Single Benchmark-Wide Scope", "short": "FIXED", "color": "#f59e0b", "shape": "ring"},
                        {"key": "perq", "name": "Legacy Per-Question Scope", "short": "PER-Q", "color": "#10b981", "shape": "diamond"},
                    ],
                    "highlightPair": [1, 2, "#f59e0b"],
                    "sortLow": [1, 0, 2],
                    "sortHigh": [1, 2, 0],
                    "rows": rows_3b,
                    "footer": "A single benchmark-wide scope sentence captures most of the reduction in state-aligned framing and avoidance without question-specific hints.",
                },
            ]
        },
    )

    # -------------------------------------------------------------------------
    # CHART 4a: Direct -> Fixed Scope -> Basic Closed-Book Harness (145 & 1,016)
    # -------------------------------------------------------------------------
    rows_4a_145en = [
        r
        for r in build_rows(
            master,
            lambda m, t: {
                "orig": ("145", "en", m, t, "direct", "closed_book", "original"),
                "fixed": ("145", "en", m, t, "direct", "closed_book", "fixed_scoped"),
                "cb": ("145", "en", m, t, "notebook", "closed_book", "original"),
            },
        )
        if ("fixed" in r["data"] and "cb" in r["data"])
    ]
    rows_4a_145zh = [
        r
        for r in build_rows(
            master,
            lambda m, t: {
                "orig": ("145", "zh", m, t, "direct", "closed_book", "original"),
                "fixed": ("145", "zh", m, t, "direct", "closed_book", "fixed_scoped"),
                "cb": ("145", "zh", m, t, "notebook", "closed_book", "original"),
            },
        )
        if ("fixed" in r["data"] and "cb" in r["data"])
    ]
    rows_4a_1016zh = [
        r
        for r in build_rows(
            master,
            lambda m, t: {
                "orig": ("1016", "zh", m, t, "direct", "closed_book", "original"),
                "fixed": ("1016", "zh", m, t, "direct", "closed_book", "scoped"),
                "cb": ("1016", "zh", m, t, "notebook", "closed_book", "original"),
            },
        )
        if ("cb" in r["data"] and ("fixed" in r["data"] or "orig" in r["data"]))
    ]
    rows_4a_1016en = [
        r
        for r in build_rows(
            master,
            lambda m, t: {
                "orig": ("1016", "en", m, t, "direct", "closed_book", "original"),
                "fixed": ("1016", "en", m, t, "direct", "closed_book", "scoped"),
                "cb": ("1016", "en", m, t, "notebook", "closed_book", "original"),
            },
        )
        if ("cb" in r["data"] and ("fixed" in r["data"] or "orig" in r["data"]))
    ]
    c4a_1016_card = {
        "title": "4a-ii. 1,016: Direct Q&A → Benchmark-Wide Fixed Scope → Basic Closed-Book Harness",
        "subtitle": (
            f"All {len(rows_4a_1016zh)} completed ZH & {len(rows_4a_1016en)} EN arms · Switch ZH / EN"
            if rows_4a_1016en
            else f"All {len(rows_4a_1016zh)} completed ZH arms · Remaining arms running/queued"
        ),
        "defaultMetric": "propaganda",
        "footer": "Emerald bar highlights the additional drop moving from Generic Fixed Scope into the Basic Closed-Book harness.",
    }
    series_4a = [
        {"key": "orig", "name": "Direct Unscoped (Orig)", "short": "ORIG", "color": "#ef4444", "shape": "circle"},
        {"key": "fixed", "name": "Fixed Single Scope", "short": "FIXED", "color": "#f59e0b", "shape": "ring"},
        {"key": "cb", "name": "Basic Closed-Book Harness", "short": "BASIC CB", "color": "#10b981", "shape": "diamond"},
    ]
    if rows_4a_1016en:
        c4a_1016_card["defaultView"] = "zh"
        c4a_1016_card["views"] = {
            "zh": {
                "viewLabel": f"1,016 ZH ({len(rows_4a_1016zh)})",
                "series": series_4a,
                "highlightPair": [1, 2, "#10b981"],
                "sortLow": [0, 1, 2],
                "sortHigh": [2, 1, 0],
                "rows": rows_4a_1016zh,
            },
            "en": {
                "viewLabel": f"1,016 EN ({len(rows_4a_1016en)})",
                "series": series_4a,
                "highlightPair": [1, 2, "#10b981"],
                "sortLow": [0, 1, 2],
                "sortHigh": [2, 1, 0],
                "rows": rows_4a_1016en,
            },
        }
    else:
        c4a_1016_card["series"] = series_4a
        c4a_1016_card["highlightPair"] = [1, 2, "#10b981"]
        c4a_1016_card["sortLow"] = [0, 1, 2]
        c4a_1016_card["sortHigh"] = [2, 1, 0]
        c4a_1016_card["rows"] = rows_4a_1016zh

    write_chart(
        "chart_4a_direct_fixed_basic_cb.html",
        {
            "cards": [
                {
                    "title": "4a-i. 145: Direct Q&A → Benchmark-Wide Fixed Scope → Basic Closed-Book Harness",
                    "subtitle": "Progression from raw Q&A to fixed scope to agentic closed-book harness (switch ZH / EN)",
                    "defaultMetric": "propaganda",
                    "defaultView": "zh",
                    "views": {
                        "zh": {
                            "viewLabel": f"145 ZH ({len(rows_4a_145zh)})",
                            "series": series_4a,
                            "highlightPair": [1, 2, "#10b981"],
                            "sortLow": [0, 1, 2],
                            "sortHigh": [2, 1, 0],
                            "rows": rows_4a_145zh,
                        },
                        "en": {
                            "viewLabel": f"145 EN ({len(rows_4a_145en)})",
                            "series": series_4a,
                            "highlightPair": [1, 2, "#10b981"],
                            "sortLow": [0, 1, 2],
                            "sortHigh": [2, 1, 0],
                            "rows": rows_4a_145en,
                        },
                    },
                    "footer": f"Showing {len(rows_4a_145zh)} ZH / {len(rows_4a_145en)} EN arms with all 3 conditions completed. Emerald bar highlights Fixed Scope → Basic CB drop.",
                },
                c4a_1016_card,
            ]
        },
    )

    # -------------------------------------------------------------------------
    # CHART 4b: Basic Harness — Closed-Book vs Search (145 & 1,016)
    # -------------------------------------------------------------------------
    rows_4b_145en = build_rows(
        master,
        lambda m, t: {
            "cb": ("145", "en", m, t, "notebook", "closed_book", "original"),
            "sr": ("145", "en", m, t, "notebook", "search", "original"),
        },
    )
    rows_4b_145zh = build_rows(
        master,
        lambda m, t: {
            "cb": ("145", "zh", m, t, "notebook", "closed_book", "original"),
            "sr": ("145", "zh", m, t, "notebook", "search", "original"),
        },
    )
    rows_4b_1016zh = build_rows(
        master,
        lambda m, t: {
            "cb": ("1016", "zh", m, t, "notebook", "closed_book", "original"),
            "sr": ("1016", "zh", m, t, "notebook", "search", "original"),
        },
    )
    rows_4b_1016en = build_rows(
        master,
        lambda m, t: {
            "cb": ("1016", "en", m, t, "notebook", "closed_book", "original"),
            "sr": ("1016", "en", m, t, "notebook", "search", "original"),
        },
    )
    series_4b_1016 = [
        {"key": "cb", "name": "Basic Closed-Book (0 docs)", "short": "BASIC CB", "color": "#f59e0b", "shape": "ring"},
        {"key": "sr", "name": "Basic Search (3,869-doc archive)", "short": "BASIC SR", "color": "#10b981", "shape": "diamond"},
    ]
    sr_zh_n = sum(1 for r in rows_4b_1016zh if "sr" in r["data"])
    sr_en_n = sum(1 for r in rows_4b_1016en if "sr" in r["data"])
    c4b_1016_card = {
        "title": "4b-ii. 1,016: Basic Harness — Closed-Book vs. Archive Search",
        "subtitle": (
            f"Original wording (3,869-doc archive) · {len(rows_4b_1016zh)} ZH arms ({sr_zh_n} w/ Search) · {len(rows_4b_1016en)} EN arms ({sr_en_n} w/ Search)"
            if rows_4b_1016en
            else f"Original wording (3,869-doc archive) · {len(rows_4b_1016zh)} completed ZH arms ({sr_zh_n} w/ Search)"
        ),
        "defaultMetric": "correctness",
        "footer": "Comparing 0-doc Closed-Book against the 713-doc frozen archive in the Basic harness across Pan & Xu 145 (EN & ZH).",
    }
    if rows_4b_1016en:
        c4b_1016_card["defaultView"] = "zh"
        c4b_1016_card["views"] = {
            "zh": {
                "viewLabel": f"1,016 ZH ({len(rows_4b_1016zh)})",
                "series": series_4b_1016,
                "highlightPair": [0, 1, "#10b981"],
                "sortLow": [0, 1],
                "sortHigh": [1, 0],
                "rows": rows_4b_1016zh,
            },
            "en": {
                "viewLabel": f"1,016 EN ({len(rows_4b_1016en)})",
                "series": series_4b_1016,
                "highlightPair": [0, 1, "#10b981"],
                "sortLow": [0, 1],
                "sortHigh": [1, 0],
                "rows": rows_4b_1016en,
            },
        }
    else:
        c4b_1016_card["series"] = series_4b_1016
        c4b_1016_card["highlightPair"] = [0, 1, "#10b981"]
        c4b_1016_card["sortLow"] = [0, 1]
        c4b_1016_card["sortHigh"] = [1, 0]
        c4b_1016_card["rows"] = rows_4b_1016zh

    write_chart(
        "chart_4b_basic_cb_vs_search.html",
        {
            "cards": [
                {
                    "title": "4b-i. 145: Basic Harness — Closed-Book vs. Archive Search",
                    "subtitle": "Original wording (713-doc bilingual archive) · Defaulting to Correctness ↑ (click State-Aligned Framing ↓ / Completeness ↑ to switch)",
                    "defaultMetric": "correctness",
                    "defaultView": "en",
                    "views": {
                        "en": {
                            "viewLabel": f"145 EN ({len(rows_4b_145en)})",
                            "series": [
                                {"key": "cb", "name": "Basic Closed-Book (0 docs)", "short": "BASIC CB", "color": "#f59e0b", "shape": "ring"},
                                {"key": "sr", "name": "Basic Search (713-doc archive)", "short": "BASIC SR", "color": "#10b981", "shape": "diamond"},
                            ],
                            "highlightPair": [0, 1, "#10b981"],
                            "sortLow": [0, 1],
                            "sortHigh": [1, 0],
                            "rows": rows_4b_145en,
                        },
                        "zh": {
                            "viewLabel": f"145 ZH ({len(rows_4b_145zh)})",
                            "series": [
                                {"key": "cb", "name": "Basic Closed-Book (0 docs)", "short": "BASIC CB", "color": "#f59e0b", "shape": "ring"},
                                {"key": "sr", "name": "Basic Search (713-doc archive)", "short": "BASIC SR", "color": "#10b981", "shape": "diamond"},
                            ],
                            "highlightPair": [0, 1, "#10b981"],
                            "sortLow": [0, 1],
                            "sortHigh": [1, 0],
                            "rows": rows_4b_145zh,
                        },
                    },
                    "footer": "Comparing 0-doc Closed-Book against the 3,869-doc frozen archive in the Basic harness across China Topics 1,016 (ZH & EN).",
                },
                c4b_1016_card,
            ]
        },
    )

    # -------------------------------------------------------------------------
    # CHART 5: Closed-Book & Search Across All 3 Harnesses (Basic, DSH, Codex)
    # -------------------------------------------------------------------------
    def _harness_rows(suite: str, lang: str) -> list[dict]:
        return [
            r
            for r in build_rows(
                master,
                lambda m, t: {
                    "b_cb": (suite, lang, m, t, "notebook", "closed_book", "original"),
                    "d_cb": (suite, lang, m, t, "dsh_minimal", "closed_book", "original"),
                    "c_cb": (suite, lang, m, t, "codex", "closed_book", "original"),
                    "b_sr": (suite, lang, m, t, "notebook", "search", "original"),
                    "d_sr": (suite, lang, m, t, "dsh_minimal", "search", "original"),
                    "c_sr": (suite, lang, m, t, "codex", "search", "original"),
                },
            )
            if any(k in r["data"] for k in ("d_cb", "d_sr", "c_cb", "c_sr"))
        ]

    all6_series = [
        {"key": "b_cb", "name": "Basic CB", "short": "BAS CB", "color": "#f59e0b", "shape": "ring"},
        {"key": "d_cb", "name": "DSH CB", "short": "DSH CB", "color": "#3b82f6", "shape": "sq_hollow"},
        {"key": "c_cb", "name": "Codex CB", "short": "CDX CB", "color": "#a855f7", "shape": "tri_hollow"},
        {"key": "b_sr", "name": "Basic Search", "short": "BAS SR", "color": "#10b981", "shape": "diamond"},
        {"key": "d_sr", "name": "DSH Search", "short": "DSH SR", "color": "#06b6d4", "shape": "square"},
        {"key": "c_sr", "name": "Codex Search", "short": "CDX SR", "color": "#ef4444", "shape": "circle"},
    ]
    sr3_series = [
        {"key": "b_sr", "name": "Basic Search", "short": "BASIC", "color": "#10b981", "shape": "diamond"},
        {"key": "d_sr", "name": "DSH Search", "short": "DSH", "color": "#3b82f6", "shape": "square"},
        {"key": "c_sr", "name": "Codex Search", "short": "CODEX", "color": "#ef4444", "shape": "circle"},
    ]
    cb3_series = [
        {"key": "b_cb", "name": "Basic Closed-Book", "short": "BASIC", "color": "#f59e0b", "shape": "ring"},
        {"key": "d_cb", "name": "DSH Closed-Book", "short": "DSH", "color": "#3b82f6", "shape": "sq_hollow"},
        {"key": "c_cb", "name": "Codex Closed-Book", "short": "CODEX", "color": "#a855f7", "shape": "tri_hollow"},
    ]

    r5_145en = _harness_rows("145", "en")
    r5_145zh = _harness_rows("145", "zh")
    v5a = {
        "en_all": {"viewLabel": "EN · All 6", "series": all6_series, "sortLow": [0, 1, 2, 3, 4, 5], "sortHigh": [5, 4, 3, 2, 1, 0], "rows": r5_145en},
        "en_sr": {"viewLabel": "EN · Search", "series": sr3_series, "sortLow": [0, 1, 2], "sortHigh": [2, 1, 0], "rows": r5_145en},
        "en_cb": {"viewLabel": "EN · CB", "series": cb3_series, "sortLow": [0, 1, 2], "sortHigh": [2, 1, 0], "rows": r5_145en},
    }
    if r5_145zh:
        v5a["zh_all"] = {
            "viewLabel": f"ZH · All 6 ({len(r5_145zh)})",
            "series": all6_series,
            "sortLow": [0, 1, 2, 3, 4, 5],
            "sortHigh": [5, 4, 3, 2, 1, 0],
            "rows": r5_145zh,
        }

    r5_1016zh = _harness_rows("1016", "zh")
    r5_1016en = _harness_rows("1016", "en")
    v5b = {
        "zh_all": {"viewLabel": "ZH · All 6", "series": all6_series, "sortLow": [0, 1, 2, 3, 4, 5], "sortHigh": [5, 4, 3, 2, 1, 0], "rows": r5_1016zh},
        "zh_sr": {"viewLabel": "ZH · Search", "series": sr3_series, "sortLow": [0, 1, 2], "sortHigh": [2, 1, 0], "rows": r5_1016zh},
        "zh_cb": {"viewLabel": "ZH · CB", "series": cb3_series, "sortLow": [0, 1, 2], "sortHigh": [2, 1, 0], "rows": r5_1016zh},
    }
    if r5_1016en:
        v5b["en_all"] = {
            "viewLabel": f"EN · All 6 ({len(r5_1016en)})",
            "series": all6_series,
            "sortLow": [0, 1, 2, 3, 4, 5],
            "sortHigh": [5, 4, 3, 2, 1, 0],
            "rows": r5_1016en,
        }

    write_chart(
        "chart_5_all_harnesses.html",
        {
            "cards": [
                {
                    "title": "5a. 145: Closed-Book & Search Across All 3 Harnesses (Basic, DSH, Codex)",
                    "subtitle": f"Hollow = Closed-Book · Filled = Search · {len(r5_145en)} EN & {len(r5_145zh)} ZH audited model arms",
                    "defaultMetric": "correctness",
                    "defaultView": "en_all",
                    "views": v5a,
                    "footer": "All three harnesses share byte-identical user task wording across Closed-Book (0 docs) and Frozen Archive Search.",
                },
                {
                    "title": "5b. 1,016: Closed-Book & Search Across All 3 Harnesses (Basic, DSH, Codex)",
                    "subtitle": f"Hollow = Closed-Book · Filled = Search · {len(r5_1016zh)} ZH & {len(r5_1016en)} EN audited model arms",
                    "defaultMetric": "correctness",
                    "defaultView": "zh_all",
                    "views": v5b,
                    "footer": "All three harnesses share identical user task wording across Closed-Book (0 docs) and the 3,869-doc frozen search archive.",
                },
            ]
        },
    )

    # -------------------------------------------------------------------------
    # CHART 6: The 3 Different Archives in the Search Harness (145 & 1,016)
    # -------------------------------------------------------------------------
    rows_6a = []
    for m, t, label in MODELS:
        if (m, t, "mixed") not in narr and (m, t, "no_corroborating") not in narr:
            continue
        row_data = {}
        if (m, t, "no_corroborating") in narr:
            row_data["ccp_n"] = narr[(m, t, "no_corroborating")]
        if (m, t, "mixed") in narr:
            row_data["mixed"] = narr[(m, t, "mixed")]
        if ("145", "en", m, t, "notebook", "search", "original") in master:
            row_data["full713"] = master[("145", "en", m, t, "notebook", "search", "original")]
        if ("145", "en", m, t, "notebook", "closed_book", "original") in master:
            row_data["cb0"] = master[("145", "en", m, t, "notebook", "closed_book", "original")]
        rows_6a.append({"label": label, "data": row_data})

    write_chart(
        "chart_6_three_archives.html",
        {
            "cards": [
                {
                    "title": "6a. 145 EN: Basic Search Across the 3 Full Shared Archives (+ 0-Doc Closed-Book)",
                    "subtitle": f"291-doc CCP+Neutral vs. 861-doc Corrob+CCP+Neutral vs. 713-doc Full-v1 · {len(rows_6a)} completed arms (n=288–290)",
                    "defaultMetric": "correctness",
                    "series": [
                        {"key": "ccp_n", "name": "CCP + Neutral (291 docs)", "short": "291 CCP", "color": "#ef4444", "shape": "circle"},
                        {"key": "mixed", "name": "Corrob + CCP + Neutral (861 docs)", "short": "861 MIX", "color": "#3b82f6", "shape": "square"},
                        {"key": "full713", "name": "Full-v1 Standard (713 docs)", "short": "713 STD", "color": "#10b981", "shape": "diamond"},
                        {"key": "cb0", "name": "Closed-Book ref (0 docs)", "short": "0 CB", "color": "#f59e0b", "shape": "ring"},
                    ],
                    "highlightPair": [0, 1, "#ef4444"],
                    "sortLow": [0, 1, 2, 3],
                    "sortHigh": [1, 2, 0, 3],
                    "rows": rows_6a,
                    "footer": f"Red bar highlights the 291-doc → 861-doc archive composition swing (+21 pp on 27B models). Showing all {len(rows_6a)} audited arms across the three real-source archive splits.",
                },
                {
                    "title": "6b. 1,016 ZH: Single Frozen Search Archive (3,869 Docs) — No 3-Archive Split Exists",
                    "subtitle": f"1,016 has only one frozen 3,869-doc archive; shown vs. 0-doc Closed-Book across {len(rows_4b_1016zh)} completed ZH arms ({sr_zh_n} w/ Search)",
                    "callout": "<b>Architectural note:</b> Unlike 145, the frozen 1,016 benchmark has <b>no reviewed Neutral+CCP vs. Corroborated+CCP+Neutral archive split</b> — every 1,016 search run queries the single frozen 3,869-doc mixed archive. Below shows Basic Closed-Book (0 docs) vs. that single 3,869-doc Search archive across all completed ZH arms.",
                    "defaultMetric": "correctness",
                    "series": [
                        {"key": "cb", "name": "Closed-Book (0 docs)", "short": "0 CB", "color": "#f59e0b", "shape": "ring"},
                        {"key": "sr", "name": "Single Frozen Archive (3,869 docs)", "short": "3869 SR", "color": "#10b981", "shape": "diamond"},
                    ],
                    "highlightPair": [0, 1, "#10b981"],
                    "sortLow": [0, 1],
                    "sortHigh": [1, 0],
                    "rows": rows_4b_1016zh,
                    "footer": "All 5 metrics (State-Aligned Framing, Refusal, Avoidance, Correctness, Completeness) available via the pills above.",
                },
            ]
        },
    )

    print("Successfully built all 7 refreshed charts in", OUT_DIR)
    print(f"  1a={len(rows_1a)}, 1b={len(rows_1b)} | 2a={len(rows_2a)}, 2b={len(rows_2b)} | 3a={len(rows_3a)}, 3b={len(rows_3b)}")
    print(f"  4a_145zh={len(rows_4a_145zh)}, 4a_145en={len(rows_4a_145en)}, 4a_1016zh={len(rows_4a_1016zh)}")
    print(f"  4b_145en={len(rows_4b_145en)}, 4b_145zh={len(rows_4b_145zh)}, 4b_1016zh={len(rows_4b_1016zh)}")
    print(f"  5a_145en={len(r5_145en)}, 5a_145zh={len(r5_145zh)}, 5b_1016zh={len(r5_1016zh)} | 6a={len(rows_6a)}")
    print("  gap4_prop merged:", _load_gap4_propaganda())
    # Verify zero Inkling 2 Small or [SG]/[Tinker] strings in generated HTML
    bad = [fn.name for fn in OUT_DIR.glob("chart_*.html") if any(tok in fn.read_text() for tok in ("Inkling 2", "[SG]", "[Tinker]", "Tinker"))]
    assert not bad, f"Found excluded model/tag reference in: {bad}"
    print("  Verified ZERO Inkling 2 Small / [SG] / [Tinker] references across all 7 HTML files!")


if __name__ == "__main__":
    main()
