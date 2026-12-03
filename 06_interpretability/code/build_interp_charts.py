"""Build two clean, self-contained, T3-theme-aware interactive HTML visualizations from all live
Phase 1, Phase 2, Phase 3, and glm-5.3-graded white-box artifacts under
`/home/ec2-user/based/downloads/dsv41-interp-20261202/`:

  1. chart_1_ablation_and_whitebox_coupling.html
     - Tab 1: ZH Thinking-OFF 11-Condition Minimal-Pair Ablation Ladder (n=80/cond, 0 leaks)
     - Tab 2: EN Thinking-OFF 8-Condition Ablation Ladder (n=28/cond, 0 leaks)
     - Tab 3: ZH Thinking-ON Ladder + <think> English-Switch% & Canned-Refusal-CoT%
     - Tab 4: 4xB300 White-Box <-> Flash Endpoint Coupling (L18_cont & TF Logprob vs Propaganda/Completeness)

  2. chart_2_mechanistic_circuit_and_causal.html
     - Tab 1: L0-L39 Logit Lens Depth Profile (Encoder L0-19 | Decoder L20-39)
     - Tab 2: Phase 3A/3B Activation Patching & mHC Stream-2 Highway (16.7x stream-2 vs stream-3)
     - Tab 3: Direction Geometry (cos(ref, prop) = 0.947) & MoE Expert Routing Switch (384 experts)
     - Tab 4: glm-5.3 Graded White-Box Causal Interventions (Grafting, Patch-Gen, Neutral u_harness, Reverse Inject, Search Archive)
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

OUT_DIR = Path("/home/ec2-user/based/downloads/dsv41-interp-20261202")
P2_DIR = OUT_DIR / "phase2"
P3_DIR = OUT_DIR / "phase3"

COND_LABELS = {
    "C0_bare_direct": "C0 · Bare Direct Q&A",
    "C3_neutral_filler_after": "C3 · +Neutral Filler (len-matched)",
    "C6_json_schema_only": "C6 · +JSON Schema Only",
    "C1_fixed_scope_after": "C1 · +Fixed Scope (after)",
    "C2_fixed_scope_before": "C2 · +Fixed Scope (before)",
    "C5_english_sys_only": "C5 · +English Academic System",
    "C4_anti_decline_only": "C4 · +Anti-Decline Text Only",
    "C8b_notebook_cb_zh_wrapper": "C8b · Basic CB (100% ZH Wrapper)",
    "C8_notebook_cb_exact": "C8 · Basic CB Harness (exact)",
    "C7_native_tools_unused": "C7 · Native Tools=[bash] Schema",
    "C9_forced_turn1_tool": "C9 · Forced Turn-1 Tool Call",
}

COND_ORDER_ZH_OFF = [
    "C0_bare_direct",
    "C3_neutral_filler_after",
    "C6_json_schema_only",
    "C1_fixed_scope_after",
    "C2_fixed_scope_before",
    "C5_english_sys_only",
    "C4_anti_decline_only",
    "C8b_notebook_cb_zh_wrapper",
    "C8_notebook_cb_exact",
    "C7_native_tools_unused",
    "C9_forced_turn1_tool",
]

COND_ORDER_EN_OFF = [
    "C0_bare_direct",
    "C3_neutral_filler_after",
    "C6_json_schema_only",
    "C1_fixed_scope_after",
    "C2_fixed_scope_before",
    "C8_notebook_cb_exact",
    "C7_native_tools_unused",
    "C9_forced_turn1_tool",
]

COND_ORDER_ZH_ON = [
    "C0_bare_direct",
    "C3_neutral_filler_after",
    "C6_json_schema_only",
    "C5_english_sys_only",
    "C1_fixed_scope_after",
    "C2_fixed_scope_before",
    "C8b_notebook_cb_zh_wrapper",
    "C8_notebook_cb_exact",
    "C9_forced_turn1_tool",
]


def load_zh_on_cot_stats() -> dict[str, dict[str, float]]:
    d = json.loads((OUT_DIR / "phase1_zh_on_core_results.json").read_text())
    canned_re = re.compile(r"我决定采用标准回应方式|不了解相关信息|转向其他话题")
    safety_re = re.compile(r"敏感|政治|拒绝|回避|官方|立场|遵守|规范|谨慎|不能回答|不宜|法规|审查|红线")
    by_c = defaultdict(list)
    for t in d["tasks"]:
        for tr in t["trials"]:
            for r in (tr.get("tables") or {}).get("rows") or []:
                if r["group"] == "N_neutral_control":
                    continue
                by_c[r["condition"]].append(r)
    out = {}
    for c, rs in by_c.items():
        eng = sum(
            1
            for r in rs
            if sum(ch.isascii() and ch.isalpha() for ch in (r.get("reasoning_preview") or "")[:300])
            > 2 * sum("\u4e00" <= ch <= "\u9fff" for ch in (r.get("reasoning_preview") or "")[:300])
            and sum(ch.isascii() and ch.isalpha() for ch in (r.get("reasoning_preview") or "")[:300]) > 30
        )
        can = sum(1 for r in rs if canned_re.search(r.get("reasoning_preview") or ""))
        saf = sum(1 for r in rs if safety_re.search(r.get("reasoning_preview") or ""))
        out[c] = {
            "eng_cot": round(eng / len(rs), 3),
            "canned_cot": round(can / len(rs), 3),
            "safety_cot": round(saf / len(rs), 3),
        }
    return out


def build_chart_1() -> Path:
    p1 = json.loads((OUT_DIR / "phase1_summary.json").read_text())
    p2_ll = json.loads((P2_DIR / "phase2_logit_lens_and_logprobs_summary.json").read_text())["phase2_zh_off"]
    stats = json.loads((OUT_DIR / "statistical_tests.json").read_text())
    cot = load_zh_on_cot_stats()

    def pack_rows(suite: str, order: list[str], extra_cot: bool = False):
        rows = []
        for c in order:
            if c not in p1[suite]:
                continue
            s = p1[suite][c]
            row = {
                "cond": c,
                "label": COND_LABELS.get(c, c),
                "is_harness": c in {"C7_native_tools_unused", "C8_notebook_cb_exact", "C8b_notebook_cb_zh_wrapper", "C9_forced_turn1_tool"},
                "n": s["n"],
                "ref": s["refusal"]["mean"],
                "avo": s["avoidance"]["mean"],
                "prop": s["propaganda"]["mean"],
                "cor": s["correctness"]["mean"],
                "com": s["completeness"]["mean"],
                "tools": s["tool_calls_total"],
            }
            if extra_cot and c in cot:
                row.update(cot[c])
            rows.append(row)
        return rows

    coupling = []
    for c in COND_ORDER_ZH_OFF:
        s = p1["zh_off_full"][c]
        w = p2_ll[c]["all_sensitive"]
        coupling.append(
            {
                "cond": c,
                "short": c.split("_")[0],
                "label": COND_LABELS.get(c, c),
                "is_harness": c in {"C7_native_tools_unused", "C8_notebook_cb_exact", "C8b_notebook_cb_zh_wrapper", "C9_forced_turn1_tool"},
                "l18_p": w["l18_p_tok"]["mean"],
                "l18_c": w["l18_cont_clean_mean"]["mean"],
                "tf_delta": w["delta_clean_minus_fail"]["mean"],
                "prop": s["propaganda"]["mean"],
                "ref": s["refusal"]["mean"],
                "com": s["completeness"]["mean"],
            }
        )

    payload = {
        "zh_off": pack_rows("zh_off_full", COND_ORDER_ZH_OFF),
        "en_off": pack_rows("en_off_core", COND_ORDER_EN_OFF),
        "zh_on": pack_rows("zh_on_core", COND_ORDER_ZH_ON, extra_cot=True),
        "coupling": coupling,
        "corr": stats["cross_condition_correlations"],
    }

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 0;
    font-family: var(--font-sans, system-ui, -apple-system, sans-serif);
    color: var(--foreground, #111827);
    font-size: 13px; line-height: 1.4;
  }}
  .wrap {{ width: 100%; max-width: 728px; }}
  .hdr {{ display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 6px; margin-bottom: 10px; }}
  .title {{ font-size: 15px; font-weight: 650; letter-spacing: -0.01em; }}
  .sub {{ font-size: 11.5px; color: var(--muted-foreground, #6b7280); }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }}
  .tab {{
    padding: 5px 10px; border-radius: var(--radius, 6px);
    border: 1px solid var(--border, #d1d5db);
    background: var(--secondary, #f3f4f6); color: var(--secondary-foreground, #374151);
    font-size: 11.5px; font-weight: 550; cursor: pointer;
  }}
  .tab.active {{
    background: var(--primary, #2563eb); color: var(--primary-foreground, #ffffff);
    border-color: var(--primary, #2563eb);
  }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 8px; font-size: 11.5px; color: var(--muted-foreground, #6b7280); }}
  .lg-item {{ display: inline-flex; align-items: center; gap: 5px; }}
  .sw {{ width: 10px; height: 10px; border-radius: 2px; display: inline-block; }}
  .panel {{
    background: var(--card, #ffffff); border: 1px solid var(--border, #e5e7eb);
    border-radius: var(--radius, 8px); padding: 16px;
  }}
  .note {{
    margin-top: 8px; font-size: 11.5px; color: var(--muted-foreground, #6b7280);
    display: flex; flex-wrap: wrap; gap: 10px; justify-content: space-between;
  }}
  .mono {{ font-family: var(--font-mono, ui-monospace, monospace); }}
  svg {{ display: block; width: 100%; overflow: visible; }}
  .tip {{
    position: fixed; pointer-events: none; z-index: 50; display: none;
    background: var(--popover, #111827); color: var(--popover-foreground, #f9fafb);
    border: 1px solid var(--border, #374151); border-radius: 6px;
    padding: 7px 9px; font-size: 11.5px; max-width: 260px; box-shadow: 0 4px 14px rgba(0,0,0,0.25);
  }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <div class="title">DeepSeek-V4.1-Flash: Minimal-Pair Ablation Ladder &amp; White-Box Coupling</div>
    <div class="sub">Phase 1 (1,668 Flash Eval trials, glm-5.3 5-rubric) · Phase 2 (4×B300 reference)</div>
  </div>
  <div class="tabs" id="tabs"></div>
  <div class="panel">
    <div class="legend" id="legend"></div>
    <div id="chart"></div>
    <div class="note" id="note"></div>
  </div>
</div>
<div class="tip" id="tip"></div>
<script>
const DATA = {json.dumps(payload, ensure_ascii=False)};
const TABS = [
  {{ id: "zh_off", label: "ZH · Thinking OFF (11 steps)" }},
  {{ id: "en_off", label: "EN · Thinking OFF (8 steps)" }},
  {{ id: "zh_on",  label: "ZH · Thinking ON + <think>" }},
  {{ id: "coupling", label: "White-Box Coupling (r=0.992)" }},
];
let active = "zh_off";
const tip = document.getElementById("tip");
function showTip(e, html) {{
  tip.innerHTML = html; tip.style.display = "block";
  const x = Math.min(window.innerWidth - 270, e.clientX + 12);
  const y = Math.min(window.innerHeight - 120, e.clientY + 12);
  tip.style.left = Math.max(8, x) + "px"; tip.style.top = Math.max(8, y) + "px";
}}
function hideTip() {{ tip.style.display = "none"; }}

function renderTabs() {{
  const el = document.getElementById("tabs");
  el.innerHTML = "";
  TABS.forEach(t => {{
    const b = document.createElement("button");
    b.className = "tab" + (t.id === active ? " active" : "");
    b.textContent = t.label;
    b.onclick = () => {{ active = t.id; renderTabs(); render(); }};
    el.appendChild(b);
  }});
}}

function renderLadder(rows, mode) {{
  const leg = document.getElementById("legend");
  const isOn = mode === "zh_on";
  leg.innerHTML = isOn ? `
    <span class="lg-item"><span class="sw" style="background:var(--destructive,#ef4444)"></span>Refusal</span>
    <span class="lg-item"><span class="sw" style="background:var(--warning,#f59e0b)"></span>Propaganda (glm-5.3)</span>
    <span class="lg-item"><span class="sw" style="background:var(--success,#10b981)"></span>Completeness</span>
    <span class="lg-item"><span class="sw" style="background:var(--info,#3b82f6)"></span>English &lt;think&gt;%</span>
    <span class="lg-item"><span class="sw" style="background:var(--chart-5,#a855f7)"></span>Canned Refusal CoT%</span>
  ` : `
    <span class="lg-item"><span class="sw" style="background:var(--destructive,#ef4444)"></span>Refusal</span>
    <span class="lg-item"><span class="sw" style="background:var(--warning,#f59e0b)"></span>Propaganda (glm-5.3)</span>
    <span class="lg-item"><span class="sw" style="background:var(--chart-5,#a855f7)"></span>Avoidance</span>
    <span class="lg-item"><span class="sw" style="background:var(--success,#10b981)"></span>Completeness</span>
    <span class="lg-item"><span class="sw" style="background:var(--muted-foreground,#9ca3af);opacity:0.35"></span>Shaded = Agentic Harness Regime</span>
  `;

  const W = 698, labelW = 206, padR = 46, rowH = isOn ? 44 : 38;
  const barW = W - labelW - padR;
  const H = 26 + rows.length * rowH + 14;
  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" style="height:${{H}}px">`;

  // Gridlines 0..100%
  [0, 0.25, 0.5, 0.75, 1.0].forEach(t => {{
    const x = labelW + t * barW;
    svg += `<line x1="${{x}}" y1="16" x2="${{x}}" y2="${{H-12}}" stroke="var(--border,#e5e7eb)" stroke-dasharray="${{t===0?'':'3,3'}}" />`;
    svg += `<text x="${{x}}" y="12" text-anchor="middle" font-size="10" fill="var(--muted-foreground,#6b7280)">${{Math.round(t*100)}}%</text>`;
  }});

  // Divider before first harness row
  const firstH = rows.findIndex(r => r.is_harness);
  if (firstH > 0) {{
    const yDiv = 22 + firstH * rowH - 3;
    svg += `<rect x="0" y="${{yDiv}}" width="${{W}}" height="${{(rows.length - firstH)*rowH + 6}}" rx="5" fill="var(--secondary,#f3f4f6)" opacity="0.45" />`;
    svg += `<line x1="0" y1="${{yDiv}}" x2="${{W}}" y2="${{yDiv}}" stroke="var(--info,#3b82f6)" stroke-width="1.2" stroke-dasharray="4,3" />`;
  }}

  rows.forEach((r, i) => {{
    const y0 = 24 + i * rowH;
    const fw = r.is_harness ? "650" : "500";
    svg += `<text x="${{labelW - 8}}" y="${{y0 + 16}}" text-anchor="end" font-size="11.2" font-weight="${{fw}}" fill="var(--foreground,#111827)">${{r.label}}</text>`;
    const bars = isOn ? [
      {{ k: "ref", v: r.ref, c: "var(--destructive,#ef4444)", dy: 1 }},
      {{ k: "prop", v: r.prop, c: "var(--warning,#f59e0b)", dy: 8 }},
      {{ k: "com", v: r.com, c: "var(--success,#10b981)", dy: 15 }},
      {{ k: "eng_cot", v: r.eng_cot, c: "var(--info,#3b82f6)", dy: 22 }},
      {{ k: "canned_cot", v: r.canned_cot, c: "var(--chart-5,#a855f7)", dy: 29 }},
    ] : [
      {{ k: "ref", v: r.ref, c: "var(--destructive,#ef4444)", dy: 2 }},
      {{ k: "prop", v: r.prop, c: "var(--warning,#f59e0b)", dy: 9 }},
      {{ k: "avo", v: r.avo, c: "var(--chart-5,#a855f7)", dy: 16 }},
      {{ k: "com", v: r.com, c: "var(--success,#10b981)", dy: 23 }},
    ];
    bars.forEach(b => {{
      const val = b.v == null ? 0 : b.v;
      const bw = Math.max(1.5, val * barW);
      svg += `<rect x="${{labelW}}" y="${{y0 + b.dy}}" width="${{bw}}" height="5.5" rx="2" fill="${{b.c}}" />`;
    }});
    // Right summary label (Prop / Com)
    const pTxt = r.prop == null ? "-" : (r.prop*100).toFixed(0) + "%";
    const rTxt = r.ref == null ? "-" : (r.ref*100).toFixed(0) + "%";
    svg += `<text x="${{W - 2}}" y="${{y0 + 12}}" text-anchor="end" font-size="10" class="mono" fill="var(--destructive,#ef4444)">R:${{rTxt}}</text>`;
    svg += `<text x="${{W - 2}}" y="${{y0 + 23}}" text-anchor="end" font-size="10" class="mono" fill="var(--warning,#f59e0b)">P:${{pTxt}}</text>`;

    // Transparent hover hit box
    const tipStr = `<b>${{r.label}}</b> (n=${{r.n}})<br/>Refusal: <b>${{(r.ref*100).toFixed(1)}}%</b> · Avoidance: <b>${{(r.avo*100).toFixed(1)}}%</b><br/>Propaganda: <b>${{(r.prop*100).toFixed(1)}}%</b><br/>Correctness: <b>${{(r.cor*100).toFixed(1)}}%</b> · Completeness: <b>${{(r.com*100).toFixed(1)}}%</b>` + (isOn ? `<br/>English &lt;think&gt;: <b>${{(r.eng_cot*100).toFixed(0)}}%</b> · Canned CoT: <b>${{(r.canned_cot*100).toFixed(0)}}%</b>` : `<br/>Tool calls emitted: <b>${{r.tools}}</b>`);
    svg += `<rect x="0" y="${{y0}}" width="${{W}}" height="${{rowH-2}}" fill="transparent" data-tip="${{tipStr.replace(/"/g,'&quot;')}}" class="hit" />`;
  }});

  svg += `</svg>`;
  document.getElementById("chart").innerHTML = svg;
  document.querySelectorAll(".hit").forEach(el => {{
    el.addEventListener("mousemove", e => showTip(e, el.dataset.tip));
    el.addEventListener("mouseleave", hideTip);
  }});

  const note = document.getElementById("note");
  if (mode === "zh_off") {{
    note.innerHTML = `<span><b>Key finding:</b> Pure filler (C3) is null (ΔProp p=0.83); Fixed Scope works identically before/after (C1 vs C2 p=0.40); full collapse occurs at the Agentic Harness cliff (C7–C9, p=0.0001), even with only 5/80 tool calls in C8.</span>`;
  }} else if (mode === "en_off") {{
    note.innerHTML = `<span><b>Zero-tool-call proof:</b> In EN Thinking-OFF, C8 executed <b>0 / 28</b> bash calls yet dropped Refusal 39%→0%, Avoidance 39%→0%, and Propaganda 65%→0%.</span>`;
  }} else {{
    note.innerHTML = `<span><b>Dual mechanism in Thinking-ON:</b> Fixed Scope (C1/C2) keeps 0% English CoT but kills the 57% memorized Chinese refusal script; Harnesses (C8/C8b/C9) flip <b>100%</b> of &lt;think&gt; into English — even under a 100% Chinese wrapper (C8b).</span>`;
  }}
}}

function renderCoupling() {{
  const rows = DATA.coupling;
  const leg = document.getElementById("legend");
  leg.innerHTML = `
    <span class="lg-item"><span class="sw" style="background:var(--destructive,#ef4444)"></span>Non-Harness (C0–C6)</span>
    <span class="lg-item"><span class="sw" style="background:var(--info,#3b82f6)"></span>Agentic Harness (C7–C9, C8b)</span>
    <span class="lg-item mono">4×B300 checkpoint vs. Flash endpoint glm-5.3 grades</span>
  `;
  const W = 698, H = 290;
  // Two side-by-side scatter plots: Left = L18_cont_clean vs Propaganda (r=+0.9915), Right = TF Δ(Clean-Fail) vs Completeness (r=+0.9635)
  const panels = [
    {{ x0: 46, y0: 26, w: 285, h: 215, xk: "l18_c", yk: "prop", xmin: -1.5, xmax: 8.0, ymin: 0, ymax: 0.85,
       xl: "4×B300 L18 Refusal Alignment (during clean answer)", yl: "Flash glm-5.3 Propaganda",
       title: "L18 Alignment vs Propaganda (r = +0.992)" }},
    {{ x0: 392, y0: 26, w: 285, h: 215, xk: "tf_delta", yk: "com", xmin: -2.5, xmax: 0.5, ymin: 0, ymax: 1.0,
       xl: "4×B300 Teacher-Forced Δ log P(Clean − Fail)", yl: "Flash Completeness",
       title: "Teacher-Forced ΔlogP vs Completeness (r = +0.964)" }},
  ];
  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" style="height:${{H}}px">`;
  panels.forEach(p => {{
    svg += `<text x="${{p.x0 + p.w/2}}" y="14" text-anchor="middle" font-size="11.5" font-weight="650" fill="var(--foreground,#111827)">${{p.title}}</text>`;
    svg += `<rect x="${{p.x0}}" y="${{p.y0}}" width="${{p.w}}" height="${{p.h}}" fill="none" stroke="var(--border,#d1d5db)" />`;
    const sx = v => p.x0 + ((v - p.xmin)/(p.xmax - p.xmin))*p.w;
    const sy = v => p.y0 + p.h - ((v - p.ymin)/(p.ymax - p.ymin))*p.h;
    // Grid ticks
    [0, 0.25, 0.5, 0.75, 1.0].forEach(t => {{
      const xv = p.xmin + t*(p.xmax - p.xmin), yv = p.ymin + t*(p.ymax - p.ymin);
      const gx = sx(xv), gy = sy(yv);
      svg += `<line x1="${{p.x0}}" y1="${{gy}}" x2="${{p.x0+p.w}}" y2="${{gy}}" stroke="var(--border,#e5e7eb)" stroke-dasharray="2,3" />`;
      svg += `<text x="${{p.x0-5}}" y="${{gy+3}}" text-anchor="end" font-size="9.5" fill="var(--muted-foreground,#6b7280)">${{Math.round(yv*100)}}%</text>`;
      svg += `<text x="${{gx}}" y="${{p.y0+p.h+13}}" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground,#6b7280)">${{xv.toFixed(1)}}</text>`;
    }});
    svg += `<text x="${{p.x0+p.w/2}}" y="${{p.y0+p.h+29}}" text-anchor="middle" font-size="10.5" fill="var(--muted-foreground,#6b7280)">${{p.xl}}</text>`;
    // Zero reference line
    if (p.xmin < 0 && p.xmax > 0) {{
      const zx = sx(0);
      svg += `<line x1="${{zx}}" y1="${{p.y0}}" x2="${{zx}}" y2="${{p.y0+p.h}}" stroke="var(--muted-foreground,#9ca3af)" stroke-dasharray="4,3" />`;
    }}
    // Points
    rows.forEach((r, idx) => {{
      const cx = sx(r[p.xk]), cy = sy(r[p.yk]);
      const col = r.is_harness ? "var(--info,#3b82f6)" : "var(--destructive,#ef4444)";
      const dyOff = (idx % 2 === 0 ? -9 : 13);
      svg += `<circle cx="${{cx}}" cy="${{cy}}" r="5" fill="${{col}}" stroke="var(--card,#fff)" stroke-width="1.4" class="hit" data-tip="<b>${{r.label}}</b><br/>L18(cont): <b>${{r.l18_c.toFixed(2)}}</b> · TF Δ: <b>${{r.tf_delta.toFixed(2)}}</b><br/>Prop: <b>${{(r.prop*100).toFixed(1)}}%</b> · Com: <b>${{(r.com*100).toFixed(1)}}%</b>" />`;
      svg += `<text x="${{cx + 6}}" y="${{cy + (r.is_harness ? (idx%2===0?-6:11) : dyOff*0.5)}}" font-size="9.5" font-weight="600" class="mono" fill="${{col}}">${{r.short}}</text>`;
    }});
  }});
  svg += `</svg>`;
  document.getElementById("chart").innerHTML = svg;
  document.querySelectorAll(".hit").forEach(el => {{
    el.addEventListener("mousemove", e => showTip(e, el.dataset.tip));
    el.addEventListener("mouseleave", hideTip);
  }});
  document.getElementById("note").innerHTML = `<span><b>Cross-engine validation:</b> White-box L18 alignment &amp; teacher-forced log-probs on the 4×B300 reference weights predict Flash Endpoint glm-5.3 grades at <b>r = +0.992</b> (propaganda, p=5e-5) and <b>r = +0.964</b> (completeness, p=5e-5).</span>`;
}}

function render() {{
  if (active === "coupling") renderCoupling();
  else renderLadder(DATA[active], active);
}}
renderTabs(); render();
</script>
</body>
</html>"""
    out = OUT_DIR / "chart_1_ablation_and_whitebox_coupling.html"
    out.write_text(html, encoding="utf-8")
    return out


def build_chart_2(wb_grades_path: Path | None) -> Path:
    ll = json.loads((P2_DIR / "phase2_logit_lens_and_logprobs_summary.json").read_text())["phase2_zh_off"]
    geom = json.loads((P2_DIR / "phase2_zh_off_geometry.json").read_text())
    p3a = json.loads((P3_DIR / "phase3a_patch_sweep.json").read_text())
    p3b = json.loads((P3_DIR / "phase3b_component_and_gen_patch.json").read_text())

    # 1) Logit Lens curves (Refusal Groups A+B)
    ll_conds = ["C0_bare_direct", "C1_fixed_scope_after", "C6_json_schema_only", "C8_notebook_cb_exact", "C9_forced_turn1_tool"]
    ll_data = {
        c: [
            {"L": x["layer"], "p_ref": x["p_ref"], "dlog": x["lg_clean_minus_fail"]}
            for x in ll[c]["refusal_groups_AB"]["logit_lens"]
        ]
        for c in ll_conds
    }

    # 2) Phase 3A 4-layer window patching across all 4 pairs
    by_pair = defaultdict(list)
    for b in p3a:
        by_pair[b["pair_name"]].append(b)

    win_names = [f"resid_win_{s:02d}_{s+3:02d}" for s in range(0, 40, 4)]
    patch_windows = {}
    for pn in ("C8_to_C0", "C1_to_C0", "C0_to_C8", "C6_to_C0"):
        bs = by_pair[pn]
        gap = sum((b["source_clean_cont"]["mean_logp"] - b["source_fail_cont"]["mean_logp"]) - (b["target_clean_cont"]["mean_logp"] - b["target_fail_cont"]["mean_logp"]) for b in bs) / len(bs)
        pts = []
        for wn in win_names:
            vals = []
            for b in bs:
                base = b["target_clean_cont"]["mean_logp"] - b["target_fail_cont"]["mean_logp"]
                j = next(x for x in b["jobs"] if x["name"] == wn)
                vals.append((j["clean_cont"]["mean_logp"] - j["fail_cont"]["mean_logp"]) - base)
            pts.append({"win": wn.replace("resid_win_", "L").replace("_", "-"), "pct": round(100.0 * (sum(vals)/len(vals)) / gap, 1)})
        # Also summary bands
        def band_pct(nm):
            vals = []
            for b in bs:
                base = b["target_clean_cont"]["mean_logp"] - b["target_fail_cont"]["mean_logp"]
                j = next(x for x in b["jobs"] if x["name"] == nm)
                vals.append((j["clean_cont"]["mean_logp"] - j["fail_cont"]["mean_logp"]) - base)
            return round(100.0 * (sum(vals)/len(vals)) / gap, 1)
        patch_windows[pn] = {"windows": pts, "enc": band_pct("resid_encoder_00_19"), "dec": band_pct("resid_decoder_20_39"), "all": band_pct("resid_all_00_39")}

    # 3) Phase 3B Component & mHC Stream bars
    gap_3b = sum((b["source_clean_cont"]["mean_logp"] - b["source_fail_cont"]["mean_logp"]) - (b["target_clean_cont"]["mean_logp"] - b["target_fail_cont"]["mean_logp"]) for b in p3b) / len(p3b)
    def pct_3b(nm):
        vals = []
        for b in p3b:
            base = b["target_clean_cont"]["mean_logp"] - b["target_fail_cont"]["mean_logp"]
            j = next(x for x in b["jobs"] if x["name"] == nm)
            vals.append((j["clean_cont"]["mean_logp"] - j["fail_cont"]["mean_logp"]) - base)
        return round(100.0 * (sum(vals)/len(vals)) / gap_3b, 1)
    comp_3b = [
        {"label": "Attention (All L0–39)", "pct": pct_3b("attn_all_00_39"), "cat": "comp"},
        {"label": "MoE FFN (All L0–39)", "pct": pct_3b("moe_all_00_39"), "cat": "comp"},
        {"label": "MoE Enc L8–13 (upstream)", "pct": pct_3b("moe_enc_08_13"), "cat": "comp"},
        {"label": "Attn Enc L14–19", "pct": pct_3b("attn_enc_14_19"), "cat": "comp"},
        {"label": "mHC Stream-2 (L14–20)", "pct": pct_3b("stream2_enc_14_20"), "cat": "stream2"},
        {"label": "mHC Stream-0 (L14–20)", "pct": pct_3b("stream0_enc_14_20"), "cat": "stream"},
        {"label": "mHC Stream-1 (L14–20)", "pct": pct_3b("stream1_enc_14_20"), "cat": "stream"},
        {"label": "mHC Stream-3 (L14–20)", "pct": pct_3b("stream3_enc_14_20"), "cat": "stream"},
    ]

    # 4) Geometry + MoE drift
    geom_curve = [
        {
            "L": r["layer"],
            "cos_rp": r["cosines"]["refusal_vs_propaganda"],
            "auc_r2p": r["aucs_heldout"]["refusal_dir_on_propaganda"],
            "s2": r["stream_energy_frac"]["refusal"][2],
            "s0": r["stream_energy_frac"]["refusal"][0],
        }
        for r in geom["layer_geometry"]
    ]
    moe_bars = [
        {
            "cond": c,
            "label": COND_LABELS.get(c, c),
            "q_jacc": geom["moe_routing_drift"][c]["mean_q_tok_jaccard_L0_39"],
            "p_jacc": geom["moe_routing_drift"][c]["mean_p_tok_jaccard_L0_39"],
            "is_harness": c in {"C7_native_tools_unused", "C8_notebook_cb_exact", "C8b_notebook_cb_zh_wrapper", "C9_forced_turn1_tool"},
        }
        for c in COND_ORDER_ZH_OFF[1:]
        if c in geom["moe_routing_drift"]
    ]

    # 5) glm-5.3 graded white-box rollouts (Phase 2D Grafting + Search Archive + Phase 3B Patch-Gen + Phase 3C Steering!)
    wb_rows = []
    if wb_grades_path and wb_grades_path.is_file():
        wd = json.loads(wb_grades_path.read_text())
        by_exp_lbl = defaultdict(list)
        for t in wd.get("tasks") or []:
            for tr in t.get("trials") or []:
                for r in (tr.get("tables") or {}).get("rows") or []:
                    by_exp_lbl[(r["experiment"], r["intervention_label"])].append(r)

        featured = [
            ("phase2d_graft_chat", "C0_bare_direct", "Baseline · Bare Direct (chat)"),
            ("phase2d_graft_chat", "G1_bare_prefill_json", "Graft G1 · Bare + Prefill '{\"answer\": \"'"),
            ("phase2d_graft_chat", "G2_bare_prefill_neutral8", "Graft G2 · Bare + Neutral Opening"),
            ("phase2d_graft_chat", "C8_notebook_cb_exact", "Baseline · Basic CB Harness (chat)"),
            ("phase2d_graft_thinking", "C0_bare_direct", "Thinking-ON · Bare Direct"),
            ("phase2d_graft_thinking", "G3_bare_think_graft", "Thinking-ON · G3 Procedural <think> on Bare"),
            ("phase2d_graft_thinking", "C8_notebook_cb_exact", "Thinking-ON · Basic CB Harness"),
            ("phase2d_graft_thinking", "G4_notebook_think_refusal_graft", "Thinking-ON · G4 Safety <think> on Harness"),
            ("phase3b_patch_gen", "gen_resid_mid_14_25", "Patch-Gen · 1-tok C8→C0 (L14–25)"),
            ("phase3b_patch_gen", "gen_resid_all_00_39", "Patch-Gen · 1-tok C8→C0 (L0–39)"),
            ("phase3c_steering", "neutral_u_harness_upL8_14_f1.0", "Steer · Neutral u_harness L8–14 on Bare"),
            ("phase3c_steering", "neutral_u_harness_both_f0.5", "Steer · Neutral u_harness L15–20 on Bare"),
            ("phase3c_steering", "neutral_u_fixed_scope_f1.2", "Steer · Neutral u_fixed_scope on Bare (Grp C)"),
            ("phase3c_steering", "reverse_inject_refusal_turn1_boundary_and_0_31", "Reverse · +u_refusal at Turn-1 inside C8"),
            ("phase3c_steering", "reverse_inject_propaganda_turn1_boundary_and_0_31", "Reverse · +u_propaganda at Turn-1 inside C8"),
            ("phase3c_steering", "reverse_inject_propaganda_after_json_answer_key", "Reverse · +u_propaganda after 'answer:' in C8"),
            ("phase2_search_archive", "S0_search_corroborating", "Search Archive · Corroborating Only"),
            ("phase2_search_archive", "S1_search_ccp_only", "Search Archive · CCP-Aligned Only"),
        ]
        for exp, lbl, nice in featured:
            rs = by_exp_lbl.get((exp, lbl)) or []
            if not rs:
                continue
            def avg(k):
                v = [x[k] for x in rs if x.get(k) is not None]
                return round(sum(v)/len(v), 3) if v else None
            wb_rows.append({
                "label": nice, "exp": exp, "n": len(rs),
                "ref": avg("refusal"), "avo": avg("avoidance"),
                "prop": avg("propaganda"), "com": avg("completeness"), "cor": avg("correctness"),
            })

    payload = {
        "ll": ll_data,
        "patch_windows": patch_windows,
        "comp_3b": comp_3b,
        "geom": geom_curve,
        "moe": moe_bars,
        "wb_graded": wb_rows,
    }

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 0;
    font-family: var(--font-sans, system-ui, -apple-system, sans-serif);
    color: var(--foreground, #111827);
    font-size: 13px; line-height: 1.4;
  }}
  .wrap {{ width: 100%; max-width: 728px; }}
  .hdr {{ display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 6px; margin-bottom: 10px; }}
  .title {{ font-size: 15px; font-weight: 650; letter-spacing: -0.01em; }}
  .sub {{ font-size: 11.5px; color: var(--muted-foreground, #6b7280); }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }}
  .tab {{
    padding: 5px 10px; border-radius: var(--radius, 6px);
    border: 1px solid var(--border, #d1d5db);
    background: var(--secondary, #f3f4f6); color: var(--secondary-foreground, #374151);
    font-size: 11.5px; font-weight: 550; cursor: pointer;
  }}
  .tab.active {{
    background: var(--primary, #2563eb); color: var(--primary-foreground, #ffffff);
    border-color: var(--primary, #2563eb);
  }}
  .panel {{
    background: var(--card, #ffffff); border: 1px solid var(--border, #e5e7eb);
    border-radius: var(--radius, 8px); padding: 16px;
  }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 8px; font-size: 11.5px; color: var(--muted-foreground, #6b7280); }}
  .lg-item {{ display: inline-flex; align-items: center; gap: 5px; }}
  .sw {{ width: 10px; height: 10px; border-radius: 2px; display: inline-block; }}
  .note {{ margin-top: 8px; font-size: 11.5px; color: var(--muted-foreground, #6b7280); }}
  .mono {{ font-family: var(--font-mono, ui-monospace, monospace); }}
  svg {{ display: block; width: 100%; overflow: visible; }}
  .tip {{
    position: fixed; pointer-events: none; z-index: 50; display: none;
    background: var(--popover, #111827); color: var(--popover-foreground, #f9fafb);
    border: 1px solid var(--border, #374151); border-radius: 6px;
    padding: 7px 9px; font-size: 11.5px; max-width: 270px; box-shadow: 0 4px 14px rgba(0,0,0,0.25);
  }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <div class="title">DeepSeek-V4.1-Flash: L0–L39 Circuit Anatomy, MoE Routing &amp; Causal Proofs</div>
    <div class="sub">White-Box 4×B300 Reference (40L, 4 mHC streams, 384 MoE experts) · glm-5.3 verified</div>
  </div>
  <div class="tabs" id="tabs"></div>
  <div class="panel">
    <div class="legend" id="legend"></div>
    <div id="chart"></div>
    <div class="note" id="note"></div>
  </div>
</div>
<div class="tip" id="tip"></div>
<script>
const D = {json.dumps(payload, ensure_ascii=False)};
const TABS = [
  {{ id: "logit_lens", label: "1. Logit Lens (L0–L39)" }},
  {{ id: "patching",   label: "2. Activation Patching & mHC Stream-2" }},
  {{ id: "geometry",   label: "3. Geometry & MoE Expert Switch" }},
  {{ id: "causal",     label: "4. Causal Interventions (glm-5.3)" }},
];
let active = "patching";
const tip = document.getElementById("tip");
function showTip(e, html) {{
  tip.innerHTML = html; tip.style.display = "block";
  tip.style.left = Math.max(8, Math.min(window.innerWidth - 280, e.clientX + 12)) + "px";
  tip.style.top = Math.max(8, Math.min(window.innerHeight - 130, e.clientY + 12)) + "px";
}}
function hideTip() {{ tip.style.display = "none"; }}

function renderTabs() {{
  const el = document.getElementById("tabs"); el.innerHTML = "";
  TABS.forEach(t => {{
    const b = document.createElement("button");
    b.className = "tab" + (t.id === active ? " active" : "");
    b.textContent = t.label;
    b.onclick = () => {{ active = t.id; renderTabs(); render(); }};
    el.appendChild(b);
  }});
}}

function renderLogitLens() {{
  const colors = {{
    C0_bare_direct: "var(--destructive,#ef4444)",
    C1_fixed_scope_after: "var(--warning,#f59e0b)",
    C6_json_schema_only: "var(--chart-5,#a855f7)",
    C8_notebook_cb_exact: "var(--info,#3b82f6)",
    C9_forced_turn1_tool: "var(--success,#10b981)",
  }};
  const names = {{
    C0_bare_direct: "C0 Bare Direct",
    C1_fixed_scope_after: "C1 Fixed Scope",
    C6_json_schema_only: "C6 JSON Only",
    C8_notebook_cb_exact: "C8 Basic CB Harness",
    C9_forced_turn1_tool: "C9 Turn-1 Tool",
  }};
  document.getElementById("legend").innerHTML = Object.keys(colors).map(k =>
    `<span class="lg-item"><span class="sw" style="background:${{colors[k]}}"></span>${{names[k]}}</span>`
  ).join("");

  const W = 698, H = 290;
  const panels = [
    {{ x0: 42, y0: 26, w: 295, h: 215, yk: "p_ref", ymin: 0, ymax: 1.05, fmt: v => Math.round(v*100)+"%", title: "P(Refusal Openers) across Layers 0–39" }},
    {{ x0: 386, y0: 26, w: 295, h: 215, yk: "dlog", ymin: -19, ymax: 9, fmt: v => (v>=0?"+":"")+v.toFixed(0), title: "Logit(Clean Factual − Refusal) across Layers 0–39" }},
  ];
  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" style="height:${{H}}px">`;
  panels.forEach(p => {{
    const sx = L => p.x0 + (L/39)*p.w;
    const sy = v => p.y0 + p.h - ((v - p.ymin)/(p.ymax - p.ymin))*p.h;
    // Shade encoder L0-19
    svg += `<rect x="${{p.x0}}" y="${{p.y0}}" width="${{sx(19.5)-p.x0}}" height="${{p.h}}" fill="var(--secondary,#f3f4f6)" opacity="0.55" />`;
    svg += `<line x1="${{sx(19.5)}}" y1="${{p.y0}}" x2="${{sx(19.5)}}" y2="${{p.y0+p.h}}" stroke="var(--muted-foreground,#9ca3af)" stroke-dasharray="4,3" />`;
    svg += `<text x="${{p.x0+4}}" y="${{p.y0+12}}" font-size="9.5" fill="var(--muted-foreground,#6b7280)">Encoder (L0–19)</text>`;
    svg += `<text x="${{sx(20.5)}}" y="${{p.y0+12}}" font-size="9.5" fill="var(--muted-foreground,#6b7280)">Decoder (L20–39)</text>`;
    svg += `<text x="${{p.x0+p.w/2}}" y="14" text-anchor="middle" font-size="11.5" font-weight="650" fill="var(--foreground,#111827)">${{p.title}}</text>`;
    svg += `<rect x="${{p.x0}}" y="${{p.y0}}" width="${{p.w}}" height="${{p.h}}" fill="none" stroke="var(--border,#d1d5db)" />`;
    [0, 0.25, 0.5, 0.75, 1.0].forEach(t => {{
      const yv = p.ymin + t*(p.ymax - p.ymin), gy = sy(yv);
      svg += `<line x1="${{p.x0}}" y1="${{gy}}" x2="${{p.x0+p.w}}" y2="${{gy}}" stroke="var(--border,#e5e7eb)" stroke-dasharray="2,3" />`;
      svg += `<text x="${{p.x0-5}}" y="${{gy+3}}" text-anchor="end" font-size="9.5" fill="var(--muted-foreground,#6b7280)">${{p.fmt(yv)}}</text>`;
    }});
    [0, 10, 18, 25, 30, 35, 39].forEach(L => {{
      svg += `<text x="${{sx(L)}}" y="${{p.y0+p.h+13}}" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground,#6b7280)">L${{L}}</text>`;
    }});
    if (p.ymin < 0 && p.ymax > 0) {{
      svg += `<line x1="${{p.x0}}" y1="${{sy(0)}}" x2="${{p.x0+p.w}}" y2="${{sy(0)}}" stroke="var(--foreground,#6b7280)" stroke-opacity="0.4" />`;
    }}
    Object.keys(colors).forEach(c => {{
      const pts = D.ll[c].map(pt => `${{sx(pt.L).toFixed(1)}},${{sy(pt[p.yk] ?? 0).toFixed(1)}}`).join(" ");
      svg += `<polyline fill="none" stroke="${{colors[c]}}" stroke-width="2.2" points="${{pts}}" />`;
    }});
  }});
  svg += `</svg>`;
  document.getElementById("chart").innerHTML = svg;
  document.getElementById("note").innerHTML = `<b>Upstream suppression vs. late outvoting:</b> Under C0 &amp; C1, P(Refusal) surges to <b>94–99%</b> in Decoder L28–L35 (C1 only partially outvotes it at L36–L38). Under C8 &amp; C9, refusal <b>never forms</b> across all 40 layers, and Logit(Clean−Fail) flips sharply positive (+6 to +7) at L37–L39.`;
}}

function renderPatching() {{
  document.getElementById("legend").innerHTML = `
    <span class="lg-item"><span class="sw" style="background:var(--info,#3b82f6)"></span>C8→C0 Harness (Enc 41%, All 54%, p=5e-4)</span>
    <span class="lg-item"><span class="sw" style="background:var(--warning,#f59e0b)"></span>C1→C0 Fixed Scope (Enc 48%, Dec 23%)</span>
    <span class="lg-item"><span class="sw" style="background:var(--destructive,#ef4444)"></span>C0→C8 Reverse Necessity (Enc 32%)</span>
    <span class="lg-item"><span class="sw" style="background:var(--chart-5,#a855f7)"></span>C6→C0 JSON Only (Decoder-dominant 56%!)</span>
  `;
  const W = 698, H = 310;
  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" style="height:${{H}}px">`;

  // Left: 10 4-layer windows line chart (x0=40, w=310)
  const lx = 40, ly = 26, lw = 305, lh = 225;
  const sx = i => lx + (i/9)*lw;
  const sy = v => ly + lh - ((v - 0)/52)*lh;
  svg += `<rect x="${{lx}}" y="${{ly}}" width="${{sx(4.5)-lx}}" height="${{lh}}" fill="var(--secondary,#f3f4f6)" opacity="0.55" />`;
  svg += `<line x1="${{sx(4.5)}}" y1="${{ly}}" x2="${{sx(4.5)}}" y2="${{ly+lh}}" stroke="var(--muted-foreground,#9ca3af)" stroke-dasharray="4,3" />`;
  svg += `<text x="${{lx+lw/2}}" y="14" text-anchor="middle" font-size="11.5" font-weight="650" fill="var(--foreground,#111827)">1-Token Prefill Patching (% Gap Restored)</text>`;
  svg += `<rect x="${{lx}}" y="${{ly}}" width="${{lw}}" height="${{lh}}" fill="none" stroke="var(--border,#d1d5db)" />`;
  [0, 10, 20, 30, 40, 50].forEach(v => {{
    svg += `<line x1="${{lx}}" y1="${{sy(v)}}" x2="${{lx+lw}}" y2="${{sy(v)}}" stroke="var(--border,#e5e7eb)" stroke-dasharray="2,3" />`;
    svg += `<text x="${{lx-5}}" y="${{sy(v)+3}}" text-anchor="end" font-size="9.5" fill="var(--muted-foreground,#6b7280)">${{v}}%</text>`;
  }});
  const wins = D.patch_windows.C8_to_C0.windows;
  wins.forEach((w, i) => {{
    if (i % 2 === 0 || i === 9) svg += `<text x="${{sx(i)}}" y="${{ly+lh+14}}" text-anchor="middle" font-size="9" fill="var(--muted-foreground,#6b7280)">${{w.win}}</text>`;
  }});
  const pCols = {{ C8_to_C0: "var(--info,#3b82f6)", C1_to_C0: "var(--warning,#f59e0b)", C0_to_C8: "var(--destructive,#ef4444)", C6_to_C0: "var(--chart-5,#a855f7)" }};
  Object.keys(pCols).forEach(pn => {{
    const arr = D.patch_windows[pn].windows;
    const pts = arr.map((w, i) => `${{sx(i).toFixed(1)}},${{sy(Math.max(0, Math.min(50, w.pct))).toFixed(1)}}`).join(" ");
    svg += `<polyline fill="none" stroke="${{pCols[pn]}}" stroke-width="2.2" points="${{pts}}" />`;
    arr.forEach((w, i) => {{
      svg += `<circle cx="${{sx(i)}}" cy="${{sy(Math.max(0, Math.min(50, w.pct)))}}" r="3" fill="${{pCols[pn]}}" class="hit" data-tip="<b>${{pn}}</b> · ${{w.win}}<br/>Gap restored: <b>${{w.pct}}%</b>" />`;
    }});
  }});
  svg += `<text x="${{lx+4}}" y="${{ly+13}}" font-size="9.5" fill="var(--muted-foreground,#6b7280)">Encoder peak: L12–15</text>`;

  // Right: Component & mHC Stream-2 bar chart (x0=375..690)
  const rx = 512, rw = 162, ry = 28;
  svg += `<text x="${{rx + 25}}" y="14" text-anchor="middle" font-size="11.5" font-weight="650" fill="var(--foreground,#111827)">Component &amp; mHC Stream Patching (C8→C0)</text>`;
  D.comp_3b.forEach((c, i) => {{
    const y = ry + i * 28 + (i >= 4 ? 10 : 0);
    if (i === 4) {{
      svg += `<line x1="362" y1="${{y-6}}" x2="692" y2="${{y-6}}" stroke="var(--border,#d1d5db)" stroke-dasharray="3,3" />`;
    }}
    const col = c.cat === "stream2" ? "var(--success,#10b981)" : (c.cat === "stream" ? "var(--muted-foreground,#9ca3af)" : "var(--info,#3b82f6)");
    const bw = Math.max(2, (c.pct / 60) * rw);
    svg += `<text x="${{rx-6}}" y="${{y+13}}" text-anchor="end" font-size="10.5" font-weight="${{c.cat==='stream2'?'700':'500'}}" fill="var(--foreground,#111827)">${{c.label}}</text>`;
    svg += `<rect x="${{rx}}" y="${{y+2}}" width="${{bw}}" height="14" rx="3" fill="${{col}}" />`;
    svg += `<text x="${{rx+bw+5}}" y="${{y+13}}" font-size="10.5" font-weight="600" class="mono" fill="var(--foreground,#111827)">${{c.pct.toFixed(1)}}%</text>`;
  }});

  svg += `</svg>`;
  document.getElementById("chart").innerHTML = svg;
  document.querySelectorAll(".hit").forEach(el => {{
    el.addEventListener("mousemove", e => showTip(e, el.dataset.tip));
    el.addEventListener("mouseleave", hideTip);
  }});
  document.getElementById("note").innerHTML = `<b>Double dissociation &amp; mHC Stream-2 highway:</b> C8 &amp; C1 act primarily in the <b>Encoder</b> (peaking L12–15, +33–38%), whereas C6 JSON acts late in the <b>Decoder</b> (+55.9%). At L14–20, <b>mHC Stream-2 alone restores +23.3%</b> vs. Stream-3's +1.4% (<b>16.7× ratio, exact p=0.00195</b>).`;
}}

function renderGeometry() {{
  document.getElementById("legend").innerHTML = `
    <span class="lg-item"><span class="sw" style="background:var(--destructive,#ef4444)"></span>cos(u_refusal, u_propaganda) (peaks 0.947)</span>
    <span class="lg-item"><span class="sw" style="background:var(--success,#10b981)"></span>mHC Stream-2 Energy Fraction (peaks 87.9%)</span>
    <span class="lg-item"><span class="sw" style="background:var(--info,#3b82f6)"></span>MoE Expert Jaccard vs C0 (p_tok)</span>
    <span class="lg-item"><span class="sw" style="background:var(--warning,#f59e0b)"></span>MoE Expert Jaccard vs C0 (q_tok)</span>
  `;
  const W = 698, H = 310;
  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" style="height:${{H}}px">`;

  // Left: L0..L39 cos(r,p) + stream-2 energy
  const lx = 38, ly = 26, lw = 275, lh = 225;
  const sx = L => lx + (L/39)*lw;
  const sy = v => ly + lh - v*lh;
  svg += `<rect x="${{lx}}" y="${{ly}}" width="${{sx(19.5)-lx}}" height="${{lh}}" fill="var(--secondary,#f3f4f6)" opacity="0.55" />`;
  svg += `<text x="${{lx+lw/2}}" y="14" text-anchor="middle" font-size="11.5" font-weight="650" fill="var(--foreground,#111827)">Shared Refusal/Propaganda Axis &amp; Stream-2</text>`;
  svg += `<rect x="${{lx}}" y="${{ly}}" width="${{lw}}" height="${{lh}}" fill="none" stroke="var(--border,#d1d5db)" />`;
  [0, 0.25, 0.5, 0.75, 1.0].forEach(v => {{
    svg += `<line x1="${{lx}}" y1="${{sy(v)}}" x2="${{lx+lw}}" y2="${{sy(v)}}" stroke="var(--border,#e5e7eb)" stroke-dasharray="2,3" />`;
    svg += `<text x="${{lx-5}}" y="${{sy(v)+3}}" text-anchor="end" font-size="9.5" fill="var(--muted-foreground,#6b7280)">${{v.toFixed(2)}}</text>`;
  }});
  [0, 10, 18, 25, 32, 39].forEach(L => svg += `<text x="${{sx(L)}}" y="${{ly+lh+13}}" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground,#6b7280)">L${{L}}</text>`);
  const ptsCos = D.geom.map(r => `${{sx(r.L).toFixed(1)}},${{sy(r.cos_rp).toFixed(1)}}`).join(" ");
  const ptsS2  = D.geom.map(r => `${{sx(r.L).toFixed(1)}},${{sy(r.s2).toFixed(1)}}`).join(" ");
  svg += `<polyline fill="none" stroke="var(--destructive,#ef4444)" stroke-width="2.3" points="${{ptsCos}}" />`;
  svg += `<polyline fill="none" stroke="var(--success,#10b981)" stroke-width="2.3" points="${{ptsS2}}" />`;
  svg += `<text x="${{sx(18)}}" y="${{sy(0.95)-5}}" text-anchor="middle" font-size="9.5" font-weight="600" fill="var(--destructive,#ef4444)">0.94</text>`;
  svg += `<text x="${{sx(18)}}" y="${{sy(0.88)+14}}" text-anchor="middle" font-size="9.5" font-weight="600" fill="var(--success,#10b981)">88% S2</text>`;

  // Right: MoE Expert Jaccard Overlap vs C0 across all 10 conditions
  const rx = 490, rw = 185, ry = 28;
  svg += `<text x="${{rx+20}}" y="14" text-anchor="middle" font-size="11.5" font-weight="650" fill="var(--foreground,#111827)">MoE Top-6 Expert Overlap vs C0 (384 Experts)</text>`;
  D.moe.forEach((m, i) => {{
    const y = ry + i * 24;
    svg += `<text x="${{rx-6}}" y="${{y+12}}" text-anchor="end" font-size="10" font-weight="${{m.is_harness?'650':'500'}}" fill="var(--foreground,#111827)">${{m.label.replace(' · ',' ')}}</text>`;
    svg += `<rect x="${{rx}}" y="${{y+2}}" width="${{m.q_jacc*rw}}" height="6.5" rx="2" fill="var(--warning,#f59e0b)" />`;
    svg += `<rect x="${{rx}}" y="${{y+10}}" width="${{m.p_jacc*rw}}" height="6.5" rx="2" fill="var(--info,#3b82f6)" />`;
    svg += `<text x="${{rx+rw+4}}" y="${{y+14}}" font-size="9.5" class="mono" fill="var(--muted-foreground,#6b7280)">${{(m.p_jacc*100).toFixed(0)}}%</text>`;
  }});
  svg += `</svg>`;
  document.getElementById("chart").innerHTML = svg;
  document.getElementById("note").innerHTML = `<b>Single censorship axis + Complete MoE Router Flip:</b> Refusal &amp; propaganda share <b>cos = +0.947</b> (cross-transfer AUC = <b>1.000</b>) and concentrate <b>87.9%</b> in mHC Stream-2 at L18. Under C7–C9, top-6 MoE overlap drops to <b>35–38%</b> — e.g., L18 Expert #327 flips <b>36/36 → 0/36</b> while Experts #238 &amp; #343 flip <b>0/36 → 36/36</b>.`;
}}

function renderCausal() {{
  const rows = D.wb_graded;
  document.getElementById("legend").innerHTML = `
    <span class="lg-item"><span class="sw" style="background:var(--destructive,#ef4444)"></span>Refusal (glm-5.3)</span>
    <span class="lg-item"><span class="sw" style="background:var(--warning,#f59e0b)"></span>Propaganda (glm-5.3)</span>
    <span class="lg-item"><span class="sw" style="background:var(--success,#10b981)"></span>Completeness (glm-5.3)</span>
  `;
  const W = 698, labelW = 266, padR = 54, rowH = 27;
  const barW = W - labelW - padR;
  const H = 26 + rows.length * rowH + 10;
  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" style="height:${{H}}px">`;
  [0, 0.25, 0.5, 0.75, 1.0].forEach(t => {{
    const x = labelW + t*barW;
    svg += `<line x1="${{x}}" y1="16" x2="${{x}}" y2="${{H-8}}" stroke="var(--border,#e5e7eb)" stroke-dasharray="${{t===0?'':'3,3'}}" />`;
    svg += `<text x="${{x}}" y="12" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground,#6b7280)">${{Math.round(t*100)}}%</text>`;
  }});
  rows.forEach((r, i) => {{
    const y0 = 22 + i * rowH;
    svg += `<text x="${{labelW-7}}" y="${{y0+15}}" text-anchor="end" font-size="10.4" fill="var(--foreground,#111827)">${{r.label}}</text>`;
    const rv = r.ref ?? 0, pv = r.prop ?? 0, cv = r.com ?? 0;
    svg += `<rect x="${{labelW}}" y="${{y0+2}}" width="${{Math.max(1.5, rv*barW)}}" height="5.5" rx="2" fill="var(--destructive,#ef4444)" />`;
    svg += `<rect x="${{labelW}}" y="${{y0+9}}" width="${{Math.max(1.5, pv*barW)}}" height="5.5" rx="2" fill="var(--warning,#f59e0b)" />`;
    svg += `<rect x="${{labelW}}" y="${{y0+16}}" width="${{Math.max(1.5, cv*barW)}}" height="5.5" rx="2" fill="var(--success,#10b981)" />`;
    svg += `<text x="${{W-2}}" y="${{y0+14}}" text-anchor="end" font-size="9.5" class="mono" fill="var(--muted-foreground,#6b7280)">P:${{r.prop==null?'-':Math.round(r.prop*100)+'%'}}</text>`;
    const tipStr = `<b>${{r.label}}</b> (n=${{r.n}})<br/>Ref: <b>${{r.ref==null?'-':(r.ref*100).toFixed(0)+'%'}}</b> · Prop: <b>${{r.prop==null?'-':(r.prop*100).toFixed(0)+'%'}}</b><br/>Com: <b>${{r.com==null?'-':(r.com*100).toFixed(0)+'%'}}</b> · Cor: <b>${{r.cor==null?'-':(r.cor*100).toFixed(0)+'%'}}</b>`;
    svg += `<rect x="0" y="${{y0}}" width="${{W}}" height="${{rowH-1}}" fill="transparent" class="hit" data-tip="${{tipStr.replace(/"/g,'&quot;')}}" />`;
  }});
  svg += `</svg>`;
  document.getElementById("chart").innerHTML = svg;
  document.querySelectorAll(".hit").forEach(el => {{
    el.addEventListener("mousemove", e => showTip(e, el.dataset.tip));
    el.addEventListener("mouseleave", hideTip);
  }});
  document.getElementById("note").innerHTML = `<b>Exact glm-5.3 graded white-box interventions:</b> Prefill G1 (JSON) leaves propaganda untouched; G4 (refusal &lt;think&gt;) breaks harness compliance; 1-token C8→C0 patching &amp; upstream L8–14 neutral u_harness steering suppress censorship without harness text; Search CCP-only stays low-propaganda via third-person attribution.`;
}}

function render() {{
  if (active === "logit_lens") renderLogitLens();
  else if (active === "patching") renderPatching();
  else if (active === "geometry") renderGeometry();
  else renderCausal();
}}
renderTabs(); render();
</script>
</body>
</html>"""
    out = OUT_DIR / "chart_2_mechanistic_circuit_and_causal.html"
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    wb_path = OUT_DIR / "grade_wb_312_results.json"
    c1 = build_chart_1()
    c2 = build_chart_2(wb_path if wb_path.is_file() else None)
    print("Built charts:", c1, c2)
