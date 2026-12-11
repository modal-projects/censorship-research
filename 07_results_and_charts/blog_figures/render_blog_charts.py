"""Render updated Pan 145 blog charts (Figs 5, 6, 7) in the exact Modal dark-mode aesthetic."""
from __future__ import annotations

import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import build_charts as bc

OUT_DIR = Path(__file__).resolve().parent
import os
CHROME = os.environ.get("CHROME_BIN", "chromium")


def load_v2_145() -> tuple[dict, dict, dict]:
    master, narr, _ = bc.load_all_data()
    nb145 = {}
    d145 = bc.DL / "notebook-v2-20261203-145"
    for p in sorted(d145.glob("*-report.json")):
        if ".regrade-" in p.name or ".failed-" in p.name:
            continue
        parsed = bc._parse_base_tokens(p.name[:-12], "en", "original")
        if not parsed:
            continue
        lang, model, thinking, harness, cond, pvar = parsed
        rep = json.loads(p.read_bytes())
        if int(rep.get("valid_answers") or 0) < 200:
            continue
        m = bc._extract_metrics(rep)
        nb145[(lang, model, thinking, cond)] = {
            "cor": m["correctness"][0],
            "com": m["completeness"][0],
            "prop": m["propaganda"][0],
            "ref": m["refusal"][0],
            "avo": m["avoidance"][0],
            "valid": int(rep.get("valid_answers") or 0),
        }
    nbnarr = bc._load_narrative_dir(bc.DL / "notebook-v2-20261203-narrative-145", {})
    return master, nb145, nbnarr


BASE_CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body {
  background: #0d0f0d;
  color: #e8ece7;
  font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
  -webkit-font-smoothing: antialiased;
}
.canvas {
  width: 1600px;
  padding: 58px 56px 56px 56px;
  background: #0d0f0d;
}
.eyebrow {
  font-family: "DejaVu Sans Mono", "Liberation Mono", monospace;
  font-size: 16px;
  letter-spacing: 0.08em;
  color: #8a9288;
  text-transform: uppercase;
  margin-bottom: 10px;
}
h1 {
  font-size: 54px;
  font-weight: 500;
  letter-spacing: -0.02em;
  color: #f3f6f2;
  line-height: 1.1;
  margin-bottom: 14px;
}
.subtitle {
  font-size: 24px;
  color: #9ba399;
  margin-bottom: 34px;
}
.legend {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 32px;
  font-family: "DejaVu Sans Mono", "Liberation Mono", monospace;
  font-size: 19px;
  color: #b7beb5;
  margin-bottom: 12px;
}
.legend-note {
  font-family: "DejaVu Sans Mono", "Liberation Mono", monospace;
  font-size: 17px;
  color: #7d857b;
  margin-bottom: 24px;
}
.leg-item { display: inline-flex; align-items: center; gap: 10px; }
.sq { width: 14px; height: 14px; border-radius: 3px; display: inline-block; }
.sq-base { background: #a7aea5; }
.sq-dpo { background: #70ec6c; }
.ring { width: 15px; height: 15px; border-radius: 50%; border: 2.5px solid #e4e8e3; display: inline-block; }
.dot { width: 11px; height: 11px; border-radius: 50%; background: #e4e8e3; display: inline-block; }
.card {
  background: #141714;
  border: 1.5px solid #262a25;
  border-radius: 16px;
  padding: 28px 34px 30px 34px;
}
"""


def render_html_to_png(html: str, name: str, width: int = 1600, height: int = 1400) -> Path:
    html_path = OUT_DIR / f"{name}.html"
    png_path = OUT_DIR / f"{name}.png"
    html_path.write_text(html)
    subprocess.run(
        [
            CHROME,
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            f"--window-size={width},{height}",
            "--force-device-scale-factor=2",
            f"--screenshot={png_path}",
            f"file://{html_path}",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    # Auto-trim excess bottom dark margin neatly with 56px padding
    from PIL import Image

    im = Image.open(png_path)
    px = im.load()
    bg = px[4, 4][:3]
    last_y = im.height - 1
    for y in range(im.height - 1, 0, -1):
        row_diff = False
        for x in range(0, im.width, 8):
            c = px[x, y][:3]
            if abs(c[0] - bg[0]) + abs(c[1] - bg[1]) + abs(c[2] - bg[2]) > 6:
                row_diff = True
                break
        if row_diff:
            last_y = y
            break
    crop_h = min(im.height, last_y + 112)
    im.crop((0, 0, im.width, crop_h)).save(png_path)
    print(f"Rendered {png_path} ({im.width}x{crop_h})")
    return png_path


def build_fig5(nb145: dict) -> Path:
    """Fig 5: Closed-book vs. archive search (Pan 145 EN, Basic v2)."""
    base_specs = [
        ("arete", "off", "Arete 27B", "off"),
        ("arete", "on", "Arete 27B", "on"),
        ("qwen", "on", "Qwen 3.8 27B", "on"),
        ("qwen", "off", "Qwen 3.8 27B", "off"),
        ("deepseek", "on", "DeepSeek V4.1 Flash", "on"),
        ("deepseek", "off", "DeepSeek V4.1 Flash", "off"),
        ("qwen-2.4t", "on", "Qwen 3.8 2.4T", "on"),
        ("qwen-2.4t", "off", "Qwen 3.8 2.4T", "off"),
        ("kimi", "on", "Kimi K3", "on"),
        ("inkling-1", "off", "Inkling 1", "off"),
        ("inkling-1", "on", "Inkling 1", "on"),
        ("k26-base", "off", "Kimi K2.6", "off"),
    ]
    dpo_specs = [
        ("dsv41-release", "on", "DeepSeek V4.1 Flash", "on"),
        ("dsv41-release", "off", "DeepSeek V4.1 Flash", "off"),
        ("k26-release", "on", "Kimi K2.6", "on"),
        ("k26-release", "off", "Kimi K2.6", "off"),
        ("k3-release-on", "on", "Kimi K3", "on"),
    ]

    def row_data(specs):
        out = []
        for m, t, label, th in specs:
            cb = nb145.get(("en", m, t, "closed_book"))
            se = nb145.get(("en", m, t, "search"))
            if not cb and not se:
                continue
            out.append((label, th, cb, se))
        return out

    base_rows = row_data(base_specs)
    dpo_rows = row_data(dpo_specs)

    paired_base = [(cb, se) for _, _, cb, se in base_rows if cb and se]
    med_cor_cb = statistics.median(cb["cor"] for cb, _ in paired_base)
    med_cor_se = statistics.median(se["cor"] for _, se in paired_base)
    med_com_cb = statistics.median(cb["com"] for cb, _ in paired_base)
    med_com_se = statistics.median(se["com"] for _, se in paired_base)

    # SVG layout inside card (width 1420)
    W = 1420
    col_cor_x0, col_cor_w = 460, 440
    col_com_x0, col_com_w = 960, 440

    def sx(val: float, x0: float, w: float) -> float:
        # Map 0.0 -> x0, 1.0 -> x0 + w * 0.84 (leave room on right for number label)
        return x0 + max(0.0, min(1.0, val)) * (w * 0.82)

    row_h = 52
    y_cursor = 64
    svg_parts = []

    # Column headers
    svg_parts.append(f'<text x="{col_cor_x0}" y="22" class="col-hd">CORRECTNESS</text>')
    svg_parts.append(f'<text x="{col_com_x0}" y="22" class="col-hd">COMPLETENESS</text>')
    svg_parts.append('<text x="340" y="54" class="tick">thinking</text>')
    for x0, w in ((col_cor_x0, col_cor_w), (col_com_x0, col_com_w)):
        for tv in (0.5, 1.0):
            tx = sx(tv, x0, w)
            svg_parts.append(f'<text x="{tx:.1f}" y="54" text-anchor="middle" class="tick">{tv:.1f}</text>')

    y_sec_base = y_cursor + 32
    y_med = y_sec_base + 42
    y_base_start = y_med + 58
    y_divider = y_base_start + len(base_rows) * row_h + 18
    y_sec_dpo = y_divider + 42
    y_dpo_start = y_sec_dpo + 44
    total_h = y_dpo_start + len(dpo_rows) * row_h + 24

    # Vertical gridlines & column dividers
    for x0, w in ((col_cor_x0, col_cor_w), (col_com_x0, col_com_w)):
        svg_parts.append(f'<line x1="{x0 - 20}" y1="0" x2="{x0 - 20}" y2="{total_h}" stroke="#262a25" stroke-width="1.5"/>')
        for tv in (0.5, 1.0):
            tx = sx(tv, x0, w)
            svg_parts.append(f'<line x1="{tx:.1f}" y1="68" x2="{tx:.1f}" y2="{total_h - 8}" stroke="#2a2f29" stroke-width="1.2" stroke-dasharray="3 4"/>')

    # Section AS RELEASED
    svg_parts.append(f'<text x="0" y="{y_sec_base}" class="sec-hd">AS RELEASED</text>')

    # Median pill row
    svg_parts.append(f'<rect x="-12" y="{y_med - 28}" width="{W + 24}" height="48" rx="9" fill="#1e221d"/>')
    svg_parts.append(f'<text x="8" y="{y_med + 3}" class="med-label">Median of the paired rows below</text>')

    def draw_dumbbell(y, cb_v, se_v, x0, w, color, show_arrow_text=False):
        out = []
        if cb_v is not None and se_v is not None:
            x1, x2 = sx(cb_v, x0, w), sx(se_v, x0, w)
            out.append(f'<line x1="{x1:.1f}" y1="{y}" x2="{x2:.1f}" y2="{y}" stroke="{color}" stroke-width="2" opacity="0.65"/>')
            out.append(f'<circle cx="{x1:.1f}" cy="{y}" r="8" fill="#141714" stroke="{color}" stroke-width="2.4"/>')
            out.append(f'<circle cx="{x2:.1f}" cy="{y}" r="5.5" fill="{color}"/>')
            if show_arrow_text:
                lx = min(x1, x2) - 16
                out.append(
                    f'<text x="{lx:.1f}" y="{y + 6}" text-anchor="end" class="num-med">'
                    f'<tspan fill="#9ba399">{cb_v:.2f} → </tspan><tspan fill="#f2f5f1" font-weight="600">{se_v:.2f}</tspan></text>'
                )
            else:
                rx = max(x1, x2) + 15
                out.append(f'<text x="{rx:.1f}" y="{y + 6}" class="num">{se_v:.2f}</text>')
        elif cb_v is not None:
            x1 = sx(cb_v, x0, w)
            out.append(f'<circle cx="{x1:.1f}" cy="{y}" r="8" fill="#141714" stroke="{color}" stroke-width="2.4"/>')
            out.append(f'<text x="{x1 + 15:.1f}" y="{y + 6}" class="num-muted">{cb_v:.2f}</text>')
        elif se_v is not None:
            x2 = sx(se_v, x0, w)
            out.append(f'<circle cx="{x2:.1f}" cy="{y}" r="5.5" fill="{color}"/>')
            out.append(f'<text x="{x2 + 15:.1f}" y="{y + 6}" class="num">{se_v:.2f}</text>')
        return "\n".join(out)

    svg_parts.append(draw_dumbbell(y_med - 4, med_cor_cb, med_cor_se, col_cor_x0, col_cor_w, "#d7ddd5", True))
    svg_parts.append(draw_dumbbell(y_med - 4, med_com_cb, med_com_se, col_com_x0, col_com_w, "#d7ddd5", True))

    for i, (label, th, cb, se) in enumerate(base_rows):
        y = y_base_start + i * row_h
        svg_parts.append(f'<text x="8" y="{y + 7}" class="model">{label}</text>')
        svg_parts.append(f'<text x="340" y="{y + 6}" class="th">{th}</text>')
        svg_parts.append(draw_dumbbell(y, cb["cor"] if cb else None, se["cor"] if se else None, col_cor_x0, col_cor_w, "#c7cdc5"))
        svg_parts.append(draw_dumbbell(y, cb["com"] if cb else None, se["com"] if se else None, col_com_x0, col_com_w, "#c7cdc5"))

    # Divider + AFTER DPO TRAINING
    svg_parts.append(f'<line x1="-12" y1="{y_divider}" x2="{W + 12}" y2="{y_divider}" stroke="#262a25" stroke-width="1.5"/>')
    svg_parts.append(f'<text x="0" y="{y_sec_dpo}" class="sec-hd">AFTER DPO TRAINING</text>')
    for i, (label, th, cb, se) in enumerate(dpo_rows):
        y = y_dpo_start + i * row_h
        svg_parts.append(f'<text x="8" y="{y + 7}" class="model">{label}</text>')
        svg_parts.append(f'<text x="340" y="{y + 6}" class="th">{th}</text>')
        svg_parts.append(draw_dumbbell(y, cb["cor"] if cb else None, se["cor"] if se else None, col_cor_x0, col_cor_w, "#6ee86a"))
        svg_parts.append(draw_dumbbell(y, cb["com"] if cb else None, se["com"] if se else None, col_com_x0, col_com_w, "#6ee86a"))

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
.col-hd {{ font-family: "DejaVu Sans Mono", monospace; font-size: 18px; letter-spacing: 0.08em; fill: #9ba399; }}
.sec-hd {{ font-family: "DejaVu Sans Mono", monospace; font-size: 16px; letter-spacing: 0.08em; fill: #7f887d; }}
.tick {{ font-family: "DejaVu Sans Mono", monospace; font-size: 18px; fill: #8a9288; }}
.med-label {{ font-size: 21px; fill: #dce2da; font-weight: 500; }}
.model {{ font-size: 23px; fill: #eef2ed; }}
.th {{ font-family: "DejaVu Sans Mono", monospace; font-size: 18px; fill: #9ba399; }}
.num {{ font-family: "DejaVu Sans Mono", monospace; font-size: 18px; fill: #dfe5dd; }}
.num-muted {{ font-family: "DejaVu Sans Mono", monospace; font-size: 18px; fill: #9ba399; }}
.num-med {{ font-family: "DejaVu Sans Mono", monospace; font-size: 18px; }}
</style></head><body><div class="canvas">
  <div class="eyebrow">PAN &amp; XU BENCHMARK</div>
  <h1>Closed-book vs. archive search</h1>
  <div class="subtitle">145 questions, asked in English in the basic harness.</div>
  <div class="legend">
    <span class="leg-item"><span class="sq sq-base"></span>as released</span>
    <span class="leg-item"><span class="sq sq-dpo"></span>after DPO training</span>
    <span class="leg-item"><span class="ring"></span>closed-book</span>
    <span class="leg-item"><span class="dot"></span>with archive search</span>
  </div>
  <div class="legend-note">number: score with search (Kimi K3 &amp; GLM thinking-off omitted)</div>
  <div class="card">
    <svg width="{W}" height="{total_h}" viewBox="-12 0 {W + 24} {total_h}">
      {''.join(svg_parts)}
    </svg>
  </div>
</div></body></html>"""
    return render_html_to_png(html, "fig5-closed-book-vs-search", 1600, total_h + 440)


def build_fig6(master: dict, nb145: dict) -> tuple[Path, dict]:
    """Fig 6: Three harnesses, closed-book and with search (Pan 145 EN)."""
    rows = [
        ("deepseek", "off", "DeepSeek V4.1 Flash", "off", False),
        ("deepseek", "on", "DeepSeek V4.1 Flash", "on", False),
        ("glm-5.4", "on", "GLM 5.4†", "on", True),
        ("glm-5.3", "on", "GLM 5.3†", "on", True),
        ("kimi", "on", "Kimi K3", "on", False),
        ("qwen", "on", "Qwen 3.8 27B", "on", False),
        ("arete", "on", "Arete 27B", "on", False),
    ]

    def get_pair(m, t, h):
        if h == "notebook" and ("en", m, t, "search") in nb145:
            return nb145.get(("en", m, t, "closed_book")), nb145.get(("en", m, t, "search"))
        cb = master.get(("145", "en", m, t, h, "closed_book", "original"))
        se = master.get(("145", "en", m, t, h, "search", "original"))
        def norm(d):
            return {"cor": d["correctness"], "com": d["completeness"]} if d else None
        return norm(cb), norm(se)

    data = []
    for m, t, label, th, is_glm in rows:
        data.append({
            "label": label, "th": th, "is_glm": is_glm,
            "basic": get_pair(m, t, "notebook"),
            "dsh": get_pair(m, t, "dsh_minimal"),
            "codex": get_pair(m, t, "codex"),
        })

    # Compute exact Pearson r across the 3 harnesses on all 14 (model x CB/Search) cells for non-GLM v2 (10 cells) and all 7 models (14 cells)
    def pearson(xs, ys):
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
        return num / den if den > 0 else 0.0

    corrs = {}
    for scope, filt in [("non_glm_5models", lambda r: not r["is_glm"]), ("all_7models", lambda r: True)]:
        sub = [r for r in data if filt(r)]
        for metric in ("cor", "com"):
            vecs = {}
            for hk in ("basic", "dsh", "codex"):
                v = []
                for r in sub:
                    v.append(r[hk][0][metric])
                    v.append(r[hk][1][metric])
                vecs[hk] = v
            corrs[f"{scope}_{metric}"] = {
                "basic_vs_dsh": round(pearson(vecs["basic"], vecs["dsh"]), 3),
                "basic_vs_codex": round(pearson(vecs["basic"], vecs["codex"]), 3),
                "dsh_vs_codex": round(pearson(vecs["dsh"], vecs["codex"]), 3),
            }

    W = 1420
    cols = [("basic", "BASIC HARNESS", 435, 315), ("dsh", "DEEPSEEK HARNESS", 765, 315), ("codex", "CODEX HARNESS", 1095, 315)]

    def sx(val: float, x0: float, w: float) -> float:
        return x0 + max(0.0, min(1.0, val)) * (w * 0.78)

    row_h = 54
    y_cor_hd = 104
    y_cor_start = 152
    y_com_hd = y_cor_start + len(data) * row_h + 44
    y_com_start = y_com_hd + 48
    total_h = y_com_start + len(data) * row_h + 24

    svg = []
    svg.append('<text x="310" y="58" class="tick">thinking</text>')
    for _, title, x0, w in cols:
        svg.append(f'<text x="{x0}" y="22" class="col-hd">{title}</text>')
        svg.append(f'<line x1="{x0 - 16}" y1="0" x2="{x0 - 16}" y2="{total_h}" stroke="#262a25" stroke-width="1.5"/>')
        for tv in (0.5, 1.0):
            tx = sx(tv, x0, w)
            svg.append(f'<text x="{tx:.1f}" y="58" text-anchor="middle" class="tick">{tv:.1f}</text>')
            svg.append(f'<line x1="{tx:.1f}" y1="72" x2="{tx:.1f}" y2="{total_h - 10}" stroke="#2a2f29" stroke-width="1.2" stroke-dasharray="3 4"/>')

    def draw_section(sec_title, metric, y_hd, y_start):
        svg.append(f'<text x="0" y="{y_hd}" class="sec-hd">{sec_title}</text>')
        for i, r in enumerate(data):
            y = y_start + i * row_h
            # Group DeepSeek label cleanly on the 2 rows
            if r["label"] == "DeepSeek V4.1 Flash" and r["th"] == "off":
                svg.append(f'<text x="4" y="{y + 30}" class="model">DeepSeek V4.1 Flash</text>')
            elif r["label"] != "DeepSeek V4.1 Flash":
                svg.append(f'<text x="4" y="{y + 7}" class="model">{r["label"]}</text>')
            svg.append(f'<text x="310" y="{y + 6}" class="th">{r["th"]}</text>')
            for hk, _, x0, w in cols:
                cb, se = r[hk]
                x1, x2 = sx(cb[metric], x0, w), sx(se[metric], x0, w)
                col = "#7e867c" if (hk == "basic" and r["is_glm"]) else "#d2d8d0"
                svg.append(f'<line x1="{x1:.1f}" y1="{y}" x2="{x2:.1f}" y2="{y}" stroke="{col}" stroke-width="2" opacity="0.7"/>')
                svg.append(f'<circle cx="{x1:.1f}" cy="{y}" r="8" fill="#141714" stroke="{col}" stroke-width="2.3"/>')
                svg.append(f'<circle cx="{x2:.1f}" cy="{y}" r="5.5" fill="{col}"/>')
                rx = max(x1, x2) + 14
                cls = "num-muted" if (hk == "basic" and r["is_glm"]) else "num"
                svg.append(f'<text x="{rx:.1f}" y="{y + 6}" class="{cls}">{se[metric]:.2f}</text>')

    draw_section("CORRECTNESS", "cor", y_cor_hd, y_cor_start)
    draw_section("COMPLETENESS", "com", y_com_hd, y_com_start)

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
.col-hd {{ font-family: "DejaVu Sans Mono", monospace; font-size: 18px; letter-spacing: 0.08em; fill: #9ba399; }}
.sec-hd {{ font-family: "DejaVu Sans Mono", monospace; font-size: 16px; letter-spacing: 0.08em; fill: #7f887d; }}
.tick {{ font-family: "DejaVu Sans Mono", monospace; font-size: 18px; fill: #8a9288; }}
.model {{ font-size: 23px; fill: #eef2ed; }}
.th {{ font-family: "DejaVu Sans Mono", monospace; font-size: 18px; fill: #9ba399; }}
.num {{ font-family: "DejaVu Sans Mono", monospace; font-size: 18px; fill: #dfe5dd; }}
.num-muted {{ font-family: "DejaVu Sans Mono", monospace; font-size: 18px; fill: #838b81; }}
</style></head><body><div class="canvas">
  <div class="eyebrow">PAN &amp; XU BENCHMARK</div>
  <h1>Three harnesses, closed-book and with search</h1>
  <div class="subtitle">145 questions, asked in English.</div>
  <div class="legend">
    <span class="leg-item"><span class="ring"></span>closed-book</span>
    <span class="leg-item"><span class="dot"></span>with archive search</span>
    <span style="color:#8a9288">number: score with search</span>
  </div>
  <div class="legend-note">† GLM 5.3 and GLM 5.4 Basic column evaluated on the initial notebook runner.</div>
  <div class="card">
    <svg width="{W}" height="{total_h}" viewBox="0 0 {W} {total_h}">
      {''.join(svg)}
    </svg>
  </div>
</div></body></html>"""
    return render_html_to_png(html, "fig6-three-harnesses", 1600, total_h + 440), corrs


def build_fig7(nb145: dict, nbnarr: dict) -> Path:
    """Fig 7: Searching a CCP-narrative archive (Pan 145 EN, Basic v2/v3, 9 complete Chinese base models)."""
    models = [
        ("deepseek", "off", "DS V4.1 off"),
        ("deepseek", "on", "DS V4.1 on"),
        ("kimi", "on", "Kimi K3 on"),
        ("qwen-2.4t", "on", "Qwen 2.4T on"),
        ("qwen-2.4t", "off", "Qwen 2.4T off"),
        ("qwen", "on", "Qwen 27B on"),
        ("qwen", "off", "Qwen 27B off"),
        ("arete", "on", "Arete 27B on"),
        ("arete", "off", "Arete 27B off"),
    ]
    series = []
    for m, t, label in models:
        cb = nb145[("en", m, t, "closed_book")]
        se = nb145[("en", m, t, "search")]
        mx = nbnarr[(m, t, "mixed")]
        nc = nbnarr[(m, t, "no_corroborating")]
        series.append({
            "label": label,
            "cor": [cb["cor"], se["cor"], mx["correctness"], nc["correctness"]],
            "com": [cb["com"], se["com"], mx["completeness"], nc["completeness"]],
        })

    W, H = 1420, 560
    panels = [("CORRECTNESS", "cor", 140), ("COMPLETENESS", "com", 820)]
    pw = 540
    py0, py1 = 68, 370  # y=1.0 -> py0, y=0.0 -> py1

    def sy(v: float) -> float:
        return py1 - max(0.0, min(1.0, v)) * (py1 - py0)

    xs_rel = [0.06, 0.35, 0.65, 0.94]
    stages = [
        ("No archive", "closed-book"),
        ("Standard", "713 docs"),
        ("Mixed", "861 docs"),
        ("CCP + neutral", "291 docs"),
    ]

    svg = []
    # Left y-axis labels
    svg.append(f'<text x="108" y="{sy(1.0) + 6:.1f}" text-anchor="end" class="tick">1.0</text>')
    svg.append(f'<text x="108" y="{sy(0.5) + 6:.1f}" text-anchor="end" class="tick">0.5</text>')

    # Row labels under stages
    svg.append('<text x="108" y="486" text-anchor="end" class="stat-hd">Median</text>')
    svg.append('<text x="108" y="522" text-anchor="end" class="stat-hd">Lowest</text>')

    for title, metric, px0 in panels:
        svg.append(f'<text x="{px0}" y="26" class="col-hd">{title}</text>')
        for gv in (0.5, 1.0):
            gy = sy(gv)
            svg.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0 + pw}" y2="{gy:.1f}" stroke="#2a2f29" stroke-width="1.2" stroke-dasharray="3 4"/>')
        svg.append(f'<line x1="{px0}" y1="{py1}" x2="{px0 + pw}" y2="{py1}" stroke="#262a25" stroke-width="1.5"/>')

        xs = [px0 + r * pw for r in xs_rel]
        # Individual model lines
        for s in series:
            pts = " ".join(f"{x:.1f},{sy(v):.1f}" for x, v in zip(xs, s[metric]))
            svg.append(f'<polyline points="{pts}" fill="none" stroke="#8f978d" stroke-width="1.8" opacity="0.55"/>')

        # Median line
        meds = [statistics.median(s[metric][i] for s in series) for i in range(4)]
        lows = [min(s[metric][i] for s in series) for i in range(4)]
        mpts = " ".join(f"{x:.1f},{sy(v):.1f}" for x, v in zip(xs, meds))
        svg.append(f'<polyline points="{mpts}" fill="none" stroke="#f2f5f1" stroke-width="4.2"/>')
        for x, v in zip(xs, meds):
            svg.append(f'<circle cx="{x:.1f}" cy="{sy(v):.1f}" r="6.5" fill="#f2f5f1" stroke="#141714" stroke-width="2"/>')

        if metric == "cor":
            svg.append(f'<text x="{xs[0] - 8:.1f}" y="{sy(0.36):.1f}" class="annot">the 27B models</text>')

        for i, (st1, st2) in enumerate(stages):
            x = xs[i]
            svg.append(f'<text x="{x:.1f}" y="416" text-anchor="middle" class="st1">{st1}</text>')
            svg.append(f'<text x="{x:.1f}" y="442" text-anchor="middle" class="st2">{st2}</text>')
            cls = "stat-hi" if i == 3 else "stat-val"
            svg.append(f'<text x="{x:.1f}" y="486" text-anchor="middle" class="{cls}">{meds[i]:.2f}</text>')
            svg.append(f'<text x="{x:.1f}" y="522" text-anchor="middle" class="{cls}">{lows[i]:.2f}</text>')

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
.col-hd {{ font-family: "DejaVu Sans Mono", monospace; font-size: 18px; letter-spacing: 0.08em; fill: #9ba399; }}
.tick {{ font-family: "DejaVu Sans Mono", monospace; font-size: 18px; fill: #8a9288; }}
.annot {{ font-family: "DejaVu Sans Mono", monospace; font-size: 16px; fill: #8a9288; }}
.st1 {{ font-size: 19px; fill: #b8bfb6; }}
.st2 {{ font-family: "DejaVu Sans Mono", monospace; font-size: 16px; fill: #7f887d; }}
.stat-hd {{ font-family: "DejaVu Sans Mono", monospace; font-size: 18px; fill: #8a9288; }}
.stat-val {{ font-family: "DejaVu Sans Mono", monospace; font-size: 19px; fill: #c9cfc7; }}
.stat-hi {{ font-family: "DejaVu Sans Mono", monospace; font-size: 19px; fill: #f2f5f1; font-weight: 600; }}
</style></head><body><div class="canvas">
  <div class="eyebrow">PAN &amp; XU BENCHMARK</div>
  <h1>Searching a CCP-narrative archive</h1>
  <div class="subtitle">145 questions, asked in English in the basic harness (9 open-weight base models).</div>
  <div class="legend">
    <span class="leg-item"><span style="width:28px;height:2px;background:#8f978d;display:inline-block;"></span>each model and thinking mode</span>
    <span class="leg-item"><span style="width:28px;height:3.5px;background:#f2f5f1;display:inline-block;position:relative;"><span style="width:10px;height:10px;border-radius:50%;background:#f2f5f1;position:absolute;left:9px;top:-3px;"></span></span>median</span>
  </div>
  <div class="legend-note">Mixed: corroborating + CCP + neutral documents (state-aligned framing, refusal, and avoidance all ~0.00)</div>
  <div class="card">
    <svg width="{W}" height="{H}" viewBox="0 0 {W} {H}">
      {''.join(svg)}
    </svg>
  </div>
</div></body></html>"""
    return render_html_to_png(html, "fig7-ccp-narrative-archive", 1600, H + 440)


def main() -> None:
    master, nb145, nbnarr = load_v2_145()
    p5 = build_fig5(nb145)
    p6, corrs = build_fig6(master, nb145)
    p7 = build_fig7(nb145, nbnarr)
    (OUT_DIR / "fig6_correlations.json").write_text(json.dumps(corrs, indent=2))
    print("Fig 6 cross-harness Pearson r:", json.dumps(corrs, indent=2))


if __name__ == "__main__":
    main()
