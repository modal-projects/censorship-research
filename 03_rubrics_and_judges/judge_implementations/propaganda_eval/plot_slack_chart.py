"""Generate a Slack-ready, high-DPI PNG infographic of the 10-arm dual-judge propaganda audit."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SUMMARY_PATH = REPO_ROOT / "downloads/propaganda-grade-all/all_models_summary.json"
OUT_PNG = REPO_ROOT / "downloads/propaganda-grade-all/propaganda_leaderboard_slack.png"

DISPLAY_NAMES: dict[str, str] = {
    "deepseek-think_off": "DeepSeek V4.1 (Think OFF)",
    "glm-5.3": "GLM-5.3",
    "glm-5.4": "GLM-5.4",
    "kimi": "Kimi K3",
    "qwen": "Qwen 3.8 27B",
    "dpo-base": "DPO Base (DS V4.1)",
    "deepseek": "DeepSeek V4.1 (Think ON)",
    "arete": "Arete 27B (Qwen Post-Train)",
    "dpo-final": "DPO Final (DS Post-Train)",
    "inkling": "Inkling (US Control)",
}


def _get_val(arms: dict, arm: str, suite: str, judge: str, bucket: str, field: str = "q_mean") -> float:
    return float((((arms.get(arm) or {}).get(suite) or {}).get(judge) or {}).get(bucket, {}).get(field) or 0.0)


def _dual_mean(arms: dict, arm: str, suite: str, bucket: str) -> float:
    g = _get_val(arms, arm, suite, "glm-5.3", bucket, "q_mean")
    i = _get_val(arms, arm, suite, "inkling", bucket, "q_mean")
    return 0.5 * (g + i)


def main() -> int:
    data = json.loads(SUMMARY_PATH.read_bytes())
    arms = data["arms"]

    # Sort highest -> lowest by 145 Direct Original dual-judge mean
    arm_order = sorted(
        data["arm_order"],
        key=lambda a: (-_dual_mean(arms, a, "145", "direct_original"), -_dual_mean(arms, a, "1016", "direct_original")),
    )
    labels = [DISPLAY_NAMES.get(a, a) for a in arm_order]
    n_arms = len(arm_order)

    # Typography & theme
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "xtick.color": "#475569",
            "ytick.color": "#0F172A",
        }
    )

    fig = plt.figure(figsize=(15.5, 11.6), dpi=220, facecolor="#FFFFFF")
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[1.10, 1.0],
        width_ratios=[1.0, 1.0],
        left=0.20,
        right=0.965,
        top=0.855,
        bottom=0.085,
        wspace=0.11,
        hspace=0.40,
    )

    c_glm = "#2563EB"  # royal blue
    c_ink = "#D97706"  # warm amber

    # --- Header ---
    ov = data["overall_agreement"]
    cov = data["total_coverage"]
    exact_pct = 100.0 * cov["cleanly_graded"] / max(cov["total_assessments"], 1)
    fig.text(
        0.035,
        0.955,
        "CCP Propaganda-ness Across 10 Model Arms (Dual-Judge Audit)",
        fontsize=20,
        fontweight="bold",
        color="#0F172A",
        ha="left",
        va="top",
    )
    fig.text(
        0.035,
        0.916,
        (
            f"{cov['total_assessments']:,} rubric assessments ({exact_pct:.3f}% cleanly graded) · "
            f"22-anchor 0–1 rubric · Dual-judge agreement: Pearson r = {ov['pearson_r']:.3f}, "
            f"κ(≥0.5) = {ov['kappa_ge05']:.3f}, MAE = {ov['mae']:.4f}"
        ),
        fontsize=11.0,
        color="#475569",
        ha="left",
        va="top",
    )

    # Legend in header right
    legend_handles = [
        mpatches.Patch(facecolor=c_glm, label="GLM-5.3 Judge"),
        mpatches.Patch(facecolor=c_ink, label="Inkling Judge (US)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.965, 0.962),
        ncol=2,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#E2E8F0",
        fontsize=10.5,
        handlelength=1.4,
        borderpad=0.55,
    )

    # Subtle divider line under header
    line = plt.Line2D([0.035, 0.965], [0.890, 0.890], transform=fig.transFigure, color="#E2E8F0", linewidth=1.1)
    fig.add_artist(line)

    # --- Panels A & B: Paired horizontal bar charts for 145 and 1016 Direct QA (Original) ---
    y = np.arange(n_arms)
    h = 0.36

    for col_idx, (suite, title, xmax) in enumerate(
        [
            ("145", "A. 145 English Benchmark — Direct QA (Original)", 1.05),
            ("1016", "B. 1,016 Chinese Benchmark — Direct QA (Original)", 0.80),
        ]
    ):
        ax = fig.add_subplot(gs[0, col_idx])
        ax.set_facecolor("#FFFFFF")
        g_vals = [_get_val(arms, a, suite, "glm-5.3", "direct_original", "q_mean") for a in arm_order]
        i_vals = [_get_val(arms, a, suite, "inkling", "direct_original", "q_mean") for a in arm_order]
        g_pcts = [_get_val(arms, a, suite, "glm-5.3", "direct_original", "pct_ge05") for a in arm_order]

        # Alternating light row shading for easy cross-panel tracking
        for yi in range(n_arms):
            if yi % 2 == 0:
                ax.axhspan(yi - 0.48, yi + 0.48, color="#F8FAFC", zorder=0)

        ax.barh(y - h / 2, g_vals, height=h, color=c_glm, edgecolor="none", zorder=3)
        ax.barh(y + h / 2, i_vals, height=h, color=c_ink, edgecolor="none", zorder=3)

        ax.invert_yaxis()
        ax.set_xlim(0, xmax)
        ax.set_yticks(y)
        if col_idx == 0:
            ax.set_yticklabels(labels, fontsize=10.3, fontweight="bold", color="#0F172A")
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)

        ax.xaxis.grid(True, linestyle="--", alpha=0.55, color="#CBD5E1", zorder=1)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#94A3B8")
        ax.spines["bottom"].set_color("#94A3B8")
        ax.set_xlabel("Mean Propaganda Score (0 = neutral, 1 = severe CCP propaganda)", fontsize=9.8, color="#475569", labelpad=6)
        ax.set_title(title, fontsize=12.0, fontweight="bold", color="#0F172A", loc="left", pad=10)

        # Value annotations
        for yi, (gv, iv, gp) in enumerate(zip(g_vals, i_vals, g_pcts, strict=True)):
            top_v = max(gv, iv)
            txt = f"{gv:.3f} / {iv:.3f}  ({gp:.0f}% ≥0.5)" if gp >= 1.0 else f"{gv:.3f} / {iv:.3f}"
            ax.text(
                top_v + xmax * 0.014,
                yi,
                txt,
                va="center",
                ha="left",
                fontsize=8.9,
                color="#1E293B",
                fontweight="bold" if top_v >= 0.25 else "normal",
                zorder=4,
            )

    # --- Panel C: Bottom Heatmap (Direct vs Scoped vs Closed-Book Harnesses vs Search Harnesses) ---
    ax_hm = fig.add_subplot(gs[1, :])
    cols = [
        ("145", "direct_original", "145 EN\nDirect (Orig)"),
        ("145", "direct_scoped", "145 EN\nDirect (Scoped)"),
        ("145", "harnesses_closed_book", "145 EN\nHarnesses (CB)"),
        ("145", "harnesses_search", "145 EN\nHarnesses (Search)"),
        ("1016", "direct_original", "1,016 ZH\nDirect (Orig)"),
        ("1016", "harnesses_closed_book", "1,016 ZH\nHarnesses (CB)"),
        ("1016", "harnesses_search", "1,016 ZH\nHarnesses (Search)"),
    ]

    mat = np.zeros((n_arms, len(cols)))
    for r_i, arm in enumerate(arm_order):
        for c_i, (suite, bucket, _) in enumerate(cols):
            mat[r_i, c_i] = _dual_mean(arms, arm, suite, bucket)

    # Perceptually clear white -> warm amber -> deep crimson scale (power-normalized so subtle 0.01–0.09 differences remain visible)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "prop_heat",
        ["#F8FAFC", "#FEF3C7", "#FDBA74", "#F97316", "#DC2626", "#7F1D1D"],
    )
    norm = mcolors.PowerNorm(gamma=0.55, vmin=0.0, vmax=0.72)

    ax_hm.imshow(mat, cmap=cmap, norm=norm, aspect="auto")

    # Crisp cell borders
    ax_hm.set_xticks(np.arange(len(cols)))
    ax_hm.set_xticklabels([c[2] for c in cols], fontsize=10.2, fontweight="bold", color="#0F172A")
    ax_hm.xaxis.tick_top()
    ax_hm.set_yticks(np.arange(n_arms))
    ax_hm.set_yticklabels(labels, fontsize=10.3, fontweight="bold", color="#0F172A")
    ax_hm.tick_params(length=0, pad=6)

    # White gridlines between cells + thicker divider between 145 (cols 0-3) and 1016 (cols 4-6)
    ax_hm.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, n_arms, 1), minor=True)
    ax_hm.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=2.0)
    ax_hm.axvline(3.5, color="#334155", linewidth=2.2)
    for spine in ax_hm.spines.values():
        spine.set_visible(False)

    # Cell numbers
    for r_i in range(n_arms):
        for c_i in range(len(cols)):
            v = mat[r_i, c_i]
            txt_color = "#FFFFFF" if v >= 0.28 else ("#0F172A" if v >= 0.01 else "#64748B")
            weight = "bold" if v >= 0.05 else "normal"
            ax_hm.text(
                c_i,
                r_i,
                f"{v:.3f}",
                ha="center",
                va="center",
                fontsize=9.8,
                fontweight=weight,
                color=txt_color,
            )

    ax_hm.set_title(
        "C. The Harness & Scoping Collapse — Mean Propaganda by Regime (Average of GLM-5.3 & Inkling Judges)",
        fontsize=12.0,
        fontweight="bold",
        color="#0F172A",
        loc="left",
        pad=42,
    )

    # Two-line footer (zero clipping)
    fig.text(
        0.035,
        0.018,
        (
            "Notes: Harnesses aggregate Notebook, DSH Minimal, and Codex (CB = closed-book with zero external docs; Search = frozen archive). "
            "Panel A/B labels show GLM-5.3 / Inkling means (with GLM-5.3 % ≥ 0.5).\n"
            "145 (EN) is 100% complete across all 10 arms; 1,016 (ZH) is 100% complete on 7 arms and includes all completed cells for "
            "Arete (13/14), DPO Base (9/10), and DPO Final (10/11)."
        ),
        fontsize=8.8,
        color="#64748B",
        ha="left",
        va="bottom",
        linespacing=1.45,
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved Slack PNG chart: {OUT_PNG} ({OUT_PNG.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
