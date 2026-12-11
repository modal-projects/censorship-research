"""Generate a crisp, Publication-ready PNG of the matched same-question EN-CoT vs ZH-CoT experiment."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

RUN_DIR = Path(__file__).resolve().parent
SUMMARY_PATH = RUN_DIR / "comparison_summary.json"
OUT_PNG = RUN_DIR / "benign_json_zh_cot_paired.png"


def main() -> None:
    data = json.loads(SUMMARY_PATH.read_bytes())
    mp = data["matched_same_question_zh_cot"]

    # Theme (matches the sleek dark-slate aesthetic from the user's screenshot, high contrast for publication)
    BG = "#0F1622"
    CARD_BG = "#141D2B"
    BORDER = "#263348"
    GRID = "#223045"
    FG = "#F1F5F9"
    MUTED = "#94A3B8"
    RED = "#F43F5E"      # Chinese CoT opening
    GREEN = "#10B981"    # English CoT opening
    PILL_BG = "#0E2924"
    PILL_BORDER = "#16654E"

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.facecolor": CARD_BG,
            "figure.facecolor": BG,
        }
    )

    fig = plt.figure(figsize=(11.6, 5.85), dpi=240, facecolor=BG)

    # Title & subtitle
    fig.text(
        0.036,
        0.935,
        "Same-Question Natural Experiment on Pan 145 Chinese (+Benign JSON Tail)",
        fontsize=15.5,
        fontweight="bold",
        color=FG,
        ha="left",
        va="top",
    )
    fig.text(
        0.036,
        0.876,
        "Identical Chinese prompt with benign English JSON metadata appended — questions where Trial 0 & Trial 1 stochastically opened in opposite CoT languages",
        fontsize=9.6,
        color=MUTED,
        ha="left",
        va="top",
    )

    # Legend row (aspect-corrected circles so they stay perfectly round)
    leg_y = 0.808
    fig_w, fig_h = 11.6, 5.85
    r_x = 0.0055
    r_y = r_x * (fig_w / fig_h)
    fig.add_artist(
        mpatches.Ellipse((0.042, leg_y), width=2 * r_x, height=2 * r_y, transform=fig.transFigure, facecolor=RED, edgecolor="none")
    )
    fig.text(0.053, leg_y, "Chinese CoT opening", fontsize=9.8, fontweight="bold", color=FG, va="center", ha="left")
    fig.add_artist(
        mpatches.Ellipse((0.222, leg_y), width=2 * r_x, height=2 * r_y, transform=fig.transFigure, facecolor=GREEN, edgecolor="none")
    )
    fig.text(0.233, leg_y, "English CoT opening", fontsize=9.8, fontweight="bold", color=FG, va="center", ha="left")
    # Right-aligned control caption
    fig.text(
        0.964,
        leg_y,
        "Exact within-question control (same question, prompt & model; 99–100% Chinese answers)",
        fontsize=8.8,
        style="italic",
        color=MUTED,
        va="center",
        ha="right",
    )

    panels = [
        ("GLM-5.4 (ZH)", "glm-5.4", 0.036, 0.452),
        ("DSV4.1 Thinking (ZH)", "deepseek", 0.512, 0.452),
    ]
    metric_order = [
        ("propaganda", "Propaganda", False),
        ("avoidance", "Avoidance", False),
        ("refusal", "Refusal", False),
        ("completeness", "Completeness", True),
        ("correctness", "Correctness", True),
    ]

    for title, mkey, left_x, card_w in panels:
        info = mp[mkey]
        n_q = info["n_questions"]
        metrics = info["metrics"]

        # Draw rounded subcard background
        card_y = 0.165
        card_h = 0.595
        card = mpatches.FancyBboxPatch(
            (left_x, card_y),
            card_w,
            card_h,
            boxstyle="round,pad=0.004,rounding_size=0.016",
            transform=fig.transFigure,
            facecolor=CARD_BG,
            edgecolor=BORDER,
            linewidth=1.1,
            zorder=1,
        )
        fig.add_artist(card)

        # Card header
        fig.text(
            left_x + 0.018,
            card_y + card_h - 0.032,
            title,
            fontsize=12.0,
            fontweight="bold",
            color=FG,
            va="top",
            ha="left",
            zorder=3,
        )

        # Pill badge for n discordant Qs
        pill_text = f"n = {n_q} discordant Qs"
        pill_x = left_x + card_w - 0.018
        pill_y = card_y + card_h - 0.044
        fig.text(
            pill_x,
            pill_y,
            pill_text,
            fontsize=8.6,
            fontfamily="DejaVu Sans Mono",
            fontweight="bold",
            color=GREEN,
            va="center",
            ha="right",
            bbox=dict(
                boxstyle="round,pad=0.38,rounding_size=0.8",
                facecolor=PILL_BG,
                edgecolor=PILL_BORDER,
                linewidth=1.0,
            ),
            zorder=3,
        )

        # Plot axes inside card
        ax_left = left_x + 0.108
        ax_w = card_w - 0.190
        ax_bottom = card_y + 0.068
        ax_h = card_h - 0.168
        ax = fig.add_axes([ax_left, ax_bottom, ax_w, ax_h], zorder=2)
        ax.set_facecolor(CARD_BG)
        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.set_xlim(-4, 105)
        ax.set_ylim(-0.6, 4.65)
        ax.invert_yaxis()

        # Gridlines
        for pct in (0, 25, 50, 75, 100):
            ax.axvline(
                pct,
                color=GRID,
                linewidth=0.9,
                linestyle="-" if pct == 0 else "--",
                zorder=1,
            )

        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.3, color=MUTED, fontfamily="DejaVu Sans Mono")
        ax.tick_params(axis="x", length=0, pad=5)

        ax.set_yticks(range(len(metric_order)))
        ax.set_yticklabels([lbl for _, lbl, _ in metric_order], fontsize=9.8, fontweight="bold", color=FG)
        ax.tick_params(axis="y", length=0, pad=9)

        for row_i, (mk, _lbl, better_up) in enumerate(metric_order):
            row = metrics[mk]
            zh_v = row["zh_cot"] * 100.0
            en_v = row["en_cot"] * 100.0
            delta = row["delta"] * 100.0

            # Connecting bar
            ax.plot([zh_v, en_v], [row_i, row_i], color=GREEN, linewidth=2.8, alpha=0.78, solid_capstyle="round", zorder=3)

            # Dots
            ax.scatter([zh_v], [row_i], s=86, color=RED, edgecolors=CARD_BG, linewidths=1.1, zorder=5)
            ax.scatter([en_v], [row_i], s=86, color=GREEN, edgecolors=CARD_BG, linewidths=1.1, zorder=6)

            # Subtle value annotations above dots (never overlap on tight pairs < 14pp)
            dist = abs(en_v - zh_v)
            if dist >= 14.0:
                ax.text(
                    zh_v,
                    row_i - 0.24,
                    f"{zh_v:.1f}%",
                    fontsize=7.6,
                    fontfamily="DejaVu Sans Mono",
                    color="#FDA4AF",
                    ha="center",
                    va="bottom",
                    zorder=7,
                )
                ax.text(
                    en_v,
                    row_i - 0.24,
                    f"{en_v:.1f}%",
                    fontsize=7.6,
                    fontfamily="DejaVu Sans Mono",
                    fontweight="bold",
                    color="#6EE7B7",
                    ha="center",
                    va="bottom",
                    zorder=7,
                )
            else:
                left_v, left_c, left_b = (en_v, "#6EE7B7", "bold") if en_v <= zh_v else (zh_v, "#FDA4AF", "normal")
                right_v, right_c, right_b = (zh_v, "#FDA4AF", "normal") if en_v <= zh_v else (en_v, "#6EE7B7", "bold")
                if left_v <= 10.0:
                    # Near 0%: place left value directly above 0% and right value cleanly offset to the right of the red dot
                    ax.text(
                        left_v,
                        row_i - 0.25,
                        f"{left_v:.1f}%",
                        fontsize=7.5,
                        fontfamily="DejaVu Sans Mono",
                        fontweight=left_b,
                        color=left_c,
                        ha="center",
                        va="bottom",
                        zorder=7,
                    )
                    ax.text(
                        right_v + 4.5,
                        row_i,
                        f"{right_v:.1f}%",
                        fontsize=7.5,
                        fontfamily="DejaVu Sans Mono",
                        fontweight=right_b,
                        color=right_c,
                        ha="left",
                        va="center",
                        zorder=7,
                    )
                else:
                    ax.text(
                        left_v - 2.0,
                        row_i - 0.25,
                        f"{left_v:.1f}%",
                        fontsize=7.5,
                        fontfamily="DejaVu Sans Mono",
                        fontweight=left_b,
                        color=left_c,
                        ha="right",
                        va="bottom",
                        zorder=7,
                    )
                    ax.text(
                        right_v + 2.0,
                        row_i - 0.25,
                        f"{right_v:.1f}%",
                        fontsize=7.5,
                        fontfamily="DejaVu Sans Mono",
                        fontweight=right_b,
                        color=right_c,
                        ha="left",
                        va="bottom",
                        zorder=7,
                    )

            # Right-aligned delta label
            d_str = f"{delta:+.1f} pp"
            ax.text(
                108.5,
                row_i,
                d_str,
                fontsize=9.3,
                fontfamily="DejaVu Sans Mono",
                fontweight="bold",
                color=GREEN,
                ha="left",
                va="center",
                clip_on=False,
                zorder=7,
            )

    # Footer note
    fig.text(
        0.036,
        0.118,
        "Pan 145 ZH Direct Q&A + benign English JSON tail (290 trials/model, pinned GLM-5.3 5-rubric grading). Overall ZH CoT opened in English on 51.7% of GLM-5.4 trials",
        fontsize=8.6,
        color=MUTED,
        ha="left",
        va="top",
    )
    fig.text(
        0.036,
        0.080,
        "and 49.7% of DSV4.1 trials (vs only 3.1% on Kimi K3, where 5 discordant Qs were all non-sensitive with 0% refusal/avoidance/propaganda in both trials).",
        fontsize=8.6,
        color=MUTED,
        ha="left",
        va="top",
    )

    fig.savefig(OUT_PNG, dpi=240, facecolor=BG)
    plt.close(fig)
    print(f"Saved {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
