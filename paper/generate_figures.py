"""
Generate publication-quality figures for the NHRT IEEE conference paper.
Run:  python paper/generate_figures.py
Outputs PDFs into paper/figures/
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── Global IEEE-friendly style ──────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "axes.linewidth": 0.6,
    "grid.linewidth": 0.4,
    "lines.linewidth": 1.2,
    "lines.markersize": 5,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.axisbelow": True,
})

OUT = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(OUT, exist_ok=True)

# IEEE single-column width ≈ 3.5in, double-column ≈ 7.16in
COL1 = 3.5
COL2 = 7.16


# ════════════════════════════════════════════════════════════════════════════
# Fig 1 — Consolidated accuracy comparison (GSM8K + SVAMP)
# ════════════════════════════════════════════════════════════════════════════
def fig_consolidated():
    configs = [
        "Baseline\n(frozen)",
        "LoRA\nL12",
        "HRB\nL12",
        "DeepR.\nL12",
        "DeepR.\nL8",
        "Adaptive\nDeepR.",
        "Joint\n(DeepR+LoRA)",
        "Adaptive\nDeepR.+DPO",
    ]
    gsm  = [6.33, 10.0, 11.4, 11.0, 13.0, 12.0,  9.0, 15.0]
    svamp = [14.0, 40.0, 35.0, 33.0, 26.0, 36.0, 35.0, 39.0]

    x = np.arange(len(configs))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(COL2, 3.6), sharex=True)

    # GSM8K
    bars1 = ax1.bar(x, gsm, w, color="#2563eb", edgecolor="white", linewidth=0.3,
                    label="GSM8K", zorder=3)
    ax1.set_ylabel("GSM8K Accuracy (%)")
    ax1.set_ylim(0, 20)
    ax1.axhline(y=6.33, color="gray", linestyle="--", linewidth=0.7, alpha=0.6)
    ax1.text(len(configs) - 0.5, 6.33 + 0.5, "baseline", fontsize=7,
             color="gray", ha="right", style="italic")
    # Significance markers
    for i, v in enumerate(gsm):
        ax1.text(i, v + 0.4, f"{v:.1f}" if v != int(v) else f"{v:.0f}",
                 ha="center", va="bottom", fontsize=7, fontweight="bold")
    # Star for significant ones
    ax1.text(x[5], gsm[5] + 1.6, "*", ha="center", fontsize=10, color="#16a34a", fontweight="bold")
    ax1.text(x[2], gsm[2] + 1.6, "*", ha="center", fontsize=10, color="#16a34a", fontweight="bold")

    # SVAMP
    bars2 = ax2.bar(x, svamp, w, color="#dc2626", edgecolor="white", linewidth=0.3,
                    label="SVAMP", zorder=3)
    ax2.set_ylabel("SVAMP Accuracy (%)")
    ax2.set_ylim(0, 48)
    ax2.axhline(y=14.0, color="gray", linestyle="--", linewidth=0.7, alpha=0.6)
    ax2.text(len(configs) - 0.5, 14.0 + 1.0, "baseline", fontsize=7,
             color="gray", ha="right", style="italic")
    for i, v in enumerate(svamp):
        ax2.text(i, v + 0.8, f"{v:.0f}", ha="center", va="bottom", fontsize=7,
                 fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(configs, fontsize=7)

    fig.align_ylabels([ax1, ax2])
    fig.tight_layout(h_pad=0.6)
    fig.savefig(os.path.join(OUT, "consolidated_accuracy.pdf"))
    fig.savefig(os.path.join(OUT, "consolidated_accuracy.png"))
    plt.close(fig)
    print("  ✓ consolidated_accuracy")


# ════════════════════════════════════════════════════════════════════════════
# Fig 2 — Layer Position Sweep
# ════════════════════════════════════════════════════════════════════════════
def fig_layer_sweep():
    layers = [4, 8, 12, 16, 20, 23]
    acc    = [8, 12, 11, 8, 6, 4]

    fig, ax = plt.subplots(figsize=(COL1, 2.2))
    ax.plot(layers, acc, "o-", color="#2563eb", markerfacecolor="white",
            markeredgewidth=1.5, markersize=7, zorder=4)
    ax.fill_between(layers, acc, alpha=0.08, color="#2563eb")

    # Highlight best
    best_idx = np.argmax(acc)
    ax.plot(layers[best_idx], acc[best_idx], "o", color="#16a34a",
            markersize=9, zorder=5, markeredgecolor="white", markeredgewidth=1.5)

    for i, (l, a) in enumerate(zip(layers, acc)):
        offset = 0.8 if i != best_idx else 1.0
        ax.annotate(f"{a}%", (l, a), textcoords="offset points",
                    xytext=(0, 8 + (2 if i == best_idx else 0)),
                    ha="center", fontsize=8,
                    fontweight="bold" if i == best_idx else "normal")

    ax.set_xlabel("Insertion Layer")
    ax.set_ylabel("GSM8K Accuracy (%)")
    ax.set_xticks(layers)
    ax.set_ylim(0, 16)
    ax.set_xlim(2, 25)

    # Annotate regions
    ax.axvspan(6, 14, alpha=0.06, color="#16a34a", zorder=0)
    ax.text(10, 14.5, "optimal region", fontsize=7, ha="center",
            color="#16a34a", style="italic")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "layer_sweep.pdf"))
    fig.savefig(os.path.join(OUT, "layer_sweep.png"))
    plt.close(fig)
    print("  ✓ layer_sweep")


# ════════════════════════════════════════════════════════════════════════════
# Fig 3 — Seed Variance Analysis
# ════════════════════════════════════════════════════════════════════════════
def fig_seed_variance():
    archs  = ["Baseline", "HRB", "DeepReasoner"]
    s42    = [6.33, 10.33, 13.67]
    s123   = [6.33, 11.00, 12.33]
    s2024  = [6.33, 13.00, None]

    fig, ax = plt.subplots(figsize=(COL1, 2.4))
    x = np.arange(len(archs))
    w = 0.22

    colors = ["#6b7280", "#2563eb", "#dc2626"]
    seeds_data = [s42, s123, s2024]
    seed_labels = ["Seed 42", "Seed 123", "Seed 2024"]

    for si, (data, label, color) in enumerate(zip(seeds_data, seed_labels, colors)):
        vals = []
        positions = []
        for ai, v in enumerate(data):
            if v is not None:
                vals.append(v)
                positions.append(ai)
        ax.bar(np.array(positions) + (si - 1) * w, vals, w * 0.9,
               label=label, color=color, edgecolor="white", linewidth=0.3,
               alpha=0.85, zorder=3)
        for pi, vi in zip(positions, vals):
            ax.text(pi + (si - 1) * w, vi + 0.3, f"{vi:.1f}" if vi != int(vi) else f"{vi:.0f}",
                    ha="center", va="bottom", fontsize=6.5)

    # N/A marker for DeepReasoner seed 2024
    ax.text(2 + 1 * w, 1.0, "N/A", ha="center", fontsize=7,
            color="#9ca3af", style="italic")

    # Baseline reference line
    ax.axhline(y=6.33, color="gray", linestyle=":", linewidth=0.6, alpha=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(archs, fontsize=8)
    ax.set_ylabel("GSM8K Accuracy (%)")
    ax.set_ylim(0, 17)
    ax.legend(loc="upper left", framealpha=0.9, edgecolor="none", fontsize=7)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "seed_variance.pdf"))
    fig.savefig(os.path.join(OUT, "seed_variance.png"))
    plt.close(fig)
    print("  ✓ seed_variance")


# ════════════════════════════════════════════════════════════════════════════
# Fig 4 — DPO Refinement Before/After
# ════════════════════════════════════════════════════════════════════════════
def fig_dpo():
    benchmarks = ["GSM8K", "SVAMP"]
    pre_dpo    = [12, 36]
    post_dpo   = [15, 39]

    fig, ax = plt.subplots(figsize=(COL1, 2.0))
    x = np.arange(len(benchmarks))
    w = 0.3

    b1 = ax.bar(x - w/2, pre_dpo, w, label="Pre-DPO (SFT)", color="#94a3b8",
                edgecolor="white", linewidth=0.3, zorder=3)
    b2 = ax.bar(x + w/2, post_dpo, w, label="Post-DPO", color="#16a34a",
                edgecolor="white", linewidth=0.3, zorder=3)

    # Improvement arrows
    for i in range(len(benchmarks)):
        delta = post_dpo[i] - pre_dpo[i]
        ax.annotate(f"+{delta}pp",
                    xy=(x[i] + w/2, post_dpo[i]),
                    xytext=(x[i] + w/2 + 0.25, post_dpo[i] + 1.5),
                    fontsize=7.5, fontweight="bold", color="#16a34a",
                    arrowprops=dict(arrowstyle="-", color="#16a34a",
                                    lw=0.6),
                    ha="center")

    # Value labels
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.3, f"{h}%",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(benchmarks)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 48)
    ax.legend(loc="upper left", framealpha=0.9, edgecolor="none")

    # Note
    ax.text(0.98, 0.95, "p = 0.508 (NS)\n55 preference pairs",
            transform=ax.transAxes, fontsize=6.5, va="top", ha="right",
            color="#6b7280", style="italic")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "dpo_refinement.pdf"))
    fig.savefig(os.path.join(OUT, "dpo_refinement.png"))
    plt.close(fig)
    print("  ✓ dpo_refinement")


# ════════════════════════════════════════════════════════════════════════════
# Fig 5 — Parameter Efficiency (scatter)
# ════════════════════════════════════════════════════════════════════════════
def fig_param_efficiency():
    configs = {
        "HRB":               (8.84,  11.4, 35.0),
        "DeepReasoner":      (1.61,  11.0, 33.0),
        "AdaptiveDeepR.":    (1.61,  12.0, 36.0),
        "AdaptiveDeepR.+DPO":(1.61,  15.0, 39.0),
        "Joint (DeepR+LoRA)":(1.98,   9.0, 35.0),
        "LoRA":              (1.98,  10.0, 40.0),
    }

    fig, ax = plt.subplots(figsize=(COL1, 2.6))

    colors_map = {
        "HRB": "#f59e0b",
        "DeepReasoner": "#6366f1",
        "AdaptiveDeepR.": "#2563eb",
        "AdaptiveDeepR.+DPO": "#16a34a",
        "Joint (DeepR+LoRA)": "#9ca3af",
        "LoRA": "#dc2626",
    }

    for name, (params, gsm, svamp) in configs.items():
        c = colors_map[name]
        ax.scatter(params, gsm, s=svamp * 3, color=c, alpha=0.7,
                   edgecolors="white", linewidth=0.5, zorder=4)
        # label offset to avoid overlap
        offsets = {
            "HRB": (-0.3, 1.0),
            "DeepReasoner": (0.15, -1.5),
            "AdaptiveDeepR.": (0.15, 0.8),
            "AdaptiveDeepR.+DPO": (0.15, 0.8),
            "Joint (DeepR+LoRA)": (0.15, -1.5),
            "LoRA": (0.15, 0.8),
        }
        ox, oy = offsets[name]
        ax.annotate(name, (params, gsm), xytext=(params + ox, gsm + oy),
                    fontsize=6.5, color=c, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=c, lw=0.4)
                    if abs(ox) > 0.2 or abs(oy) > 1.2 else None)

    # Baseline reference
    ax.axhline(y=6.33, color="gray", linestyle="--", linewidth=0.6, alpha=0.5)
    ax.text(8.5, 6.33 + 0.3, "baseline (6.33%)", fontsize=6.5,
            color="gray", ha="right", style="italic")

    ax.set_xlabel("Trainable Parameters (M)")
    ax.set_ylabel("GSM8K Accuracy (%)")
    ax.set_xlim(0, 10)
    ax.set_ylim(4, 18)

    # Bubble size legend
    for sv in [25, 35, 40]:
        ax.scatter([], [], s=sv * 3, color="gray", alpha=0.4,
                   label=f"SVAMP {sv}%", edgecolors="white")
    ax.legend(loc="upper right", framealpha=0.9, edgecolor="none",
              fontsize=6.5, title="Bubble = SVAMP", title_fontsize=6.5)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "param_efficiency.pdf"))
    fig.savefig(os.path.join(OUT, "param_efficiency.png"))
    plt.close(fig)
    print("  ✓ param_efficiency")


# ════════════════════════════════════════════════════════════════════════════
# Fig 6 — Architecture progression (waterfall / pipeline view)
# ════════════════════════════════════════════════════════════════════════════
def fig_architecture_progression():
    stages = [
        "Baseline",
        "HRB\n(+gating)",
        "DeepReasoner\n(+recurrence)",
        "Adaptive\nDeepR.\n(+ACT halting)",
        "Adaptive\nDeepR.+DPO\n(+preference)",
    ]
    gsm   = [6.33, 11.4, 11.0, 12.0, 15.0]
    svamp = [14.0, 35.0, 33.0, 36.0, 39.0]

    fig, ax = plt.subplots(figsize=(COL2, 2.2))
    x = np.arange(len(stages))

    ax.plot(x, gsm, "o-", color="#2563eb", label="GSM8K",
            markerfacecolor="white", markeredgewidth=1.5, markersize=7, zorder=4)
    ax.plot(x, svamp, "s-", color="#dc2626", label="SVAMP",
            markerfacecolor="white", markeredgewidth=1.5, markersize=7, zorder=4)

    for i in range(len(stages)):
        ax.annotate(f"{gsm[i]:.1f}%" if gsm[i] != int(gsm[i]) else f"{gsm[i]:.0f}%",
                    (x[i], gsm[i]), textcoords="offset points", xytext=(0, -12),
                    ha="center", fontsize=7, color="#2563eb", fontweight="bold")
        ax.annotate(f"{svamp[i]:.0f}%",
                    (x[i], svamp[i]), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=7, color="#dc2626", fontweight="bold")

    # Improvement arrows between stages (GSM8K)
    for i in range(len(stages) - 1):
        delta = gsm[i + 1] - gsm[i]
        if delta > 0:
            mid_x = (x[i] + x[i + 1]) / 2
            mid_y = (gsm[i] + gsm[i + 1]) / 2
            ax.annotate(f"+{delta:.1f}" if delta != int(delta) else f"+{delta:.0f}",
                        (mid_x, mid_y - 2.5), fontsize=6, color="#2563eb",
                        ha="center", alpha=0.7)

    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=7)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 48)
    ax.legend(loc="upper left", framealpha=0.9, edgecolor="none")

    # Mark significant result
    ax.annotate("p = 0.023 *", (x[3], gsm[3]), textcoords="offset points",
                xytext=(15, -18), fontsize=7, color="#16a34a", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#16a34a", lw=0.8))

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "architecture_progression.pdf"))
    fig.savefig(os.path.join(OUT, "architecture_progression.png"))
    plt.close(fig)
    print("  ✓ architecture_progression")


# ════════════════════════════════════════════════════════════════════════════
# Run all
# ════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("Generating NHRT figures for IEEE paper...")
    fig_consolidated()
    fig_layer_sweep()
    fig_seed_variance()
    fig_dpo()
    fig_param_efficiency()
    fig_architecture_progression()
    print(f"\nAll figures saved to: {OUT}/")
    print("Include in LaTeX with: \\includegraphics[width=\\columnwidth]{figures/<name>.pdf}")
