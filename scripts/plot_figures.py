"""Generate result figures for report/PPT."""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 13,
    "figure.dpi": 150,
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Global color scheme — same color = same method across all figures
C_BM25 = "#2E7D32"       # green
C_BLOCK = "#1565C0"      # blue — Block-DNA / semantic
C_BGE = "#7B1FA2"        # purple — BGE
C_DNA_SENT = "#F57C00"   # orange — D&A sentence
C_LISTWISE = "#F57C00"   # orange — listwise (same family as D&A)
C_VERICITE = "#C62828"   # red — VeriCite (coupled)


def fig1_window_sweep():
    """Bi-directional wsweep: LBC vs TROVE — direct evidence for granularity alignment."""
    windows = [1, 2, 3, 5, 7, 10]
    trove_f1 = np.array([0.2669, 0.1732, 0.1410, 0.0914, 0.0781, 0.0552]) * 100
    lbc_f1   = np.array([0.1202, 0.1547, 0.1451, 0.1479, 0.1876, 0.1995]) * 100

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(windows, lbc_f1, "o-", color=C_BLOCK, linewidth=2.5, markersize=9,
            label="LBC（单篇长文档，gold ≈ 段落）", zorder=3)
    ax.plot(windows, trove_f1, "s-", color="#D32F2F", linewidth=2.5, markersize=9,
            label="TROVE（多文档，gold = 句子）", zorder=3)

    for w, f in zip(windows, lbc_f1):
        ax.annotate(f"{f:.1f}", (w, f), textcoords="offset points",
                    xytext=(0, -16), ha="center", fontsize=10, color=C_BLOCK)
    for w, f in zip(windows, trove_f1):
        ax.annotate(f"{f:.1f}", (w, f), textcoords="offset points",
                    xytext=(0, 11), ha="center", fontsize=10, color="#D32F2F")

    ax.set_xlabel("块窗口大小 $w$（每块包含的句子数）", fontsize=12.5)
    ax.set_ylabel("Citation F1 (%)", fontsize=12.5)
    ax.set_title("双向块窗口大小对照\n粒度对齐假说的直接对照证据", fontsize=13, weight="bold")
    ax.set_xticks(windows)
    ax.legend(fontsize=10.5, loc="upper right", bbox_to_anchor=(1.0, 0.85),
              frameon=False)
    ax.set_ylim(0, 35)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_window_sweep.pdf")
    fig.savefig(OUT / "fig1_window_sweep.png")
    plt.close(fig)
    print("  fig1_window_sweep done")


def fig2_cross_dataset():
    """Unified color per method across subplots."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))

    # --- Left: LBC + TROVE grouped bars ---
    ax = axes[0]
    methods = ["BM25", "BGE", "D&A-Sent", "Block-DNA"]
    lbc = np.array([0.1593, 0.0797, 0.1227, 0.1995]) * 100
    trove = np.array([0.3551, 0.3035, 0.2669, 0.0552]) * 100

    x = np.arange(len(methods))
    w = 0.35
    b1 = ax.bar(x - w/2, lbc, w, label="LBC (single long doc)", color="#90CAF9", edgecolor=C_BLOCK, linewidth=1.2)
    b2 = ax.bar(x + w/2, trove, w, label="TROVE (multi-doc)", color="#A5D6A7", edgecolor=C_BM25, linewidth=1.2)

    ax.bar_label(b1, fmt="%.1f%%", fontsize=9.5, padding=2)
    ax.bar_label(b2, fmt="%.1f%%", fontsize=9.5, padding=2)

    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=11)
    ax.set_ylabel("Citation F1 (%)", fontsize=12)
    ax.set_title("(a) LBC vs TROVE", fontsize=12, weight="bold")
    ax.legend(fontsize=10.5, loc="upper center", bbox_to_anchor=(0.5, 1.0),
              frameon=False, ncol=2, columnspacing=2.0, handletextpad=0.6)
    ax.set_ylim(0, 50)

    # --- Right: ASQA ---
    ax = axes[1]
    methods_asqa = ["Listwise", "Block-DNA", "BM25", "VeriCite"]
    vals_asqa = [20.3, 33.4, 35.0, 70.1]
    colors = [C_LISTWISE, C_BLOCK, C_BM25, C_VERICITE]

    bars = ax.bar(methods_asqa, vals_asqa, color=colors, edgecolor="white", linewidth=0.8)
    ax.bar_label(bars, fmt="%.1f%%", fontsize=10.5, padding=3)

    ax.axvline(2.5, color="gray", linestyle=":", linewidth=1.5, alpha=0.7)
    # 范式标签放在 y 轴顶部，避开柱顶数据标签
    ax.text(1, 88, "Decoupled", ha="center", fontsize=10.5, color="#333", style="italic")
    ax.text(3, 88, "Coupled", ha="center", fontsize=10.5, color=C_VERICITE, weight="bold", style="italic")

    ax.set_ylabel("Citation F1 (%)", fontsize=12)
    ax.set_title("(b) ASQA (ALCE scorer)", fontsize=12, weight="bold")
    ax.set_ylim(0, 95)

    fig.suptitle("Method Performance Across Datasets", fontsize=14, weight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT / "fig2_cross_dataset.pdf")
    fig.savefig(OUT / "fig2_cross_dataset.png")
    plt.close(fig)
    print("  fig2_cross_dataset done")


def fig3_paradigm_gap():
    """Clean grouped bar — no floating annotations."""
    methods = ["VeriCite\n(Coupled)", "BM25\n(Post-hoc)", "Block-DNA\n(Post-hoc)", "Listwise\n(Post-hoc)"]
    recall = [74.39, 28.66, 26.98, 15.67]
    precision = [66.22, 44.93, 43.73, 28.96]
    f1 = [70.1, 35.0, 33.4, 20.3]

    x = np.arange(len(methods))
    w = 0.22

    fig, ax = plt.subplots(figsize=(9, 5.5))
    b1 = ax.bar(x - w, recall, w, label="Recall", color="#4477AA", edgecolor="white")
    b2 = ax.bar(x, precision, w, label="Precision", color="#EE6677", edgecolor="white")
    b3 = ax.bar(x + w, f1, w, label="F1", color="#999999", edgecolor="white")

    ax.bar_label(b1, fmt="%.1f", fontsize=9, padding=2)
    ax.bar_label(b2, fmt="%.1f", fontsize=9, padding=2)
    ax.bar_label(b3, fmt="%.1f", fontsize=9, padding=2)

    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=11)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title("Coupled vs Decoupled (ASQA, ALCE scorer)", fontsize=13, weight="bold")
    ax.legend(fontsize=11, loc="upper right", frameon=False)
    ax.set_ylim(0, 88)

    # Recall gap bracket
    ax.plot([-w, -w, 1-w, 1-w], [76, 80, 80, 30], color="black", lw=1.5)
    ax.text(0.5 - w, 81.5, "Recall -46pp", ha="center", fontsize=10.5, color="black", weight="bold")

    # Paradigm boundary
    ax.axvline(0.55, color="gray", linestyle=":", linewidth=1.2, alpha=0.5)

    fig.tight_layout()
    fig.savefig(OUT / "fig3_paradigm_gap.pdf")
    fig.savefig(OUT / "fig3_paradigm_gap.png")
    plt.close(fig)
    print("  fig3_paradigm_gap done")


if __name__ == "__main__":
    print(f"Generating figures -> {OUT}")
    fig1_window_sweep()
    fig2_cross_dataset()
    fig3_paradigm_gap()
    print(f"Done. 6 files in {OUT}")
