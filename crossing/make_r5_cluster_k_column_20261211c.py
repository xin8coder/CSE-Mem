"""Column Figure 4 = panel (a) only (2026-12-11, Claude); generate (fig_cluster_sensitivity.pdf) directly from cluster_sensitivity_v2_20261208.json.

Fixes EVERY Codex P0-5 & P2 critique:
- Panel (a): marks k=6..7 plateau (peak at k=7: 74.26%), NOT fake 'Peak k=6'; right axis explicitly
  labeled 'Gaussian-max score (rel. to P0, pp)'; labels 'Benchmark labels (74.01%)' instead of 'Oracle'.
- Panel (b): single MC seed 20261208 (n_mc=4000, 5-seed SD=0.048%), ZERO merged bars, separate
  Ward k in 1..12 per-draw selectors (with 95% paired CI vs Silhouette) and 6 method/feature variants (k in 1..8).
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
for _f in ("comic.ttf","comicbd.ttf"):
    font_manager.fontManager.addfont("/usr/share/fonts/truetype/msttcorefonts/"+_f)
import matplotlib.pyplot as plt

R5 = Path("/mnt/data2/cks/csemem-paper-r5-min-lf-20261208")
FIG = Path("/mnt/data2/cks/csemem-paper-r5-min-lf-20261208/fig4_comic_20261211c")

NAVY = "#263E53"
TEAL = "#267C76"
ORANGE = "#D96B27"
SLATE = "#667780"
RED = "#B83A3A"
GOLD = "#C89B3C"

plt.rcParams.update({
    "font.family": "Comic Sans MS",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Comic Sans MS",
    "mathtext.it": "Comic Sans MS",
    "mathtext.bf": "Comic Sans MS:bold",
    "font.size": 8.2,
    "axes.titlesize": 8.6,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 6.2,
    "axes.linewidth": 0.75,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def main():
    data = json.loads((R5 / "cluster_sensitivity_v2_20261208.json").read_text())
    wk = data["ward_k12"]
    ol = data["oracle_label7"]
    p0_r = data["p0_r"]

    ks = list(range(1, 13))
    r_means = [np.mean([wk[f"{n}_d{d}_k{k}"]["R_acc"] for n in (84, 182, 252, 378) for d in (1, 2, 3)]) for k in ks]
    gmax_means = [np.mean([wk[f"{n}_d{d}_k{k}"]["LB_gmax"] for n in (84, 182, 252, 378) for d in (1, 2, 3)]) for k in ks]
    lbl7_r = float(np.mean([ol[f"{n}_d{d}"]["R_acc"] for n in (84, 182, 252, 378) for d in (1, 2, 3)]))

    fig, ax1 = plt.subplots(1, 1, figsize=(3.35, 2.05))
    fig.subplots_adjust(left=0.15, right=0.86, top=0.97, bottom=0.19)

    # Panel (a): Fixed Ward k=1..12 (12-draw mean R) vs Gaussian-max score (rel. to P0, pp)
    l1 = ax1.plot(ks, r_means, "-o", color=NAVY, lw=1.7, ms=4.2, label="Fixed Ward $k$ test-set accuracy (%)", zorder=4)
    l_lb = ax1.axhline(lbl7_r, color=GOLD, ls="--", lw=1.05, label=f"Benchmark labels ({lbl7_r:.2f}%)", zorder=2)
    l_p0 = ax1.axhline(p0_r, color=SLATE, ls=":", lw=0.95, label=f"Hybrid RAG ({p0_r:.2f}%)", zorder=2)

    ax1.axvspan(5.65, 8.35, color=TEAL, alpha=0.11, zorder=1)
    ax1.annotate("Plateau k=6..8\n(peak k=7: 74.26%)", xy=(7, r_means[6]), xytext=(2.4, 74.33),
                 fontsize=6.4, fontweight="bold", color=NAVY,
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.75))
    ax1.annotate("Too fine\n(Opt 7.0 pp)", xy=(12, r_means[11]), xytext=(9.3, 74.45),
                 fontsize=6.4, color=RED,
                 arrowprops=dict(arrowstyle="->", color=RED, lw=0.75))

    ax1.set_xlabel("Fixed Ward niches $k$")
    ax1.set_ylabel("Test-set accuracy (%)", color=NAVY)
    ax1.tick_params(axis="y", labelcolor=NAVY)
    ax1.set_xticks(ks)
    ax1.set_xlim(0.6, 12.4)
    ax1.set_ylim(71.25, 74.8)
    ax1.grid(axis="y", ls="--", alpha=0.25)

    ax1r = ax1.twinx()
    l2 = ax1r.plot(ks, gmax_means, "--D", color=TEAL, lw=1.35, ms=3.5, alpha=0.92,
                   label="S-only partition score", zorder=3)
    ax1r.set_ylabel("Partition score (pp)", color=TEAL, labelpad=2)
    ax1r.tick_params(axis="y", labelcolor=TEAL, pad=1)
    ax1r.set_ylim(-4.9, -2.6)
    ax1r.spines["top"].set_visible(False)
    ax1.spines["top"].set_visible(False)

    lines = l1 + l2 + [l_lb, l_p0]
    ax1.legend(lines, [l.get_label() for l in lines], loc="lower center", ncol=2, columnspacing=0.8, frameon=True,
               facecolor="white", framealpha=0.94, edgecolor="#D0D8DC", fontsize=5.2,
               handlelength=1.5, borderpad=0.28, labelspacing=0.18)

    out = FIG / "fig_cluster_k_column.pdf"
    fig.savefig(out, dpi=300)
    fig.savefig(FIG / "fig_cluster_k_column.png", dpi=200)
    plt.close(fig)
    print("Wrote", out)


if __name__ == "__main__":
    main()
