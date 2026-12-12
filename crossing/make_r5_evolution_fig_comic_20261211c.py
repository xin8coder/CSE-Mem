"""R5 MIN-LF version (2026-12-11, Claude): evolution figure only, Comic Sans, MIN-LF numbers from paper-manifest-20261211.json.
Generate publication-quality matplotlib vector PDFs for the updated minimal-CSE paper:
1. figures/v6/fig_cluster_sensitivity.pdf
2. figures/v6/fig_evolution_r4.pdf
Reads ONLY verified archived JSON outputs (cluster_sensitivity_20261208.json & R4 results.json).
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

R4 = Path("/mnt/data2/cks/csemem-paper-r4-razor-20261207")
FIG = Path("/mnt/data2/cks/csemem-paper-r5-min-lf-20261208/fig4_comic_20261211c")

NAVY = "#263E53"
TEAL = "#267C76"
ORANGE = "#D96B27"
SLATE = "#667780"
RED = "#B83A3A"
GOLD = "#C89B3C"
LIGHT_BG = "#F7F9FA"

plt.rcParams.update({
    "font.family": "Comic Sans MS",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Comic Sans MS",
    "mathtext.it": "Comic Sans MS",
    "mathtext.bf": "Comic Sans MS:bold",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.linewidth": 0.75,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def make_evolution_r5_figure():
    # Exact verified 9-draw scaling numbers from R4 results.json and archived controls
    sizes = [84, 182, 378]
    x = np.arange(len(sizes))
    p0 = 72.384
    M = json.loads(Path("/mnt/data2/cks/csemem-paper-r5-min-lf-20261208/paper-manifest-20261211.json").read_text())
    dr = [M["ladder"][str(n)]["draws"] for n in sizes]
    min_r = [float(np.mean([d["R"] for d in ds])) for ds in dr]
    min_s = [float(np.mean([d["S"] for d in ds])) for ds in dr]
    min_lo = [min(d["R"] for d in ds) for ds in dr]
    min_hi = [max(d["R"] for d in ds) for ds in dr]
    cse_r = [74.866, 75.574, 76.166]
    d2_r  = [73.396, 75.904, 76.727]
    lib_r = [75.20, 73.37, 74.18]  # actual anchors, MATCHED_ANCHOR_20261211.json
    ev_r  = [72.360, 72.070, 71.533]
    print("MIN-LF R", min_r, "S", min_s)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.2), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.subplots_adjust(wspace=0.30, left=0.075, right=0.985, top=0.85, bottom=0.25)

    # Panel (a): Scaling across |S| in {84, 182, 378}
    ax1.fill_between(x, min_lo, min_hi, color=TEAL, alpha=0.14)
    ax1.plot(x, min_r, "-o", color=TEAL, lw=2.1, ms=5.2, label="CSE-Mem (ours)", zorder=5)
    ax1.plot(x, cse_r, "--s", color=NAVY, lw=1.35, ms=4.2, label="Multi-operator variant", zorder=4)
    ax1.plot(x, d2_r, ":^", color=ORANGE, lw=1.55, ms=4.8, label="No library anchor", zorder=4)
    ax1.plot(x, lib_r, "-.v", color=SLATE, lw=1.25, ms=4.2, label="Anchors (no evolution)", zorder=3)
    ax1.plot(x, ev_r, "--x", color=RED, lw=1.35, ms=4.8, label="EvolveMem$_{\\mathrm{UMSS}}$ (single prog.)", zorder=3)
    ax1.axhline(p0, color="#999999", ls=":", lw=0.95, label=f"Hybrid RAG ({p0:.1f}%)")

    ax1.annotate("Anchor: +2.5", xy=(0, d2_r[0]), xytext=(0.12, 71.0),
                 fontsize=6.9, color=ORANGE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.85))
    ax1.set_xticks(x)
    ax1.set_xticklabels(["84\n(12/bench)", "182\n(26/bench)", "378\n(54/bench)"])
    ax1.set_xlabel("Search-set size $|S|$ (3 seeds each)")
    ax1.set_ylabel("Test-set accuracy (%)")
    ax1.set_ylim(70.5, 82.0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", ls="--", alpha=0.25)
    ax1.set_title("(a) Scaling across search-set sizes", fontweight="bold", pad=6)
    ax1.legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.92,
               edgecolor="#D0D8DC", fontsize=6.0, ncol=2, columnspacing=0.8, borderpad=0.3, labelspacing=0.22)

    # Panel (b): Gain kept on R (dark) vs Optimism S-R (light stacked) for MIN vs EvolveMem_UMSS
    w = 0.25
    min_gain = [r - p0 for r in min_r]
    min_opt  = [s - r for s, r in zip(min_s, min_r)]
    ev_gain  = [r - p0 for r in ev_r]
    ev_opt   = [1.7, 2.6, 1.3]  # abs S-R, MATCHED_ANCHOR_20261211.json

    ax2.bar(x - w/2 - 0.02, ev_gain, width=w, color=RED, alpha=0.88, label="EvolveMem$_{\\mathrm{UMSS}}$ R gain")
    ax2.bar(x - w/2 - 0.02, ev_opt, width=w, bottom=[max(g, 0) for g in ev_gain], color=RED, alpha=0.25,
            edgecolor=RED, lw=0.6, hatch="///", label="EvolveMem$_{\\mathrm{UMSS}}$ optimism")

    ax2.bar(x + w/2 + 0.02, min_gain, width=w, color=TEAL, alpha=0.90, label="CSE-Mem R gain")
    ax2.bar(x + w/2 + 0.02, min_opt, width=w, bottom=min_gain, color=TEAL, alpha=0.24,
            edgecolor=TEAL, lw=0.6, hatch="///", label="CSE-Mem optimism")

    for i in range(3):
        ax2.text(x[i] + w/2 + 0.02, min_gain[i]/2, f"+{min_gain[i]:.1f}", ha="center", va="center",
                 fontsize=7.0, fontweight="bold", color="white")
        ax2.text(x[i] + w/2 + 0.02, min_gain[i] + min_opt[i] + 0.35, f"Opt {min_opt[i]:.1f}",
                 ha="center", va="bottom", fontsize=6.6, color=NAVY)

    ax2.axhline(0, color="#444444", lw=0.75)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["84", "182", "378"])
    ax2.set_xlabel("Search-set size $|S|$")
    ax2.set_ylabel("R gain / optimism (pp)")
    ax2.set_ylim(-1.6, 21.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", ls="--", alpha=0.25)
    ax2.set_title("(b) Retained R gain vs. optimism (Eq. 1)", fontweight="bold", pad=6)
    ax2.legend(loc="upper center", ncol=2, columnspacing=0.8, frameon=True, facecolor="white", framealpha=0.92,
               edgecolor="#D0D8DC", fontsize=6.4, borderpad=0.3, labelspacing=0.22)

    out = FIG / "fig_evolution_r5.pdf"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Wrote", out)


if __name__ == "__main__":
    make_evolution_r5_figure()
