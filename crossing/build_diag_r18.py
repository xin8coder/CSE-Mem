"""Fig. 2 (diagnosis) redrawn in the style of Fig. 4; data unchanged from build_diag_r10.py."""

from collections import defaultdict
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from matplotlib import font_manager
for _f in ("comic.ttf", "comicbd.ttf"):
    font_manager.fontManager.addfont("/usr/share/fonts/truetype/msttcorefonts/" + _f)


ARCHIVE = Path("/home/cks/csemem_aec/crossing")
SIZES = (84, 182, 252, 378)
SCOPES = {f"u{n}-d{d}" for n in SIZES for d in (1, 2, 3)}
COLORS = {"ev": "#3f6396", "cse": "#267b54"}

# r11 (2026-12-11): same style as Fig. 4 (make_r5_evolution_fig_comic_20261211c.py)
NAVY, TEAL, SLATE, RED = "#263E53", "#267C76", "#667780", "#B83A3A"
plt.rcParams.update({
    "font.family": "Comic Sans MS", "mathtext.fontset": "custom",
    "mathtext.rm": "Comic Sans MS", "mathtext.it": "Comic Sans MS", "mathtext.bf": "Comic Sans MS:bold",
    "font.size": 7.6, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .75, "axes.labelsize": 7.4, "axes.titlesize": 8.0, "axes.titleweight": "bold",
    "xtick.labelsize": 6.9, "ytick.labelsize": 6.9,
    "legend.fontsize": 6.2, "legend.frameon": True, "legend.facecolor": "white",
    "legend.framealpha": .92, "legend.edgecolor": "#D0D8DC", "legend.borderpad": .3, "legend.labelspacing": .22,
})


def write_figure(fig, name):
    fig.savefig("/mnt/data2/cks/csemem-paper-r5-min-lf-20261208/fig4_comic_20261211c/" + name)
    plt.close(fig)


def gains(rows):
    points = defaultdict(list)
    for row in rows:
        tag = "u" + row["system"].rsplit("-u", 1)[1]
        if not row["system"].startswith("libonly:"):
            method = "ev" if row["kind"] == "single" else "cse"
            points[tag, method] = row
    assert set(points) == {(tag, method) for tag in SCOPES for method in COLORS}
    return points


def evolution(points):
    archive = json.loads((ARCHIVE / "fig_data_u8_20261130.json").read_bytes())["curves"]
    fig, axes = plt.subplots(1, 4, figsize=(7, 1.85), sharey=True)
    fig.subplots_adjust(left=.075, right=.987, bottom=.22, top=.69, wspace=.25)
    # Keep actual logged costs, including boundary rounds that exceed the target.
    grid = np.unique(np.r_[np.linspace(0, 16, 321),
                          [step[1] for tag in SCOPES for method in COLORS
                           for step in archive[tag][method]]])
    for ax, n in zip(axes, SIZES):
        tags = [f"u{n}-d{d}" for d in (1, 2, 3)]
        for method, color in COLORS.items():
            s = []
            for tag in tags:
                trace = archive[tag]
                a = np.array(trace[method])
                idx = np.clip(np.searchsorted(a[:, 1], grid, side="right") - 1, 0, len(a)-1)
                s.append(a[idx, 2] - trace["p0_S"])
                assert abs(s[-1][-1] - points[tag, method]["gain_S"]) < .25, tag
            m = np.mean(s, axis=0)
            ax.fill_between(grid, np.min(s, axis=0), np.max(s, axis=0), color=color, alpha=.13)
            ax.plot(grid, m, color=color, lw=1.2)
            r = np.mean([points[t, method]["gain_R"] for t in tags])
            ax.plot([16, 18.5], [m[-1], r], ls="--", color=color, lw=.85)
            ax.plot(18.5, r, "o", color=color, ms=3)
        ax.axhline(0, lw=.45, color=".65", zorder=0)
        ax.axvline(15, lw=.45, ls=":", color=".57", zorder=0)
        ax.set(xlim=(0, 19), ylim=(-3.3, 17), xticks=(0, 5, 10, 15, 18.5), yticks=(0, 5, 10, 15))
        ax.set_xticklabels(("0", "5", "10", "15", "R"))
        ax.text(.5, 1.14, f"{n} questions", transform=ax.transAxes, ha="center", fontsize=7, weight="bold")
        ax.text(.5, 1.04, f"{n//7} per benchmark, 3 draws", transform=ax.transAxes, ha="center", fontsize=5.6)
    axes[0].set_ylabel("gain over P0 (points)")
    fig.supxlabel(r"search cost ($\times |S|$ program–question evaluations)", y=.02, fontsize=6.4)
    fig.legend(handles=[Line2D([], [], color=COLORS["cse"], label="CSE-Mem"),
                        Line2D([], [], color=COLORS["ev"], label="EvolveMem"),
                        Patch(color=".6", alpha=.24, label="range over draws"),
                        Line2D([], [], color=".35", marker="o", ls="--", label="drop to R (optimism)")],
               loc="upper center", ncol=4, borderaxespad=.3)
    write_figure(fig, "fig_evolution_84_378.pdf")


def _style(ax):
    ax.grid(axis="y", ls="--", alpha=.25)
    ax.set_axisbelow(True)
    ax.axhline(0, color="#444444", lw=.6)


def diagnosis(rows, points):
    data = json.loads((ARCHIVE / "diag_u8_20261129.json").read_bytes())
    fig = plt.figure(figsize=(3.03, 3.5))
    gs = fig.add_gridspec(3, 2, height_ratios=(1, 1.12, 1), wspace=.42, hspace=1.0,
                          top=.94, bottom=.105, left=.165, right=.975)
    a, b, c, d = (fig.add_subplot(s) for s in (gs[0, 0], gs[0, 1], gs[1, :], gs[2, :]))
    # (a) one program vs one per benchmark: search set (hatched) vs held-out (solid)
    est, held = (list(data[k][f] for k in ("b_single", "b_per_bench")) for f in ("est", "held"))
    cols = (RED, NAVY)
    for i in range(2):
        a.bar(i - .16, est[i], .3, color=cols[i], alpha=.22, edgecolor=cols[i], lw=.6, hatch="///")
        a.bar(i + .16, held[i], .3, color=cols[i], alpha=.9)
    a.legend(handles=[Patch(facecolor=SLATE, alpha=.22, edgecolor=SLATE, hatch="///", label="search set"),
                      Patch(color=SLATE, label="test set")], loc="upper left", handlelength=1.1)
    a.set(xticks=(0, 1), xticklabels=("one\nfor all", "per\nbenchmark"), ylim=(-2, 9.5), ylabel="Gain over RAG (pp)")
    a.set_title("(a) Specialize", pad=3); _style(a)
    # (b) estimated vs held-out gain of the per-benchmark winner
    curve = data["c_curve"]; n = list(map(int, curve))
    b.plot(n, [curve[str(i)]["est"] for i in n], "--o", color=NAVY, alpha=.45, lw=1.1, ms=3, label="search set")
    b.plot(n, [curve[str(i)]["held"] for i in n], "-o", color=NAVY, lw=1.4, ms=3, label="test set")
    b.legend(loc="upper right", handlelength=1.6, borderaxespad=.1)
    b.set(xticks=n, xlabel="Qs per benchmark", ylim=(-3, 25), yticks=(0, 10, 20))
    b.set_title("(b) More questions", pad=3); _style(b)
    # (c) optimism vs plug-in reference
    c.plot([0, 30], [0, 30], lw=.7, ls=":", color="#999999", label="y = x")
    for kind, col, mk, label in (("single", RED, "x", "one program"), ("routed", NAVY, "s", "one per kind")):
        for lib in (False, True):
            r = [x for x in rows if x["kind"] == kind and x["system"].startswith("libonly:") == lib]
            if lib:
                c.scatter([x["X"] for x in r], [x["optim"] for x in r], s=12, marker="o", linewidths=.7,
                          facecolors="none", edgecolors=col)
            else:
                c.scatter([x["X"] for x in r], [x["optim"] for x in r], s=12 if mk == "x" else 9, marker=mk,
                          linewidths=.9, color=col, label=label)
    c.scatter([], [], s=12, marker="o", facecolors="none", edgecolors=SLATE, linewidths=.7, label="library routing")
    c.legend(loc="upper left", borderaxespad=.2)
    c.set(xlim=(0, 30), ylim=(-1.6, 21), xlabel="Eq. 2 plug-in reference (pp)", ylabel="Observed optimism (pp)")
    c.set_title("(c) Earlier runs: optimism vs. Eq. 2", pad=3); _style(c)
    # (d) where the search-set gain goes: R gain (solid) + optimism (hatched), as in Fig. 4b
    for j, (method, color) in enumerate((("ev", RED), ("cse", NAVY))):
        for i, size in enumerate(SIZES):
            r = [points[f"u{size}-d{k}", method] for k in (1, 2, 3)]
            kept, optimism = (np.mean([x[k] for x in r]) for k in ("gain_R", "optim"))
            pos = i + (.18 if j else -.18)
            d.bar(pos, kept, .33, color=color, alpha=.9)
            d.bar(pos, optimism, .33, bottom=max(kept, 0), color=color, alpha=.22, edgecolor=color, lw=.6, hatch="///")
    d.set(xticks=range(4), xticklabels=SIZES, xlabel="Search-set size |S|", ylabel="pp", ylim=(-1.4, 21))
    d.set_title("(d) Earlier runs: R gain + optimism", pad=3); _style(d)
    d.legend(handles=[Patch(color=RED, label="single program"), Patch(color=NAVY, label="multi-operator"),
                      Patch(facecolor=SLATE, alpha=.22, edgecolor=SLATE, hatch="///", label="optimism")],
             loc="upper right", ncol=3, handlelength=1.1, columnspacing=.8)
    write_figure(fig, "fig2_diag_r18.pdf")


if __name__ == "__main__":
    rows = [r for r in (json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()) if r["size"] in SIZES]
    assert len(rows) == 48 and {row["size"] for row in rows} == set(SIZES)
    points = gains(rows)
    diagnosis(rows, points)
