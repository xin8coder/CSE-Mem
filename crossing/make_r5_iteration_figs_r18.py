"""Appendix iteration figures (Fig. 4 style) from iter_20261212/iteration_curves.json (r5_iteration_curves_20261212.py)."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
for _f in ("comic.ttf", "comicbd.ttf"):
    font_manager.fontManager.addfont("/usr/share/fonts/truetype/msttcorefonts/" + _f)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

D = Path("/mnt/data2/cks/csemem-paper-r5-min-lf-20261208/iter_20261212")
J = json.loads((D / "iteration_curves.json").read_text())
NAVY, TEAL, SLATE, RED = "#263E53", "#267C76", "#667780", "#B83A3A"
plt.rcParams.update({
    "font.family": "Comic Sans MS", "mathtext.fontset": "custom", "mathtext.rm": "Comic Sans MS",
    "mathtext.it": "Comic Sans MS", "mathtext.bf": "Comic Sans MS:bold",
    "font.size": 8.5, "axes.titlesize": 9.0, "axes.titleweight": "bold", "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "legend.fontsize": 7.0, "axes.linewidth": .75,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "legend.frameon": True, "legend.facecolor": "white", "legend.framealpha": .92, "legend.edgecolor": "#D0D8DC",
    "legend.borderpad": .3, "legend.labelspacing": .22,
})
RX = 17.3          # x position of the test-set column
XT = (0, 5, 10, 15, RX)
XL = ("0", "5", "10", "15", "test")


def frame(ax):
    ax.grid(axis="y", ls="--", alpha=.25)
    ax.set_axisbelow(True)
    ax.axvspan(15.9, 18.6, color="#EEF2F4", zorder=0)
    ax.set_xlim(-0.5, 18.6)
    ax.set_xticks(XT)
    ax.set_xticklabels(XL)


# ---------------- (1) whole system, one column (3.03 in, no rescaling): search-set gain per round, test-set gain apart ----
rounds = np.arange(16)
RXc = 19.5
with plt.rc_context({"font.size": 7.6, "axes.titlesize": 7.8, "axes.labelsize": 7.4, "xtick.labelsize": 7.0,
                     "ytick.labelsize": 7.0, "legend.fontsize": 7.0}):
    fig, axes = plt.subplots(1, 3, figsize=(3.03, 2.3), sharey=True)
    fig.subplots_adjust(left=.155, right=.99, top=.8, bottom=.17, wspace=.1)
    for ax, n in zip(axes, (84, 182, 378)):
        runs = [J["runs"][f"{n}-{d}"] for d in (1, 2, 3)]
        ax.axvspan(17.2, 22.4, color="#EEF2F4", zorder=0, lw=0)
        for key, rkey, col, mk in (("ours_S", "ours_R", TEAL, "o"), ("evo_S", "evo_R", RED, "x")):
            g = np.array([np.array(r[key]) - r["S_P0"] for r in runs])
            t = np.array([r[rkey] - r["R_P0"] for r in runs])
            ax.fill_between(rounds, g.min(0), g.max(0), color=col, alpha=.13, lw=0)
            ax.plot(rounds, g.mean(0), "-", color=col, lw=1.6 if col == TEAL else 1.2)
            ax.plot(RXc + (0.8 if col == TEAL else 0), t.mean(), mk, color=col, ms=5 if mk == "o" else 5.5, mew=1.5, zorder=4)
        to = np.mean([r["ours_R"] - r["R_P0"] for r in runs])
        ta = np.mean([r["anchor_R"] - r["R_P0"] for r in runs])
        ax.plot(RXc - 0.8, ta, "v", color=SLATE, ms=5, zorder=3)
        ax.annotate(f"+{to - ta:.1f}", (RXc + 0.8, to), xytext=(0, 4.5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6.8, color=TEAL, fontweight="bold")
        ax.axhline(0, color="#444444", lw=.6)
        ax.grid(axis="y", ls="-", lw=.4, alpha=.25)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.8, 22.4)
        ax.set_xticks((0, 15, RXc))
        ax.set_xticklabels(("0", "15", "R"))
        ax.set_title(f"|S| = {n}", pad=2.5)
        ax.set_ylim(-3.2, 13.8)
        ax.set_yticks((0, 5, 10))
    axes[1].set_xlabel("Round on S  |  test set R", labelpad=1.5)
    axes[0].set_ylabel("Gain over hybrid RAG (pp)", labelpad=2)
    fig.legend(handles=[Line2D([], [], color=TEAL, lw=1.6, marker="o", ms=4, label="CSE-Mem"),
                        Line2D([], [], color=RED, lw=1.2, marker="x", ms=4.5, label="EvolveMem$_{\\mathrm{UMSS}}$"),
                        Line2D([], [], color=SLATE, lw=0, marker="v", ms=4.5, label="anchors (R)")],
               loc="upper center", ncol=3, bbox_to_anchor=(.55, 1.01), columnspacing=1.0, handlelength=1.6,
               borderpad=.25, labelspacing=.15)
    fig.savefig(D / "fig_iter_overall_col_r18.pdf")
    plt.close(fig)

# ---------------- (2) per niche at |S| = 378, three seeds ----------------------------------------
ORDER = ("2Wiki+MuSiQue", "LongMemEval", "PersonaMem", "BEAM", "LoCoMo", "HaluMem")
TITLE = {"2Wiki+MuSiQue": "Documents (2Wiki, MuSiQue)"}
LS = ("-", "--", ":")
NAMES = {"amem": "A-Mem", "react_search": "ReAct", "rag_hybrid": "Hybrid RAG", "rag_dense": "Dense RAG",
         "hyde": "HyDE", "hop_enum": "Bridge", "lme_recipe": "LME recipe", "readagent": "ReadAgent",
         "memgpt": "MemGPT", "recent_ctx": "Recent ctx", "rag_bm25_turn": "Lexical RAG"}
rows = {}
for k, v in J["niches378"].items():
    d = int(k.split(":")[0])
    rows.setdefault(v["source"], {})[d] = v
assert sorted(rows) == sorted(ORDER), sorted(rows)
fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.3))
fig.subplots_adjust(left=.075, right=.99, top=.83, bottom=.1, wspace=.24, hspace=.62)
for ax, src in zip(axes.flat, ORDER):
    seeds = rows[src]
    lo, hi = 100, 0
    allc = []
    for d in (1, 2, 3):
        v = seeds[d]
        cand = [(r, y) for r, y in enumerate(v["q_cand"]) if y is not None]
        allc.extend(cand)
        ax.step(rounds, v["q_best"], where="post", color=TEAL, ls=LS[d - 1], lw=1.5)
        ax.plot(RX - .55 + .55 * (d - 1), v["R_final"], "o", color=TEAL, ms=4.6, mfc=TEAL if v["changed"] else "white", mew=1.2)
        if v["changed"]:
            ax.plot(RX - .55 + .55 * (d - 1), v["R_anchor"], "v", color=SLATE, ms=4.2, alpha=.9)
        lo = min(lo, min(v["q_best"]), v["R_final"], v["R_anchor"], v["R_P0"])
        hi = max(hi, max(v["q_best"]), v["R_final"], v["R_anchor"], v["R_P0"])
    rp0 = seeds[1]["R_P0"]
    ax.plot([16.1, 18.4], [rp0, rp0], ":", color="#999999", lw=1.0)
    frame(ax)
    floor = lo - 3
    ax.set_ylim(floor, hi + 3)
    inside = [(r, y) for r, y in allc if y >= floor]
    below = [(r, y) for r, y in allc if y < floor]
    ax.scatter([r for r, _ in inside], [y for _, y in inside], s=6, color=TEAL, alpha=.22, lw=0)
    for r, y in below:
        ax.plot(r, floor, marker="v", color=TEAL, alpha=.55, ms=3.2, clip_on=False, zorder=5)
    print("BELOW", src, len(below), len(allc), round(min(y for _, y in allc), 2))
    anchors = ", ".join(NAMES.get(seeds[d]["anchor"], seeds[d]["anchor"]) for d in (1, 2, 3))
    ax.set_title(TITLE.get(src, src), pad=13)
    ax.text(.5, 1.03, "anchors: " + anchors, transform=ax.transAxes, ha="center", va="bottom", fontsize=6.4, color=SLATE)
for ax in axes[1]:
    ax.set_xlabel("Round")
for ax in axes[:, 0]:
    ax.set_ylabel("Niche accuracy (%)")
fig.legend(handles=[Line2D([], [], color=TEAL, lw=1.5, ls=LS[0], label="seed 1"),
                    Line2D([], [], color=TEAL, lw=1.5, ls=LS[1], label="seed 2"),
                    Line2D([], [], color=TEAL, lw=1.5, ls=LS[2], label="seed 3"),
                    Line2D([], [], color=TEAL, lw=0, marker="o", ms=4, alpha=.35, label="candidate (S)"),
                    Line2D([], [], color=TEAL, lw=0, marker="v", ms=3.5, alpha=.6, label="candidate below axis"),
                    Line2D([], [], color=TEAL, lw=0, marker="o", ms=5, label="elite (test; hollow = anchor kept)"),
                    Line2D([], [], color=SLATE, lw=0, marker="v", ms=5, label="replaced anchor (test)"),
                    Line2D([], [], color="#999999", ls=":", label="hybrid RAG (test)")],
           loc="upper center", ncol=4, bbox_to_anchor=(.52, 1.0), columnspacing=.8, handlelength=1.6, fontsize=6.3)
fig.savefig(D / "fig_iter_niches_r18.pdf")
plt.close(fig)
print("FIGS_OK")
