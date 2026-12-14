"""Draw the figure of the experiment from results/summary.csv and
results/guarantee.csv.

Rows:    parameter s of the decision-scaled SA,
         violation probability V(x_hat) (median and range between the 5th and
         95th percentiles over replications),
         failure frequency; the red vertical line marks the smallest N of the
         grid such that the feasibility guarantee of the decision-scaled SA
         holds for this N and for every larger N of the grid (column
         `guaranteed` of results/guarantee.csv, written by guarantee_check.py),
         cost -1^T x_hat (median and range between the 5th and 95th
         percentiles over replications).
Columns: eps = 1e-3, 1e-4, 1e-5.
Markers: hollow, in the last three rows, where the failure frequency exceeds beta.
Outputs: results/figures/norm_optimization.pdf and results/figures/norm_optimization.png
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from config import EPSILONS, BETA

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
STYLE = {"SA": ("Classical SA", "#1f77b4", "o"), "DSSA": ("Decision-scaled SA", "#ff7f0e", "s")}
REF = dict(ls="--", color="0.1", lw=1.3)          # reference lines (beta, eps)
GUAR = dict(ls="-", color="#d62728", lw=1.6)      # smallest N with the feasibility guarantee
GUAR_LABEL = "Smallest $N$ with guarantee"
FIG_SIZE = (6.5, 7.7)                             # inches

plt.rcParams.update({
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
    "font.size": 10.5, "axes.labelsize": 11, "axes.titlesize": 12,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 11.5,
    "lines.linewidth": 1.4, "lines.markersize": 3.5,
})


def first_guaranteed_N(guar, eps):
    """Smallest N of the grid of eps such that `guaranteed` equals 1 for this N and
    for every larger N of the grid (None if there is no such N)."""
    g = guar[np.isclose(guar["eps"], eps)].sort_values("N")
    ok = g["guaranteed"].to_numpy().astype(bool)
    tail = np.logical_and.accumulate(ok[::-1])[::-1]      # True where all larger N are guaranteed too
    return int(g["N"].to_numpy()[tail][0]) if tail.any() else None


def main():
    summ = pd.read_csv(os.path.join(RES, "summary.csv"))
    guar = pd.read_csv(os.path.join(RES, "guarantee.csv"))
    fig, ax = plt.subplots(4, len(EPSILONS), figsize=FIG_SIZE)
    s_max = summ.loc[summ["method"] == "DSSA", "s"].max()
    for b, eps in enumerate(EPSILONS):
        sub = summ[np.isclose(summ["eps"], eps)]
        Ns = np.sort(sub["N"].unique())
        a_s, a_v, a_f, a_c = ax[0, b], ax[1, b], ax[2, b], ax[3, b]
        for method in ["SA", "DSSA"]:
            lab, col, mk = STYLE[method]
            g = sub[sub["method"] == method].sort_values("N")
            N = g["N"].to_numpy()
            if method == "DSSA":      # the classical SA has no parameter s
                a_s.plot(N, g["s"], marker=mk, color=col)
            a_v.plot(N, g["V_q50"], marker=mk, color=col, label=lab)
            a_v.fill_between(N, g["V_q05"], g["V_q95"], color=col, alpha=0.25, lw=0)
            a_f.plot(N, g["failure_freq"], marker=mk, color=col)
            a_c.plot(N, g["cost_q50"], marker=mk, color=col)
            a_c.fill_between(N, g["cost_q05"], g["cost_q95"], color=col, alpha=0.25, lw=0)
            hollow = g[g["failure_freq"] > BETA]      # hollow markers: the failure frequency exceeds beta
            for a, y in [(a_v, "V_q50"), (a_f, "failure_freq"), (a_c, "cost_q50")]:
                a.plot(hollow["N"], hollow[y], ls="none", marker=mk, mfc="white", mec=col)
        # row 1: parameter s of the decision-scaled SA (same y-range in all columns)
        a_s.set_ylim(0.93, 1.04 * s_max)
        a_s.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.25))
        # row 2: violation probability
        a_v.axhline(eps, **REF)
        a_v.text(Ns[-1], eps * 3.0, r"$\varepsilon$", ha="right", va="bottom", color="0.1", fontsize=13)
        a_v.set_yscale("log")
        a_v.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=7))
        a_v.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        # row 3: failure frequency
        n_guar = first_guaranteed_N(guar, eps)
        if n_guar is not None:
            a_f.axvline(n_guar, zorder=1.5, **GUAR)
        a_f.axhline(BETA, **REF)
        a_f.text(Ns[-1] * 1.2, BETA + 0.025, r"$\beta$", ha="right", va="bottom", color="0.1", fontsize=13)
        a_f.set_ylim(-0.03, 1.03)
        a_f.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.25))
        # row 4: cost
        a_c.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, min_n_ticks=4))
        for a in ax[:, b]:
            a.set_xscale("log"); a.grid(alpha=0.25, lw=0.6); a.set_xlim(Ns[0] / 1.5, Ns[-1] * 1.5)
            a.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=10))
        a_s.set_title(r"$\varepsilon=10^{%d}$" % round(np.log10(eps)))
        a_c.set_xlabel("$N$")
    ax[0, 0].set_ylabel("Parameter $s$")
    ax[1, 0].set_ylabel(r"Violation prob. $V(\hat{\mathbf{x}})$")
    ax[2, 0].set_ylabel("Failure frequency")
    ax[3, 0].set_ylabel(r"Cost $-\mathbf{1}^\top\hat{\mathbf{x}}$")
    handles = [Line2D([], [], color=STYLE[m][1], marker=STYLE[m][2], lw=1.6, ms=5, label=STYLE[m][0]) for m in ["SA", "DSSA"]]
    handles.append(Line2D([], [], label=GUAR_LABEL, **GUAR))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0),
               fontsize=10.5, columnspacing=1.4, handlelength=1.8)
    fig.align_ylabels(ax[:, 0])
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=0.5, w_pad=0.2)
    out = os.path.join(RES, "figures")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "norm_optimization.pdf"))
    fig.savefig(os.path.join(out, "norm_optimization.png"), dpi=300)
    print("saved figures to", out)


if __name__ == "__main__":
    main()
