#!/usr/bin/env python3
"""Figure for C7a: (Z, class) model-space census vs dE_tol, from the CSVs
written by census.py.  Curves are exact step functions built from the plateau
tables (the structure only changes at the in-block energy gaps); the sliding
window comparison comes from the scan CSVs.

    python3 analysis/c7a/plot_census.py
"""
from __future__ import annotations

import csv
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
COLORS = {11: "#257de0", 28: "#f47230", 35: "#00b894"}   # validated categorical order
XMIN, XMAX = 3e-3, 4.0
RECOMMENDED = [0.3, 1.0]


def _read(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def _f(x):
    return math.inf if x == "inf" else float(x)


def steps(prow, key):
    """x, y for a post-step plot over [XMIN, XMAX]."""
    xs, ys = [], []
    for p in prow:
        lo, hi = _f(p["lo"]), _f(p["hi"])
        lo = max(lo, XMIN)
        hi = min(hi, XMAX)
        if hi <= XMIN or lo >= XMAX:
            continue
        xs += [lo, hi]
        ys += [_f(p[key])] * 2
    return xs, ys


def plot(grids=(11, 28, 35)):
    grids = [M for M in grids if os.path.exists(os.path.join(HERE, f"plateaus_{M}.csv"))]
    pl = {M: _read(os.path.join(HERE, f"plateaus_{M}.csv")) for M in grids}
    sc = {M: _read(os.path.join(HERE, f"census_{M}.csv")) for M in grids}

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#666666",
                         "xtick.color": "#444444", "ytick.color": "#444444"})
    fig, axs = plt.subplots(2, 2, figsize=(9.0, 6.6), sharex=True)
    panels = [
        (axs[0, 0], "(a) number of (Z, class) blocks", [("n_classes", "-")]),
        (axs[0, 1], "(b) class size (ordered pair states)",
         [("mean_size", "-"), ("max_size", "--")]),
        (axs[1, 0], "(c) momentum-changing partners per state", [("partners_avg", "-")]),
        (axs[1, 1], r"(d) distinct class $\lambda$ values (fused at $10^{-9}$)",
         [("n_lambda", "-"), ("n_lambda_nf", "--")]),
    ]
    for ax, title, keys in panels:
        for M in grids:
            for key, ls in keys:
                x, y = steps(pl[M], key)
                ax.plot(x, y, ls, color=COLORS[M], lw=1.8,
                        label=f"{M} modes" if ls == "-" else None)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=10, loc="left", color="#191919")
        ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
        for xr in RECOMMENDED:
            ax.axvline(xr, color="#999999", lw=0.8, ls=":")
        ax.set_xlim(XMIN, XMAX)
    # sliding-window comparison in (c)
    axc = axs[1, 0]
    for M in grids:
        xs = [_f(r["dE_tol"]) for r in sc[M]]
        ys = [_f(r["window_partners_avg"]) for r in sc[M]]
        pts = [(x, y) for x, y in zip(xs, ys) if XMIN <= x <= XMAX]
        axc.plot([p[0] for p in pts], [p[1] for p in pts], ":", color=COLORS[M], lw=1.2)
    # style keys (black) for the line styles used
    from matplotlib.lines import Line2D
    axs[0, 1].legend(handles=[Line2D([], [], color="#444444", ls="-", label="mean"),
                              Line2D([], [], color="#444444", ls="--", label="max")],
                     frameon=False, fontsize=9, loc="upper left")
    axc.legend(handles=[Line2D([], [], color="#444444", ls="-", label="gap-based classes"),
                        Line2D([], [], color="#444444", ls=":", label="sliding window (old)")],
               frameon=False, fontsize=9, loc="upper left")
    axs[1, 1].legend(handles=[Line2D([], [], color="#444444", ls="-", label="all classes"),
                              Line2D([], [], color="#444444", ls="--",
                                     label="non-forward classes")],
                     frameon=False, fontsize=8.5, loc="lower right", handlelength=1.6,
                     bbox_to_anchor=(1.03, -0.02))
    axs[0, 0].legend(frameon=False, fontsize=9, loc="upper right")
    for ax in axs[1]:
        ax.set_xlabel(r"$\Delta E_{\rm tol}$  [units of $2\pi/L$]")
    axs[0, 0].text(XMIN * 1.15, 0.03, r"left edge = exact shell ($\Delta E_{\rm tol}=0$)"
                   "\nright edge = bare $H_{\\nu\\nu}$", transform=axs[0, 0].get_xaxis_transform(),
                   fontsize=8, color="#666666", va="bottom")
    for ax in axs[0]:
        ax.text(0.3, 1.0, "0.3", transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=8, color="#666666")
        ax.text(1.0, 1.0, "1", transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=8, color="#666666")
    from matplotlib.ticker import FixedLocator, ScalarFormatter, NullFormatter
    for ax, ticks in [(axs[0, 0], [30, 100, 300, 600]), (axs[0, 1], [2, 5, 10, 20, 30]),
                      (axs[1, 0], [0.2, 0.5, 1, 2, 5, 10]), (axs[1, 1], [2, 5, 10, 20, 50, 100])]:
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
    fig.tight_layout(h_pad=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"c7a_census.{ext}"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    plot()
