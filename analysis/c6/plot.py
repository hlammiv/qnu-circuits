"""Figure for C6: cost of one first-order Trotter step (interaction part) vs
N on 11 modes, collective twirl vs pairwise, near-term and fault-tolerant,
plus the Trotter error and leak of both products for N = 3.  Reads
costs.json and trotter.csv; writes c6_costs.png / .pdf.

  python3 analysis/c6/plot.py
"""
import csv
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # reference palette slots 1-3
INK, MUTED = "#1f1f1f", "#6b6b6b"


def C2(N):
    return N * (N - 1) / 2


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)


def main():
    d = json.load(open(os.path.join(HERE, "costs.json")))
    L = 28
    Ns = np.arange(2, 25)
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.2))
    # (a) NT SUM per step
    ax = axs[0, 0]
    a, b = d["rows"]["11 nt"]["formula_point"]["sum"]
    pair = d["pair_nt"]["11"]["sum"]
    ax.plot(Ns, L * (a * Ns + b * C2(Ns)), color=BLUE, lw=2, label="collective twirl (leak-free)")
    ax.plot(Ns, pair * C2(Ns), color=ORANGE, lw=2, label="pairwise (leaks for N ≥ 3)")
    meas = d["rows"]["11 nt"]
    xs = [int(k) for k in meas if k.isdigit()]
    ax.plot(xs, [meas[str(x)]["step"]["sum"] for x in xs], "o", color=BLUE, ms=8, mec="white",
            mew=1.5, label="built and counted")
    be = d["rows"]["11 nt"]["breakeven_sum"]
    ax.axvline(be, color=MUTED, lw=1, ls=":")
    ax.text(be + 0.3, ax.get_ylim()[1] * 0.05, f"break-even N = {be}", color=INK, fontsize=8)
    ax.set_yscale("log")
    ax.set_title("Near term: SUM gates per Trotter step", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("neutrinos N", fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    style(ax)
    # (b) FT T count, (c) FT synthesized single-qutrit gates
    for ax, key, title in ((axs[0, 1], "T", "Fault tolerant: T gates per Trotter step"),
                           (axs[1, 0], "units_ii",
                            "Fault tolerant: synthesized 1q rotations per step\n"
                            "(single = 1, general / non-diagonal = 2; ζ9-class excluded)")):
        a, b = d["rows"]["11 ft"]["formula_point"][key]
        ax.plot(Ns, L * (a * Ns + b * C2(Ns)), color=BLUE, lw=2, label="collective twirl")
        for var, col, nm in (("G/interleaved", ORANGE, "pairwise, Givens W (C5 FT)"),
                             ("M/fit", AQUA, "pairwise, mux W + fit (C5)")):
            ax.plot(Ns, d["pair_ft"][f"11 {var}"][key] * C2(Ns), color=col, lw=2, label=nm)
        meas = d["rows"]["11 ft"]
        ax.plot(xs, [meas[str(x)]["step"][key] for x in xs], "o", color=BLUE, ms=8, mec="white",
                mew=1.5)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("neutrinos N", fontsize=9)
        ax.legend(fontsize=8, frameon=False)
        style(ax)
    # (d) Trotter error / leak, N = 3, mu = 0.3
    ax = axs[1, 1]
    rows = [r for r in csv.DictReader(open(os.path.join(HERE, "trotter.csv")))
            if float(r["mu"]) == 0.3]
    for scheme, col in (("collective", BLUE), ("pairwise", ORANGE)):
        for order, ls in (("1", "-"), ("2", "--")):
            rr = [r for r in rows if r["scheme"] == scheme and r["order"] == order]
            ax.plot([float(r["dt"]) for r in rr], [float(r["err"]) for r in rr], ls, color=col,
                    lw=2, marker="o", ms=5, label=f"{scheme}, order {order}: error")
        if scheme == "pairwise":
            for order, mk in (("1", "s"), ("2", "^")):
                rr = [r for r in rows if r["scheme"] == scheme and r["order"] == order]
                ax.plot([float(r["dt"]) for r in rr], [float(r["leak"]) for r in rr], ":",
                        color=col, lw=1.5, marker=mk, ms=5, label=f"pairwise, order {order}: leak")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("N = 3, 11 modes, μ = 0.3, t = 0.8: state error and leak\n"
                 "(collective leak ≤ 1e-14, not shown)", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("dt", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"c6_costs.{ext}"), dpi=150)


if __name__ == "__main__":
    main()
