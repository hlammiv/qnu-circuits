"""Figure for M1: the assembled N = 3 circuit (11 modes, 24 qutrits) vs exact
evolution.  Reads series.csv, exact.csv, validate.json; writes m1_validation.png / .pdf.

  python3 analysis/m1/plot.py
"""
import csv
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # reference palette slots 1-3
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
# light -> dark steps of one hue per order (sequential: smaller dt = darker)
SEQ = {1: ["#9dc8f7", "#6aabf1", "#257de0", "#0f4a96"],
       2: ["#f9c3a6", "#f69a6b", "#f47230", "#a8460f"]}
FLAV = [("N_e", "e", BLUE), ("N_mu", "μ", ORANGE), ("N_tau", "τ", AQUA)]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def load(name):
    with open(os.path.join(HERE, name)) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def main():
    ser = load("series.csv")
    ex = load("exact.csv")
    js = json.load(open(os.path.join(HERE, "validate.json")))
    dts = {int(k): v for k, v in js["setup"]["dts"].items()}
    E = defaultdict(list)
    for r in ex:
        E[r["state"]].append(r)
    C = defaultdict(list)
    for r in ser:
        C[(r["scheme"], int(r["order"]), round(r["dt"], 10), r["state"])].append(r)
    for v in C.values():
        v.sort(key=lambda r: r["t"])

    fig, axs = plt.subplots(2, 3, figsize=(12.5, 7.2))
    # (a), (b): flavor populations, exact vs circuit (order 2, dt 0.1) vs mu = 0
    for ax, st, title in ((axs[0, 0], "eemu", "(a) N_α(t), initial e e μ"),
                          (axs[0, 1], "coh", "(b) N_α(t), initial (e+μ)/√2 orbitals")):
        e = E[st]
        t = [r["t"] for r in e]
        for key, lab, col in FLAV:
            ax.plot(t, [r[key] for r in e], color=col, lw=2, label=f"exact N_{lab}")
            ax.plot(t, [r[key + "_mu0"] for r in e], color=col, lw=1, ls=":", alpha=0.9)
            c = C[("circuit", 2, 0.1, st)][::4]
            ax.plot([r["t"] for r in c], [r[key] for r in c], "o", ms=4.5, mfc="white",
                    mec=col, mew=1.2)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("t  [L/2π]", fontsize=8, color=INK)
        style(ax)
    axs[0, 0].plot([], [], "o", ms=4.5, mfc="white", mec=MUTED, label="circuit, order 2, dt 0.1")
    axs[0, 0].plot([], [], ":", color=MUTED, label="exact, μ = 0")
    axs[0, 0].legend(fontsize=7, frameon=False, loc="center right")
    # (c) Loschmidt echo
    ax = axs[0, 2]
    for (st, lab), col in zip((("eee", "e e e"), ("eemu", "e e μ"), ("coh", "(e+μ)/√2")),
                              (BLUE, ORANGE, AQUA)):
        e = E[st]
        ax.plot([r["t"] for r in e], [r["echo"] for r in e], color=col, lw=2, label=f"{lab} exact")
        ax.plot([r["t"] for r in e], [r["echo_mu0"] for r in e], color=col, lw=1, ls=":")
        c = C[("circuit", 2, 0.1, st)][::4]
        ax.plot([r["t"] for r in c], [r["echo"] for r in c], "o", ms=4.5, mfc="white", mec=col, mew=1.2)
    ax.set_title("(c) Loschmidt echo |⟨ψ₀|ψ(t)⟩|²", fontsize=9, color=INK, loc="left")
    ax.set_xlabel("t", fontsize=8, color=INK)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    style(ax)
    # (d) in-space error vs t (max over the three states)
    ax = axs[1, 0]
    for order in (1, 2):
        for i, dt in enumerate(dts[order]):
            rows = defaultdict(float)
            for st in ("eee", "eemu", "coh"):
                for r in C[("circuit", order, dt, st)]:
                    rows[r["t"]] = max(rows[r["t"]], r["err_A"])
            tt = sorted(rows)
            ax.plot(tt[1:], [rows[x] for x in tt[1:]], color=SEQ[order][i], lw=1.6,
                    label=f"order {order}, dt {dt:g}")
    ax.set_yscale("log")
    ax.set_title("(d) circuit error in A, ‖P_A ψ − ψ_exact‖ (max over states)", fontsize=9,
                 color=INK, loc="left")
    ax.set_xlabel("t", fontsize=8, color=INK)
    ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="lower right")
    style(ax)
    # (e) convergence at t = T, circuit vs pairwise
    ax = axs[1, 1]
    fin = js["finals"]
    for order, col, mk in ((1, BLUE, "o"), (2, ORANGE, "s")):
        c = [f for f in fin if f["scheme"] == "circuit" and f["order"] == order]
        x = np.array([f["dt"] for f in c])
        y = np.array([max(f["err_A"]) for f in c])
        sl = np.polyfit(np.log(x), np.log(y), 1)[0]
        ax.plot(x, y, "-" + mk, color=col, lw=2, ms=5, label=f"collective circuit, order {order} (slope {sl:.2f})")
        p = [f for f in fin if f["scheme"] == "pairwise equal dt" and f["order"] == order]
        ax.plot([f["dt"] for f in p], [max(f["err"]) for f in p], "--" + mk, color=col, lw=1.2, ms=4,
                mfc="white", label=f"pairwise product, equal dt, order {order}")
        q = [f for f in fin if f["scheme"] == "pairwise equal cost" and f["order"] == order]
        ax.plot([f["dt_collective"] for f in q], [max(f["err"]) for f in q], ":" + mk, color=MUTED,
                lw=1.2, ms=4, mfc="white" if order == 1 else MUTED,
                label=f"pairwise product, equal NT cost, order {order}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("dt of the collective circuit", fontsize=8, color=INK)
    ax.set_title(f"(e) error at t = {js['setup']['T']:g} vs dt (max over states)", fontsize=9,
                 color=INK, loc="left")
    ax.legend(fontsize=6.3, frameon=False, loc="lower right")
    style(ax)
    # (f) leak out of A vs t
    ax = axs[1, 2]
    for order, col in ((1, BLUE), (2, ORANGE)):
        dt = dts[order][-2]
        rows = defaultdict(float)
        for st in ("eee", "eemu", "coh"):
            for r in C[("pairwise equal dt", order, dt, st)]:
                rows[r["t"]] = max(rows[r["t"]], r["leak_A"])
        tt = sorted(rows)[1:]
        ax.plot(tt, [rows[x] for x in tt], color=col, lw=1.6, label=f"pairwise product, order {order}, dt {dt:g}")
        rows = defaultdict(float)
        for st in ("eee", "eemu", "coh"):
            for r in C[("circuit", order, dt, st)]:
                rows[r["t"]] = max(rows[r["t"]], r["leak_A"], 1e-17)
        tt = sorted(rows)[1:]
        ax.plot(tt, [rows[x] for x in tt], color=col, lw=1, ls=(0, (1, 1.5)),
                label=f"collective circuit, order {order}, dt {dt:g}")
    ax.set_yscale("log")
    ax.set_ylim(1e-17, 1)
    ax.set_title("(f) leak out of A, ‖(1 − P_A) ψ‖ (max over states)", fontsize=9, color=INK, loc="left")
    ax.set_xlabel("t", fontsize=8, color=INK)
    ax.legend(fontsize=6.5, frameon=False, loc="center right")
    style(ax)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"m1_validation.{ext}"), dpi=160)


if __name__ == "__main__":
    main()
