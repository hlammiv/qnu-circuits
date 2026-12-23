"""Paper figure 1: overview.  (a) A pair collision on the 11-mode grid,
(b) the registers and the two Trotter steps, (c) the fault-tolerant total to
t = 6 at eps = 1e-3 against N (l3cd.json, Clifford+D, measured gadgets,
maximum K).  Writes overview.pdf / .png next to this file.

  python3 analysis/paper_figs/fig_overview.py
"""
import json
import os

import numpy as np
from matplotlib.patches import FancyBboxPatch, Wedge

from paper_style import plt, OI, TREAT, GRID_MK, GRID_LS, GRAY, LIGHT, PAGE, panel, save

HERE = os.path.dirname(os.path.abspath(__file__))
LJ = json.load(open(os.path.join(HERE, "..", "l3cd", "l3cd.json")))

fig = plt.figure(figsize=(PAGE, 2.45))
gs = fig.add_gridspec(1, 3, width_ratios=[0.78, 1.9, 1.05], wspace=0.32)

# (a) pair collision on the 11-mode grid: momentum vectors, total momentum P = p + q = p' + q'
ax = fig.add_subplot(gs[0])
pm = 3
modes = [(x, y) for x in range(1, pm + 1) for y in range(-pm, pm + 1) if x * x + y * y <= pm * pm]
th = np.linspace(-np.pi / 2, np.pi / 2, 200)
ax.add_patch(Wedge((0, 0), pm, -90, 90, fc="#eef4f9", ec="none", zorder=0))
ax.plot(pm * np.cos(th), pm * np.sin(th), color=GRAY, lw=0.7, ls="--", zorder=1)
ax.scatter(*zip(*modes), s=14, color="#b9c7d3", zorder=2, linewidths=0)
p, q, pp, qp = (1, 1), (2, -1), (1, -1), (2, 1)
P = (p[0] + q[0], p[1] + q[1])
for a_, b_ in ((p, P), (q, P), (pp, P), (qp, P)):           # parallelograms to P
    ax.plot(*zip(a_, b_), color=GRAY, lw=0.5, ls=":", zorder=2)


def vec(v, col, ls="-"):
    ax.annotate("", xy=v, xytext=(0, 0), zorder=3,
                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.0, ls=ls, shrinkA=0, shrinkB=3,
                                mutation_scale=7))


vec(p, OI[0]); vec(q, OI[0]); vec(pp, OI[1]); vec(qp, OI[1])
vec(P, "black")
ax.scatter([0], [0], s=14, facecolor="white", edgecolor="black", linewidth=0.6, zorder=4)
ax.scatter(*zip(p, q), s=26, color=OI[0], zorder=5, edgecolor="white", linewidth=0.6)
ax.scatter(*zip(pp, qp), s=26, color=OI[1], zorder=5, edgecolor="white", linewidth=0.6)
ax.scatter(*P, s=30, color="black", zorder=5, edgecolor="white", linewidth=0.6)
for (x, y), s_, dx, dy, c in ((p, r"$\mathbf{p}$", -0.05, 0.3, OI[0]), (q, r"$\mathbf{q}$", 0.05, -0.65, OI[0]),
                              (pp, r"$\mathbf{p}'$", -0.05, -0.65, OI[1]), (qp, r"$\mathbf{q}'$", 0.05, 0.3, OI[1]),
                              (P, r"$\mathbf{P}$", 0.3, 0.25, "black")):
    ax.text(x + dx, y + dy, s_, fontsize=8, ha="center", color=c)
ax.text(-0.35, -3.6, r"$\mathbf{P}=\mathbf{p}+\mathbf{q}=\mathbf{p}'+\mathbf{q}'$", fontsize=7)
ax.set_xlim(-0.45, 3.6)
ax.set_ylim(-3.8, 3.5)
ax.set_aspect("equal")
ax.set_xticks([0, 1, 2, 3])
ax.set_yticks([-3, 0, 3])
ax.tick_params(length=0)
ax.grid(False)
for s_ in ax.spines.values():
    s_.set_visible(False)
ax.set_xlabel(r"$p_x$")
ax.set_ylabel(r"$p_y$", labelpad=1)
panel(ax, "a", x=0.0)

# (b) registers and Trotter steps
ax = fig.add_subplot(gs[1])
ax.set_xlim(0, 10)
ax.set_ylim(0, 6)
ax.axis("off")


def box(x, y, w, h, text, fc, fs=7, ec="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=ec, lw=0.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


ys = [4.6, 3.6, 1.6]
for k, y in enumerate(ys):
    name = [r"$\nu_1$", r"$\nu_2$", r"$\nu_N$"][k]
    ax.text(0.05, y + 0.3, name, ha="left", va="center", fontsize=7.5)
    box(0.55, y, 0.6, 0.6, r"$\alpha$", "#ffffff")
    box(1.25, y, 0.9, 0.6, r"$p_x$", "#ffffff")
    box(2.25, y, 0.9, 0.6, r"$p_y$", "#ffffff")
ax.text(1.85, 2.75, r"$\vdots$", ha="center", va="center", fontsize=9)
ax.text(1.85, 5.55, "1 + 2 + 2 qutrits", ha="center", fontsize=6.5, color=GRAY)
box(3.45, 1.6, 0.75, 3.6, r"$\mathcal{A}$", "#f2f2f2", fs=9)
ax.text(3.83, 1.25, "antisym.", ha="center", fontsize=6, color=GRAY)
ax.annotate("", xy=(4.75, 4.15), xytext=(4.3, 3.4), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="black"))
ax.annotate("", xy=(4.75, 2.25), xytext=(4.3, 3.0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="black"))
FULL, NEAR = "#cce3f0", "#f7d7c2"     # 80%-white Okabe-Ito blue / vermillion
ax.text(4.85, 5.2, "full", fontsize=7.5, color=TREAT["full"])
box(4.85, 3.85, 1.0, 0.95, r"$\mathfrak{U}_{\rm kin}$", "#ffffff", fs=7)
box(5.95, 3.85, 2.9, 0.95, "collective step", FULL, fs=7)
box(8.95, 3.85, 1.0, 0.95, r"$\mathfrak{U}_{\rm kin}$", "#ffffff", fs=7)
ax.text(5.95, 3.45, r"leak-free, $\propto N$", fontsize=6.5, color=GRAY)
ax.text(4.85, 2.85, "near-shell", fontsize=7.5, color=TREAT["near"])
box(4.85, 1.5, 1.0, 0.95, r"$\mathfrak{U}_{\rm kin}$", "#ffffff", fs=7)
box(5.95, 1.5, 2.9, 0.95, r"pair terms $P_{ij}$", NEAR, fs=7)
box(8.95, 1.5, 1.0, 0.95, r"$\mathfrak{U}_{\rm kin}$", "#ffffff", fs=7)
ax.text(5.95, 1.1, r"small leak, $\propto N^2$", fontsize=6.5, color=GRAY)
panel(ax, "b", x=0.0, y=0.93)

# (c) fault-tolerant total against N
ax = fig.add_subplot(gs[2])
for case, treat, g in (("(A) 11", "full", 11), ("(B) 11 walk", "near", 11),
                       ("(A) 20", "full", 20), ("(B) 20", "near", 20)):
    r = sorted([x for x in LJ["rows"] if x["case"] == case and x["eps"] == 1e-3], key=lambda x: x["N"])
    ax.plot([x["N"] for x in r], [x["Teq_CD_meas_Kmax"] for x in r], GRID_LS[g], marker=GRID_MK[g],
            color=TREAT[treat], ms=3,
            label=rf"$H_{{\rm {'f' if treat == 'full' else 'ns'}}}^{{{g}}}$")
ax.axvline(6, color=GRAY, lw=0.6, ls=":")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks([2, 4, 8, 16, 32])
ax.set_xticklabels(["2", "4", "8", "16", "32"])
ax.minorticks_off()
ax.set_xlabel(r"$N$")
ax.set_ylabel(r"$T$-equivalents to $t=6$", labelpad=2)
ax.legend(loc="upper left", fontsize=6)
panel(ax, "c")

save(fig, HERE, "overview")
