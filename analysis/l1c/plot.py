"""Figure for L1c: the assembled (B) circuit against exact evolution, and its
cost per step.  Reads l1c.json; writes l1c.png / .pdf.

  python3 analysis/l1c/plot.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "l1c.json")))
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
COL = {"0.0": "#2b6cb0", "0.3": "#d97706", "1.0": "#2f855a"}
LAB = {"0.0": r"$\Delta E_{\rm tol}=0$", "0.3": r"$\Delta E_{\rm tol}=0.3$", "1.0": r"$\Delta E_{\rm tol}=1$"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


fig, axs = plt.subplots(1, 3, figsize=(14, 4.3))
runs = R["runs"]
DTS = [0.05, 0.1, 0.2]

ax = axs[0]
for dE, c in COL.items():
    ea = [runs[f"N3/{dE}/layers-cyclic/{d}"]["errA_T"] for d in DTS]
    lk = [runs[f"N3/{dE}/layers-cyclic/{d}"]["leak_max"] for d in DTS]
    ax.loglog(DTS, ea, "-o", color=c, ms=4, lw=1.6, label=LAB[dE] + r", err$_A(6)$")
    ax.loglog(DTS, lk, "--s", color=c, ms=4, lw=1.2, mfc="none", label=LAB[dE] + ", max leak")
n4 = R.get("n4run", {})
d4 = [d for d in (0.1, 0.2) if f"N4/0.3/layers-cyclic/{d}" in n4]
if d4:
    ax.loglog(d4, [n4[f"N4/0.3/layers-cyclic/{d}"]["errA_T"] for d in d4], ":^", color=INK, ms=5,
              label=r"$N=4$, 0.3, err$_A(6)$")
    ax.loglog(d4, [n4[f"N4/0.3/layers-cyclic/{d}"]["leak_max"] for d in d4], ":v", color=INK, ms=5,
              mfc="none", label=r"$N=4$, 0.3, max leak")
ax.set_xticks(DTS)
ax.set_xticklabels([str(d) for d in DTS])
ax.minorticks_off()
ax.set_xlabel(r"$\delta t$")
ax.set_title(r"(a) circuit vs exact, $t\in[0,6]$ ($N=3$ unless noted)", loc="left", fontsize=10)
ax.legend(fontsize=6.5, frameon=False, ncol=1)

ax = axs[1]
for dE, c in COL.items():
    y = runs[f"N3/{dE}/layers-cyclic/0.1"]["leak_series"]
    ax.semilogy(0.1 * (1 + np.arange(len(y))), y, color=c, lw=1.3, label=LAB[dE])
if "N4/0.3/layers-cyclic/0.1" in n4:
    y = n4["N4/0.3/layers-cyclic/0.1"]["leak_series"]
    ax.semilogy(0.1 * (1 + np.arange(len(y))), y, color=INK, lw=1.0, ls=":", label=r"$N=4$, 0.3")
ax.set_xlabel("t")
ax.set_ylabel(r"$\|(1-P_A)\psi\|$")
ax.set_title(r"(b) leak of the circuit state, $\delta t=0.1$", loc="left", fontsize=10)
ax.legend(fontsize=7, frameon=False)

ax = axs[2]
C = R.get("costs", {})
G = R.get("gk", {})
bars, vals, cols = [], [], []
for N in (3, 4):
    for dE, c in COL.items():
        k = f"N{N}/{dE}/nt"
        if k in C:
            bars.append(f"(B) N={N}\n{dE}")
            vals.append(C[k]["per_step"]["sum"])
            cols.append(c)
for ordering in ("kg", "gk"):
    k = f"N3/o2/nt/{ordering}"
    if k in G:
        bars.append(f"(A) coll.\nN=3 {ordering}")
        vals.append(G[k]["sum"])
        cols.append("#9a9a9a" if ordering == "kg" else "#5a5a5a")
x = np.arange(len(bars))
ax.bar(x, vals, color=cols, width=0.7)
for xi, v in zip(x, vals):
    ax.text(xi, v * 1.08, f"{v:.0f}", ha="center", fontsize=6.5, color=INK)
ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xticklabels(bars, fontsize=6.5)
ax.set_ylabel("NT SUM per order-2 step")
ax.set_title("(c) near-term cost per Trotter step (11 modes)", loc="left", fontsize=10)

for a in axs:
    style(a)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l1c.{ext}"), dpi=150)
print("wrote l1c.png/.pdf")
