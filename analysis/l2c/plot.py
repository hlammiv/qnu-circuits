"""Figure for L2c: CSY one-body entropy at N = 4 (treatment A, 11 modes),
exact vs circuit vs classical product.  Reads l2c.json; writes l2c.png / .pdf.

  python3 analysis/l2c/plot.py
"""
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "l2c.json")))
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
SC = {"eeee": "#2b6cb0", "eemumu": "#d97706", "coh": "#2f855a"}
SL = {"eeee": r"$eeee$", "eemumu": r"$ee\mu\mu$", "coh": r"$(e{+}\mu)/\sqrt{2}$ orbitals"}
DC = {"circuit 0.2": ("#9b2c2c", "o", r"circuit $\delta t=0.2$"),
      "circuit 0.1": ("#6b46c1", "s", r"circuit $\delta t=0.1$"),
      "classical 0.05": ("#2c7a7b", "^", r"classical product $\delta t=0.05$")}
NAMES = R["setup"]["states"]
E = R["exact"]
t = np.array(E["t"])
plt.rcParams.update({"font.size": 11})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))

# (a) S(t): exact lines, circuit dt = 0.2 markers
ax = axs[0]
for i, nm in enumerate(NAMES):
    ax.plot(t, [r["S"] for r in E["series"][nm]], "-", color=SC[nm], lw=1.6, label=SL[nm] + " exact")
    s = R["runs"]["circuit 0.2"]["series"]
    ax.plot([x["t"] for x in s], [x["S"][i] for x in s], "o", color=SC[nm], ms=6, mfc="white", mew=1.5)
ax.plot([], [], "o", color=MUTED, mfc="white", mew=1.5, label=r"circuit $\delta t=0.2$")
ax.axhline(math.log(4), color=MUTED, lw=0.8, ls=":")
ax.text(0.15, math.log(4) + 0.02, r"$\log N$", color=MUTED, ha="left", va="bottom")
ax.set_xlabel("t")
ax.set_ylabel(r"$S(\rho^{(1)})$")
ax.set_title(r"(a) one-body entropy, $N=4$ (A)", loc="left")
ax.legend(frameon=False, fontsize=9, loc="lower right")
style(ax)

# (b) kinetic / flavor split (exact)
ax = axs[1]
for nm in NAMES:
    ax.plot(t, [r["S_K"] for r in E["series"][nm]], "--", color=SC[nm], lw=1.4)
    ax.plot(t, [r["S_AF"] for r in E["series"][nm]], "-.", color=SC[nm], lw=1.4)
ax.plot([], [], "--", color=MUTED, label=r"kinetic $S(\rho^{(1),K})$")
ax.plot([], [], "-.", color=MUTED, label=r"flavor $S^{(1),AF}=S-S_K$")
ax.set_xlabel("t")
ax.set_ylabel("entropy (exact)")
ax.set_title("(b) kinetic and flavor parts", loc="left")
ax.legend(frameon=False, fontsize=9)
style(ax)

# (c) max_t |S - S_exact| vs dt (circuit 0.2, 0.1; classical product 0.05)
ax = axs[2]
sm = R["summary"]
seq = ["circuit 0.2", "circuit 0.1", "classical 0.05"]
dts = np.array([0.2, 0.1, 0.05])
for i, nm in enumerate(NAMES):
    ax.loglog(dts, [sm[k]["max_abs_dS"][i] for k in seq], "-o", color=SC[nm], lw=1.4, ms=6,
              label=SL[nm] + r": $S$")
    ax.loglog(dts, [sm[k]["max_abs_dS_AF"][i] for k in seq], ":s", color=SC[nm], lw=1.2, ms=5, mfc="white",
              label=SL[nm] + r": $S^{(1),AF}$")
ref = sm["circuit 0.2"]["max_abs_dS"][0]
ax.loglog(dts, ref * 1.6 * (dts / 0.2) ** 2, "--", color=MUTED, lw=1.0, label=r"$\propto\delta t^2$")
ax.set_xlabel(r"$\delta t$  (0.2, 0.1: circuit; 0.05: classical product)")
ax.set_ylabel(r"$\max_{t\leq 6}\,|S - S_{\rm exact}|$")
ax.set_title(r"(c) entropy error vs $\delta t$", loc="left")
ax.set_xticks(dts)
ax.set_xticks([], minor=True)
ax.set_xticklabels([f"{x:g}" for x in dts])
ax.legend(frameon=False, fontsize=8.5, ncol=1, loc="lower right")
style(ax)

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l2c.{ext}"), dpi=150)
