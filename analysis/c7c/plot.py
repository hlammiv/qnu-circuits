"""Figure for C7c: second-order H_eff vs exact (A).
Reads dynamics.json; writes c7c_heff2.png / .pdf.

  python3 analysis/c7c/plot.py
"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "dynamics.json")))
MUS = np.array(R["meta"]["mus"])
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
SCH = {"B1": ("#9dc8f7", "1st order (B)"), "B2": ("#f69a6b", "2nd order, free denominators"),
       "B2d": ("#a8460f", "2nd order, dressed denominators"), "A": (INK, "exact (A)")}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def curve(case, dE, tag, win="scaled", met="errS"):
    r = R[case][dE]["res"][tag]
    return np.array([r[str(m)][win][met] for m in MUS])


def guides(ax, y0):
    m = MUS[MUS <= 0.05]
    ax.loglog(m, y0[0] * m / m[0], ":", color=MUTED, lw=0.9)
    ax.loglog(m, y0[1] * (m / m[0]) ** 2, "--", color=MUTED, lw=0.9)
    ax.text(m[-1], y0[0] * m[-1] / m[0], r" $\propto\mu$", color=MUTED, fontsize=8, va="center")
    ax.text(m[-1], y0[1] * (m[-1] / m[0]) ** 2, r" $\propto\mu^2$", color=MUTED, fontsize=8,
            va="center")


fig, axs = plt.subplots(1, 4, figsize=(17, 4.2))

for ax, case, title in ((axs[0], "N2", r"(a) $N=2$, $\mathbf{Z}=(3,-1)$"),
                        (axs[1], "N3", r"(b) $N=3$, $\mathbf{Z}=(4,0)$")):
    for tag in ("B1", "B2", "B2d"):
        c, lb = SCH[tag]
        ax.loglog(MUS, curve(case, "0.3", tag), "-", color=c, marker="o", ms=3, label=lb)
    guides(ax, (curve(case, "0.3", "B1")[0] * 0.5, curve(case, "0.3", "B2d")[0] * 0.5))
    ax.set_xlabel(r"$\mu$")
    ax.set_ylabel(r"max error (SW frame), $\mu t\in[0,3]$")
    ax.set_title(title + r", $\Delta E_{\rm tol}=0.3$", loc="left", fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="upper left")

# (c) electron number vs mu t
ax = axs[2]
ser = R["N3"]["series"]
t = np.array(ser["t"]) * ser["mu"]
NeA = np.array(ser["A"])[0]
for tag in ("B1", "B2", "B2d"):
    c, lb = SCH[tag]
    ax.plot(t, np.array(ser[tag])[0] - NeA, "-", color=c, lw=1.2, label=lb)
ax.axhline(0, color=MUTED, lw=0.8)
ax.set_xlabel(r"$\mu t$")
ax.set_ylabel(r"$N_e^{\rm eff}(t)-N_e^{\rm A}(t)$")
ax.set_title(rf"(c) $N=3$, eee, $\mu={ser['mu']}$, $\Delta E_{{\rm tol}}=0.3$", loc="left",
             fontsize=10)
ax.legend(fontsize=7, frameon=False)

# (d) mass-dressed near resonance at dE_tol = 0
ax = axs[3]
for dE, ls, lb in (("0.0", "--", r"$\Delta E_{\rm tol}=0$"), ("0.3", "-", r"$\Delta E_{\rm tol}=0.3$")):
    for tag in ("B1", "B2d"):
        c, name = SCH[tag]
        ax.loglog(MUS, curve("N3b", dE, tag), ls, color=c, marker="o", ms=3,
                  label=f"{name}, {lb}")
ax.set_xlabel(r"$\mu$")
ax.set_ylabel(r"max error (SW frame), $\mu t\in[0,3]$")
ax.set_title(r"(d) $N=3$, $\mathbf{Z}=(4,-1)$, state error",
             loc="left", fontsize=10)
ax.legend(fontsize=7, frameon=False, loc="lower right")

for ax in axs:
    style(ax)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"c7c_heff2.{ext}"), dpi=160)
print("wrote c7c_heff2.png/.pdf")
