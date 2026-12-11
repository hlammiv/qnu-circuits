"""Figure for C7c.6-8.  Reads structure.json and dynamics_<case>.json; writes c7c2.png/.pdf.

  python3 analysis/c7c2/plot.py
"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ST = json.load(open(os.path.join(HERE, "structure.json")))
D = {k: json.load(open(os.path.join(HERE, f"dynamics_{k}.json"))) for k in ("N3", "N3b", "N4")}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
BLUE, BLUE_L, ORANGE, ORANGE_L, AQUA = "#257de0", "#9dc8f7", "#a8460f", "#f69a6b", "#00b894"
LAB = {"B1f": ("1st order, free classes (B)", BLUE_L, "o", "-"),
       "B2f": ("2nd order, free classes", BLUE, "o", "-"),
       "B1d": ("1st order, dressed classes", ORANGE_L, "s", "--"),
       "B2d": ("2nd order, dressed classes", ORANGE, "s", "--")}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def curve(R, key):
    mus = np.array(R["mus"])
    r = R["res"][key]
    y = np.array([r[str(m)]["scaled"]["errS"] if "scaled" in r[str(m)] else np.nan for m in mus])
    return mus, y


def guides(ax, mus, y1, y2):
    m = mus[mus <= 0.05]
    ax.loglog(m, y1 * m / m[0], ":", color=MUTED, lw=0.9)
    ax.loglog(m, y2 * (m / m[0]) ** 2, ":", color=MUTED, lw=0.9)
    ax.text(m[-1], y1 * m[-1] / m[0], r" $\propto\mu$", color=MUTED, fontsize=8, va="center")
    ax.text(m[-1], y2 * (m[-1] / m[0]) ** 2, r" $\propto\mu^2$", color=MUTED, fontsize=8, va="center")


fig, axs = plt.subplots(1, 4, figsize=(17, 4.2))

# (a) smallest OUT denominator vs dE_tol
ax = axs[0]
cen = ST["census"]
x = np.array([max(r["dE"], 3e-3) for r in cen])
ax.loglog(x, [r["min_den_free_classes_dressed_E"] for r in cen], "o-", color=BLUE, lw=2, ms=6,
          label="free classes, $H_{\\rm kin}$ denominators")
ax.loglog(x, [r["min_den_dressed_classes"] for r in cen], "s--", color=ORANGE, lw=2, ms=6,
          label="dressed classes")
ax.loglog([3e-3, 1.2], [3e-3, 1.2], ":", color=MUTED, lw=0.9)
ax.text(0.5, 0.5, " $=\\Delta E_{\\rm tol}$", color=MUTED, fontsize=8, va="top")
ax.set_xticks(x)
ax.set_xticklabels(["0"] + [f"{r['dE']:g}" for r in cen[1:]], fontsize=7)
ax.set_xlabel(r"$\Delta E_{\rm tol}$")
ax.set_ylabel("smallest out-of-class pair denominator")
ax.set_title("(a) pair denominators, 11 modes", fontsize=10)
ax.legend(fontsize=7, frameon=False, loc="upper left")
style(ax)

# (b) N=3 (4,-1): the dE_tol = 0 near resonance and its cure
ax = axs[1]
R = D["N3b"]
for key, lab, col, mk, ls in (("B2f|0.0", "2nd, free classes, $\\Delta E_{\\rm tol}=0$", BLUE_L, "o", "-"),
                              ("B2d|0.0", "2nd, dressed classes, $\\Delta E_{\\rm tol}=0$", ORANGE_L, "s", "--"),
                              ("B2d|0.01", "2nd, dressed classes, $\\Delta E_{\\rm tol}=0.01$", ORANGE, "s", "--"),
                              ("B1f|0.3", "1st, free classes, $\\Delta E_{\\rm tol}=0.3$", MUTED, "^", "-"),
                              ("B2d|0.3", "2nd, dressed classes, $\\Delta E_{\\rm tol}=0.3$", AQUA, "D", "-")):
    m, y = curve(R, key)
    ax.loglog(m, y, ls, marker=mk, color=col, lw=2, ms=5, label=lab)
guides(ax, np.array(R["mus"]), 0.25, 1e-4)
ax.set_title(r"(b) $N=3$, $\mathbf{Z}=(4,-1)$", fontsize=10)
ax.set_xlabel(r"$\mu$")
ax.set_ylabel(r"max state error, SW frame, $\mu t\in[0,3]$")
ax.legend(fontsize=6.5, frameon=False, loc="lower right")
style(ax)

for ax, case, dE, title in ((axs[2], "N3", "1.0", r"(c) $N=3$, $\mathbf{Z}=(4,0)$, $\Delta E_{\rm tol}=1$"),
                            (axs[3], "N4", "0.3", r"(d) $N=4$, $\mathbf{Z}=(6,0)$, $\Delta E_{\rm tol}=0.3$")):
    R = D[case]
    for tag in ("B1f", "B2f", "B1d", "B2d"):
        lab, col, mk, ls = LAB[tag]
        m, y = curve(R, f"{tag}|{dE}")
        s = R["slopes"][f"{tag}|{dE}"]["errS"]
        ax.loglog(m, y, ls, marker=mk, color=col, lw=2, ms=5, label=f"{lab} (slope {s:.2f})")
    guides(ax, np.array(R["mus"]), 0.2, 1e-4)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(r"$\mu$")
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    style(ax)

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"c7c2.{ext}"), dpi=150)
print("wrote c7c2.png/.pdf")
