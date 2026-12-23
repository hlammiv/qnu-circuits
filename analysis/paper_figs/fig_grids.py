"""Paper figure: the two-dimensional momentum grids (11, 28 and 48 modes).
Writes grids.pdf / .png next to this file.

  python3 analysis/paper_figs/fig_grids.py
"""
import os

import numpy as np

from paper_style import plt, OI, GRAY, LIGHT, PAGE, panel, save

HERE = os.path.dirname(os.path.abspath(__file__))


def modes(pmax, half):
    r = range(-pmax, pmax + 1)
    return [(x, y) for x in r for y in r
            if 0 < x * x + y * y <= pmax * pmax and (x > 0 or not half)]


PANELS = [(3, True), (3, False), (4, False)]

fig, axes = plt.subplots(1, 3, figsize=(PAGE, 2.55))
L = 5
th = np.linspace(0, 2 * np.pi, 400)
for i, (ax, (pm, half)) in enumerate(zip(axes, PANELS)):
    pts = modes(pm, half)
    lat = [(x, y) for x in range(-L, L + 1) for y in range(-L, L + 1)]
    ax.scatter(*zip(*lat), s=5, color=LIGHT, zorder=1, linewidths=0)
    ax.plot(pm * np.cos(th), pm * np.sin(th), color=GRAY, lw=0.8, ls="--", zorder=2)
    if half:
        ax.axvspan(-L - 0.6, 0.5, color="#f2f2f2", zorder=0, lw=0)
    ax.scatter(*zip(*pts), s=22, color=OI[0], edgecolor="white", linewidth=0.8, zorder=3)
    ax.scatter([0], [0], s=22, facecolor="white", edgecolor="black", linewidth=0.8, zorder=3)
    ax.set_title(f"{len(pts)} modes" + (r", $p_x>0$" if half else "") + rf", $p_{{\max}}={pm}$")
    ax.set_xlim(-L - 0.6, L + 0.6)
    ax.set_ylim(-L - 0.6, L + 0.6)
    ax.set_aspect("equal")
    ax.set_xticks(range(-4, 5, 2))
    ax.set_yticks(range(-4, 5, 2))
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel(r"$p_x$")
    panel(ax, "abc"[i], x=0.02, y=1.0)
axes[0].set_ylabel(r"$p_y$")
fig.tight_layout(w_pad=0.5)
save(fig, HERE, "grids")
print([len(modes(*a)) for a in PANELS])
