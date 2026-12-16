"""Momentum grids in the 2D plane: 11-mode flux (z_max=3), 28-mode full (z_max=3),
48-mode full (z_max=4). Writes grids.png / grids.pdf next to this file."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
INK, SOFT, GRID, MARK = "#1f2430", "#5b6170", "#c9ced6", "#2a6fbb"

def modes(zmax, flux):
    r = range(-zmax, zmax + 1)
    return [(x, y) for x in r for y in r
            if 0 < x * x + y * y <= zmax * zmax and (x > 0 or not flux)]

panels = [(3, True, "flux, $z_{\\max}=3$", "(A); regression"),
          (3, False, "full, $z_{\\max}=3$", "(B) isotropic control"),
          (4, False, "full, $z_{\\max}=4$", "cost / convergence only")]

fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9))
L = 5
for ax, (zm, flux, name, use) in zip(axes, panels):
    pts = modes(zm, flux)
    lat = [(x, y) for x in range(-L, L + 1) for y in range(-L, L + 1)]
    ax.scatter(*zip(*lat), s=9, color=GRID, zorder=1, linewidths=0)
    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(zm * np.cos(th), zm * np.sin(th), color=SOFT, lw=1, ls="--", zorder=2)
    if flux:
        ax.axvspan(-L - 0.6, 0.5, color="#eef0f3", zorder=0)
        ax.text(-2.4, -4.9, "$z_x\\leq 0$ cut", color=SOFT, fontsize=9, ha="center")
    ax.scatter(*zip(*pts), s=46, color=MARK, edgecolor="white", linewidth=1.2, zorder=3)
    ax.scatter([0], [0], s=46, facecolor="white", edgecolor=INK, linewidth=1.2, zorder=3)
    ax.set_title(f"{len(pts)} modes: {name}\n{use}", fontsize=11, color=INK)
    ax.set_xlim(-L - 0.6, L + 0.6); ax.set_ylim(-L - 0.6, L + 0.6)
    ax.set_aspect("equal")
    ax.set_xticks(range(-4, 5, 2)); ax.set_yticks(range(-4, 5, 2))
    ax.tick_params(colors=SOFT, labelsize=9, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("$z_x$", color=SOFT)
axes[0].set_ylabel("$z_y$", color=SOFT)
fig.text(0.5, 0.005, "Momentum $\\mathbf{p}=(2\\pi/L)\\,\\mathbf{z}$. Filled: modes; open: $\\mathbf{z}=0$ (excluded); dashed: $|\\mathbf{z}|=z_{\\max}$.",
         ha="center", fontsize=9, color=SOFT)
fig.tight_layout(rect=(0, 0.04, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"grids.{ext}"), dpi=200)
print([len(modes(*a)) for a in [(3, True), (3, False), (4, False)]])
