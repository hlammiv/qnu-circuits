"""Figure for C10i: per-step cost of the (A) and (B) Trotter steps, 3D vs 2D, and the
3D N = 3 gate-level / classical check against c10's exact curve.
Reads c10i.json (run `c10i.py merge` first); writes c10i.png / .pdf.

  python3 analysis/c10i/plot.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(HERE, "c10i.json")))["summary"]
INK, MUTED = "#191919", "#666666"
C3, C2 = "#257de0", "#f47230"          # 3D, 2D
G3, G2 = "3d-z2-flux", "2d-z3-flux"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


def bars(ax, key, title, ylab):
    cats = [(sec, N) for sec in ("stepA", "stepB") for N in (3, 4)]
    x = np.arange(len(cats))
    w = 0.38
    for off, g, col, lab in ((-w / 2, G3, C3, "3D z_max=2 flux (10 modes)"),
                             (w / 2, G2, C2, "2D z_max=3 flux (11 modes)")):
        mode = "nt" if key == "sum" else "ft"
        v = [S[sec].get(f"{g}/N{N}/{mode}", {}).get(key, np.nan) for sec, N in cats]
        ax.bar(x + off, v, w * 0.94, color=col, label=lab)
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi * 3)
    ax.set_xticks(x, [f"({'A' if s == 'stepA' else 'B'}) N={N}" for s, N in cats])
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.set_ylabel(ylab, color=INK)
    style(ax)


fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
bars(axs[0], "sum", "(a) near term: SUM per order-2 step", "SUM gates")
bars(axs[1], "Teq", "(b) fault tolerant: T-eq per step (CD meas, delta=1e-10)", "T-equivalents")
axs[0].legend(frameon=False, fontsize=8, loc="upper left")
ax = axs[2]
R = S["ref"]
t = np.array(R["t"])
ax.plot(t, R["obs_exact"], color=INK, lw=2, label="exact (c10, 3D N=3)")
ax.plot(t, R["obs_trotter_dt0.125"], color=C3, lw=2, ls="--", label="(A) Trotter, dt=0.125")
gt = R["gate"]
tg = gt["dt"] * np.arange(gt["steps"] + 1)
ax.plot(tg, gt["obs"], "o", ms=8, mfc="none", mec=C2, mew=2, label="(A) gate-level circuit")
ax.set_xlabel("t", color=INK)
ax.set_ylabel(r"$\langle n_{e,z_a}\rangle$", color=INK)
ax.set_title("(c) 3D z_max=2 flux, N=3, mu=0.3", color=INK, fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=8)
style(ax)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"c10i.{ext}"), dpi=150)
print("wrote c10i.png/.pdf")
