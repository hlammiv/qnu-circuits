"""Paper figure: the two clocks (11 modes).  Rise of S_K, S - S_K and N_e towards their late-time
values for the full Hamiltonian at N = 8, mu = 0.3 and 0.05 (the half-rise times against N, the old
panel (a), are given in the text only).  Data: analysis/l4.  Writes clocks.pdf / .png next to this file."""
import numpy as np

from paper_style import plt, GRAY, COL as COLW, panel, save
from fig_ent_common import HERE, COL, C_SK, C_FL, C_NE, REP_N, REP_STATE, Ns_all, sel, part

fig, b = plt.subplots(1, 1, figsize=(COLW, 2.3))

for mu, ls in ((0.3, "-"), (0.05, "--")):
    d = part("A", REP_N, mu)
    t = np.array(d["t"])
    late = t >= t[-1] / 2
    r = d["states"][REP_STATE]
    for y, c, lab in ((np.array(r["S_K"]), C_SK, r"$S_K$"),
                      (np.array(r["S"]) - np.array(r["S_K"]), C_FL, r"$S-S_K$"),
                      (np.array(r["N_alpha"])[:, 0], C_NE, r"$N_e$")):
        prog = (y - y[0]) / (y[late].mean() - y[0])
        b.plot(t[1:], prog[1:], color=c, ls=ls, lw=1.0, label=lab if mu == 0.3 else None)
b.axhline(1, color=GRAY, lw=0.6)
b.set_xscale("log")
b.set_xlim(0.01, 200)
b.set_ylim(-0.2, 1.9)
b.set_xlabel(r"$t$")
b.set_ylabel(r"$\left[X(t)-X(0)\right]/\left[X_\infty-X(0)\right]$")
b.plot([], [], "-", color=GRAY, label=r"$\mu=0.3$")
b.plot([], [], "--", color=GRAY, label=r"$\mu=0.05$")
b.legend(fontsize=6.5, loc="upper left", ncol=2)
b.text(0.98, 0.04, rf"$H_{{\rm f}}$, $N={REP_N}$", transform=b.transAxes, ha="right", fontsize=7)

fig.tight_layout()
save(fig, HERE, "clocks")
