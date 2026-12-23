"""Paper figure: the two clocks (11 modes).  (a) half-rise times against N, (b) progress to the plateau
for the full Hamiltonian at N = 8.  Data: analysis/l4.  Writes clocks.pdf / .png next to this file."""
import numpy as np

from paper_style import plt, GRAY, COL as COLW, panel, save
from fig_ent_common import HERE, COL, C_SK, C_FL, C_NE, REP_N, REP_STATE, Ns_all, sel, part

fig, (a, b) = plt.subplots(2, 1, figsize=(COLW, 4.3))
SER = (("t50_SK", "A", C_SK, r"$S_K$, $H_{\rm f}$"), ("t50_SK", "B03", COL["B03"], r"$S_K$, $H_{\rm ns}$"),
       ("t50_SAF", "A", C_FL, r"$S-S_K$, $H_{\rm f}$"), ("t50_SAF", "F", COL["F"], r"$S-S_K$, $H_{\rm fwd}$"),
       ("t50_Ne", "A", C_NE, r"$N_e$, $H_{\rm f}$"))
for mu, ls, fill in ((0.3, "-", True), (0.05, "--", False)):
    for key, H, c, lab in SER:
        Ns, m = [], []
        for n in Ns_all:
            v = [r[key] for r in sel(H=H, N=n, mu=mu) if r[key] is not None]
            if v:
                Ns.append(n); m.append(np.median(v))
        a.plot(Ns, m, color=c, ls=ls, lw=1.0, marker="o", ms=3, mfc=c if fill else "white",
               label=lab if fill else None)
a.plot([], [], "-", color=GRAY, label=r"$\mu=0.3$")
a.plot([], [], "--", color=GRAY, label=r"$\mu=0.05$")
a.set_yscale("log")
a.set_ylim(0.08, 1e5)
a.set_xticks([2, 4, 6, 8])
a.set_xlabel(r"$N$")
a.set_ylabel(r"half-rise time $t_{50}$")
a.legend(fontsize=6, ncol=3, loc="upper center", columnspacing=0.7, handlelength=1.6)
panel(a, "a")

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
b.set_ylabel("progress to plateau")
b.legend(fontsize=6.5, loc="upper left", ncol=3)
b.text(0.98, 0.04, rf"$H_{{\rm f}}$, $N={REP_N}$", transform=b.transAxes, ha="right", fontsize=7)
panel(b, "b")

fig.tight_layout(h_pad=0.6)
save(fig, HERE, "clocks")
