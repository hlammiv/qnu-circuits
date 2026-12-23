"""Appendix figure: one-body entropy (11 modes).  (a) S and S_K against t at N = 8, (b) late-time S against
N, (c) excess of S over the forward model against mu.  Data: analysis/l4.  Writes onebody.pdf / .png."""
import math

import numpy as np

from paper_style import plt, GRAY, PAGE, panel, save
from fig_ent_common import HERE, HS, LAB, COL, MK, REP_N, REP_STATE, Ns_all, N, sel, part

fig, (a, b, c) = plt.subplots(1, 3, figsize=(PAGE, 2.5))
for H in HS:
    d = part(H, REP_N, 0.3)
    t = np.array(d["t"])
    r = d["states"][REP_STATE]
    a.plot(t[1:], r["S"][1:], color=COL[H], label=LAB[H])
    a.plot(t[1:], r["S_K"][1:], color=COL[H], lw=0.8, ls="--")
a.axhline(math.log(REP_N), color=GRAY, lw=0.7, ls="-.")
a.set_xscale("log")
a.set_xlim(0.01, 200)
a.set_xlabel(r"$t$")
a.set_ylabel(r"$S$ (solid), $S_K$ (dashed)")
a.legend(loc="upper left", fontsize=6)
panel(a, "a")

for H in HS:
    Ns, m, lo, hi = [], [], [], []
    for n in Ns_all:
        v = [r["S_plateau"] for r in sel(H=H, N=n, mu=0.3)]
        if v:
            Ns.append(n); m.append(np.mean(v)); lo.append(min(v)); hi.append(max(v))
    m, lo, hi = map(np.array, (m, lo, hi))
    b.errorbar(np.array(Ns) + 0.08 * (HS.index(H) - 1.5), m, yerr=[m - lo, hi - m], color=COL[H],
               marker=MK[H], ms=3.2, lw=1.0, capsize=1.5)
b.plot(N, np.log(N), color=GRAY, ls="-.", lw=0.8)
b.plot(N, [np.mean([r["S_haar"] for r in sel(N=n, mu=0.3)]) for n in Ns_all], color="black", ls=":", lw=0.8)
b.axhline(math.log(33), color=GRAY, lw=0.6)
b.set_xticks([2, 4, 6, 8])
b.set_xlabel(r"$N$")
b.set_ylabel(r"late-time $S$")
panel(b, "b")

mus = sorted({r["mu"] for r in sel()})
for H in ("A", "B03", "B0"):
    for n_, ls in ((4, "-"), (6, "--")):
        xs, ys = [], []
        for mu in mus:
            dd = [x[0]["S_plateau"] - f[0]["S_plateau"] for st in ("ee", "emu", "coh")
                  for x, f in [(sel(H=H, N=n_, mu=mu, state=st), sel(H="F", N=n_, mu=mu, state=st))] if x and f]
            if dd:
                xs.append(mu); ys.append(np.mean(dd))
        c.plot(xs, ys, color=COL[H], marker=MK[H], ms=3.2, ls=ls, lw=1.0, mfc="white" if n_ == 6 else COL[H])
c.plot([], [], "-", color=GRAY, label=r"$N=4$")
c.plot([], [], "--", color=GRAY, mfc="white", label=r"$N=6$")
c.set_xscale("log")
c.set_xlabel(r"$\mu$")
c.set_ylabel(r"$S-S_{\rm fwd}$")
c.legend(fontsize=6, loc="upper left")
panel(c, "c")

fig.tight_layout(w_pad=0.8)
save(fig, HERE, "onebody")
