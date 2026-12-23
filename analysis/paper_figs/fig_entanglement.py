"""Paper figure: mode entanglement under the full, near-shell and forward Hamiltonians (11 modes).
(a) mode entropy against t at N = 8, alternating e and mu flavors, mu = 0.3; (b) its late-time value
against N.  Data: analysis/l4.  Writes entanglement.pdf / .png next to this file."""
import json
import os

import numpy as np

from paper_style import plt, GRAY, COL as COLW, panel, save
from fig_ent_common import HERE, PARTS, LAB, COL, MK, REP_N, REP_STATE, Ns_all, N, sel, part

fig, (a, b) = plt.subplots(2, 1, figsize=(COLW, 4.3))
HS3 = ["A", "B03", "F"]

for H in HS3:
    d = part(H, REP_N, 0.3)
    r = d["states"][REP_STATE]
    a.plot(r["t_mode"][1:], r["S_mode"][1:], color=COL[H], label=LAB[H])
ref = part("A", REP_N, 0.3)["ref"]
a.axhline(ref["haar_sector_Smode"], color=COL["A"], lw=0.7, ls=":")
a.axhline(ref["haar_fwd_Smode"], color=COL["F"], lw=0.7, ls=":")
a.text(0.012, ref["haar_sector_Smode"] + 0.12, "random state", fontsize=6.5, color=GRAY)
a.text(0.012, ref["haar_fwd_Smode"] - 0.15, "random, fixed occupations", fontsize=6.5, color=GRAY, va="top")
a.set_xscale("log")
a.set_xlim(0.01, 200)
a.set_ylim(0, 8.3)
a.set_xlabel(r"$t$")
a.set_ylabel("mode entropy")
a.legend(loc="upper left", bbox_to_anchor=(0, 0.83), fontsize=7)
a.text(0.98, 0.04, rf"$N={REP_N}$, $\mu=0.3$", transform=a.transAxes, ha="right", fontsize=7)
panel(a, "a")

for H in HS3:
    Ns = [n for n in Ns_all if sel(H=H, N=n, mu=0.3, state=REP_STATE)]
    b.plot(Ns, [sel(H=H, N=n, mu=0.3, state=REP_STATE)[0]["Smode_plateau"] for n in Ns], color=COL[H],
           marker=MK[H], ms=3.6, lw=1.1, label=LAB[H])
b.plot(N, [np.mean([r["Smode_haar"] for r in sel(N=n, mu=0.3)]) for n in Ns_all], color=COL["A"], ls=":", lw=0.8)
b.plot(N, [np.mean([r["Smode_haar_fwd"] for r in sel(N=n, mu=0.3) if r["Smode_haar_fwd"] is not None])
           for n in Ns_all], color=COL["F"], ls=":", lw=0.8)
b.plot(N, np.log(N), color=GRAY, ls="-.", lw=0.8, label=r"$\log N$")
sp_ = os.path.join(PARTS, "spin.json")
if os.path.exists(sp_):
    s = json.load(open(sp_))
    b.plot([x["N"] for x in s], [max(x["S_beam"]) for x in s], color=GRAY, marker="x", ms=3.5, lw=0.8,
           label="two beams, forward")
b.set_xticks([2, 4, 6, 8, 10])
b.set_xlabel(r"$N$")
b.set_ylabel("late-time mode entropy")
b.legend(loc="upper left", fontsize=6.5, ncol=2, columnspacing=0.8)
b.set_ylim(0, 8.3)
panel(b, "b")

fig.tight_layout(h_pad=0.6)
save(fig, HERE, "entanglement")
