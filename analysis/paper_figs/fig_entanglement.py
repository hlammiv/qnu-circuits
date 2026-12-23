"""Paper figure: entanglement and thermalization on the 11-mode grid.  Same
data as analysis/l4/plot.py (l4.json, parts/*.json).  Writes
entanglement.pdf / .png next to this file.

  python3 analysis/paper_figs/fig_entanglement.py
"""
import json
import math
import os

import numpy as np

from paper_style import plt, OI, TREAT, TREAT_MK, GRAY, PAGE, panel, save

HERE = os.path.dirname(os.path.abspath(__file__))
L4 = os.path.join(HERE, "..", "l4")
PARTS = os.path.join(L4, "parts")
HS = ["A", "B03", "B0", "F"]
KEY = {"A": "full", "B03": "near", "B0": "near0", "F": "forward"}
LAB = {"A": "full", "B03": r"near-shell, $\Delta E_{\rm tol}=0.3$", "B0": r"near-shell, $\Delta E_{\rm tol}=0$",
       "F": "forward"}
COL = {h: TREAT[KEY[h]] for h in HS}
MK = {h: TREAT_MK[KEY[h]] for h in HS}
C_SK, C_FL, C_NE = OI[0], OI[4], OI[5]       # kinetic, flavor part of S, electron number
REP_N, REP_STATE = 8, "emu"

rows = json.load(open(os.path.join(L4, "l4.json")))["rows"]


def sel(**kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def part(H, N, mu):
    fn = os.path.join(PARTS, f"{H}_N{N}_mu{mu}.json")
    return json.load(open(fn)) if os.path.exists(fn) else None


fig, ax = plt.subplots(2, 3, figsize=(PAGE, 4.7))
Ns_all = sorted({r["N"] for r in rows})
Nrep = REP_N if any(r["N"] == REP_N for r in rows) else max(Ns_all)
N = np.array(Ns_all)

# (a) S(t) and S_K(t)
a = ax[0, 0]
for H in HS:
    d = part(H, Nrep, 0.3)
    if d is None:
        continue
    t = np.array(d["t"])
    r = d["states"][REP_STATE]
    a.plot(t[1:], r["S"][1:], color=COL[H], label=LAB[H])
    a.plot(t[1:], r["S_K"][1:], color=COL[H], lw=0.9, ls="--")
d = part("A", Nrep, 0.3)
if d:
    a.axhline(d["ref"]["haar_sector_S"], color=GRAY, lw=0.8, ls=":")
    a.text(0.012, d["ref"]["haar_sector_S"] + 0.05, "random state", color=GRAY, fontsize=6.5)
    a.axhline(math.log(Nrep), color=GRAY, lw=0.8, ls="-.")
    a.text(15, math.log(Nrep) + 0.05, r"$\log N$", color=GRAY, fontsize=6.5)
a.set_xscale("log")
a.set_xlim(0.01, 200)
a.set_xlabel(r"$t$")
a.set_ylabel(r"$S$ (solid), $S_K$ (dashed)")
a.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), fontsize=5.8)
panel(a, "a")

# (b) one-body plateau against N
a = ax[0, 1]
for H in HS:
    Ns, m, lo, hi = [], [], [], []
    for n in Ns_all:
        v = [r["S_plateau"] for r in sel(H=H, N=n, mu=0.3)]
        if v:
            Ns.append(n); m.append(np.mean(v)); lo.append(min(v)); hi.append(max(v))
    m, lo, hi = map(np.array, (m, lo, hi))
    a.errorbar(np.array(Ns) + 0.08 * (HS.index(H) - 1.5), m, yerr=[m - lo, hi - m], color=COL[H],
               marker=MK[H], ms=3.5, lw=1.0, capsize=1.5, label=LAB[H])
a.plot(N, np.log(N), color=GRAY, ls="-.", lw=0.8)
a.plot(N, [np.mean([r["S_haar"] for r in sel(N=n, mu=0.3)]) for n in Ns_all], color="black", ls=":", lw=0.9)
a.axhline(math.log(33), color=GRAY, lw=0.6)
a.text(Ns_all[0], math.log(33) + 0.05, r"$\log 33$", color=GRAY, fontsize=6.5)
a.set_xlabel(r"$N$")
a.set_xticks([2, 4, 6, 8])
a.set_ylabel(r"late-time $S$")
panel(a, "b")

# (c) mode entropy against N
a = ax[0, 2]
for H in HS:
    for st, ls, open_ in (("emu", "-", False), ("ee", "--", True)):
        if st == "ee" and H not in ("A", "F"):
            continue
        Ns = [n for n in Ns_all if sel(H=H, N=n, mu=0.3, state=st)]
        a.plot(Ns, [sel(H=H, N=n, mu=0.3, state=st)[0]["Smode_plateau"] for n in Ns], color=COL[H],
               marker=MK[H], ms=3.5, ls=ls, lw=1.0, mfc="white" if open_ else COL[H])
a.plot(N, [np.mean([r["Smode_haar"] for r in sel(N=n, mu=0.3)]) for n in Ns_all], color="black", ls=":",
       lw=0.9, label="random state")
hf = [np.mean([r["Smode_haar_fwd"] for r in sel(N=n, mu=0.3) if r["Smode_haar_fwd"] is not None])
      for n in Ns_all]
a.plot(N, hf, color=COL["F"], ls=":", lw=0.9, alpha=0.6, label="random, fixed occupations")
a.plot(N, np.log(N), color=GRAY, ls="-.", lw=0.8, label=r"$\log N$")
sp_ = os.path.join(PARTS, "spin.json")
if os.path.exists(sp_):
    s = json.load(open(sp_))
    a.plot([x["N"] for x in s], [max(x["S_beam"]) for x in s], color=GRAY, marker="x", ms=3.5, lw=0.8,
           label="two-beam spins")
a.plot([], [], "-", color=GRAY, label=r"$e\mu$ alternating")
a.plot([], [], "--", color=GRAY, mfc="white", label=r"all $e$")
a.set_xlabel(r"$N$")
a.set_xticks([2, 4, 6, 8, 10])
a.set_ylabel(r"mode entropy, $p_x=1$ | rest")
a.set_ylim(top=10.5)
a.legend(loc="upper left", fontsize=5.5, ncol=2, columnspacing=0.8)
panel(a, "c")

# (d) half-rise times against N
a = ax[1, 0]
for mu, ls, fill in ((0.3, "-", True), (0.05, "--", False)):
    for key, H, c, lab in (("t50_SK", "A", C_SK, r"$S_K$, full"),
                           ("t50_SK", "B03", COL["B03"], r"$S_K$, near-shell"),
                           ("t50_SAF", "A", C_FL, r"$S-S_K$, full"),
                           ("t50_SAF", "F", COL["F"], r"$S-S_K$, forward"),
                           ("t50_Ne", "A", C_NE, r"$N_e$, full")):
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
a.set_ylim(0.04, 3e5)
a.set_xlabel(r"$N$")
a.set_xticks([2, 4, 6, 8])
a.set_ylabel(r"half-rise time $t_{50}$")
a.legend(fontsize=5.8, ncol=2, loc="upper center")
panel(a, "d")

# (e) progress to the plateau, full Hamiltonian
a = ax[1, 1]
for mu, ls in ((0.3, "-"), (0.05, "--")):
    d = part("A", Nrep, mu)
    if d is None:
        continue
    t = np.array(d["t"])
    late = t >= t[-1] / 2
    r = d["states"][REP_STATE]
    for y, c, lab in ((np.array(r["S_K"]), C_SK, r"$S_K$"),
                      (np.array(r["S"]) - np.array(r["S_K"]), C_FL, r"$S-S_K$"),
                      (np.array(r["N_alpha"])[:, 0], C_NE, r"$N_e$")):
        prog = (y - y[0]) / (y[late].mean() - y[0])
        a.plot(t[1:], prog[1:], color=c, ls=ls, lw=1.0, label=lab if mu == 0.3 else None)
a.axhline(1, color=GRAY, lw=0.6)
a.set_xscale("log")
a.set_xlim(0.01, 200)
a.set_ylim(-0.3, 1.6)
a.set_xlabel(r"$t$")
a.set_ylabel("progress to plateau")
a.legend(fontsize=6, loc="upper left")
panel(a, "e")

# (f) excess of S over the forward model against mu
a = ax[1, 2]
mus = sorted({r["mu"] for r in rows})
for H in ("A", "B03", "B0"):
    for N_, ls in ((4, "-"), (6, "--")):
        xs, ys = [], []
        for mu in mus:
            dd = []
            for st in ("ee", "emu", "coh"):
                x = sel(H=H, N=N_, mu=mu, state=st)
                f = sel(H="F", N=N_, mu=mu, state=st)
                if x and f:
                    dd.append(x[0]["S_plateau"] - f[0]["S_plateau"])
            if dd:
                xs.append(mu); ys.append(np.mean(dd))
        a.plot(xs, ys, color=COL[H], marker=MK[H], ms=3.5, ls=ls, lw=1.0,
               mfc="white" if N_ == 6 else COL[H], label=f"{LAB[H]}, $N={N_}$")
a.set_xscale("log")
a.set_xlabel(r"$\mu$")
a.set_ylabel(r"$S-S_{\rm forward}$")
a.set_ylim(top=2.2)
a.legend(fontsize=5.5, loc="upper left")
panel(a, "f")

fig.tight_layout(h_pad=0.8, w_pad=0.8)
save(fig, HERE, "entanglement")
