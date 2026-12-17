"""Draw l4.png / l4.pdf from parts/*.json and l4.json (run l4.py merge first)."""
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = os.path.join(HERE, "parts")
HS = ["A", "B03", "B0", "F"]
LAB = {"A": "(A) full", "B03": "(B) ΔE_tol=0.3", "B0": "(B) ΔE_tol=0 = H$^{(K)}$", "F": "forward only"}
COL = {"A": "#257de0", "B03": "#f47230", "B0": "#00b894", "F": "#d28e05"}
MK = {"A": "o", "B03": "s", "B0": "^", "F": "D"}
INK, INK2 = "#191919", "#666666"
REP_N, REP_STATE = 8, "emu"

rows = json.load(open(os.path.join(HERE, "l4.json")))["rows"]


def sel(**kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def part(H, N, mu):
    fn = os.path.join(PARTS, f"{H}_N{N}_mu{mu}.json")
    return json.load(open(fn)) if os.path.exists(fn) else None


plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False})
fig, ax = plt.subplots(2, 3, figsize=(14, 8.2))
Ns_all = sorted({r["N"] for r in rows})
Nrep = REP_N if any(r["N"] == REP_N for r in rows) else max(Ns_all)

# (a) S(t) and S_K(t), representative N, mu = 0.3
a = ax[0, 0]
for H in HS:
    d = part(H, Nrep, 0.3)
    if d is None:
        continue
    t = np.array(d["t"]); r = d["states"][REP_STATE]
    a.plot(t[1:], r["S"][1:], color=COL[H], lw=2, label=LAB[H])
    a.plot(t[1:], r["S_K"][1:], color=COL[H], lw=1.2, ls="--")
d = part("A", Nrep, 0.3)
if d:
    a.axhline(d["ref"]["haar_sector_S"], color=INK2, lw=1, ls=":")
    a.text(0.3, d["ref"]["haar_sector_S"] - 0.06, "Haar in sector", color=INK2, fontsize=8)
    a.axhline(math.log(Nrep), color=INK2, lw=0.8, ls="-.")
    a.text(20, math.log(Nrep) + 0.02, "log N (t = 0)", color=INK2, fontsize=8)
a.set_xscale("log"); a.set_xlim(0.01, 200)
a.set_xlabel("t  [L/2π]"); a.set_ylabel("one-body entropy  [nats]")
a.set_title(f"(a) S (solid), S_K (dashed); N = {Nrep}, {REP_STATE}, μ = 0.3", fontsize=9)
a.legend(loc="upper left", fontsize=8)


def vsN(a, key, mu, ref=None):
    for H in HS:
        Ns, m, lo, hi = [], [], [], []
        for N in Ns_all:
            v = [r[key] for r in sel(H=H, N=N, mu=mu)]
            if v:
                Ns.append(N); m.append(np.mean(v)); lo.append(min(v)); hi.append(max(v))
        m, lo, hi = map(np.array, (m, lo, hi))
        a.errorbar(np.array(Ns) + 0.06 * (HS.index(H) - 1.5), m, yerr=[m - lo, hi - m], color=COL[H],
                   marker=MK[H], ms=6, lw=1.6, capsize=2, label=LAB[H])


# (b) one-body plateau vs N
a = ax[0, 1]
vsN(a, "S_plateau", 0.3)
N = np.array(Ns_all)
a.plot(N, np.log(N), color=INK2, ls="-.", lw=1, label="log N (initial)")
a.plot(N, np.log(3 * N), color=INK2, ls="--", lw=1, label="log 3N (forward bound)")
hs = [np.mean([r["S_haar"] for r in sel(N=n, mu=0.3)]) for n in Ns_all]
a.plot(N, hs, color=INK, ls=":", lw=1.2, label="Haar in sector")
a.axhline(math.log(33), color="#999999", lw=0.8)
a.text(Ns_all[0], math.log(33) + 0.04, "log 33", color=INK2, fontsize=8)
a.set_xlabel("N"); a.set_ylabel("plateau of S  [nats]")
a.set_title("(b) one-body S, late-time mean (μ = 0.3; bars: range over 3 states)", fontsize=9)
a.legend(fontsize=7, loc="lower right", ncol=2)

# (c) mode-bipartition entropy plateau vs N, per state, + two-beam forward reference
a = ax[0, 2]
for H in HS:
    for st, ls, mfc in (("emu", "-", None), ("ee", "--", "white")):
        if st == "ee" and H not in ("A", "F"):
            continue
        Ns = [n for n in Ns_all if sel(H=H, N=n, mu=0.3, state=st)]
        a.plot(Ns, [sel(H=H, N=n, mu=0.3, state=st)[0]["Smode_plateau"] for n in Ns], color=COL[H],
               marker=MK[H], ms=5, ls=ls, mfc=mfc or COL[H], label=f"{LAB[H]}, {st}")
hs = [np.mean([r["Smode_haar"] for r in sel(N=n, mu=0.3)]) for n in Ns_all]
a.plot(N, hs, color=INK, ls=":", lw=1.4, label="Haar in sector")
hf = [np.mean([r["Smode_haar_fwd"] for r in sel(N=n, mu=0.3) if r["Smode_haar_fwd"] is not None])
      for n in Ns_all]
a.plot(N, hf, color=COL["F"], ls=":", lw=1.4, label="Haar, fixed mode occupations")
a.plot(N, np.log(N), color=INK2, ls="-.", lw=1, label="log N")
sp_ = os.path.join(PARTS, "spin.json")
if os.path.exists(sp_):
    s = json.load(open(sp_))
    a.plot([x["N"] for x in s], [max(x["S_beam"]) for x in s], color=INK2, marker="x", lw=1, ls="-",
           label="two-beam forward spin model (max$_t$)")
a.set_xlabel("N"); a.set_ylabel("entropy, modes z_x = 1 | rest  [nats]")
a.set_title("(c) mode-bipartition entropy, late-time mean (μ = 0.3)", fontsize=9)
a.legend(fontsize=6.5, loc="upper left", ncol=2)

# (d) timescales vs N
a = ax[1, 0]
for mu, ls, fill in ((0.3, "-", True), (0.05, "--", False)):
    for key, H, c, lab in (("t50_SK", "A", COL["A"], "S_K, (A)"),
                           ("t50_SK", "B03", COL["B03"], "S_K, (B) 0.3"),
                           ("t50_SAF", "A", "#6a4ce2", "S − S_K, (A)"),
                           ("t50_SAF", "F", COL["F"], "S − S_K, forward"),
                           ("t50_Ne", "A", "#ec4647", "N_e, (A)")):
        Ns, m = [], []
        for n in Ns_all:
            v = [r[key] for r in sel(H=H, N=n, mu=mu) if r[key] is not None]
            if v:
                Ns.append(n); m.append(np.median(v))
        a.plot(Ns, m, color=c, ls=ls, marker="o", ms=5, mfc=c if fill else "white",
               label=f"{lab}, μ={mu}")
a.set_yscale("log"); a.set_xlabel("N"); a.set_ylabel("t$_{50}$  [L/2π]  (median over states)")
a.set_title("(d) half-rise times: kinetic vs flavor", fontsize=9)
a.set_ylim(0.04, 3000)
a.legend(fontsize=6.5, ncol=2, loc="upper center")

# (e) normalised progress vs t, (A), N = Nrep, mu = 0.3 and 0.05
a = ax[1, 1]
for mu, ls in ((0.3, "-"), (0.05, "--")):
    d = part("A", Nrep, mu)
    if d is None:
        continue
    t = np.array(d["t"]); late = t >= t[-1] / 2
    r = d["states"][REP_STATE]
    for y, c, lab in ((np.array(r["S_K"]), COL["A"], "S_K"),
                      (np.array(r["S"]) - np.array(r["S_K"]), "#6a4ce2", "S − S_K"),
                      (np.array(r["N_alpha"])[:, 0], "#ec4647", "N_e")):
        prog = (y - y[0]) / (y[late].mean() - y[0])
        a.plot(t[1:], prog[1:], color=c, ls=ls, lw=1.6, label=f"{lab}, μ={mu}")
a.axhline(1, color=INK2, lw=0.8); a.set_xscale("log"); a.set_xlim(0.01, 200); a.set_ylim(-0.3, 1.6)
a.set_xlabel("t  [L/2π]"); a.set_ylabel("(y(t) − y(0)) / (late mean − y(0))")
a.set_title(f"(e) progress to plateau, (A), N = {Nrep}, {REP_STATE}", fontsize=9)
a.legend(fontsize=7, loc="upper left")

# (f) excess over forward vs mu
a = ax[1, 2]
mus = sorted({r["mu"] for r in rows})
for H in ("A", "B03", "B0"):
    for N_, ls in ((4, "-"), (6, "--")):
        xs, ys = [], []
        for mu in mus:
            d = []
            for st in ("ee", "emu", "coh"):
                x = sel(H=H, N=N_, mu=mu, state=st); f = sel(H="F", N=N_, mu=mu, state=st)
                if x and f:
                    d.append(x[0]["S_plateau"] - f[0]["S_plateau"])
            if d:
                xs.append(mu); ys.append(np.mean(d))
        a.plot(xs, ys, color=COL[H], marker=MK[H], ls=ls, ms=6, label=f"{LAB[H]}, N={N_}")
a.set_xscale("log"); a.set_xlabel("μ  [2π/L]"); a.set_ylabel("S$_H$ − S$_{forward}$ plateau  [nats]")
a.set_title("(f) one-body entropy above forward vs μ (mean of 3 states)", fontsize=9)
a.legend(fontsize=7, loc="upper left")

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l4.{ext}"), dpi=150)
print("wrote l4.png/pdf")
