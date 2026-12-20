"""Draw l4e.png / l4e.pdf from parts/*.json and l4e.json (run l4e.py merge first)."""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = os.path.join(HERE, "parts")
INK, INK2 = "#191919", "#666666"
COL = {0.1: "#257de0", 0.3: "#f47230"}
STATES = ("ee", "emu", "coh")
MK = {"ee": "v", "emu": "o", "coh": "s"}
d = json.load(open(os.path.join(HERE, "l4e.json")))
rows, fits = d["rows"], d["fits"]
MUS = sorted({r["mu"] for r in rows})
Ns = sorted({r["N"] for r in rows})

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False})
fig, ax = plt.subplots(2, 2, figsize=(10.5, 7.6))

# (a) progress of S_K vs t*mu, e/mu state, mu = 0.3, every N
a = ax[0, 0]
cm = plt.get_cmap("Greys")
for N in Ns:
    fn = os.path.join(PARTS, f"A_N{N}_mu0.3.json")
    if not os.path.exists(fn):
        continue
    p = json.load(open(fn))
    t = np.array(p["t"]); y = np.array(p["states"]["emu"]["S_K"])
    yp = y[t >= t[-1] / 2].mean()
    a.plot(t[1:] * 0.3, ((y - y[0]) / (yp - y[0]))[1:], color=cm(0.3 + 0.7 * (N - Ns[0]) / max(1, Ns[-1] - Ns[0])),
           lw=1.6 if N >= 9 else 1.0, label=f"N = {N}" if N in (Ns[0], 8, 9, 10) else None)
a.axhline(0.5, color=INK2, lw=0.8, ls=":")
a.set_xscale("log"); a.set_xlim(2e-3, 15); a.set_ylim(-0.2, 1.6)
a.set_xlabel("t μ"); a.set_ylabel("(S_K − S_K(0)) / (plateau − S_K(0))")
a.set_title("(a) kinetic progress, e/μ, μ = 0.3 (light → dark: N = 3 → 10)", fontsize=9)
a.legend(loc="upper left", fontsize=8)

# (b) t50(S_K) * mu vs N with power-law fits
a = ax[0, 1]
for mu in MUS:
    f = fits[str(mu)]
    for k in STATES:
        pts = [(r["N"], r["t50_SK_interp"] * mu) for r in rows if r["mu"] == mu and r["state"] == k
               and r["t50_SK_interp"] is not None]
        if pts:
            x, y = zip(*sorted(pts))
            a.plot(np.array(x) + (0.08 if mu == 0.3 else -0.08), y, ls="none", marker=MK[k], ms=4,
                   mfc="none", mec=COL[mu], alpha=0.7)
    x = np.array([n for n, y in zip(f["N"], f["t50mu_SK"]) if y is not None])
    y = np.array([y for y in f["t50mu_SK"] if y is not None])
    a.plot(x, y, color=COL[mu], marker="o", ms=7, lw=0, label=f"μ = {mu}, median of 3 states")
    for key, ls, lab in (("SK_fit_N4-10", "-", "median"), ("SK_fit_emu_N4+", "--", "e/μ")):
        fk = f.get(key)
        if fk:
            xx = np.linspace(4, 10, 50)
            a.plot(xx, fk["a"] * xx ** fk["b"], color=COL[mu], lw=1.3, ls=ls,
                   label=f"{lab}, N = 4–10: N^({fk['b']:.2f} ± {fk['sigma_b']:.2f})")
xx = np.linspace(3, 10, 50)
y0 = np.median([y for mu in MUS for y in fits[str(mu)]["t50mu_SK"] if y is not None])
a.plot(xx, y0 * np.ones_like(xx), color=INK2, ls=":", lw=1, label="flat")
a.plot(xx, y0 * (xx / 6) ** -0.5, color=INK2, ls=(0, (1, 3)), lw=1.2, label="∝ N^(−1/2)")
a.set_xscale("log"); a.set_yscale("log")
a.set_xticks(Ns); a.set_xticklabels([str(n) for n in Ns]); a.minorticks_off()
a.set_xlabel("N"); a.set_ylabel("t₅₀(S_K) μ")
a.set_title("(b) half-rise time of S_K × μ (open: ee ▽, e/μ ○, coh □)", fontsize=9)
a.set_ylim(0.03, 0.4)
a.legend(fontsize=6.5, loc="upper center", ncol=2)

# (c) size of the S_K rise vs N (Pauli ceiling on 11 modes)
a = ax[1, 0]
for mu in MUS:
    for k in STATES:
        pts = sorted((r["N"], r["dSK"]) for r in rows if r["mu"] == mu and r["state"] == k)
        x, y = zip(*pts)
        a.plot(np.array(x) + (0.08 if mu == 0.3 else -0.08), y, color=COL[mu], marker=MK[k], ms=5,
               lw=1, label=f"μ = {mu}" if k == "emu" else None)
xx = np.array(Ns)
a.plot(xx, np.log(11) - np.log(xx), color=INK2, ls="--", lw=1, label="log 11 − log N (ceiling)")
a.axhline(0.02, color=INK2, ls=":", lw=0.8)
a.text(3, 0.03, "0.02: t₅₀ cut of l4", color=INK2, fontsize=8)
a.set_xlabel("N"); a.set_ylabel("S_K plateau − log N  [nats]")
a.set_title("(c) size of the kinetic rise (markers as (b))", fontsize=9)
a.legend(fontsize=8)

# (d) second clock: fraction of neutrinos moved out of their modes
a = ax[1, 1]
for mu in MUS:
    f = fits[str(mu)]
    x = np.array([n for n, y in zip(f["N"], f["t50mu_DK"]) if y is not None])
    y = np.array([y for y in f["t50mu_DK"] if y is not None])
    a.plot(x, y, color=COL[mu], marker="o", ms=7, lw=0, label=f"μ = {mu}")
    fk = f.get("DK_fit_N4-10")
    if fk:
        xx = np.linspace(4, 10, 50)
        a.plot(xx, fk["a"] * xx ** fk["b"], color=COL[mu], lw=1.5,
               label=f"fit N = 4–10: ∝ N^({fk['b']:.2f} ± {fk['sigma_b']:.2f})")
a.set_xscale("log"); a.set_yscale("log")
a.set_xticks(Ns); a.set_xticklabels([str(n) for n in Ns]); a.minorticks_off()
a.set_xlabel("N"); a.set_ylabel("t₅₀(D_K) μ")
a.set_title("(d) half-rise of D_K = ½Σ_m|N_m(t) − N_m(0)|/N, median of 3 states", fontsize=9)
a.legend(fontsize=8)

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l4e.{ext}"), dpi=150)
