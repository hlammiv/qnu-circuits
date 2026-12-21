"""Draw l4e2.png / l4e2.pdf from parts/*.json, l4e2.json and ../l4e/l4e.json (run l4e2.py merge first)."""
import json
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
d = json.load(open(os.path.join(HERE, "l4e2.json")))
rows, fits = d["rows"], d["fits"]
e11 = json.load(open(os.path.join(HERE, "..", "l4e", "l4e.json")))
MUS = sorted({r["mu"] for r in rows})
Ns = sorted({r["N"] for r in rows})
NMAX = Ns[-1]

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
    a.plot(t[1:] * 0.3, ((y - y[0]) / (yp - y[0]))[1:], color=cm(0.3 + 0.7 * (N - Ns[0]) / max(1, NMAX - Ns[0])),
           lw=1.0, label=f"N = {N}")
a.axhline(0.5, color=INK2, lw=0.8, ls=":")
a.set_xscale("log"); a.set_xlim(2e-3, 15); a.set_ylim(-0.2, 1.6)
a.set_xlabel("t μ"); a.set_ylabel("(S_K − S_K(0)) / (plateau − S_K(0))")
a.set_title(f"(a) kinetic progress, e/μ, μ = 0.3, 20 modes (light → dark: N = {Ns[0]} → {NMAX})", fontsize=9)
a.legend(loc="upper left", fontsize=7, ncol=2)

# (b) t50(S_K) * mu vs N with power-law fits; 11-mode medians (l4e) in grey
a = ax[0, 1]
for mu in MUS:
    f = fits[str(mu)]
    for k in STATES:
        pts = [(r["N"], r["t50_SK_interp"] * mu) for r in rows if r["mu"] == mu and r["state"] == k
               and r["t50_SK_interp"] is not None]
        if pts:
            x, y = zip(*sorted(pts))
            a.plot(np.array(x) * (1.012 if mu == 0.3 else 0.988), y, ls="none", marker=MK[k], ms=4,
                   mfc="none", mec=COL[mu], alpha=0.7)
    x = np.array([n for n, y in zip(f["N"], f["t50mu_SK"]) if y is not None])
    y = np.array([y for y in f["t50mu_SK"] if y is not None])
    a.plot(x, y, color=COL[mu], marker="o", ms=7, lw=0, label=f"μ = {mu}, 20 modes, median")
    fk = f.get(f"SK_fit_N4-{NMAX}")
    if fk:
        xx = np.linspace(4, NMAX, 50)
        a.plot(xx, fk["a"] * xx ** fk["b"], color=COL[mu], lw=1.3,
               label=f"fit N = 4–{NMAX}: N^({fk['b']:.2f} ± {fk['sigma_b']:.2f})")
    g = e11["fits"].get(str(mu))
    if g:
        xs = [n for n, v in zip(g["N"], g["t50mu_SK"]) if v is not None and n <= NMAX]
        ys = [v for n, v in zip(g["N"], g["t50mu_SK"]) if v is not None and n <= NMAX]
        a.plot(xs, ys, color=COL[mu], marker="x", ms=5, lw=0.8, ls=":", alpha=0.6,
               label=f"μ = {mu}, 11 modes (l4e)")
xx = np.linspace(3, NMAX, 50)
y0 = np.median([y for mu in MUS for y in fits[str(mu)]["t50mu_SK"] if y is not None])
a.plot(xx, y0 * np.ones_like(xx), color=INK2, ls=(0, (4, 2)), lw=1, label="flat")
a.plot(xx, y0 * (xx / 5) ** -0.5, color=INK2, ls=(0, (1, 2)), lw=1.4, label="∝ N^(−1/2)")
a.set_xscale("log"); a.set_yscale("log")
a.set_xticks(Ns); a.set_xticklabels([str(n) for n in Ns]); a.minorticks_off()
a.set_xlabel("N"); a.set_ylabel("t₅₀(S_K) μ")
a.set_title("(b) half-rise time of S_K × μ (open: ee ▽, e/μ ○, coh □)", fontsize=9)
a.set_ylim(0.025, 0.2)
a.set_yticks([0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.15]); a.set_yticklabels(["0.03", "0.04", "0.05", "0.06", "0.08", "0.1", "0.15"])
a.legend(fontsize=6.5, loc="upper center", ncol=2)

# (c) size of the S_K rise vs N against the Pauli ceiling log 20 - log N
a = ax[1, 0]
for mu in MUS:
    for k in STATES:
        pts = sorted((r["N"], r["dSK"]) for r in rows if r["mu"] == mu and r["state"] == k)
        x, y = zip(*pts)
        a.plot(np.array(x) + (0.05 if mu == 0.3 else -0.05), y, color=COL[mu], marker=MK[k], ms=5,
               lw=1, label=f"μ = {mu}" if k == "emu" else None)
pts = sorted((r["N"], r["dSK"]) for r in e11["rows"] if r["mu"] == 0.3 and r["state"] == "emu" and r["N"] <= NMAX)
x, y = zip(*pts)
a.plot(x, y, color=INK2, marker="x", ms=5, lw=0.8, ls=":", label="11 modes, e/μ, μ = 0.3 (l4e)")
xx = np.arange(3, NMAX + 1)
a.plot(xx, np.log(20) - np.log(xx), color=INK2, ls="--", lw=1, label="log 20 − log N (ceiling)")
a.plot(xx, np.log(11) - np.log(xx), color=INK2, ls="-.", lw=0.8, label="log 11 − log N")
a.axhline(0.02, color=INK2, ls=":", lw=0.8)
a.set_xlabel("N"); a.set_ylabel("S_K plateau − log N  [nats]")
a.set_title("(c) size of the kinetic rise (markers as (b))", fontsize=9)
a.legend(fontsize=7)

# (d) plateau-free clocks: time for S_K to rise by a fixed 0.10 / 0.25 nats (median of 3 states)
a = ax[1, 1]
ref = d["l4e_ref_tmu_dSK"]
for mu in MUS:
    f = fits[str(mu)]
    for key, rk, mk, lab in (("tmu_dSK010", "dSK0.1", "o", "0.10"), ("tmu_dSK025", "dSK0.25", "s", "0.25")):
        x = np.array([n for n, y in zip(f["N"], f[key]) if y is not None])
        y = np.array([y for y in f[key] if y is not None])
        fk = f.get(f"{key.replace('tmu_', '')}_fit_N3-{NMAX}")
        a.plot(x, y, color=COL[mu], marker=mk, ms=6, lw=1,
               label=f"μ = {mu}, ΔS_K = {lab}: N^({fk['b']:.2f} ± {fk['sigma_b']:.2f})" if fk else None)
        r = ref[rk][str(mu)]
        xs = [int(n) for n in sorted(r, key=int) if r[n] is not None and int(n) <= 7]
        a.plot(xs, [r[str(n)] for n in xs], color=COL[mu], marker=mk, ms=4, mfc="none", lw=0.7, ls=":",
               alpha=0.6)
a.set_xscale("log"); a.set_yscale("log")
a.set_xticks(Ns); a.set_xticklabels([str(n) for n in Ns]); a.minorticks_off()
a.set_xlabel("N"); a.set_ylabel("t(S_K − S_K(0) = ΔS) μ")
yt = [0.012, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07]
a.set_ylim(0.011, 0.08); a.set_yticks(yt); a.set_yticklabels([f"{v:g}" for v in yt])
a.set_title("(d) time to a fixed S_K rise × μ, median of 3 states (dotted: 11 modes)", fontsize=9)
a.legend(fontsize=6.5, loc="center", bbox_to_anchor=(0.5, 0.31))

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l4e2.{ext}"), dpi=150)
