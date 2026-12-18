"""Draw l2e.png / l2e.pdf from l2e.json and parts/ (run l2e.py merge first)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
COL = {"B03": "#f47230", "B0": "#00b894", "free": "#999999", "A": "#257de0"}
LAB = {"A": "(A) full", "B03": "(B) ΔE_tol=0.3", "B0": "(B) ΔE_tol=0", "free": "μ = 0 (free)"}
INK, INK2 = "#191919", "#666666"
rows = json.load(open(os.path.join(HERE, "l2e.json")))["rows"]
MUS = sorted({r["mu"] for r in rows})

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False})
fig, ax = plt.subplots(2, 3, figsize=(14, 8.2))


def band(a, key, hz, h, ratio_to=None, fill=True, **kw):
    """median (and range) over grids, N, sets, states"""
    med, lo, hi = [], [], []
    for mu in MUS:
        rs = [r for r in rows if r["mu"] == mu and r["horizon"] == hz]
        v = np.array([r[key] / r[ratio_to] if ratio_to else r[key] for r in rs])
        med.append(np.median(v)); lo.append(v.min()); hi.append(v.max())
    if fill:
        a.fill_between(MUS, lo, hi, color=COL[h], alpha=0.15, lw=0)
    a.plot(MUS, med, "o-", color=COL[h], lw=2, ms=6, **kw)


# (a)-(c) B - A relative to the interaction signal |A - free|, mu t <= 3
for a, obs, ttl in zip(ax[0], ("S", "n_e", "echo"), ("entropy S", "electron fraction n_e", "Loschmidt echo")):
    for h in ("B03", "B0"):
        band(a, f"d_{h}_{obs}", "mut3", h, ratio_to=f"sig_{obs}", label=LAB[h])
    a.axhline(1, color=INK2, lw=1, ls=":")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("μ"); a.set_ylabel("max |X_B − X_A| / max |X_A − X_free|")
    a.set_title(f"({'abc'[['S', 'n_e', 'echo'].index(obs)]}) {ttl}, μt ≤ 3", fontsize=9, color=INK, loc="left")
ax[0, 0].legend(loc="lower right")

# (d) infidelity 1 - |<A|X>|^2, mu t <= 3 (solid) and t <= 6 (dashed)
a = ax[1, 0]
for h in ("B03", "B0", "free"):
    band(a, f"infid_{h}", "mut3", h, fill=False, label=LAB[h])
    med = [np.median([r[f"infid_{h}"] for r in rows if r["mu"] == mu and r["horizon"] == "t6"]) for mu in MUS]
    a.plot(MUS, med, "--", color=COL[h], lw=1.2)
m = np.array([0.01, 0.05])
a.plot(m, 150 * m ** 2, color=INK2, lw=1, ls=":")
a.text(0.03, 150 * 0.03 ** 2 * 0.5, "∝ μ²", color=INK2, fontsize=8)
a.set_xscale("log"); a.set_yscale("log")
a.set_xlabel("μ"); a.set_ylabel("max_t (1 − |⟨ψ_A|ψ_X⟩|²)")
a.set_title("(d) infidelity to (A), median; solid μt ≤ 3, dashed t ≤ 6", fontsize=9, color=INK, loc="left")
a.legend(loc="lower right")

# (e), (f) S(t) vs mu t, one state, small and large mu
for a, mu, lt in ((ax[1, 1], 0.02, "e"), (ax[1, 2], 0.3, "f")):
    d = json.load(open(os.path.join(HERE, "l2e.json")))["example"].get(str(mu))
    if d is None:
        continue
    t = np.array(d["t"])
    for h in ("A", "B03", "B0", "free"):
        a.plot(t * mu, d[h], color=COL[h], lw=2 if h == "A" else 1.4, label=LAB[h])
    a.set_xlabel("μ t"); a.set_ylabel("S")
    a.set_title(f"({lt}) S vs μt, 20 modes, N = 4 mid, e/μ, μ = {mu}", fontsize=9, color=INK, loc="left")
ax[1, 1].legend(loc="lower right")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l2e.{ext}"), dpi=130)
