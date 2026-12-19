"""K_LO (delta-t -> 0) of (B) on 11 modes vs N: every state (dots), max over states (lines),
the cover used in analysis/l3cd beyond N = 7 (dashed), and the l3e6/l3e7 finite-dt maxima (crosses).
Writes l3e3_k.png / .pdf next to this file."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NS = range(3, 10)
k = lambda r, key: r.get(key + "_inf", r[key])
data = {N: [json.loads(l) for l in open(os.path.join(HERE, "parts", f"lo_B_11_N{N}.jsonl"))] for N in NS}
# l3e6 / l3e7 finite-dt maxima (analysis/l3e7/RESULTS.md), pf and raw
fin = {"K_phasefixed": {3: 2.04, 4: 7.18, 5: 5.74, 6: 6.26, 7: 5.31}, "K": {3: 2.40, 4: 8.84, 5: 10.91, 6: 19.16, 7: 23.87}}
cover = {"K_phasefixed": lambda n: np.maximum(7.2, 1.15 * n), "K": lambda n: 3.41 * n}
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
rng = np.random.default_rng(0)
for ax, key, title in zip(axs, ("K_phasefixed", "K"), ("(a) phase-fixed (used)", "(b) raw")):
    for N in NS:
        v = np.array([k(r, key) for r in data[N]])
        ax.scatter(N + rng.uniform(-0.18, 0.18, len(v)), v, s=4, color="#2a78d6", alpha=0.35, lw=0)
    mx = [max(k(r, key) for r in data[N]) for N in NS]
    ax.plot(list(NS), mx, "-o", color="#2a78d6", lw=2, ms=5, label="max over states, LO")
    f = fin[key]
    ax.plot(list(f), list(f.values()), "x", color="k", ms=6, label="l3e6/l3e7, finite δt")
    n = np.linspace(3, 9, 50)
    ax.plot(n, cover[key](n), "--", color="#eb6834", lw=1.5, label="cover used beyond N = 7")
    ax.set_yscale("log"); ax.set_ylim(1e-2, 60); ax.set_xlabel("N"); ax.set_title(title, fontsize=10, loc="left")
    ax.grid(alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("K = err / δt²  (t = 6)")
axs[0].legend(fontsize=8, frameon=False, loc="lower right")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l3e3_k.{ext}"), dpi=150)
