"""Draw c6g.png / c6g.pdf from c6g.json."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "c6g.json")))
CASES = [("B", "11", "#257de0"), ("A", "11", "#f47230"), ("B", "28", "#00b894"), ("A", "28", "#f2a600")]
INK, INK2 = "#191919", "#666666"

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for tr, g, col in CASES:
    rows = [r for r in R["tables"] if (r["treatment"], r["grid"], r["eps"]) == (tr, g, 1e-3)]
    N = [r["N"] for r in rows]
    ax[0].plot(N, [r["alpha"] for r in rows], color=col, lw=2)
    ax[0].annotate(f"({tr}) {g}", (N[-1], rows[-1]["alpha"]), xytext=(4, 0), textcoords="offset points",
                   color=INK, fontsize=8, va="center")
    for eps, ls in ((1e-3, "-"), (1e-2, "--")):
        rr = [r for r in R["tables"] if (r["treatment"], r["grid"], r["eps"]) == (tr, g, eps)
              and r["ratio_be_over_trotter"]]
        ax[1].plot([r["N"] for r in rr], [r["ratio_be_over_trotter"] for r in rr], color=col, lw=2, ls=ls,
                   marker="o", ms=4)
    rr = [r for r in R["tables"] if (r["treatment"], r["grid"], r["eps"]) == (tr, g, 1e-3)]
    ax[1].annotate(f"({tr}) {g}", (rr[-1]["N"], rr[-1]["ratio_be_over_trotter"]), xytext=(4, {("B", "11"): 5, ("A", "28"): -5}.get((tr, g), 0)),
                   textcoords="offset points", color=INK, fontsize=8, va="center")
for s in R.get("spectra", []):
    col = {(c[0], c[1]): c[2] for c in CASES}[(s["treatment"], s["grid"])]
    ax[0].plot(s["N"], s["full"]["half_range"], ls="none", marker="o", ms=8, mfc="white", mec=col, mew=2)
ax[0].set(xscale="log", yscale="log", xlabel="N", ylabel=r"$\alpha$ (lines) and exact $\|H-c\|$ (circles)",
          title=r"(a) block-encoding normalisation $\alpha = N a_k + \binom{N}{2}\mu\lambda_{\max}$")
ax[1].axhline(1, color=INK2, lw=1)
ax[1].set(xscale="log", yscale="log", xlabel="N", ylabel="T-eq(BE + QSP) / T-eq(Trotter), to t = 6",
          title=r"(b) cost ratio, Clifford+D measured; solid $\epsilon$=1e-3, dashed 1e-2")
for a in ax:
    a.grid(True, which="major", color="#e6e6e6", lw=0.8)
    a.set_xlim(1.8, 45)
    a.set_xticks([2, 4, 8, 16, 32])
    a.set_xticklabels(["2", "4", "8", "16", "32"])
    a.minorticks_off()
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    a.title.set_fontsize(9)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"c6g.{ext}"), dpi=150)
