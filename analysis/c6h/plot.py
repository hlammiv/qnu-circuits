"""C6h figure: c6h.png / c6h.pdf from c6h.json.
(a) one pair layer (group 2) vs N: FT T-eq (delta 1e-10) and NT SUM, pairwise vs count register.
(b) FT T-eq per order-2 (A) step vs N (11 / 20 modes), pairwise vs count pair layers;
    (B) at dE_tol = 0.3 for reference.
(c) FT totals to t = 6 (eps 1e-3, max-state K) vs N on 11 / 20 modes: (A) pairwise, (A) count, (B).
(d) (B) at dE_tol = 0: FT T-eq per step, pairwise vs collective (shared W, pairwise / count layers).
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = json.load(open(os.path.join(HERE, "c6h.json")))
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2 = "#191919", "#666666"
T_RZ = 4.5 + 6.36 * 20.959    # CD measured R_Z at delta 1e-10 (log3 1e10 = 20.959)


def teq_layer(c):
    return c["T"] + 4 * c["zeta9"] + 2 * T_RZ * (c["single"] + c["general"])


fig, ax = plt.subplots(2, 2, figsize=(10.5, 8))
# (a)
a = ax[0, 0]
lay = R["layer_census"]
Ns = [r["N"] for r in lay]
a.plot(Ns, [teq_layer(r["pair_ft_g1"]) for r in lay], color=BLUE, lw=2, ls="--", label="FT T-eq, pairwise")
a.plot(Ns, [teq_layer(r["count_ft_g1"]) for r in lay], color=BLUE, lw=2, label="FT T-eq, count register")
a.plot(Ns, [r["pair_nt_g1"]["sum"] for r in lay], color=ORANGE, lw=2, ls="--", label="NT SUM, pairwise")
a.plot(Ns, [r["count_nt_g1"]["sum"] for r in lay], color=ORANGE, lw=2, label="NT SUM, count register")
a.set_xscale("log")
a.set_yscale("log")
a.set_xlabel("N")
a.set_ylabel("cost of one pair layer (group 2)")
a.set_title("(a) one collective pair layer", fontsize=10, color=INK)
a.legend(fontsize=7, frameon=False)
# (b)
a = ax[0, 1]
for g, col in (("11", BLUE), ("20", ORANGE)):
    rows = R["A"]["per_step"][f"ft_{g}"]
    a.plot([r["N"] for r in rows], [r["pairwise"] for r in rows], color=col, lw=2, ls="--", label=f"(A) {g}, pairwise layers")
    a.plot([r["N"] for r in rows], [r["count"] for r in rows], color=col, lw=2, label=f"(A) {g}, count register")
a.set_xscale("log")
a.set_yscale("log")
a.set_xlabel("N")
a.set_ylabel("FT T-eq per order-2 step")
a.set_title("(b) (A) step, shared W, $\\delta=10^{-10}$", fontsize=10, color=INK)
a.legend(fontsize=7, frameon=False)
# (c)
a = ax[1, 0]
for g, col in (("11", BLUE), ("20", ORANGE)):
    rows = [r for r in R["A"]["totals"][g] if r["eps"] == 1e-3]
    N = [r["N"] for r in rows]
    a.plot(N, [r["Teq_pairwise"] for r in rows], color=col, lw=2, ls="--", label=f"(A) {g}, pairwise layers")
    a.plot(N, [r["Teq_count"] for r in rows], color=col, lw=2, label=f"(A) {g}, count register")
    a.plot(N, [r["Teq_B"] for r in rows], color=col, lw=1.2, ls=":", marker="o", ms=3, label=f"(B) {g}, $\\Delta E_{{\\rm tol}}=0.3$")
a.set_xscale("log")
a.set_yscale("log")
a.set_xlabel("N")
a.set_ylabel("FT T-eq to t = 6")
a.set_title("(c) totals, $\\varepsilon=10^{-3}$, max-state K", fontsize=10, color=INK)
a.legend(fontsize=7, frameon=False, ncol=1)
# (d)
a = ax[1, 1]
ps = R["B0"]["per_step"]
for g, col in (("11", BLUE), ("20", ORANGE)):
    rows = ps.get(g, [])
    if not rows:
        continue
    N = [r["N"] for r in rows]
    a.plot(N, [r["pair_ft"] for r in rows], color=col, lw=2, ls="--", label=f"{g}: pairwise (C5k2)")
    key = "coll_ft_shared" if "coll_ft_shared" in rows[0] else "coll_ft_C6cW"
    lab = "shared W" if key == "coll_ft_shared" else "C6c W"
    if key in rows[0]:
        a.plot(N, [r[key] for r in rows], color=col, lw=1.5, ls="-.", label=f"{g}: collective, {lab}")
        a.plot(N, [r[key + "_count"] for r in rows], color=col, lw=2, label=f"{g}: collective, {lab}, count")
a.set_xscale("log")
a.set_yscale("log")
a.set_xlabel("N")
a.set_ylabel("FT T-eq per order-2 step")
a.set_title("(d) (B) at $\\Delta E_{\\rm tol}=0$: pairwise vs collective", fontsize=10, color=INK)
a.legend(fontsize=7, frameon=False)
for x in ax.ravel():
    x.grid(True, which="major", color="#e6e6e6", lw=0.6)
    for s in ("top", "right"):
        x.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "c6h.png"), dpi=150)
fig.savefig(os.path.join(HERE, "c6h.pdf"))
