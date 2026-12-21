"""L3i figure: l3i.png / l3i.pdf from l3i.json.
(a) FT price (T-eq, Clifford+D measured, delta 1e-10, model census) of every
    junction of the forward sweep, per register, against the block it replaces
    (W, T^dag, W^dag with the default W) and the C6c-frame junction.
(b) shared / default total to t = 6 (eps 1e-3) vs N, compiled and model census.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "l3i.json")))
COL = {"11": "#257de0", "20": "#f47230", "28": "#00b894"}
INK, INK2 = "#191919", "#666666"

fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
a = ax[0]
for key, sw in sorted(R["sweep"].items()):
    g = sw["grid"]
    rows = sw["best_rows"]
    if rows is None:
        continue
    ks = [r["k"] for r in rows]
    if sw["W"].startswith("conf"):
        a.plot(ks, [r["teq"] / 1e3 for r in rows], color=COL[g], lw=2, label=f"{g} modes, shared W")
        ref = R["default_block_teq"][g]
        a.axhline(ref / 1e3, color=COL[g], lw=1.5, ls="--")
        a.text(ks[-1], ref / 1e3, f" W T$^\\dagger$W$^\\dagger$ ({g})", color=INK2, fontsize=7, va="bottom", ha="right")
    elif sw["W"] == "C6c":
        a.plot(ks, [r["teq"] / 1e3 for r in rows], color=COL[g], lw=1, ls=":",
               label=f"{g} modes, junction in the C6c frame")
a.set_xlabel("junction k (forward sweep)")
a.set_ylabel("T-eq per register (10$^3$)")
a.set_title("(a) one junction vs the block it replaces", fontsize=10, color=INK)
a.legend(fontsize=7, frameon=False)
a.set_ylim(bottom=0)

b = ax[1]
for g in ("11", "20", "28"):
    rows = sorted([r for r in R["rows"] if r["case"] == f"(A) {g}" and r["eps"] == 1e-3], key=lambda r: r["N"])
    if not rows:
        continue
    Ns = [r["N"] for r in rows]
    b.plot(Ns, [r["ratio_CD_meas"] for r in rows], color=COL[g], lw=2, marker="o", ms=4,
           label=f"(A) {g}, compiled census")
    b.plot(Ns, [r["ratio_CD_meas_modelcensus"] for r in rows], color=COL[g], lw=1.5, ls="--",
           label=f"(A) {g}, model census")
b.set_xscale("log", base=2)
b.set_xlabel("N")
b.set_ylabel("total T-eq: shared W / default")
b.set_title("(b) totals to t = 6, $\\epsilon$ = 1e-3, Clifford+D meas.", fontsize=10, color=INK)
b.axhline(1, color=INK2, lw=0.8)
b.set_ylim(0.4, 1.05)
b.legend(fontsize=7, frameon=False, ncol=1)
for x in ax:
    x.spines[["top", "right"]].set_visible(False)
    x.grid(alpha=0.25, lw=0.5)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l3i.{ext}"), dpi=160)
