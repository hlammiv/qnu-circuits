"""Plot Q1: (a) near-term two-body gates per (B) step at N = 3, (b) FT T-equivalents
per step at eps = 1e-3.  Reads q1.json; writes q1.png / q1.pdf."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "q1.json")))
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"     # qutrit, qubit, forward baseline
INK, INK2 = "#191919", "#666666"

st, pr = R["step"], R["price"]["eps"]["0.001"]
tu = R["price"]["turro_L3d"]
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.4), gridspec_kw=dict(wspace=0.75))

rows = [("(B) step, qutrit SUM", st["nt"]["qutrit_per_step"]["sum"], BLUE),
        ("(B) step, qubit CNOT (embedded)", st["nt"]["per_step"]["cnot"], ORANGE),
        ("forward [Turro], qutrit CX", tu["qutrit_CX"], AQUA),
        ("forward [Turro], qubit CNOT", tu["qubit_CNOT_a2a"], AQUA)]
for i, (lab, v, c) in enumerate(rows[::-1]):
    a.hlines(i, 1, v, color="#dddddd", lw=1, zorder=1)
    a.plot(v, i, "o", ms=9, color=c, mec="white", mew=2, zorder=3)
    a.text(v * 1.25, i, f"{v:,.0f}", va="center", fontsize=8, color=INK)
a.set_yticks(range(len(rows)))
a.set_yticklabels([r[0] for r in rows[::-1]], fontsize=8, color=INK)
a.set_xscale("log")
a.set_xlim(5, 3e5)
a.set_xlabel("two-body entangling gates per step (log)", fontsize=8, color=INK2)
a.set_title("(a) near term, N = 3, 11 modes", loc="left", fontsize=9, color=INK)

bars = [("qutrit, Clifford+D measured", pr["qutrit_step_CD_meas"], BLUE),
        ("qutrit, Clifford+D unitary", pr["qutrit_step_CD_unit"], BLUE),
        ("qubit, RUS", pr["qubit_step_RUS"], ORANGE),
        ("qubit, Ross-Selinger", pr["qubit_step_RS"], ORANGE)]
for i, (lab, v, c) in enumerate(bars[::-1]):
    b.barh(i, v, height=0.55, color=c, edgecolor="white", lw=2)
    b.text(v * 1.02, i, f"{v:.2e}", va="center", fontsize=8, color=INK)
b.set_yticks(range(len(bars)))
b.set_yticklabels([x[0] for x in bars[::-1]], fontsize=8, color=INK)
b.set_xlim(0, 1.3 * max(x[1] for x in bars))
b.set_xlabel(r"T-equivalents per step ($\varepsilon=10^{-3}$ to $t=6$)", fontsize=8, color=INK2)
b.set_title("(b) fault tolerant", loc="left", fontsize=9, color=INK)
for ax in (a, b):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="x", alpha=0.2)
fig.savefig(os.path.join(HERE, "q1.png"), dpi=150, bbox_inches="tight")
fig.savefig(os.path.join(HERE, "q1.pdf"), bbox_inches="tight")
