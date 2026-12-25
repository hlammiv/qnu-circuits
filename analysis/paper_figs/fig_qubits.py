"""Paper figure: qubits against qutrits for the full step, as a break-even cost of
a qutrit gate in qubit gates, against the number of neutrinos N.

(a) Fault tolerant.  r* = qubit T / qutrit T for the single-register part of a twirl
    point (W, W^dag, T_1^dag and the frames), each side at its best (the cheaper of
    unbatched and batched across registers).  The qutrit step needs fewer T gates
    only if a qutrit T gate costs less than r* qubit T gates.  The band spans the
    qubit rotation synthesis, 41 T (repeat-until-success) to 83 T (Ross--Selinger).
      qubit: analysis/q2c/parts/batch.json (qubit_w2 W and T^dag, unbatched and
             Hamming-weight batched, per register).
      qutrit unbatched: 119 T per compiled factor, 1.07 factors per non-diagonal gate,
             3.45 factors for the frames, the junction's exact T and 4 T per zeta_9
             (analysis/l3i/parts/pg_<grid>.json, mean over junctions).
      qutrit batched: the junction's exact T and zeta_9 plus (pg diagonals + 15 frame
             diagonals) x g(N), g(N) = (layer T + 202 T per output diagonal) / N with the
             4:2 / 3:2 compressor cells (analysis/q2c/parts/batch2.json, cells_432).
    These are the conventions of analysis/q2c/RESULTS.md.
(b) Near term.  CNOT per SUM gate for the whole order-2 step, each side at its best at
    each N (pairwise or count pair layers): the native qubit step against the
    near-term qutrit step (NT beam W; pairwise layers of analysis/nta or the C6h count
    layers), analysis/q2c/parts/ntcount.json.  The qutrit step needs fewer errors only
    if a SUM gate has at most this many times the error of a CNOT gate.

Writes qubits.pdf / .png next to this file and prints the plotted values.

  python3 analysis/paper_figs/fig_qubits.py
"""
import json
import os

import numpy as np

from paper_style import plt, OI, GRID_MK, GRID_LS, GRAY, PAGE, panel, save

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(HERE, "..")
BQ = json.load(open(os.path.join(A, "q2c", "parts", "batch.json")))["qubit"]
B2 = json.load(open(os.path.join(A, "q2c", "parts", "batch2.json")))["cost2"]["cells_432"]
NC = json.load(open(os.path.join(A, "q2c", "parts", "ntcount.json")))["grids"]
PG = {g: json.load(open(os.path.join(A, "l3i", "parts", f"pg_{g}.json")))["mean"] for g in ("11", "20", "28")}

R_QUBIT = (41, 83)            # T per synthesized qubit rotation (RUS, Ross--Selinger)
T_FACTOR = 119                # T per compiled qutrit factor (Clifford+D)
F_NONDIAG = 1.07              # compiled factors per non-diagonal qutrit gate
F_FRAMES = 3.45               # compiled factors of the U_g frames per point
FRAME_DIAG = 15               # frame diagonals in the Clifford+diagonal (pg) form
T_OUTDIAG = 2 * 0.85 * T_FACTOR   # one synthesized output diagonal of a batched layer
GRIDS = (11, 20, 28)
NS_FT = sorted(int(n) for n in B2)


def g_layer(N):
    c = B2[str(N)]["general"]
    return (c["T"] + T_OUTDIAG * c["general"]) / N


def qutrit_ft(g, N):
    m = PG[str(g)]
    exact = m["nondiag_form"]["T"] + 4 * m["nondiag_form"]["zeta9"]
    unb = T_FACTOR * F_NONDIAG * (m["nondiag_form"]["nondiag"] + F_FRAMES) + exact
    bat = m["pg_form"]["T"] + 4 * m["pg_form"]["zeta9"] + (m["pg_form"]["general"] + FRAME_DIAG) * g_layer(N)
    return min(unb, bat)


def qubit_ft(g, N, R):
    q = BQ[str(g)]
    u = q["unbatched_per_register"]
    unb = sum(v["T"] + R * v["rotations"] for v in u.values())
    b = q["batched_per_register"][str(N)]
    return min(unb, b["T"] + R * b["rotations"])


def rstar(g, N):
    return [qubit_ft(g, N, R) / qutrit_ft(g, N) for R in R_QUBIT]


def nt_ratio(g, N):
    return NC[str(g)]["rows"][str(N)]["ratio_best"]


fig, axs = plt.subplots(1, 2, figsize=(PAGE, 2.5), sharey=True)
ax = axs[0]
for g in GRIDS:
    lo, hi = np.array([rstar(g, N) for N in NS_FT]).T
    ax.fill_between(NS_FT, lo, hi, color=OI[0], alpha=0.12, lw=0)
    for y in (lo, hi):
        ax.plot(NS_FT, y, color=OI[0], ls=GRID_LS[g], lw=0.9)
    ax.plot(NS_FT, np.sqrt(lo * hi), color=OI[0], ls="none", marker=GRID_MK[g], mfc="white",
            label=f"{g} modes")
    print("FT", g, {N: (round(l_, 3), round(h_, 3)) for N, l_, h_ in zip(NS_FT, lo, hi)})
ax.set_title("fault tolerant: qutrit $T$ gate in qubit $T$ gates")
panel(ax, "a")

ax = axs[1]
Nm = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
for g in GRIDS:
    ax.plot(Nm, [nt_ratio(g, N) for N in Nm], color=OI[0], ls=GRID_LS[g], lw=1.2, marker=GRID_MK[g],
            mfc="white", label=f"{g} modes")
    print("NT", g, {N: round(nt_ratio(g, N), 3) for N in Nm})
ax.set_title("near term: SUM gate in CNOT gates")
panel(ax, "b")

for ax in axs:
    ax.set_xscale("log", base=2)
    ax.set_xlim(1.6, 1300)
    ax.set_xticks([2, 8, 32, 128, 512])
    ax.set_xticklabels(["2", "8", "32", "128", "512"])
    ax.axhline(1.0, color=GRAY, lw=0.8, ls=":")
    ax.set_xlabel("neutrinos $N$")
axs[0].set_ylim(0, 2.0)
axs[0].set_ylabel("break-even cost of a qutrit gate")
axs[1].legend(loc="upper left")
fig.tight_layout(w_pad=1.0)
save(fig, HERE, "qubits")
