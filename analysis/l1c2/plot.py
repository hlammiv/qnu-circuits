"""Figure for L1c2: FT cost of the assembled (B) Trotter step.
Reads l1c2.json; writes l1c2.png / .pdf.

  python3 analysis/l1c2/plot.py
"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "l1c2.json")))
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
PIECE = {"adder": "#bdbdbd", "flavor": "#f69a6b", "S": "#7a7a7a", "Phi, trees": "#9dc8f7"}
GROUP = {"adder": "adder", "adder^dag": "adder", "flavor": "flavor", "flavor_head": "flavor",
         "flavor_tail": "flavor", "S": "S", "S^dag": "S", "Phi": "Phi, trees",
         "Phi^dag": "Phi, trees", "T": "Phi, trees", "T^dag": "Phi, trees"}
VCOL = {"c5w": "#a8460f", "flags": "#f69a6b", "single": "#e3b48f", "exact": "#9dc8f7",
        "mbu walk": "#6a9fd8", "mbu": "#2f6db5", "mbu single": "#1b3f6b", "mbu+neg": "#7a7a7a"}
VLAB = {"c5w": "C5w (committed)", "flags": "+ C2 flags kinetic", "single": "single-level lines",
        "exact": "exact (no meas.)", "mbu walk": "MBU, walk kinetic", "mbu": "MBU + flagsq",
        "mbu single": "MBU + flagsq, single-level", "mbu+neg": "MBU + flagsq + C+T negation"}
WIN = ("0.0", "0.3", "1.0")


def style(ax, axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


fig, axs = plt.subplots(1, 3, figsize=(17, 4.4))

# (a) one pair term: T by piece
ax = axs[0]
pv = ("c5w", "exact", "mbu", "mbu+neg")
pc = R.get("pieces", {})
x, labels, w = [], [], 0.8
xi = 0
for dE in WIN:
    for v in pv:
        rec = pc.get(f"{dE}/general/{v}")
        if rec is None:
            continue
        bottom = 0
        for g, col in PIECE.items():
            val = sum(p["T"] for nm, p in rec["pieces"].items() if GROUP.get(nm) == g)
            ax.bar(xi, val, w, bottom=bottom, color=col, edgecolor="white", lw=1,
                   label=g if xi == 0 else None)
            bottom += val
        ax.text(xi, bottom + 6, f"{int(bottom)}", ha="center", fontsize=7, color=INK)
        x.append(xi)
        labels.append(v)
        xi += 1
    xi += 0.6
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
for j, dE in enumerate(WIN):
    ax.text(j * (len(pv) + 0.6) + (len(pv) - 1) / 2, -0.26, rf"$\Delta E_{{\rm tol}}={dE}$",
            transform=ax.get_xaxis_transform(), ha="center", fontsize=8, color=INK)
ax.set_ylabel("T per pair term")
ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
ax.set_title("(a) one (B) pair term, 11 modes: T by piece", loc="left", fontsize=10)
ax.legend(fontsize=7, frameon=False)
style(ax)

# (b) per Trotter step: T
ax = axs[1]
st = R.get("step", {})
sv = ("c5w", "flags", "exact", "mbu walk", "mbu")
cases = [(N, dE) for N in (3, 4) for dE in WIN if f"N{N}/{dE}/c5w" in st]
bw = 0.8 / len(sv)
for i, v in enumerate(sv):
    vals = [st.get(f"N{N}/{dE}/{v}", {}).get("per_step", {}).get("T", np.nan) for N, dE in cases]
    ax.bar(np.arange(len(cases)) + (i - (len(sv) - 1) / 2) * bw, vals, bw * 0.92,
           color=VCOL[v], label=VLAB[v])
ax.set_xticks(np.arange(len(cases)))
ax.set_xticklabels([f"N={N}\n{dE}" for N, dE in cases], fontsize=8)
ax.set_yscale("log")
ax.set_ylabel("T per order-2 step")
ax.set_title(r"(b) per step, N = 3, 4 at $\Delta E_{\rm tol}$ = 0, 0.3, 1", loc="left",
             fontsize=10)
ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
style(ax)

# (c) trade-off: T vs model-(ii) units per step, N = 3, dE_tol = 0
ax = axs[2]
mk = {"0.0": "o", "0.3": "s", "1.0": "^"}
for v in ("c5w", "flags", "single", "exact", "mbu walk", "mbu", "mbu single", "mbu+neg"):
    for dE in WIN:
        r = st.get(f"N3/{dE}/{v}")
        if r is None:
            continue
        ps = r["per_step"]
        ax.plot(ps["T"], ps["units_ii"], mk[dE], color=VCOL[v], ms=8, mec="white", mew=1.2,
                label=VLAB[v] if dE == "0.0" else None)
        if dE == "0.0":
            ax.annotate(v, (ps["T"], ps["units_ii"]), xytext=(5, 4), textcoords="offset points",
                        fontsize=7, color=INK)
ax.set_xscale("log")
ax.set_xlabel("T per step (N = 3)")
ax.set_ylabel("rotation units per step, model (ii)")
ax.set_title(r"(c) T vs rotations, N = 3 (o: 0, s: 0.3, $\triangle$: 1)", loc="left",
             fontsize=10)
ax.legend(fontsize=7, frameon=False, loc="upper right")
style(ax, "both")

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l1c2.{ext}"), dpi=150)
print("wrote l1c2.png/.pdf")
