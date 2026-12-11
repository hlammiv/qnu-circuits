"""Figure for C5h: a cheaper flavor stage for the (B) pair term.
Reads c5h.json; writes c5h.png / .pdf.

  python3 analysis/c5h/plot.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "c5h.json")))
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
PIECE = {"adder": "#bdbdbd", "Phi, S": "#7a7a7a", "trees": "#9dc8f7", "flavor": "#f69a6b"}
GROUP = {"adder": "adder", "adder^dag": "adder", "Phi": "Phi, S", "Phi^dag": "Phi, S",
         "S": "Phi, S", "S^dag": "Phi, S", "T": "trees", "T^dag": "trees", "flavor": "flavor",
         "flavor_head": "flavor", "flavor_tail": "flavor"}
OLD, NEW = "#a8460f", "#2f6db5"
WIN = ("0.0", "0.3", "1.0")


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def stacked(ax, mode, key, oldname, ylab, title):
    pr = R.get("pair", {})
    xi, xs, labs = 0, [], []
    for dE in WIN:
        for v, lab in ((oldname, "C5w" if mode == "nt" else "L1c2"),
                       ("support+junction", "C5h")):
            rec = pr.get(f"{dE}/{mode}/{v}")
            if rec is None:
                continue
            bottom = 0
            for g, col in PIECE.items():
                val = sum(p[key] for nm, p in rec["pieces"].items() if GROUP.get(nm) == g)
                ax.bar(xi, val, 0.8, bottom=bottom, color=col, edgecolor="white", lw=2,
                       label=g if xi == 0 else None)
                bottom += val
            ax.text(xi, bottom * 1.01, f"{int(round(bottom))}", ha="center", va="bottom",
                    fontsize=8, color=INK)
            xs.append(xi)
            labs.append(lab)
            xi += 1
        xi += 0.6
    ax.set_xticks(xs)
    ax.set_xticklabels(labs, fontsize=8)
    for j, dE in enumerate(WIN):
        ax.text(j * 2.6 + 0.5, -0.13, rf"$\Delta E_{{\rm tol}}={dE}$",
                transform=ax.get_xaxis_transform(), ha="center", fontsize=8, color=INK)
    ax.set_ylabel(ylab)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    ax.set_title(title, loc="left", fontsize=10)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    style(ax)


def per_step(ax, old, new, key, ylab, title):
    st = R.get("step", {})
    cases = [(N, dE) for N in (3, 4) for dE in WIN if f"N{N}/{dE}/{old}" in st]
    for i, (N, dE) in enumerate(cases):
        o = st[f"N{N}/{dE}/{old}"]["per_step"][key]
        n_ = st.get(f"N{N}/{dE}/{new}", {}).get("per_step", {}).get(key)
        ax.bar(i - 0.2, o, 0.38, color=OLD, label="C5w / L1c2" if i == 0 else None)
        if n_ is not None:
            ax.bar(i + 0.2, n_, 0.38, color=NEW, label="C5h" if i == 0 else None)
            ax.text(i + 0.2, n_ * 1.01, f"{n_ / o:.2f}x", ha="center", va="bottom", fontsize=7,
                    color=INK)
    ax.set_xticks(range(len(cases)))
    ax.set_xticklabels([f"N={N}\n{dE}" for N, dE in cases], fontsize=8)
    ax.set_ylabel(ylab)
    ax.set_title(title, loc="left", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    style(ax)


fig, axs = plt.subplots(2, 2, figsize=(13, 8.2))
stacked(axs[0, 0], "nt", "sum", "c5w", "SUM per pair term",
        "(a) one (B) pair term, near-term: SUM by piece")
stacked(axs[0, 1], "ft", "T", "c5w", "T per pair term",
        "(b) one (B) pair term, FT (MBU): T by piece")
per_step(axs[1, 0], "c5w nt", "c5h nt", "sum", "SUM per Trotter step",
         r"(c) assembled (B) step, near-term SUM (N, $\Delta E_{\rm tol}$)")
per_step(axs[1, 1], "l1c2 mbu", "c5h mbu", "T", "T per Trotter step",
         r"(d) assembled (B) step, FT (MBU, walk kinetic) T (N, $\Delta E_{\rm tol}$)")
fig.tight_layout(h_pad=2.5)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"c5h.{ext}"), dpi=150)
print("wrote c5h.png/.pdf")
