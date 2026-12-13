"""Figure for L3h.  Reads l3h.json (``l3h.py``); writes l3h.png / .pdf.

Left: PG T-equivalents of one order-2 (A) step on 11 modes (eps = 1e-3) per
variant (synthesized rotations are 97-99 % of each bar).
Right: total T-equivalents to t = 6 vs N, the three (A) variants against (B) walk.

  python3 analysis/l3h/plot.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "l3h.json")))
INK, MUTED, GRIDC = "#1f1f1f", "#6b6b6b", "#e6e6e6"
COL = {"C6c": "#9a9a9a", "pg": "#257de0", "axis": "#00b894", "B": "#f47230"}
LAB = {"C6c": "C6c (L3f)", "pg": "pg frames", "axis": "axis W + pg"}
plt.rcParams.update({"font.size": 9})
EPS = 1e-3
rows = [r for r in R["totals"]["rows"] if r["eps"] == EPS]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, axis="y", color=GRIDC, lw=0.6)
    ax.set_axisbelow(True)


fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
style(a1)
style(a2)
Ns = [2, 3, 4]
V = ["C6c", "pg", "axis"]
w = 0.26
base = {}
for j, v in enumerate(V):
    xs, ys = [], []
    for i, N in enumerate(Ns):
        r = [x for x in rows if x["grid"] == "11" and x["N"] == N and x["variant"] == v][0]
        xs.append(i + (j - 1) * w)
        ys.append(r["Teq_step"] / 1e6)
        base.setdefault(N, ys[-1])
        lab = f"{ys[-1]:.1f}" if v == "C6c" else f"{ys[-1]:.1f}\n÷{base[N] / ys[-1]:.1f}"
        a1.text(xs[-1], ys[-1], lab, ha="center", va="bottom", fontsize=7, color=INK)
    a1.bar(xs, ys, w - 0.03, color=COL[v], label=LAB[v])
a1.set_xticks(range(len(Ns)), [f"N = {N}" for N in Ns])
a1.set_ylabel("T-equivalents per (A) step (millions)")
a1.set_ylim(0, 28)
a1.set_title("One order-2 (A) step, 11 modes, ε = 1e-3", fontsize=9, color=INK, loc="left")
a1.legend(fontsize=7, frameon=False, loc="upper left")

for v, ls in (("C6c", "-"), ("pg", "-"), ("axis", "-")):
    pts = sorted((r["N"], r["Teq_total"]) for r in rows if r["grid"] == "11" and r["variant"] == v)
    a2.plot(*zip(*pts), ls, marker="o", ms=6, mec="white", mew=1.2, color=COL[v], lw=2,
            label=f"(A) {LAB[v]}")
    a2.annotate(f"{pts[-1][1]:.2g}", pts[-1], textcoords="offset points", xytext=(6, -3),
                fontsize=7, color=INK)
pts = sorted((r["N"], r["B_Teq_total"]) for r in rows if r["grid"] == "11" and r["variant"] == "C6c")
a2.plot(*zip(*pts), marker="s", ms=6, mec="white", mew=1.2, color=COL["B"], lw=2, label="(B) walk (L3f)")
a2.annotate(f"{pts[-1][1]:.2g}", pts[-1], textcoords="offset points", xytext=(6, -3), fontsize=7,
            color=INK)
a2.set_yscale("log")
a2.set_xticks(Ns)
a2.set_xlim(1.7, 4.6)
a2.set_xlabel("N")
a2.set_ylabel("total T-equivalents to t = 6")
a2.set_title("Totals (PGb/kind5, ζ9 = 39 T assumed)", fontsize=9, color=INK, loc="left")
a2.legend(fontsize=7, frameon=False, loc="center right")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l3h.{ext}"), dpi=180)
