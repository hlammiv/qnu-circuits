"""Figure for C5w: the cheaper state preparation W.
Reads c5w.json; writes c5w.png / .pdf.

  python3 analysis/c5w/plot.py
"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "c5w.json")))
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
PIECE = {"adder": "#bdbdbd", "W": "#2f6db5", "Phi": "#9dc8f7", "S": "#7a7a7a",
         "flavor": "#f69a6b"}
OLD, NEW = "#a8460f", "#2f6db5"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


fig, axs = plt.subplots(1, 5, figsize=(22, 4.3))

# (a) one pair term by piece, old vs new
ax = axs[0]
keys = [k for k in ("A", "B0.0", "B0.3", "B1.0") if k in R.get("pair", {})]
lab = {"A": "(A)", "B0.0": "(B) 0", "B0.3": "(B) 0.3", "B1.0": "(B) 1"}
x = np.arange(len(keys))
w = 0.38
for off, which in ((-w / 2 - 0.01, "old_pieces"), (w / 2 + 0.01, "new_pieces")):
    bottom = np.zeros(len(keys))
    for p, col in PIECE.items():
        v = np.array([R["pair"][k][which].get(p, 0) for k in keys], dtype=float)
        ax.bar(x + off, v, w, bottom=bottom, color=col, edgecolor="white", lw=0.5,
               label=p if which == "new_pieces" else None)
        bottom += v
    for xi, b in zip(x + off, bottom):
        ax.text(xi, b + 15, f"{int(b)}", ha="center", fontsize=7, color=INK)
ax.set_xticks(x)
ax.set_xticklabels([f"{lab[k]}\nold | new" for k in keys], fontsize=8)
ax.set_ylabel("SUM per pair term")
ax.set_title("(a) one pair term, 11 modes, by piece", loc="left", fontsize=10)
ax.legend(fontsize=7, frameon=False, ncol=2)
style(ax)

# (b) ablation, one option at a time
ax = axs[1]
for dE, mk in (("0.0", "o"), ("0.3", "s"), ("1.0", "^")):
    rows = R.get("ablate", {}).get(dE)
    if not rows:
        continue
    ax.plot(range(len(rows)), [r["sum"] for r in rows], "-", marker=mk, ms=4, color=NEW,
            alpha={"0.0": 1.0, "0.3": 0.65, "1.0": 0.35}[dE], label=rf"$\Delta E_{{\rm tol}}={dE}$")
if R.get("ablate"):
    names = [r["name"] for r in next(iter(R["ablate"].values()))]
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=40, ha="right", fontsize=7)
ax.set_ylabel("SUM per pair term")
ax.set_title("(b) (B) pair term: options added in turn", loc="left", fontsize=10)
ax.legend(fontsize=7, frameon=False)
style(ax)

# (c) per Trotter step, NT SUM and FT T
ax = axs[2]
st = R.get("step", {})
cases = [(N, dE) for N in (3, 4) for dE in ("0.0", "0.3", "1.0") if f"N{N}/{dE}/nt" in st]
x = np.arange(len(cases))
o = [st[f"N{N}/{dE}/nt"]["old"]["sum"] for N, dE in cases]
n_ = [st[f"N{N}/{dE}/nt"]["new"]["sum"] for N, dE in cases]
ax.bar(x - 0.2, o, 0.38, color=OLD, label="old (C5 mux-layered)")
ax.bar(x + 0.2, n_, 0.38, color=NEW, label="new (C5w)")
for xi, a, b in zip(x, o, n_):
    ax.text(xi + 0.2, b + 100, f"{b / a:.2f}x", ha="center", fontsize=7, color=INK)
ax.set_xticks(x)
ax.set_xticklabels([f"N={N}\n{dE}" for N, dE in cases], fontsize=8)
ax.set_ylabel("NT SUM per order-2 step")
ax.set_title(r"(c) assembled (B) step, 11 modes", loc="left", fontsize=10)
ax.legend(fontsize=7, frameon=False)
style(ax)

# (d) depth vs count
ax = axs[3]
rows = R.get("depth", {}).get("0.3", [])
if rows:
    ax.plot([r["sum"] for r in rows], [r["depth2"] for r in rows], "-o", color=NEW, ms=4,
            label="whole pair term")
    for r in rows:
        ax.annotate(f"r={r['n_pivots']}", (r["sum"], r["depth2"]), fontsize=7, color=MUTED,
                    xytext=(4, 2), textcoords="offset points")
    if "pair" in R and "B0.3" in R["pair"]:
        o = R["pair"]["B0.3"]["old"]
        ax.plot([o["sum"]], [o["depth2"]], "o", color=OLD, ms=5, label="old")
ax.set_xlabel("SUM per pair term")
ax.set_ylabel("two-qutrit depth")
ax.set_title(r"(d) depth vs count, $r$ walk pivots, (B) 0.3", loc="left", fontsize=10)
ax.legend(fontsize=7, frameon=False)
style(ax)
ax.grid(True, axis="x", color=GRID, lw=0.6)

# (e) FT: non-Clifford units vs T, (A) pair term, 11 modes
ax = axs[4]
ft = R.get("ft", {})
pts = [("c5 G/C3", "Givens (C3)", OLD, "s"), ("c5 G/interleaved", "Givens (interleaved)", OLD, "D"),
       ("A old M/fit", "mux old", OLD, "o"), ("A new", "mux new", NEW, "o"),
       ("A new single-level", "mux new, single-level", NEW, "^")]
for key, lab_, col, mk in pts:
    if key in ft:
        ax.plot([ft[key]["T"]], [ft[key]["units_ii"]], mk, color=col, ms=6,
                mfc=col if "new" in key else "white", label=lab_)
ax.set_xscale("log")
ax.set_xlabel("Clifford+T T count (adder, controls)")
ax.set_ylabel("rotation units, model (ii)")
ax.set_title("(e) FT cost of one (A) pair term", loc="left", fontsize=10)
ax.legend(fontsize=7, frameon=False)
style(ax)
ax.grid(True, axis="x", color=GRID, lw=0.6)

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"c5w.{ext}"), dpi=160)
