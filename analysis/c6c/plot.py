"""Figure for C6c: cheaper W for the collective step.
Reads costs.json and junction.json; writes c6c.png / .pdf.

  python3 analysis/c6c/plot.py
"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(os.path.join(HERE, "costs.json")))
J = json.load(open(os.path.join(HERE, "junction.json")))
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
VAR = {"C6": ("#c9c9c9", "C6 (as in M1)"), "fuse": ("#9dc8f7", "+ SUM fusion"),
       "prune": ("#5a9bd8", "+ pruned flags"), "C6c": ("#a8460f", "C6c W (all)")}
PAIR = "#f69a6b"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


fig, axs = plt.subplots(1, 4, figsize=(17, 4.2))

# (a), (b): per-register cost of one point, by grid and variant
for ax, mode, key, ylab, title in ((axs[0], "nt", "sum", "SUM per register per point",
                                    "(a) near term"),
                                   (axs[1], "ft", "T", r"$T$ per register per point",
                                    "(b) fault tolerant")):
    grids = ["11", "28", "35"]
    x = np.arange(len(grids))
    w = 0.2
    for i, v in enumerate(VAR):
        vals = [C["A"][f"{g} {mode} {v}"]["point"][key] for g in grids]
        c, lb = VAR[v]
        b = ax.bar(x + (i - 1.5) * w, vals, w, color=c, label=lb)
        for xx, vv in zip(x + (i - 1.5) * w, vals):
            ax.text(xx, vv, f"{vv}", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(x, [f"{g} modes" for g in grids])
    ax.set_ylabel(ylab)
    ax.set_title(title, loc="left", fontsize=10)
    style(ax)
axs[0].legend(fontsize=7, frameon=False, loc="upper left")

# (c): order-2 step on 11 modes vs N, NT SUM, with the pairwise product
ax = axs[2]
Ns = np.array([2, 3, 4])
for v, ls in (("C6", "-"), ("C6c", "-")):
    y = [C["B"][f"nt order2 N{N} {v}"]["sum"] for N in Ns]
    c, lb = VAR[v]
    ax.plot(Ns, y, ls, color=c if v != "C6" else MUTED, marker="o", ms=4, label=lb)
    for N, yy in zip(Ns, y):
        ax.text(N, yy * 1.03, f"{yy}", ha="center", fontsize=7, color=INK)
kin = 13
Nf = np.linspace(2, 4, 50)
ax.plot(Nf, 920 * (Nf * (Nf - 1) - 1) + kin * Nf, "--", color=PAIR,
        label=r"pairwise, $920\,(2\binom{N}{2}-1)$ (leaks)")
ax.set_xticks(Ns)
ax.set_xlabel(r"$N$")
ax.set_ylabel("SUM per second-order step")
ax.set_title("(c) 11 modes, order-2 step (kg)", loc="left", fontsize=10)
ax.legend(fontsize=7, frameon=False, loc="upper left")
style(ax)

# (d): goal 1, the merged junction vs two W
ax = axs[3]
r = J["nt"]
items = [("C6\nF$^\\dagger$W T$^\\dagger$W$^\\dagger$F", r["C6"]["reference"]["sum"], VAR["C6"][0]),
         ("C6c\nsame,\ncheaper W", r["C6c"]["reference"]["sum"], VAR["C6c"][0])]
for tag, lab in (("two_row_4", "merged,\n2 rows\n+ flags"), ("two_row_5", "merged,\n2 rows,\nflags inside")):
    # best start frame (C6 or C6c W), median over the junctions after the first
    v = min(int(np.median([x["sum"] for x in r[w][tag][1:]]))
            + (2 * r[w]["flags_sum"] if tag == "two_row_4" else 0) for w in ("C6", "C6c"))
    items.append((lab, v, "#5a9bd8"))
items.append(("literal J\n(all\ncolumns)", r["C6"]["literal"]["cost_model"], PAIR))
x = np.arange(len(items))
ax.bar(x, [i[1] for i in items], 0.6, color=[i[2] for i in items])
for xx, (_, v, _) in zip(x, items):
    ax.text(xx, v * 1.08, f"{v}", ha="center", fontsize=7, color=INK)
ax.set_yscale("log")
ax.set_xticks(x, [i[0] for i in items], fontsize=6.5)
ax.set_ylabel("SUM per register per junction")
ax.set_title("(d) junction between two points, 11 modes", loc="left", fontsize=10)
style(ax)

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"c6c.{ext}"), dpi=160)
