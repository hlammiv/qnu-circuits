"""NTA figure: nta.png / nta.pdf from parts/*.json and nta.json.
(a) NT SUM per register and twirl point by piece (W + W^dag, flags + flags^dag, or one shared-W junction
    in place of W T^dag W^dag), default C6c / c10f W, NT beam W, NT shared W; 11 / 20 / 28 modes.
(b) NT SUM per order-2 step / default step vs N (11 / 20 / 28 modes, beam W).
(c) NT totals to t = 6 at eps = 1e-2, (A) / (B) vs N, default and beam W (11 / 20 / 28 modes).
"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = os.path.join(HERE, "parts")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#dddddd"
COL = {"11": BLUE, "20": ORANGE, "28": AQUA}


def get(name):
    p = os.path.join(PARTS, name)
    return json.load(open(p)) if os.path.exists(p) else None


R = json.load(open(os.path.join(HERE, "nta.json")))
grids = [g for g in ("11", "20", "28") if g in R["laws"]]
fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))

# (a) per-register point pieces
a = ax[0]
xt, xl = [], []
x = 0
for g in grids:
    bd = get(f"breakdown_{g}.json")
    wb = get(f"wbeam_{g}.json")["best"]
    if bd is None:
        continue
    pr = get(f"pairs_{g}.json")
    bars = [("dflt", 2 * bd["W"], 2 * bd["flags"]), ("beam", 2 * wb["W"], 2 * wb["flags"])]
    if pr:
        ok = [r for r in pr["rows"] if "failed" not in r]
        best = min(ok, key=lambda r: r["score"])
        bars.append(("shared", min(min(r["junctions"]) for r in ok), 2 * best["flags"]))
    for name, w, f in bars:
        a.bar(x, w, width=0.8, color=COL[g], edgecolor="white", linewidth=2)
        a.bar(x, f, bottom=w, width=0.8, color=COL[g], alpha=0.4, edgecolor="white", linewidth=2)
        a.text(x, w + f + 6, f"{w + f}", ha="center", va="bottom", fontsize=8, color=INK)
        xt.append(x)
        xl.append(f"{g}\n{name}")
        x += 1
    x += 0.6
a.set_xticks(xt)
a.set_xticklabels(xl, fontsize=7)
a.set_ylabel("NT SUM per register and point")
a.set_title("(a) W (solid) + flags (light), before fusion; 11 / 20 / 28 modes", fontsize=10, loc="left")
a.grid(axis="y", color=GRID, lw=0.6)
a.set_axisbelow(True)

# (b) per-step ratio vs N
b = ax[1]
Ns = list(range(2, 129))
for g in grids:
    lw = R["laws"][g]
    d, n = lw["default"], lw["beam"]
    b.plot(Ns, [(n["a"] * N + n["b"] * math.comb(N, 2)) / (d["a"] * N + d["b"] * math.comb(N, 2)) for N in Ns],
           color=COL[g], lw=2, label=f"{g} modes")
b.set_xscale("log")
b.set_xlabel("N")
b.set_ylabel("NT SUM per step, beam W / default W")
b.set_title("(b) per order-2 step", fontsize=10, loc="left")
b.grid(color=GRID, lw=0.6)
b.legend(frameon=False, fontsize=8)

# (c) A/B totals
c = ax[2]
for g in grids:
    rr = sorted((r for r in R["rows"] if r["grid"] == g and r["eps"] == 1e-2 and r.get("A_over_B_old")),
                key=lambda r: r["N"])
    c.plot([r["N"] for r in rr], [r["A_over_B_old"] for r in rr], color=COL[g], lw=2, ls="--")
    c.plot([r["N"] for r in rr], [r["A_over_B_new"] for r in rr], color=COL[g], lw=2, label=f"{g} modes")
c.axhline(1, color=INK2, lw=1)
c.set_xscale("log")
c.set_yscale("log")
c.set_xlabel("N")
c.set_ylabel("NT SUM to t = 6, (A) / (B)")
c.set_title("(c) totals, eps = 1e-2, (B) C10h (dashed: default W)", fontsize=10, loc="left")
c.grid(color=GRID, lw=0.6)
c.legend(frameon=False, fontsize=8)
for s in ax:
    for sp in ("top", "right"):
        s.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "nta.png"), dpi=150)
fig.savefig(os.path.join(HERE, "nta.pdf"))
