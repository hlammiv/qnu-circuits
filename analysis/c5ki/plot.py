"""Figure for C5k / C5i.  Reads c5ki.json; writes c5ki.png / .pdf.

  python3 analysis/c5ki/plot.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "c5ki.json")))
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
GROUPS = [("trees", "#257de0"), ("Phi", "#f47230"), ("S", "#00b894"), ("other", "#b0b0b0")]
LADDER = [("baseline", "L3"), ("negate", "+neg"), ("negate+lookup", "+lookup"), ("C5k", "+search")]
GRIDS = [("z3-flux", "11 flux"), ("z4-flux", "20 flux"), ("z3-full", "28 full")]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[2.2, 1.2, 1.2]))
# (a) FT price per pair term, ladder, stacked by piece group (pieces priced with the
#     pair's own per-gate rates, so the stack sums to the whole-term price up to merge_1q)
ax = axes[0]
x, ticks, labs = 0, [], []
for g, gl in GRIDS:
    pr = R.get(f"pair_{g}_0.3")
    if not pr:
        continue
    base = pr["baseline"]["price"]
    for key, lab in LADDER:
        if key not in pr:
            continue
        r = pr[key]
        tot = sum(v["share"] for v in r["groups"].values())
        bottom = 0.0
        for gname, col in GROUPS:
            h = r["price"] / base * r["groups"][gname]["share"] / tot
            ax.bar(x, h, 0.75, bottom=bottom, color=col, edgecolor="white", lw=1.0,
                   label=("Φ" if gname == "Phi" else gname) if x == 0 else None)
            bottom += h
        ax.text(x, bottom + 0.01, f"{r['price'] / base:.2f}", ha="center", va="bottom",
                fontsize=7.5, color=INK)
        ticks.append(x)
        labs.append(lab)
        x += 1
    ax.text(x - 2.5, -0.15, gl, ha="center", va="top", fontsize=9, color=INK,
            transform=ax.get_xaxis_transform())
    x += 0.8
ax.set_xticks(ticks)
ax.set_xticklabels(labs, fontsize=7.5, rotation=35, ha="right")
ax.set_ylabel("FT cost per pair term / L3 baseline", color=INK)
ax.set_title("(a) one (B) pair term, ΔE_tol = 0.3, Clifford+D (meas.)", fontsize=9.5,
             color=INK, loc="left")
ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper right")
ax.set_ylim(0, 1.18)
style(ax)

# (b) totals to t = 6, eps = 1e-3, ratio after / before vs N
ax = axes[1]
rows = R.get("totals", {}).get("rows", [])
for (case, col) in (("(B) 11 walk", "#257de0"), ("(B) 20", "#f47230"), ("(B) 28", "#00b894")):
    rr = sorted((r for r in rows if r["case"] == case), key=lambda r: r["N"])
    if not rr:
        continue
    ax.plot([r["N"] for r in rr], [r["CD_meas"]["ratio"] for r in rr], "-o", color=col, lw=2,
            ms=5, label=case[4:].replace(" walk", ""))
ax.set_xscale("log", base=2)
ax.set_xlabel("N", color=INK)
ax.set_ylabel("total T-eq, after / before", color=INK)
ax.set_title("(b) totals to t = 6, ε = 1e-3", fontsize=9.5, color=INK, loc="left")
ax.legend(frameon=False, fontsize=8, title="modes", title_fontsize=8)
style(ax)

# (c) C5i: OMP engine wall time
ax = axes[2]
xs, labs2 = [], []
i = 0
for g, gl in GRIDS:
    f = R.get(f"fft_{g}")
    if not f:
        continue
    ax.bar(i - 0.2, f["build_dense_s"], 0.38, color="#b0b0b0", label="dense" if i == 0 else None)
    ax.bar(i + 0.2, f["build_fft_s"], 0.38, color="#257de0", label="FFT" if i == 0 else None)
    xs.append(i)
    labs2.append(gl)
    i += 1
f = R.get("fft_z3-full")
if f and "search_fft_s" in f:
    ax.bar(i - 0.2, f["search_dense_s_l2d"], 0.38, color="#b0b0b0")
    ax.bar(i + 0.2, f["search_fft_s"], 0.38, color="#257de0")
    xs.append(i)
    labs2.append("28 full\nflag search")
ax.set_yscale("log")
ax.set_xticks(xs)
ax.set_xticklabels(labs2, fontsize=8)
ax.set_ylabel("wall time [s], one thread", color=INK)
ax.set_title("(c) sparse fits: dense vs FFT OMP", fontsize=9.5, color=INK, loc="left")
ax.legend(frameon=False, fontsize=8)
style(ax)

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"c5ki.{ext}"), dpi=160)
