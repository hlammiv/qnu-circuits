"""Figure for C10f: truncation error against the cost of one Trotter step.
Reads c10f.json (run `c10f.py combine` first); writes c10f.png / .pdf.

  python3 analysis/c10f/plot.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "c10f.json")))
ERR = R["combine"]["errors"]
COST = R["combine"]["cost_N3"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
FAM = {"flux": ("#257de0", "o", "flux"), "full": ("#f47230", "s", "full")}
MU = {"0.05": "-", "0.3": ":"}
ZS = (2, 3, 4, 5)
DE = "B0.3"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def err(N, mu, fam, z):
    e = ERR.get(f"N{N}-mu{mu}-2D-{fam}", {}).get("err", {})
    return e.get(f"z{z}")


def cost(fam, z, which, key):
    row = COST.get(f"z{z}-{fam}", {})
    if which == "B":
        return row.get(DE, {}).get(key)
    return row.get(which, {}).get(key)


fig, axs = plt.subplots(2, 3, figsize=(15, 8.6))

# (a) error vs z_max, N = 3 (2D), both mu; 3D for reference (thin)
ax = axs[0, 0]
for fam, (c, m, lab) in FAM.items():
    for mu, ls in MU.items():
        zz = [z for z in ZS if err(3, mu, fam, z) is not None]
        ax.plot(zz, [err(3, mu, fam, z) for z in zz], ls=ls, marker=m, color=c, lw=2, ms=7,
                label=f"2D {lab}, μ = {mu}")
ax.set_yscale("log")
ax.set_xticks(ZS)
ax.set_xlabel("z_max")
ax.set_ylabel("max_t |O − O_ref|  (N = 3)")
ax.set_title("(a) truncation error, N = 3", loc="left", color=INK)
ax.legend(frameon=False, fontsize=8)
style(ax)

# (b), (c) cost per order-2 step, N = 3
for ax, key_b, key_a, ttl, yl in ((axs[0, 1], "nt_sum", "A_nt", "(b) near term", "SUM per step"),
                                  (axs[0, 2], "ft_T", "A_ft", "(c) fault tolerant", "T per step")):
    for fam, (c, m, lab) in FAM.items():
        zz = [z for z in ZS if cost(fam, z, "B", key_b) is not None]
        ax.plot(zz, [cost(fam, z, "B", key_b) for z in zz], "-", marker=m, color=c, lw=2, ms=7,
                label=f"(B) {lab}")
        k = "sum" if key_a == "A_nt" else "T"
        zz = [z for z in ZS if cost(fam, z, key_a, k) is not None]
        ax.plot(zz, [cost(fam, z, key_a, k) for z in zz], "--", marker=m, color=c, lw=2, ms=7,
                mfc="white", label=f"(A) {lab}")
        for z in (3, 4):
            v = cost(fam, z, "B", key_b)
            if v is not None:
                ax.annotate(f"{v:,}", (z, v), textcoords="offset points", xytext=(6, -10),
                            fontsize=7, color=INK)
    ax.set_yscale("log")
    ax.set_xticks(ZS)
    ax.set_xlabel("z_max")
    ax.set_ylabel(yl + ", N = 3, order 2")
    ax.set_title(ttl + ": cost per Trotter step", loc="left", color=INK)
    ax.legend(frameon=False, fontsize=8)
    style(ax)

# (d)-(f) error vs cost per step
for ax, (which, key, xl, ttl) in zip(axs[1], (("B", "nt_sum", "(B) SUM per step", "(d)"),
                                             ("B", "ft_units", "(B) FT rotation units per step", "(e)"),
                                             ("A_nt", "sum", "(A) SUM per step", "(f)"))):
    for fam, (c, m, lab) in FAM.items():
        for mu, ls in MU.items():
            pts = [(cost(fam, z, which, key), err(3, mu, fam, z), z) for z in ZS]
            pts = [p for p in pts if p[0] is not None and p[1] is not None]
            if not pts:
                continue
            ax.plot([p[0] for p in pts], [p[1] for p in pts], ls=ls, marker=m, color=c, lw=2,
                    ms=7, label=f"{lab}, μ = {mu}")
            if mu == "0.05":
                for x, y, z in pts:
                    ax.annotate(f"z{z}", (x, y), textcoords="offset points", xytext=(5, 4),
                                fontsize=7, color=MUTED)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xl + " (N = 3, order 2)")
    ax.set_ylabel("truncation error (N = 3)")
    ax.set_title(f"{ttl} error vs {xl}", loc="left", color=INK)
    ax.legend(frameon=False, fontsize=8)
    style(ax)

fig.text(0.01, 0.005, "2D grids. Error: max_t |O − O_ref| against the family's largest grid "
         "(c10). (B) at ΔE_tol = 0.3, rank fits; FT = MBU pair term + walk kinetic; "
         "rotation units = model (ii) (single 1, general 2, non-diagonal 2). (A) = C6c collective step.", fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.02, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"c10f.{ext}"), dpi=150)
print("wrote c10f.png/.pdf")
