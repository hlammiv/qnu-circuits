"""Figure for L1i: max leak of the N = 5 pairwise Strang product vs dt for the
zero-gate schedules.  Reads dynamics_m11.json, dynamics_g5.json; writes
l1i_n5.png / .pdf.

  python3 analysis/l1i/plot.py
"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
SCH = {"none": ("#9a9a9a", "none (plain Strang)", "-"),
       "layers-cyclic": ("#f2a600", "layers, rotated (5)", "--"),
       "alt": ("#f47230", r"$A_5$ palindrome (120)", "-"),
       "a4-pal": ("#00b894", r"a4-pal: $A_4$ palindrome (24)", "--"),
       "a4": ("#257de0", r"a4: $A_4$ relabelings of $w_*$ (12)", "-")}


def load(sec):
    out = {}
    for suf in ("", "_A", "_B0.3"):
        p = os.path.join(HERE, f"dynamics_{sec}{suf}.json")
        if os.path.exists(p):
            out.update(json.load(open(p)))
    return out


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def leak_vs_dt(ax, runs, title):
    for sch, (c, lb, ls) in SCH.items():
        if sch not in runs:
            continue
        d = sorted(float(x) for x in runs[sch])
        ax.loglog(d, [runs[sch][str(x)]["leak_max"] for x in d], ls, color=c, marker="o", ms=4, lw=2, label=lb)
    ax.set_xticks([0.025, 0.05, 0.1, 0.2, 0.4]); ax.set_xticklabels(["0.025", "0.05", "0.1", "0.2", "0.4"]); ax.minorticks_off()
    ax.set_xlabel(r"$\delta t$")
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    style(ax)


m11, g5 = load("m11"), load("g5")
panels = []
for case, lb in (("A", "(A)"), ("B0.3", r"(B) $\Delta E_{\rm tol}=0.3$")):
    if case in m11:
        panels.append((m11[case]["runs"], rf"max leak, 11 modes, {lb}"))
if "A" in g5:
    panels.append((g5["A"]["runs"], "max leak, 5 modes ((A) = (B))"))
fig, axs = plt.subplots(1, len(panels) + 1, figsize=(4.2 * (len(panels) + 1), 4.0))
for i, (runs, title) in enumerate(panels):
    leak_vs_dt(axs[i], runs, f"({chr(97 + i)}) {title}")
axs[0].set_ylabel(r"max$_{t\leq 6}\ \|(1-P_A)\psi\|$")
axs[0].legend(fontsize=7, frameon=False)
# leak vs t, 11 modes (B), dt = 0.1
ax = axs[-1]
case = "B0.3" if "B0.3" in m11 else None
if case:
    runs = m11[case]["runs"]
    for sch, (c, lb, ls) in SCH.items():
        if sch in runs and "0.1" in runs[sch]:
            y = runs[sch]["0.1"]["series_leak"]
            ax.semilogy(0.1 * np.arange(1, len(y) + 1), y, ls, color=c, lw=1.5)
    ax.set_xlabel("$t$")
    ax.set_title(rf"({chr(97 + len(panels))}) leak vs $t$, 11 modes, (B) 0.3, $\delta t=0.1$",
                 loc="left", fontsize=10, color=INK)
    style(ax)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l1i_n5.{ext}"), dpi=150)
