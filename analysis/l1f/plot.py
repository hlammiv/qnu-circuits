"""Figure for L1f: leak of the pairwise product (Strang, relabeling twirl).
Reads leak_bound.json; writes l1f_leak.png / .pdf.

  python3 analysis/l1f/plot.py
"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "leak_bound.json")))
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
SCH = {"o1": ("#9dc8f7", "order 1"), "o1+twirl": ("#257de0", "order 1 + twirl"),
       "o2": ("#f69a6b", "order 2"), "o2+twirl": ("#a8460f", "order 2 + twirl")}
CASE_LS = {"A": ":", "B0": "-.", "B0.3": "-", "B1": "--"}
CASE_LB = {"A": "(A)", "B0": r"(B) $\Delta E_{\rm tol}=0$", "B0.3": r"(B) $\Delta E_{\rm tol}=0.3$",
           "B1": r"(B) $\Delta E_{\rm tol}=1$"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def dts(runs, sch):
    d = sorted(float(x) for x in runs[sch])
    return np.array(d), runs[sch]


fig, axs = plt.subplots(1, 4, figsize=(17, 4.2))
n3 = R["n3"]

# (a) max leak vs dt, all cases and schemes
ax = axs[0]
for case in CASE_LS:
    if case not in n3:
        continue
    runs = n3[case]["runs"]
    for sch, (c, lb) in SCH.items():
        d, r = dts(runs, sch)
        ax.loglog(d, [r[str(x)]["leak_max"] for x in d], CASE_LS[case], color=c, marker="o", ms=3,
                  label=lb if case == "B0.3" else None)
for case in CASE_LS:
    if case in n3:
        ax.plot([], [], CASE_LS[case], color=MUTED, label=CASE_LB[case])
ax.set_xlabel(r"$\delta t$")
ax.set_title(r"(a) max leak over $t\in[0,6]$, $N=3$", loc="left", fontsize=10)
ax.legend(fontsize=7, frameon=False)

# (b) leak vs t, (B) 0.3, dt = 0.1
ax = axs[1]
runs = n3["B0.3"]["runs"]
for sch, (c, lb) in SCH.items():
    r = runs[sch]["0.1"]
    ax.semilogy(r["series_t"], r["series_leak"], color=c, lw=1.2, label=lb)
ax.set_xlabel("t")
ax.set_title(r"(b) leak vs $t$, (B) $\Delta E_{\rm tol}=0.3$, $\delta t=0.1$", loc="left", fontsize=10)
ax.legend(fontsize=7, frameon=False)

# (c) error in A vs leak at t = 6, order 2 +/- twirl, (B) 0.3
ax = axs[2]
for sch in ("o2", "o2+twirl"):
    c, lb = SCH[sch]
    d, r = dts(runs, sch)
    ax.loglog(d, [r[str(x)]["errA_T"] for x in d], "-", color=c, marker="o", ms=3, label=lb + r": error in $A$")
    ax.loglog(d, [r[str(x)]["leak_T"] for x in d], ":", color=c, marker="s", ms=3, label=lb + r": leak")
ax.set_xlabel(r"$\delta t$")
ax.set_title(r"(c) $t=6$, (B) $\Delta E_{\rm tol}=0.3$", loc="left", fontsize=10)
ax.legend(fontsize=7, frameon=False)

# (d) N = 4
ax = axs[3]
if "n4" in R:
    for case in ("A", "B0.3"):
        if case not in R["n4"]:
            continue
        runs4 = R["n4"][case]["runs"]
        for sch, (c, lb) in SCH.items():
            if sch not in runs4:
                continue
            d, r = dts(runs4, sch)
            ax.loglog(d, [r[str(x)]["leak_max"] for x in d], CASE_LS[case], color=c, marker="o", ms=3,
                      label=lb if case == "B0.3" else None)
    ax.plot([], [], CASE_LS["A"], color=MUTED, label=CASE_LB["A"])
    ax.plot([], [], CASE_LS["B0.3"], color=MUTED, label=CASE_LB["B0.3"])
    ax.legend(fontsize=7, frameon=False)
ax.set_xlabel(r"$\delta t$")
ax.set_title(r"(d) max leak, $N=4$, 11 modes ($A_4$ twirl)", loc="left", fontsize=10)

for ax in axs:
    style(ax)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l1f_leak.{ext}"), dpi=150)
print("wrote l1f_leak.png/.pdf")
