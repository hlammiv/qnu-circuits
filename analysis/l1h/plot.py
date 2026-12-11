"""Figure for L1h: max leak of the pairwise Strang product vs dt for the
relabeling schedules.  Reads schedules.json; writes l1h_schedules.png / .pdf.

  python3 analysis/l1h/plot.py
"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "schedules.json")))
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
SCH = {"none": ("#9a9a9a", "none (plain Strang)", "-"),
       "alt": ("#f69a6b", r"$A_N$ palindrome (24 steps; $C_3$ at $N=3$)", "-"),
       "D4": ("#9dc8f7", r"$D_4$ palindrome (16)", "--"),
       "layers-cyclic": ("#7fbf7f", "layers, rotated (3)", "--"),
       "layers": ("#1b7f3b", "layers, rotated, palindrome (6)", "-")}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    if ax.get_xscale() == "log":
        ax.set_xticks([0.05, 0.1, 0.2, 0.4])
        ax.set_xticklabels(["0.05", "0.1", "0.2", "0.4"])
        ax.minorticks_off()


def leak_vs_dt(ax, runs, title, key="leak_max"):
    for sch, (c, lb, ls) in SCH.items():
        if sch not in runs:
            continue
        d = sorted(float(x) for x in runs[sch])
        ax.loglog(d, [runs[sch][str(x)][key] for x in d], ls, color=c, marker="o", ms=3.5, lw=1.6, label=lb)
    ax.set_xlabel(r"$\delta t$")
    ax.set_title(title, loc="left", fontsize=10)


panels = []
if "n4" in R:
    for case, lb in (("A", "(A)"), ("B0.3", r"(B) $\Delta E_{\rm tol}=0.3$")):
        if case in R["n4"]:
            panels.append(("n4", case, rf"max leak, $N=4$, 11 modes, {lb}"))
fig, axs = plt.subplots(1, len(panels) + 2, figsize=(4.3 * (len(panels) + 2), 4.2))
i = 0
for sec, case, title in panels:
    leak_vs_dt(axs[i], R[sec][case]["runs"], f"({chr(97+i)}) {title}")
    i += 1
axs[0].set_ylabel(r"max$_{t\leq 6}\ \|(1-P_A)\psi\|$")
axs[0].legend(fontsize=7, frameon=False)

# leak vs t at dt = 0.1, N = 4 (A)
ax = axs[i]
runs = R["n4"]["A"]["runs"]
for sch, (c, lb, ls) in SCH.items():
    if sch in runs and "0.1" in runs[sch]:
        y = runs[sch]["0.1"]["series_leak"]
        t = 0.1 * (1 + np.arange(len(y)))
        ax.semilogy(t, y, color=c, lw=1.2, ls=ls)
ax.set_xlabel("t")
ax.set_title(rf"({chr(97+i)}) leak vs $t$, $N=4$ (A), $\delta t=0.1$", loc="left", fontsize=10)
i += 1

# N = 3: layers vs C3
ax = axs[i]
if "n3" in R:
    for case, mk in (("A", ":"), ("B0.3", "-")):
        if case not in R["n3"]:
            continue
        runs = R["n3"][case]["runs"]
        for sch in ("none", "alt", "layers", "layers-cyclic"):
            c, lb, _ = SCH[sch]
            d = sorted(float(x) for x in runs[sch])
            big = sch == "alt"                       # alt and layers coincide at N = 3: hollow markers
            ax.loglog(d, [runs[sch][str(x)]["leak_max"] for x in d], mk, color=c, marker="o",
                      ms=7 if big else 3, mfc="none" if big else c, lw=1.4)
    ax.plot([], [], ":", color=MUTED, label="(A)")
    ax.plot([], [], "-", color=MUTED, label=r"(B) $\Delta E_{\rm tol}=0.3$")
    ax.legend(fontsize=7, frameon=False)
ax.set_xlabel(r"$\delta t$")
ax.set_title(rf"({chr(97+i)}) max leak, $N=3$ (layers = $C_3$ set)", loc="left", fontsize=10)

for ax in axs:
    style(ax)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l1h_schedules.{ext}"), dpi=150)
print("wrote l1h_schedules.png/.pdf")
