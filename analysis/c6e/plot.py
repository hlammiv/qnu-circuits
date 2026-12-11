"""Figure for C6e: second-order Trotter error at t = 6 of the collective step
(group orderings) and of the pairwise product, vs dt, for N = 2, 3, 4.
Reads order2.json; writes c6e_order2.png / .pdf.

  python3 analysis/c6e/plot.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "order2.json")))
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
COL = {"collective/kg": ("#257de0", "collective, (k,g) order (default)", "-"),
       "collective/gk": ("#9dc8f7", "collective, (g,k) order", "--"),
       "collective/stride": ("#1b7f3b", "collective, k stride order", "-."),
       "collective/random": ("#7fbf7f", "collective, random order", ":"),
       "pairwise": ("#a8460f", r"pairwise, error in $A$", "-"),
       "pairwise/layers-fixed": ("#f69a6b", r"pairwise, layered pair order, error in $A$", "--")}
NCOL = {"n2": "#9a9a9a", "n3": "#257de0", "n4s": "#7fbf7f", "n4": "#1f1f1f"}
NLAB = {"n2": "N=2 (11 modes)", "n3": "N=3 (11 modes)", "n4s": "N=4 (5 modes)", "n4": "N=4 (11 modes)"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    if ax.get_xscale() == "log" and ax is not axs[-1]:
        ax.set_xticks([0.05, 0.1, 0.2, 0.4])
        ax.set_xticklabels(["0.05", "0.1", "0.2", "0.4"])
        ax.minorticks_off()


def err(row, key):
    return row["errA_T"] if key.startswith("pairwise") else row["err_T"]


secs = [s for s in ("n2", "n3", "n4", "n4s") if s in R]
fig, axs = plt.subplots(1, len(secs) + 1, figsize=(4.1 * (len(secs) + 1), 4.2))
for ax, sec in zip(axs, secs):
    for key, (c, lb, ls) in COL.items():
        runs = R[sec]["runs"].get(key)
        if not runs:
            continue
        d = sorted(float(x) for x in runs)
        ax.loglog(d, [err(runs[str(x)], key) for x in d], ls, color=c, marker="o", ms=3.5, lw=1.5, label=lb)
    ax.set_xlabel(r"$\delta t$")
    ax.set_title(f"({chr(97 + secs.index(sec))}) error at t=6, {NLAB[sec]}", loc="left", fontsize=10)
axs[0].set_ylabel(r"$\|\psi(6)-\psi_{\rm exact}(6)\|$")
axs[0].legend(fontsize=7, frameon=False)

# ratio to the pairwise error in A at dt = 0.1, vs N
ax = axs[-1]
main = [c for c in ("n2", "n3", "n4") if c in R]          # 11 modes, connected
xpos = {"n2": 2, "n3": 3, "n4": 4, "n4s": 4.25}               # 5-mode N = 4: separate marker
for key, (c, lb, ls) in COL.items():
    if key == "pairwise":
        continue

    def ratio(sec):
        runs = R[sec]["runs"]
        return (err(runs[key]["0.1"], key) / err(runs["pairwise"]["0.1"], "pairwise")
                if key in runs and "0.1" in runs[key] else float("nan"))
    ax.plot([xpos[c_] for c_ in main], [ratio(c_) for c_ in main], ls, color=c, marker="o", ms=4, lw=1.3)
    if "n4s" in R:
        ax.plot([xpos["n4s"]], [ratio("n4s")], color=c, marker="D", ms=5, mfc="none", ls="none")
ax.axhline(1.0, color=COL["pairwise"][0], lw=1.0)
ax.set_yscale("log")
ax.set_yticks([0.25, 0.5, 1, 2, 4])
ax.set_yticklabels(["0.25", "0.5", "1", "2", "4"])
ax.minorticks_off()
ax.set_xticks([2, 3, 4])
ax.set_xlabel("N (lines: 11 modes; open diamonds: N = 4 on 5 modes)", fontsize=8)
ax.set_ylabel("error / pairwise error in A", fontsize=9)
ax.set_title(r"(%s) ratio to pairwise at $\delta t=0.1$" % chr(97 + len(secs)), loc="left", fontsize=10)
for ax in axs:
    style(ax)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"c6e_order2.{ext}"), dpi=150)
print("wrote c6e_order2.png/.pdf")
