"""Draw l1i3.png / l1i3.pdf from results.jsonl (CP-SAT runs of cpsat.py)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2 = "#191919", "#666666"
COL = {"tour": "#257de0", "lex": "#f47230"}
rows = [json.loads(l) for l in open(os.path.join(HERE, "results.jsonl"))]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False})
fig, ax = plt.subplots(figsize=(6.4, 4.2))
lab = {}
for r in rows:
    if r.get("kind") == "count":
        continue
    x = r["K"] + (-0.15 if r["form"] == "tour" else 0.15)
    st = r["status"]
    if st == "INFEASIBLE":
        mk, fc, txt = "o", COL[r["form"]], "no cycle"
    elif st in ("OPTIMAL", "FEASIBLE"):
        mk, fc, txt = "*", COL[r["form"]], "cycle found"
    else:
        mk, fc, txt = "^", "white", "no verdict (time limit)"
    ms = 13 if mk == "*" else 8
    ax.plot([x], [r["time"]], ls="none", marker=mk, ms=ms, mfc=fc, mec=COL[r["form"]], mew=1.5)
    note = r.get("note", "")
    if note:
        ax.annotate(note, (x, r["time"]), textcoords="offset points", xytext=(7, -3), fontsize=7, color=INK2)
for f in ("tour", "lex"):
    ax.plot([], [], ls="none", marker="s", ms=7, color=COL[f], label=f"form {f}")
for mk, fc, txt in (("o", INK2, "infeasible (proof)"), ("*", INK2, "solution found, checked exactly"),
                    ("^", "white", "stopped at time limit, no verdict")):
    ax.plot([], [], ls="none", marker=mk, ms=8, mfc=fc, mec=INK2, label=txt)
ax.set_yscale("log")
ax.set_xticks([3, 6, 9, 12])
ax.set_xlim(1.5, 14.5)
ax.set_xlabel("cycle length K")
ax.set_ylabel("CP-SAT wall time [s], 1 worker")
ax.set_title("N = 5 cancelling cycles: CP-SAT runs (K = 12 rows are controls)", fontsize=9)
ax.legend(fontsize=7, loc="upper left")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l1i3.{ext}"), dpi=150)
