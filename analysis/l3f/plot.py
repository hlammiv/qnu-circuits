"""Figure for L3f.  Reads l3f.json (``l3f.py``); writes l3f.png / .pdf.

  python3 analysis/l3f/plot.py
"""
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "l3f.json")))
INK, MUTED, GRIDC = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10})

M = R["model"]
x = np.array([r["log10_inv_delta"] for r in M])
fig, ax = plt.subplots(figsize=(6.4, 5.4))
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(MUTED)
ax.tick_params(colors=MUTED, labelcolor=INK)
ax.grid(True, color=GRIDC, lw=0.6)
ax.set_axisbelow(True)

# L3 models (gray family, dashed): what L3 assumed
for key, ls, lab in (("L3_MP", (0, (1, 1.5)), "L3 MP  624 log3(1/δ)"),
                     ("L3_PG", "--", "L3 PG  72⌈log3(1/δ)⌉ − 144 (assumed)"),
                     ("L3_LB", "-.", "L3 LB  8 log6(1/δ)")):
    ax.plot(x, [r[key] for r in M], color=MUTED, ls=ls, lw=1.6, label=lab, drawstyle="steps-post"
            if key == "L3_PG" else "default")
# built PG, per L3 rotation unit (single = 1, general = 2, nondiag = 2 units)
for key, col, lab in (("per_unit_nondiag", "#f47230", "built PG, non-diagonal (5 rotations / 2 units)"),
                      ("per_unit_single", "#257de0", "built PG, single-level (1 rotation / unit)"),
                      ("per_unit_general", "#00b894", "built PG, general diagonal (1 rotation / 2 units)")):
    ax.plot(x, [r[key] for r in M], color=col, lw=2, drawstyle="steps-post", label=lab)
# built and simulated points: b = 2..7, general, per unit
B = [r for r in R["build"]["rows"] if r["mbu"] and r["max_sim_err"] is not None]
xb = [math.log10(1 / r["delta_bound"]) for r in B]
ax.plot(xb, [r["T"] / 2 for r in B], "o", ms=7, color="#00b894", mec="white", mew=1.5, zorder=5,
        label="built + simulated (b = 2–7), general / 2")
ax.set_yscale("log")
ax.set_xlim(0, 16)
ax.set_xlabel("log10(1/δ)   (δ: error per rotation, operator norm mod phase)")
ax.set_ylabel("T per rotation unit")
ax.set_title("T per rotation unit: built qutrit phase gradient vs the L3 models", fontsize=10,
             color=INK, loc="left")
ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l3f.{ext}"), dpi=180)
