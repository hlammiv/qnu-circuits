"""Figure for L3e: K = err_A(6) / dt^2 vs N for (A) and (B).  Reads l3e.json
(``l3e.py merge``); writes l3e.png / .pdf.

  python3 analysis/l3e/plot.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "l3e.json")))
INK, MUTED, GRIDC = "#1f1f1f", "#6b6b6b", "#e6e6e6"
COL = {"A": "#b91c1c", "B": "#1d4ed8"}
LAB = {"A": "(A) collective kg", "B": "(B) ΔE_tol 0.3, layers-cyclic"}
plt.rcParams.update({"font.size": 10})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, color=GRIDC, lw=0.6)
    ax.set_axisbelow(True)


fig, axs = plt.subplots(1, 2, figsize=(12, 5.2))

# (a) K vs N
ax = axs[0]
for tr in ("A", "B"):
    rows, alt, l3k = R["rows"][tr], R["second_state"][tr], R["K_for_l3"][tr]
    Ns = sorted(int(n) for n in rows)
    K = np.array([rows[str(n)]["K"] for n in Ns])
    new = np.array([rows[str(n)]["source"].startswith("l3e") for n in Ns])
    ax.plot(np.array(Ns)[~new], K[~new], "o", color=COL[tr], mfc="white", ms=6, zorder=3)
    ax.plot(np.array(Ns)[new], K[new], "o", color=COL[tr], ms=6, zorder=3)
    Na = sorted(int(n) for n in alt)
    ax.plot(Na, [alt[str(n)]["K"] for n in Na], "D", color=COL[tr], ms=5.5, mfc="white", mew=1.4, zorder=3)
    Nl = sorted(int(n) for n in l3k)
    ax.plot(Nl, [l3k[str(n)]["K"] for n in Nl], "-", color=COL[tr], lw=1.4, label=LAB[tr] + ": K used by L3 (max)")
    fl = R["fits"][tr]
    x = np.linspace(fl["N_max_measured"], 16, 30)
    ax.plot(x, fl["a"] + fl["b"] * x, ":", color=COL[tr], lw=1.4)
ax.set_xlabel("N")
ax.set_ylabel("K = err_A(6) / δt²  (smallest δt)")
ax.set_xlim(2.5, 16.5)
ax.set_title("(a) Trotter constant vs N, 11 modes", loc="left", fontsize=10, color=INK)
ax.plot([], [], "o", color=MUTED, mfc="white", label="state chain, earlier tasks")
ax.plot([], [], "o", color=MUTED, label="state chain, this task")
ax.plot([], [], "D", color=MUTED, mfc="white", label="second state, this task")
ax.plot([], [], ":", color=MUTED, label="K = b N fit on N ≥ 5 (L3 extrapolation)")
ax.legend(frameon=False, fontsize=8, loc="upper left")
style(ax)

# (b) err/dt^2 vs dt (order-2 check)
ax = axs[1]
mk = {3: "v", 4: "s", 5: "D", 6: "o", 7: "^", 8: "P"}
for tr in ("A", "B"):
    for key, ls in (("rows", "-"), ("second_state", "--")):
        for n, r in sorted(R[key][tr].items(), key=lambda x: int(x[0])):
            if len(r["dt"]) < 2 or int(n) < 5:
                continue
            ax.plot(r["dt"], r["K_per_dt"], ls, marker=mk[int(n)], color=COL[tr], ms=5, lw=1,
                    mfc="white" if key == "second_state" else COL[tr],
                    label=f"{tr} N={n}" + (" (2nd)" if key == "second_state" else ""))
ax.set_xscale("log")
ax.set_xticks([0.05, 0.1, 0.2, 0.4])
ax.set_xticklabels(["0.05", "0.1", "0.2", "0.4"])
ax.minorticks_off()
ax.set_xlabel("δt")
ax.set_ylabel("err_A(6) / δt²")
ax.set_title("(b) order-2 check, N ≥ 5: err/δt² vs δt", loc="left", fontsize=10, color=INK)
ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15))
style(ax)

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l3e.{ext}"), dpi=150)
print("wrote l3e.png / l3e.pdf")
