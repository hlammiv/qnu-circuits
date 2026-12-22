"""ANU2 figure: reads anu2_{labels,trot,cost}.json, writes anu2_fig.pdf / .png."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def load(n):
    with open(os.path.join(HERE, f"anu2_{n}.json")) as fh:
        return json.load(fh)


lab, tro, cost = load("labels"), load("trot"), load("cost")
C_NN, C_NB = "#257de0", "#f47230"          # validated default slots 1, 2
C_O1, C_O2 = "#00b894", "#6a4ce2"          # slots 3, 7 (orders)
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 2})
fig, ax = plt.subplots(1, 4, figsize=(14, 3.4))

# (a) twirl length
g = sorted(lab, key=lambda k: lab[k]["modes"]) if "nb_gamma" not in lab else \
    sorted([k for k in lab if k != "nb_gamma"], key=lambda k: lab[k]["modes"])
x = [lab[k]["modes"] for k in g]
a = ax[0]
a.plot(x, [lab[k]["L_nunu"] for k in g], "o-", color=C_NN, ms=6, label=r"$\nu\nu$ (Z labels)")
a.plot(x, [lab[k]["L_joint"] for k in g], "s-", color=C_NB, ms=6, label=r"$\nu\bar\nu$ + $\nu\nu$ (crossed $z-w$)")
for k in g:
    a.annotate(str(lab[k]["L_joint"]), (lab[k]["modes"], lab[k]["L_joint"]), textcoords="offset points",
               xytext=(-4, 6), color=INK, fontsize=8)
a.set_xlabel("modes")
a.set_ylabel("twirl points L (lattice optimal)")
a.legend(frameon=False, fontsize=8)
a.set_title("(a) twirl length", loc="left", color=INK)

# (b) full 2+1 step vs exact, t = 6
r = tro["full_2+1"]
a = ax[1]
for o, c in ((1, C_O1), (2, C_O2)):
    d = r[f"order{o}"]
    a.loglog(d["dt"], d["err_A_t6"], "o-", color=c, ms=6, label=f"order {o}: error")
    a.loglog(d["dt"], np.maximum(d["max_leak"], 1e-16), "o--", color=c, ms=6, lw=1.5,
             label=f"order {o}: leak")
a.set_xticks([0.05, 0.1, 0.2, 0.4], ["0.05", "0.1", "0.2", "0.4"])
a.minorticks_off()
a.set_xlabel(r"$\delta t$")
a.set_ylabel(r"norm at $t=6$ (4 modes, $2\nu+1\bar\nu$)")
a.legend(frameon=False, fontsize=7, ncol=1)
a.set_title("(b) collective step vs exact", loc="left", color=INK)

# (c) cost per point, 11 modes
f_nt, f_ft = cost["nt"]["fit"], cost["ft"]["fit"]
cats = ["SUM\nper reg\n(NT)", "SUM\nper pair\n(NT)", "T\nper reg\n(FT)", "rotations\nper pair\n(FT)"]
vnn = [f_nt["sum"]["nunu_per_register"], f_nt["sum"]["nunu_per_pair"],
       f_ft["T"]["nunu_per_register"], f_ft["rot"]["nunu_per_pair"]]
vnb = [f_nt["sum"]["nb_per_register"], f_nt["sum"]["nb_per_pair"],
       f_ft["T"]["nb_per_register"], f_ft["rot"]["nb_per_pair"]]
a = ax[2]
xi = np.arange(len(cats))
w = 0.38
a.bar(xi - w / 2 - 0.01, vnn, w, color=C_NN, label=r"$\nu\nu$ point")
a.bar(xi + w / 2 + 0.01, vnb, w, color=C_NB, label=r"$\nu\bar\nu$ point")
for i, (p, q) in enumerate(zip(vnn, vnb)):
    a.text(i - w / 2, p, f"{p:.0f}", ha="center", va="bottom", fontsize=7, color=INK)
    a.text(i + w / 2, q, f"{q:.0f}", ha="center", va="bottom", fontsize=7, color=INK)
a.set_xticks(xi, cats, fontsize=7)
a.set_ylabel("per twirl point")
a.legend(frameon=False, fontsize=8)
a.set_title("(c) one point, 11 modes (C6c W)", loc="left", color=INK)

# (d) order-2 step NT SUM vs N, 11 modes
L_nn, L_j = cost["L_nunu"], cost["L_joint"]
Ns = np.arange(2, 33, 2)
rn, pn = f_nt["sum"]["nunu_per_register"], f_nt["sum"]["nunu_per_pair"]
pb = f_nt["sum"]["nb_per_pair"]
nn_only = (2 * L_nn - 1) * (rn * Ns + pn * Ns * (Ns - 1) / 2)
h = Ns / 2
mixed = (2 * L_j - 1) * (rn * Ns + pn * 2 * h * (h - 1) / 2 + pb * h * h)
a = ax[3]
a.loglog(Ns, nn_only, "o-", color=C_NN, ms=5, label=rf"$N$ $\nu$ (L={L_nn})")
a.loglog(Ns, mixed, "s-", color=C_NB, ms=5, label=rf"$N/2$ $\nu$ + $N/2$ $\bar\nu$ (L={L_j})")
a.set_xlabel("registers N")
a.set_ylabel("NT SUM per order-2 step (model)")
a.legend(frameon=False, fontsize=8)
a.set_title("(d) step cost", loc="left", color=INK)

fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, f"anu2_fig.{ext}"), dpi=160)
print("ratio mixed/nn_only at N =", list(Ns[[0, 1, 3, 7, 15]]), (mixed / nn_only)[[0, 1, 3, 7, 15]].round(2).tolist())
