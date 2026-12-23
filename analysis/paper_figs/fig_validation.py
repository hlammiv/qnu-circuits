"""Paper figure: the assembled N = 3 circuit of the full treatment (11 modes)
against exact evolution.  Same data as analysis/m1/plot.py (series.csv,
exact.csv, validate.json), without the superseded equal-cost curve of panel (e).
Writes validation.pdf / .png next to this file.

  python3 analysis/paper_figs/fig_validation.py
"""
import csv
import json
import os
from collections import defaultdict

import numpy as np

from paper_style import plt, OI, GRAY, PAGE, panel, save

HERE = os.path.dirname(os.path.abspath(__file__))
M1 = os.path.join(HERE, "..", "m1")
FLAV = [("N_e", "e", OI[0]), ("N_mu", r"\mu", OI[1]), ("N_tau", r"\tau", OI[2])]
STATES = [("eee", r"$eee$"), ("eemu", r"$ee\mu$"), ("coh", r"$(e+\mu)/\sqrt{2}$")]
ORD = {1: OI[0], 2: OI[1]}


def load(name):
    with open(os.path.join(M1, name)) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


ser = load("series.csv")
ex = load("exact.csv")
js = json.load(open(os.path.join(M1, "validate.json")))
dts = {int(k): v for k, v in js["setup"]["dts"].items()}
E = defaultdict(list)
for r in ex:
    E[r["state"]].append(r)
C = defaultdict(list)
for r in ser:
    C[(r["scheme"], int(r["order"]), round(r["dt"], 10), r["state"])].append(r)
for v in C.values():
    v.sort(key=lambda r: r["t"])


def maxover(scheme, order, dt, key, floor=0.0):
    rows = defaultdict(float)
    for st, _ in STATES:
        for r in C[(scheme, order, dt, st)]:
            rows[r["t"]] = max(rows[r["t"]], r[key], floor)
    tt = sorted(rows)[1:]
    return tt, [rows[x] for x in tt]


fig, axs = plt.subplots(2, 3, figsize=(PAGE, 4.5))

# (a), (b) flavor content
for ax, st, letter, name in ((axs[0, 0], "eemu", "a", r"$ee\mu$"),
                             (axs[0, 1], "coh", "b", r"$(e+\mu)/\sqrt{2}$")):
    e = E[st]
    t = [r["t"] for r in e]
    for key, lab, col in FLAV:
        ax.plot(t, [r[key] for r in e], color=col, label=rf"$N_{lab}$")
        ax.plot(t, [r[key + "_mu0"] for r in e], color=col, lw=0.8, ls=":")
        c = C[("circuit", 2, 0.1, st)][::4]
        ax.plot([r["t"] for r in c], [r[key] for r in c], "o", ms=3.2, mfc="white", mec=col, mew=0.9)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$N_\alpha(t)$")
    ax.set_title(name, fontsize=8)
    panel(ax, letter)
axs[0, 0].set_ylim(-0.1, 2.75)
axs[0, 0].legend(loc="upper center", ncol=3, fontsize=6.5)
axs[0, 1].set_ylim(-0.1, 2.3)
axs[0, 1].plot([], [], "o", ms=3.2, mfc="white", mec=GRAY, label=r"circuit, $\delta t=0.1$")
axs[0, 1].plot([], [], ":", color=GRAY, lw=0.8, label=r"exact, $\mu=0$")
axs[0, 1].legend(handles=axs[0, 1].get_legend_handles_labels()[0][-2:], loc="upper left", fontsize=6.5)

# (c) Loschmidt echo
ax = axs[0, 2]
for (st, lab), col in zip(STATES, OI[:3]):
    e = E[st]
    ax.plot([r["t"] for r in e], [r["echo"] for r in e], color=col, label=lab)
    ax.plot([r["t"] for r in e], [r["echo_mu0"] for r in e], color=col, lw=0.8, ls=":")
    c = C[("circuit", 2, 0.1, st)][::4]
    ax.plot([r["t"] for r in c], [r["echo"] for r in c], "o", ms=3.2, mfc="white", mec=col, mew=0.9)
ax.set_xlabel(r"$t$")
ax.set_ylabel(r"$|\langle\psi_0|\psi(t)\rangle|^2$")
ax.set_ylim(0, 1.3)
ax.legend(loc="upper center", ncol=3, fontsize=6, columnspacing=1.0, handlelength=1.5)
panel(ax, "c")

# (d) error inside the antisymmetric space against t
ax = axs[1, 0]
LS = ["-", "--", "-.", ":"]
for order in (1, 2):
    for i, dt in enumerate(dts[order]):
        tt, y = maxover("circuit", order, dt, "err_A")
        ax.plot(tt, y, color=ORD[order], ls=LS[i % 4], lw=1.0,
                label=rf"order {order}, $\delta t={dt:g}$")
ax.set_yscale("log")
ax.set_xlabel(r"$t$")
ax.set_ylabel(r"$\|P_A\psi-\psi_{\rm exact}\|$")
ax.set_ylim(1e-8, 5)
ax.legend(ncol=2, loc="lower right", fontsize=5.5, columnspacing=0.8, handlelength=2.0)
panel(ax, "d")

# (e) error at t = T against dt: collective circuit and pairwise product
ax = axs[1, 1]
fin = js["finals"]
for order, mk in ((1, "o"), (2, "s")):
    col = ORD[order]
    c = [f for f in fin if f["scheme"] == "circuit" and f["order"] == order]
    x = np.array([f["dt"] for f in c])
    y = np.array([max(f["err_A"]) for f in c])
    sl = np.polyfit(np.log(x), np.log(y), 1)[0]
    ax.plot(x, y, "-" + mk, color=col, label=rf"collective, order {order} (slope {sl:.2f})")
    p = [f for f in fin if f["scheme"] == "pairwise equal dt" and f["order"] == order]
    ax.plot([f["dt"] for f in p], [max(f["err"]) for f in p], "--" + mk, color=col, lw=1.0,
            mfc="white", label=f"pairwise, order {order}")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(r"$\delta t$")
ax.set_ylabel(rf"error at $t={js['setup']['T']:g}$")
ax.set_ylim(top=8)
ax.legend(loc="upper left", fontsize=5.8)
panel(ax, "e")

# (f) leak out of the antisymmetric space
ax = axs[1, 2]
for order in (1, 2):
    dt = dts[order][-2]
    tt, y = maxover("pairwise equal dt", order, dt, "leak_A")
    ax.plot(tt, y, color=ORD[order], label=rf"pairwise, order {order}, $\delta t={dt:g}$")
    tt, y = maxover("circuit", order, dt, "leak_A", floor=1e-17)
    ax.plot(tt, y, color=ORD[order], lw=1.0, ls=":", label=rf"collective, order {order}")
ax.set_yscale("log")
ax.set_ylim(1e-17, 1)
ax.set_xlabel(r"$t$")
ax.set_ylabel(r"$\|(1-P_A)\psi\|$")
ax.legend(loc="center right", fontsize=6)
panel(ax, "f")

fig.tight_layout(h_pad=0.8, w_pad=0.8)
save(fig, HERE, "validation")
