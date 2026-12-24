"""ANU4 figure: electron-flavor survival of the neutrinos against time, 11 modes, 2 nu + 2 nubar.

(a) ELN-crossing start, (b) bipolar start.  Colour: nu-nubar flavor channel on (full CSY
nu-nubar term) or off (--noann, F_nunubar -> 1/2).  Line style: mu = 0.3 (solid), 0.05 (dashed).
The dotted line is full mixing, n(nu_e)/N_nu = 1/3.

Run from the qnu-circuits root:  python3 analysis/anu4/plot_anu4.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "paper_figs"))

import paper_style as PS  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

COLOR = {False: PS.OI[0], True: PS.OI[1]}
LAB = {False: r"$\nu\bar\nu$ flavor channel on", True: r"$\nu\bar\nu$ flavor channel off"}
LS = {0.3: "-", 0.05: "--"}


def load(state, mu, noann):
    tag = f"11_22_{state}_mu{mu}" + ("_noann" if noann else "")
    with open(os.path.join(HERE, "parts", tag + ".json")) as f:
        return json.load(f)


fig, axes = plt.subplots(1, 2, figsize=(PS.PAGE, 2.3), sharey=True)
for ax, state, letter in zip(axes, ("eln", "bip"), "ab"):
    for noann in (False, True):
        for mu in (0.3, 0.05):
            d = load(state, mu, noann)
            t = np.array(d["t"])
            ne = np.array(d["n_nu_flavor"])[:, 0] / d["n_nu"]
            ax.plot(t, ne, color=COLOR[noann], ls=LS[mu],
                    label=(LAB[noann] if mu == 0.3 else None))
    ax.axhline(1 / 3, color=PS.GRAY, ls=":", lw=1.0)
    ax.set_xlabel(r"$t$")
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 1.05)
    PS.panel(ax, letter)
axes[0].set_ylabel(r"$n(\nu_e)/N_\nu$")
h0 = axes[0].get_legend_handles_labels()
mu_h = [plt.Line2D([], [], color="k", ls=LS[m], label=rf"$\mu={m}$") for m in (0.3, 0.05)]
fig.legend(h0[0] + mu_h, h0[1] + [h.get_label() for h in mu_h], loc="lower center",
           ncol=4, bbox_to_anchor=(0.5, 0.98))
PS.save(fig, HERE, "anu4_survival")
print("wrote anu4_survival.pdf/png")
