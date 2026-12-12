"""Figure for L2a: the assembled (A) circuit at N = 4 on 11 modes against exact
evolution.  Reads l2a.json (and, for the pairwise comparison, analysis/l1f and
analysis/l1c); writes l2a.png / .pdf.

  python3 analysis/l2a/plot.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "l2a.json")))
L1F = json.load(open(os.path.join(HERE, "..", "l1f", "leak_bound.json")))["n4"]
L1C = json.load(open(os.path.join(HERE, "..", "l1c", "l1c.json")))["n4run"]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
SC = {"eeee": "#2b6cb0", "eemumu": "#d97706", "coh": "#2f855a"}
SL = {"eeee": r"$eeee$", "eemumu": r"$ee\mu\mu$", "coh": r"$(e{+}\mu)/\sqrt{2}$ orbitals"}
DC = {0.2: "#9b2c2c", 0.1: "#6b46c1", 0.05: "#2c7a7b"}
NAMES = list(R["setup"]["states"])
runs = R["runs"]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


fig, axs = plt.subplots(1, 4, figsize=(18, 4.4))

CL = R.get("classical", {})
CMP = R.get("circuit_vs_classical", {})


def full_runs(w):
    return sorted(float(k.split()[1]) for k in runs if k.split()[0] == w and "tmax" not in k)


# (a) err_A(6) vs dt, with the pairwise products for e e e e
ax = axs[0]
dcl = sorted(float(k) for k in CL)
for i, nm in enumerate(NAMES):
    d = full_runs("c6c")
    ax.loglog(d, [runs[f"c6c {x}"]["series"][-1]["err_A"][i] for x in d], "o", color=SC[nm], ms=6,
              label=f"(A) circuit, {SL[nm]}")
    ax.loglog(dcl, [CL[str(x)]["series"][-1]["err_A"][i] for x in dcl], "-", color=SC[nm], lw=1.4)
ax.plot([], [], "-", color=MUTED, lw=1.4, label="(A) classical collective product")
d6 = full_runs("c6")
if d6:
    ax.loglog(d6, [runs[f"c6 {x}"]["series"][-1]["err_A"][0] for x in d6], "x", color=INK, ms=8,
              label="(A) circuit with C6 W, $eeee$")
pa = L1F["A"]["runs"]["o2"]
dp = sorted(float(k) for k in pa)
ax.loglog(dp, [pa[str(x)]["errA_T"] for x in dp], "--s", color=MUTED, ms=4, mfc="none", lw=1.2,
          label="(A) pairwise, classical (L1f), $eeee$")
db = sorted(float(k.split("/")[-1]) for k in L1C)
ax.loglog(db, [L1C[f"N4/0.3/layers-cyclic/{x}"]["errA_T"] for x in db], ":^", color=MUTED, ms=5,
          label=r"(B) $\Delta E_{\rm tol}=0.3$ circuit (L1c), $eeee$")
xx = np.array([0.05, 0.2])
y0 = CL["0.2"]["series"][-1]["err_A"][0]
ax.loglog(xx, y0 * (xx / 0.2) ** 2, color=GRID, lw=4, zorder=0, label=r"$\propto\delta t^2$")
ax.set_xticks([0.05, 0.1, 0.2])
ax.set_xticklabels(["0.05", "0.1", "0.2"])
ax.minorticks_off()
ax.set_xlabel(r"$\delta t$")
ax.set_ylabel(r"err$_A(6)=\|P_A\psi(6)-\psi_{\rm exact}(6)\|$")
ax.set_title("(a) error at $t=6$ vs exact", loc="left", fontsize=10)
ax.legend(fontsize=6.3, frameon=False)

# (b) err_A(t), max over states
ax = axs[1]
for x in full_runs("c6c"):
    s = runs[f"c6c {x}"]["series"]
    t = [r["t"] for r in s]
    ax.semilogy(t[1:], [max(r["err_A"]) for r in s[1:]], color=DC[x], lw=1.6, label=rf"circuit, $\delta t={x}$")
for x in dcl:
    s = CL[str(x)]["series"]
    ax.semilogy([r["t"] for r in s][1:], [max(r["err_A"]) for r in s][1:], "D", color=DC[x], ms=4, mfc="none",
                label=rf"classical, $\delta t={x}$")
ax.set_xlabel("$t$")
ax.set_ylabel("err$_A(t)$, max over states")
ax.set_title("(b) error vs time", loc="left", fontsize=10)
ax.legend(fontsize=6.5, frameon=False)

# (c) round-off checks
ax = axs[2]
for k, v in CMP.items():
    x = float(k.split()[1])
    ts = sorted(float(t) for t in v)
    ax.semilogy(ts[1:], [v[f"{t:g}"] for t in ts][1:], "-o", color=DC[x], ms=4, lw=1.4,
                label=rf"|circuit $-$ classical|, {k.split()[0].upper()}, $\delta t={x}$")
for k in runs:
    w, x = k.split()[0], float(k.split()[1])
    if w != "c6c":
        continue
    s = runs[k]["series"]
    ax.semilogy([r["t"] for r in s][1:], [max(max(r["leak_A"]), 1e-17) for r in s][1:], "--", color=DC[x],
                lw=1.0, label=rf"$\|(1-P_A)\psi\|$, $\delta t={x}$" + (" (short run)" if "tmax" in k else ""))
ax.set_ylim(1e-17, 1e-9)
ax.set_xlabel("$t$")
ax.set_title("(c) circuit = classical product; no leak", loc="left", fontsize=10)
ax.legend(fontsize=6.0, frameon=False)

# (d) observable: N_e(t), exact lines and circuit markers
ax = axs[3]
E = R["exact"]
te = np.array(E["t"])
for i, nm in enumerate(NAMES):
    ax.plot(te, [v[0] for v in E["series"][nm]["N_alpha"]], color=SC[nm], lw=1.4, label=SL[nm] + ", exact")
    for x, mk in ((0.2, "o"), (0.1, "s")):
        if f"c6c {x}" not in runs:  # noqa
            continue
        s = runs[f"c6c {x}"]["series"]
        ax.plot([r["t"] for r in s][::2], [r["N_alpha"][i][0] for r in s][::2], mk, color=SC[nm], ms=3.5,
                mfc="none" if x == 0.2 else SC[nm], lw=0)
ax.plot([], [], "o", color=MUTED, mfc="none", ms=3.5, label=r"circuit, $\delta t=0.2$")
ax.plot([], [], "s", color=MUTED, ms=3.5, label=r"circuit, $\delta t=0.1$")
ax.set_xlabel("$t$")
ax.set_ylabel(r"$N_e(t)$")
ax.set_title("(d) electron number", loc="left", fontsize=10)
ax.legend(fontsize=6.5, frameon=False)

for ax in axs:
    style(ax)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l2a.{ext}"), dpi=160)
print("wrote l2a.png/.pdf")
