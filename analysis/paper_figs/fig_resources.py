"""Paper figure: resources against N.  Same inputs and pricing as
analysis/l3cd/plot_resources.py (l3/l3.json, l3cd.json, derived.json and the
l3cd.py rules), restricted to the headline designs of the resource table
(full: NTA beam W near term, shared W + count registers fault tolerant;
near-shell: C10h pair terms near term, C5k2 pair term fault tolerant, walk
kinetic step).  Writes resources.pdf / .png next to this file.

  python3 analysis/paper_figs/fig_resources.py
"""
import json
import math
import os
import sys

import numpy as np

from paper_style import plt, TREAT, GRID_MK, GRID_LS, GRAY, PAGE, panel, save

HERE = os.path.dirname(os.path.abspath(__file__))
L3CD = os.path.join(HERE, "..", "l3cd")
sys.path.insert(0, L3CD)
import l3cd as CD  # noqa: E402

R = json.load(open(os.path.join(HERE, "..", "l3", "l3.json")))
T = R["tables"]
DV = json.load(open(os.path.join(L3CD, "derived.json")))
LJ = json.load(open(os.path.join(L3CD, "l3cd.json")))
CORR = LJ["census_corr"]
rows = T["L3b"]["rows"]
Ns = np.array([r["N"] for r in rows])
DELTA = 1e-10
TURRO_RZ = 3 * 1.07
BNT = {"B11": "B11_nt", "B20": "B20_nt"}
CASE = {"A11": "(A) 11", "A20": "(A) 20", "B11": "(B) 11 walk", "B20": "(B) 20", "B28": "(B) 28"}
SERIES = [("A11", "full", 11), ("A20", "full", 20), ("B11", "near", 11), ("B20", "near", 20), ("B28", "near", 28)]


def lab(treat, grid):
    return f"{'full' if treat == 'full' else 'near-shell'}, {grid} modes"


def series_nt(key):
    y = np.array([r[f"{key}_nt"]["sum"] for r in rows], float)
    if key in BNT:
        fb = {d["N"]: d[BNT[key]] for d in DV["forward_baseline"]["rows"]}
        y = np.array([fb[r["N"]] for r in rows], float)
    if key in ("A11", "A20"):
        y = np.array([CD.nt_beam(key[1:], r["N"], v) for r, v in zip(rows, y)], float)
    meas = np.array([r[f"{key}_nt"].get("kind") == "measured" for r in rows])
    return y, meas


def ft_of(r, key):
    ft = dict(r[f"{key}_ft"])
    if "single" not in ft:
        assert key == "A20", key
        ft.update(CD.step2_law("20", "default", r["N"]))
    if key in ("A11", "A20"):
        ft = CD.ft_count(CD.ft_shared(ft, key[1:], r["N"]), key[1:], r["N"])
    else:
        ft = CD.ft_c5k2(ft, key[1:3], r["N"])
    return ft


def step_cd(ft, gad, corr=None):
    t_rz, t_ref = CD.per_factor("CD", gad, DELTA)
    n_rz, n_ref, z9 = 2 * (ft["single"] + ft["general"]), 3 * ft["nondiag"], ft.get("zeta9", 0)
    if corr:
        z9 += corr["z9_per_diag"] * (ft["single"] + ft["general"])
        n_rz, n_ref = corr["rz"] * n_rz, corr["ref"] * n_ref
    return ft["T"] + CD.D4[gad] * z9 + n_rz * t_rz + n_ref * t_ref


def teq(key):
    meas = np.array([r[f"{key}_ft"].get("kind") == "measured" for r in rows])
    return np.array([step_cd(ft_of(r, key), "meas", CORR.get(CASE[key])) for r in rows]), meas


def logN(ax):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([2, 4, 8, 16, 32])
    ax.set_xticklabels(["2", "4", "8", "16", "32"])
    ax.minorticks_off()
    ax.set_xlabel(r"$N$")


tr = T["L3d"]["rows"]
turro_ft = np.array([r["ft_units"] / 2 * TURRO_RZ * CD.per_factor("CD", "meas", DELTA)[0] for r in tr])

fig, axs = plt.subplots(2, 2, figsize=(PAGE, 5.0))

# (a) near-term SUM per step
ax = axs[0, 0]
for key, treat, g in SERIES:
    y, meas = series_nt(key)
    ax.plot(Ns, y, ":", color=TREAT[treat], lw=1.0)
    ax.plot(Ns[meas], y[meas], GRID_LS[g], marker=GRID_MK[g], color=TREAT[treat], label=lab(treat, g))
ax.plot(Ns, [r["qutrit_CX"] for r in tr], "-", color=GRAY, lw=1.0, label="forward (Turro et al.)")
logN(ax)
ax.set_ylabel("SUM gates per step")
ax.set_ylim(1, 1e9)
ax.legend(loc="upper left", fontsize=6, ncol=2)
panel(ax, "a")

# (b) fault-tolerant T-equivalents per step
ax = axs[0, 1]
for key, treat, g in SERIES:
    y, meas = teq(key)
    ax.plot(Ns, y, ":", color=TREAT[treat], lw=1.0)
    ax.plot(Ns[meas], y[meas], GRID_LS[g], marker=GRID_MK[g], color=TREAT[treat], label=lab(treat, g))
ax.plot(Ns, turro_ft, "-", color=GRAY, lw=1.0, label="forward (Turro et al.)")
logN(ax)
ax.set_ylabel(r"$T$-equivalents per step")
ax.set_ylim(1e2, 3e9)
panel(ax, "b")

# (c) total to t = 6 against the target error
ax = axs[1, 0]
cur = T["curve"]
KMAX = {(r["case"], r["N"]): r["K_max"] for r in LJ["rows"]}
ext = {r["N"]: r for r in rows}
for key, treat, g in (("A11", "full", 11), ("B11", "near", 11), ("A20", "full", 20), ("B20", "near", 20)):
    name = CASE[key]
    for N, ls in ((4, "-"), (16, "--")):
        c = [d for d in cur if d["case"] == name and d["N"] == N]
        if not c:
            continue
        e = [d["eps"] for d in c]
        ft = ft_of(ext[N], key)
        prep = ext[N]["antisym"]["T"]
        km = KMAX.get((name, N))
        ns = [d["n_steps"] if km is None else math.ceil(6 * math.sqrt(km / d["eps"])) for d in c]
        lo = [CD.price(ft, n, prep, d["eps"], "CD", "meas", CORR.get(name))["total"] for n, d in zip(ns, c)]
        hi = [CD.price(ft, n, prep, d["eps"], "CD", "unit", CORR.get(name))["total"] for n, d in zip(ns, c)]
        ax.plot(e, lo, ls, color=TREAT[treat], marker=GRID_MK[g], markevery=4, mfc="white" if g == 20 else None,
                label=f"{lab(treat, g)}, $N={N}$")
        if N == 4:
            ax.fill_between(e, lo, hi, color=TREAT[treat], alpha=0.12, lw=0)
ax.set_xscale("log")
ax.set_yscale("log")
ax.invert_xaxis()
ax.set_xlabel(r"target error $\varepsilon$")
ax.set_ylabel(r"$T$-equivalents to $t=6$")
ax.set_ylim(top=3e13)
ax.legend(loc="upper left", fontsize=5.8, ncol=2)
panel(ax, "c")

# (d) our cost per step over the forward baseline
ax = axs[1, 1]
fbr = DV["forward_baseline"]["rows"]
ax.plot(Ns, [r["ratio_A11_over_qutrit"] for r in tr], "-o", color=TREAT["full"], label="full, 11 modes, SUM")
ax.plot(Ns, [r["ratio_B11_over_qutrit"] for r in fbr], "-o", color=TREAT["near"], label="near-shell, 11 modes, SUM")
ax.plot(Ns, [r["ratio_B20_over_qutrit"] for r in fbr], "--s", color=TREAT["near"], label="near-shell, 20 modes, SUM")
yB, _ = teq("B11")
ax.plot(Ns, yB / turro_ft, ":^", color=TREAT["near"], mfc="white", label=r"near-shell, 11 modes, $T$-eq.")
ax.axvspan(4.5, 33, color="#f2f2f2", zorder=0, lw=0)
ax.text(5, 0.92, "near-shell extrapolated", transform=ax.get_xaxis_transform(), color=GRAY, fontsize=6.5)
logN(ax)
ax.set_ylabel("ratio to forward, per step")
ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.86), fontsize=6)
panel(ax, "d")

fig.tight_layout(h_pad=0.8, w_pad=1.0)
save(fig, HERE, "resources")
for key, _, _ in SERIES:
    print(key, "N=4 SUM %.2e" % series_nt(key)[0][list(Ns).index(4)], "T-eq %.2e" % teq(key)[0][list(Ns).index(4)])
