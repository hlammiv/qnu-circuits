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
SERIES = [("A11", "full", 11), ("A20", "full", 20), ("A28", "full", 28),
          ("B11", "near", 11), ("B20", "near", 20), ("B28", "near", 28)]

# built steps of the full treatment beyond l3's rows: 20 modes from analysis/l3m (census of the
# C10f step; the l3cd law reproduces it exactly in every gate kind), 28 modes from analysis/l3e7c
L3M = json.load(open(os.path.join(HERE, "..", "l3m", "l3m.json")))
BUILT = {"A20": {int(n) for n in L3M["z4-flux"]["nt"]},
         "A28": {int(n) for n in json.load(open(os.path.join(HERE, "..", "l3e7c", "l3e7c.json")))["census"]["nt"]}}
# (A) 28 per step from l3cd (headline: NT beam W; FT shared W + count registers), one row per N
A28 = {r["N"]: r for r in LJ["A28"]["rows"]}
CORR28 = LJ["A28"]["census_corr"]


def lab(treat, grid):
    return rf"$H_{{\rm {'f' if treat == 'full' else 'ns'}}}^{{{grid}}}$"


def built(key, meas):
    if key in BUILT:
        return np.array([r["N"] in BUILT[key] for r in rows])
    return meas


def series_nt(key):
    if key == "A28":
        return np.array([A28[r["N"]]["nt_sum_step"] for r in rows], float), built(key, None)
    y = np.array([r[f"{key}_nt"]["sum"] for r in rows], float)
    if key in BNT:
        fb = {d["N"]: d[BNT[key]] for d in DV["forward_baseline"]["rows"]}
        y = np.array([fb[r["N"]] for r in rows], float)
    if key in ("A11", "A20"):
        y = np.array([CD.nt_beam(key[1:], r["N"], v) for r, v in zip(rows, y)], float)
    meas = np.array([r[f"{key}_nt"].get("kind") == "measured" for r in rows])
    return y, built(key, meas)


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
    if key == "A28":
        ks = lambda a: dict(T=a["T_exact"], zeta9=a["zeta9"], single=a["single"], general=a["general"], nondiag=a["nondiag"])
        return np.array([step_cd(ks(A28[r["N"]]), "meas", CORR28) for r in rows]), built(key, None)
    meas = np.array([r[f"{key}_ft"].get("kind") == "measured" for r in rows])
    return np.array([step_cd(ft_of(r, key), "meas", CORR.get(CASE[key])) for r in rows]), built(key, meas)


def logN(ax):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([2, 4, 8, 16, 32])
    ax.set_xticklabels(["2", "4", "8", "16", "32"])
    ax.minorticks_off()
    ax.set_xlabel(r"$N$")


tr = T["L3d"]["rows"]
turro_ft = np.array([r["ft_units"] / 2 * TURRO_RZ * CD.per_factor("CD", "meas", DELTA)[0] for r in tr])

NX = np.array([2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128])   # N axis, extended past the l3 rows
TLS = {"full": "-", "near": "--"}


def basis(treat, N):
    """Per-step cost is linear in these: full a N + b C(N,2); near-shell x P(N) + y N, P = 2C(N,2) - floor(N/2)."""
    N = np.asarray(N, float)
    c2 = N * (N - 1) / 2
    return np.stack([N, c2] if treat != "near" else [2 * c2 - np.floor(N / 2), N], axis=1)


def extend(treat, y, tag):
    """Fit the per-step law on the rows at N = 16 and 32, check it at N = 24, evaluate on NX."""
    i16, i24, i32 = (list(Ns).index(n) for n in (16, 24, 32))
    A = basis(treat, [16, 32])
    coef = np.linalg.solve(A, [y[i16], y[i32]])
    chk = basis(treat, [24]) @ coef
    print(f"[law] {tag}: N=24 law/row = {chk[0] / y[i24]:.4f}")
    out = basis(treat, NX) @ coef
    out[:len(Ns)] = y            # rows as they are up to N = 32
    return out


def crossing(yf, yn):
    """First N (log-interpolated) where the full curve drops below the near-shell one."""
    d = np.log(yf) - np.log(yn)
    for i in range(1, len(NX)):
        if d[i - 1] > 0 >= d[i]:
            f = d[i - 1] / (d[i - 1] - d[i])
            return float(np.exp(np.log(NX[i - 1]) + f * (np.log(NX[i]) - np.log(NX[i - 1]))))
    return None


def per_step(ax, get, baseline, tagq):
    ys = {}
    for key, treat, g in SERIES:
        y, meas = get(key)
        yy = extend(treat, y, f"{tagq} {key}")
        ys[key] = yy
        m = np.zeros(len(NX), bool)
        m[:len(Ns)] = meas
        c = TREAT[treat]
        ax.plot(NX, yy, TLS[treat], color=c, lw=1.1, zorder=2)
        ax.plot(NX[~m], yy[~m], GRID_MK[g], color=c, mfc="white", mew=0.8, ms=3.2, ls="none", zorder=3)
        ax.plot(NX[m], yy[m], GRID_MK[g], color=c, ms=3.2, ls="none", zorder=4)
    ax.plot(NX, extend("full", np.asarray(baseline, float), f"{tagq} forward"), ":", color=GRAY, lw=1.0)
    pts = []
    for g, fk, nk in ((11, "A11", "B11"), (20, "A20", "B20"), (28, "A28", "B28")):
        nx = crossing(ys[fk], ys[nk])
        print(f"[cross] {tagq} {g} modes: N = {nx}")
        if nx:
            yv = float(np.exp(np.interp(np.log(nx), np.log(NX), np.log(ys[fk]))))
            ax.plot([nx], [yv], "o", ms=5, mfc="none", mec="black", mew=0.8, zorder=5)
            pts.append((nx, yv))
    if pts:
        xl, yl = min(pts, key=lambda p: p[1])
        vals = list(dict.fromkeys(f"{p[0]:.0f}" for p in pts))
        lab = r"$N\approx" + r",\,".join(vals) + "$"
        ax.annotate(lab, (xl, yl), xytext=(2, -16), textcoords="offset points", fontsize=6.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([2, 4, 8, 16, 32, 64, 128])
    ax.set_xticklabels(["2", "4", "8", "16", "32", "64", "128"])
    ax.minorticks_off()
    ax.set_xlabel(r"$N$")


fig, axs = plt.subplots(1, 3, figsize=(PAGE, 2.6))

ax = axs[0]
per_step(ax, series_nt, [r["qutrit_CX"] for r in tr], "SUM")
ax.set_ylabel("SUM gates per step")
ax.set_ylim(1, 1e11)
ax.set_yticks([1e0, 1e2, 1e4, 1e6, 1e8, 1e10])
h = [plt.Line2D([], [], color=TREAT[t], ls=TLS[t], marker=GRID_MK[g], ms=3.2, label=lab(t, g)) for _, t, g in SERIES]
h += [plt.Line2D([], [], color=GRAY, ls=":", label="forward"),
      plt.Line2D([], [], color="black", marker="o", ls="none", ms=3.2, label="built"),
      plt.Line2D([], [], color="black", marker="o", mfc="white", ls="none", ms=3.2, label="law")]
ax.legend(handles=h, loc="upper left", fontsize=6, ncol=3, columnspacing=0.8, handlelength=1.8)
panel(ax, "a")

ax = axs[1]
per_step(ax, teq, turro_ft, "Teq")
ax.set_ylabel(r"$T$-equivalents per step")
ax.set_ylim(1e2, 1e11)
panel(ax, "b")

ax = axs[2]
fbr = DV["forward_baseline"]["rows"]
ax.plot(Ns, [r["ratio_A11_over_qutrit"] for r in tr], "-o", color=TREAT["full"], ms=3.2, label=r"$H_{\rm f}^{11}$, SUM")
ax.plot(Ns, [r["ratio_B11_over_qutrit"] for r in fbr], "--o", color=TREAT["near"], ms=3.2, label=r"$H_{\rm ns}^{11}$, SUM")
ax.plot(Ns, [r["ratio_B20_over_qutrit"] for r in fbr], "--s", color=TREAT["near"], ms=3.2, label=r"$H_{\rm ns}^{20}$, SUM")
yB, _ = teq("B11")
ax.plot(Ns, yB / turro_ft, ":^", color=TREAT["near"], mfc="white", ms=3.2, label=r"$H_{\rm ns}^{11}$, $T$-eq.")
logN(ax)
ax.set_ylabel("ratio to forward, per step")
ax.legend(loc="upper right", fontsize=6)
panel(ax, "c")

fig.tight_layout(w_pad=0.8)
save(fig, HERE, "resources")
