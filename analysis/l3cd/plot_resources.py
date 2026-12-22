"""Resources figure with the L3cd pricing (Clifford+D synthesis).  Same panels
as analysis/l3/plot.py, with the FT panels re-priced: Clifford+D, measured
gadgets (band: unitary gadgets); (A) FT with the shared W of analysis/l3i
(l3cd.ft_shared, the L3i2 junctions) and the count-register pair layers of analysis/c6h
(l3cd.ft_count); NT panels: (A) with the NTA beam W (l3cd.nt_beam), pairwise layers; (B) FT with the C5k2 pair term of
analysis/c5ki/c5k2.py (l3cd.ft_c5k2; NT panels keep the pre-C5k pair terms).  Reads ../l3/l3.json and l3cd.py's rules;
writes resources.png / .pdf.

  python3 analysis/l3cd/plot_resources.py
"""
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)
import l3cd as CD  # noqa: E402
R = json.load(open(os.path.join(HERE, "..", "l3", "l3.json")))
T = R["tables"]
INK, MUTED, GRIDC = "#1f1f1f", "#6b6b6b", "#e6e6e6"
COL = {"A11": "#b91c1c", "A20": "#f87171", "B11": "#1d4ed8", "B11q": "#0e7490", "B20": "#7c3aed",
       "B28": "#d97706", "turro": "#4b5563"}
LAB = {"A11": "(A) 11 flux", "A20": "(A) 20 flux", "B11": "(B) 11 flux, walk", "B11q": "(B) 11 flux, flagsq",
       "B20": "(B) 20 flux", "B28": "(B) 28 full"}
plt.rcParams.update({"font.size": 10})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, color=GRIDC, lw=0.6)
    ax.set_axisbelow(True)


rows = T["L3b"]["rows"]
Ns = np.array([r["N"] for r in rows])
DELTA = 1e-10


DV = json.load(open(os.path.join(HERE, "derived.json")))   # derived.py: (B) NT steps with the C10h pair terms
BNT = {"B11": "B11_nt", "B20": "B20_nt"}


def series(key, q, mode):
    y = np.array([r[f"{key}_{mode}"][q] for r in rows], float)
    if mode == "nt" and q == "sum" and key in BNT:   # C10h (B) pair terms (L3's are C10g)
        fb = {d["N"]: d[BNT[key]] for d in DV["forward_baseline"]["rows"]}
        y = np.array([fb[r["N"]] for r in rows], float)
    if mode == "nt" and q == "sum" and key in ("A11", "A20"):   # NTA beam W (l3cd headline NT (A))
        y = np.array([CD.nt_beam(key[1:], r["N"], v) for r, v in zip(rows, y)], float)
    meas = np.array([r[f"{key}_{mode}"].get("kind") == "measured" for r in rows])
    return y, meas


def ft_of(r, key):
    ft = dict(r[f"{key}_ft"])
    if "single" not in ft:  # (A) 20: every kind from the step2 law (l3cd census fix)
        assert key == "A20", key
        ft.update(CD.step2_law("20", "default", r["N"]))
    if key in ("A11", "A20"):  # (A) fault tolerant: shared W (L3i2 junctions), count-register pair layers (C6h)
        ft = CD.ft_count(CD.ft_shared(ft, key[1:], r["N"]), key[1:], r["N"])
    else:  # (B) fault tolerant: C5k2 pair term (flagsq: same pair term as walk)
        ft = CD.ft_c5k2(ft, key[1:3], r["N"])
    return ft


CORR = json.load(open(os.path.join(HERE, "l3cd.json")))["census_corr"]   # compiled census (l3j)
CASE = {"A11": "(A) 11", "A20": "(A) 20", "B11": "(B) 11 walk", "B11q": "(B) 11 flagsq", "B20": "(B) 20", "B28": "(B) 28"}


def step_cd(ft, gad, delta=DELTA, corr=None):
    t_rz, t_ref = CD.per_factor("CD", gad, delta)
    n_rz, n_ref, z9 = 2 * (ft["single"] + ft["general"]), 3 * ft["nondiag"], ft.get("zeta9", 0)
    if corr:
        z9 += corr["z9_per_diag"] * (ft["single"] + ft["general"])
        n_rz, n_ref = corr["rz"] * n_rz, corr["ref"] * n_ref
    return ft["T"] + CD.D4[gad] * z9 + n_rz * t_rz + n_ref * t_ref


def teq(key, gad="meas"):
    meas = np.array([r[f"{key}_ft"].get("kind") == "measured" for r in rows])
    return np.array([step_cd(ft_of(r, key), gad, corr=CORR.get(CASE[key])) for r in rows]), meas


TURRO_RZ = 3 * 1.07  # per pair: G(theta) is no Clifford-diagonalizable phase and needs 3 reflections (l3j), ~1.07 R_Z each


fig, axs = plt.subplots(2, 2, figsize=(12, 9))

# (a) NT SUM per step vs N
ax = axs[0, 0]
for key in ("A11", "A20", "B11", "B20", "B28"):
    y, meas = series(key, "sum", "nt")
    ax.plot(Ns, y, ":", color=COL[key], lw=1.5)
    ax.plot(Ns[meas], y[meas], "o-", color=COL[key], lw=2, ms=5, label=LAB[key])
tr = T["L3d"]["rows"]
ax.plot(Ns, [r["qutrit_CX"] for r in tr], "--", color=COL["turro"], lw=1.5, label="Turro et al., qutrit CX")
ax.plot(Ns, [r["qubit_CNOT_a2a"] for r in tr], "-.", color=COL["turro"], lw=1.5, label="Turro et al., qubit CNOT")
ax.text(9, 12, "markers: built and censused\ndotted: formula / extrapolation", color=MUTED, fontsize=8)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks([2, 4, 8, 16, 32])
ax.set_xticklabels(["2", "4", "8", "16", "32"])
ax.set_xlabel("N")
ax.set_ylabel("two-qudit gates (SUM / CX / CNOT) per order-2 step")
ax.set_title("(a) near-term cost per Trotter step", loc="left")
ax.legend(frameon=False, fontsize=7.5, loc="upper left")
style(ax)

# (b) FT T-equivalents per step
ax = axs[0, 1]
for key in ("A11", "A20", "B11", "B11q", "B20", "B28"):
    y, meas = teq(key)
    ax.plot(Ns, y, ":", color=COL[key], lw=1.5)
    ax.plot(Ns[meas], y[meas], "o-", color=COL[key], lw=2, ms=5, label=LAB[key])
ax.plot(Ns, [r["ft_units"] / 2 * TURRO_RZ * CD.per_factor("CD", "meas", DELTA)[0] for r in tr], "--",
        color=COL["turro"], lw=1.5, label="Turro et al. (3 reflections per pair, 0 T)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks([2, 4, 8, 16, 32])
ax.set_xticklabels(["2", "4", "8", "16", "32"])
ax.set_xlabel("N")
ax.set_ylabel(r"T-equivalents per step ($\delta = 10^{-10}$, Clifford+D)")
ax.set_title("(b) fault-tolerant cost per Trotter step", loc="left")
ax.legend(frameon=False, fontsize=7.5, loc="upper left")
style(ax)

# (c) total to t = 6 vs target error
ax = axs[1, 0]
cur = T["curve"]
KMAX = {(r["case"], r["N"]): r["K_max"] for r in json.load(open(os.path.join(HERE, "l3cd.json")))["rows"]}
ext = {r["N"]: r for r in rows}
for key, name in (("A11", "(A) 11"), ("B11", "(B) 11 walk"), ("B11q", "(B) 11 flagsq"), ("B20", "(B) 20")):
    for N, ls in ((4, "-"), (16, "--")):
        c = [d for d in cur if d["case"] == name and d["N"] == N]
        e = [d["eps"] for d in c]
        ft = ft_of(ext[N], key)
        prep = ext[N]["antisym"]["T"]
        km = KMAX.get((name, N))
        ns = [d["n_steps"] if km is None else math.ceil(6 * math.sqrt(km / d["eps"])) for d in c]
        lo = [CD.price(ft, n, prep, d["eps"], "CD", "meas", CORR.get(name))["total"] for n, d in zip(ns, c)]
        hi = [CD.price(ft, n, prep, d["eps"], "CD", "unit", CORR.get(name))["total"] for n, d in zip(ns, c)]
        ax.plot(e, lo, ls, color=COL[key], lw=2,
                label=f"{LAB[key]}, N = {N}" + (" (extrap.)" if N == 16 else ""))
        if N == 4:
            ax.fill_between(e, lo, hi, color=COL[key], alpha=0.12, lw=0)
ax.set_xscale("log")
ax.set_yscale("log")
ax.invert_xaxis()
ax.set_xlabel(r"target Trotter error $\varepsilon$ at t = 6 (synthesis error $\leq \varepsilon$)")
ax.set_ylabel("T-equivalents to t = 6")
ax.set_title("(c) FT cost to t = 6 (Clifford+D, max-state K)", loc="left")
ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper left")
style(ax)

# (d) ratio to the forward baseline
ax = axs[1, 1]
fbr = DV["forward_baseline"]["rows"]   # C10h (B) steps (derived.py)
ax.plot(Ns, [r["ratio_B11_over_qutrit"] for r in fbr], "o-", color=COL["B11"], lw=2, ms=4,
        label="(B) 11 SUM / Turro qutrit CX")
ax.plot(Ns, [r["ratio_B20_over_qutrit"] for r in fbr], "o-", color=COL["B20"], lw=2, ms=4,
        label="(B) 20 SUM / Turro qutrit CX")
ax.plot(Ns, [r["ratio_A11_over_qutrit"] for r in tr], "o-", color=COL["A11"], lw=2, ms=4,
        label="(A) 11 SUM / Turro qutrit CX")
ax.plot(Ns, [r["ratio_B11_over_qubitCNOT"] for r in fbr], "s--", color=COL["B11"], lw=1.5, ms=4,
        label="(B) 11 SUM / Turro qubit CNOT")
yB, _ = teq("B11")
ax.plot(Ns, yB / np.array([r["ft_units"] / 2 * TURRO_RZ * CD.per_factor("CD", "meas", DELTA)[0] for r in tr]),
        "^:", color=COL["B11q"], lw=1.5, ms=4, label="(B) 11 FT T-eq / Turro (Clifford+D)")
ax.axvspan(4.5, 33, color="#f3f4f6", zorder=0)
ax.text(5, 1500, "(B) extrapolated", color=MUTED, fontsize=8)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks([2, 4, 8, 16, 32])
ax.set_xticklabels(["2", "4", "8", "16", "32"])
ax.set_xlabel("N")
ax.set_ylabel("ours / forward baseline, per order-2 step")
ax.set_title("(d) price of momentum exchange vs Turro et al.", loc="left")
ax.legend(frameon=False, fontsize=7.5)
style(ax)

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"resources.{ext}"), dpi=150)
print("wrote resources.png / resources.pdf")
