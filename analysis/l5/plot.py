"""Figure for L5.  Reads l5.json (``l5.py merge``); writes l5.png / .pdf.

  python3 analysis/l5/plot.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "l5.json")))
INK, MUTED, GRIDC = "#191919", "#666666", "#e6e6e6"
SER = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
FLAV = {0: ("e", SER[0]), 1: ("μ", SER[1]), 2: ("τ", SER[2])}
SEQ = ["#bcd6f5", "#86b4ea", "#4f91de", "#257de0", "#1a5aa6", "#103a6e"]   # light -> dark
M11 = [(1, -2), (1, -1), (1, 0), (1, 1), (1, 2), (2, -2), (2, -1), (2, 0), (2, 1), (2, 2), (3, 0)]
plt.rcParams.update({"font.size": 9})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, color=GRIDC, lw=0.6)
    ax.set_axisbelow(True)


def label(ax, s):
    ax.text(-0.14, 1.05, s, transform=ax.transAxes, fontsize=11, fontweight="bold", color=INK)


def title(ax, s):
    ax.set_title(s, fontsize=8.5, color=INK, loc="left")


def pick(L, c, dE, dt):
    return next(r for r in L if r["circuit"] == c and r["dE"] == dE and abs(r["dt"] - dt) < 1e-9)


def shots_panel(ax, recs, key, idx, colors, names, se_key):
    """exact lines + 1e3-shot circuit points; first (rec, state) filled, second open."""
    for i, (rec, state) in enumerate(recs):
        r = rec["states"][state]
        t = np.array(rec["t"])
        ex = np.array(r["exact_" + key])
        sh = r["shots"]["1000"]
        v, se = np.array(sh[key]), np.array(sh[se_key])
        for a, c, nm in zip(idx, colors, names):
            if i == 0:
                ax.plot(t, ex[:, a], color=c, lw=2, label=nm)
            ax.errorbar(t + 0.07 * i, v[:, a], yerr=se[:, a], fmt="o" if i == 0 else "s", ms=4,
                        mfc=c if i == 0 else "white", mec=c, ecolor=c, elinewidth=1, lw=0)
    ax.set_xlabel("t")
    style(ax)


fig, axs = plt.subplots(3, 3, figsize=(15, 12.5))
fig.subplots_adjust(wspace=0.3, hspace=0.5, left=0.06, right=0.98, top=0.95, bottom=0.05)
a2 = R["a2"]
N2 = [(pick(a2, "B", None, 0.4), "eμ"), (pick(a2, "A", None, 0.4), "eμ")]

# (a) N = 2 flavor
ax = axs[0, 0]
shots_panel(ax, N2, "n", [0, 1, 2], [c for _, c in FLAV.values()],
            [f"n_{nm}" for nm, _ in FLAV.values()], "n_se")
ax.set_ylabel("flavor fraction n_α")
ax.set_ylim(-0.03, 0.8)
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
title(ax, "(a) L5a, N = 2, eμ: exact (lines) vs 1e3 shots of the\n"
          "gate-level circuit, δt = 0.4: (B) pairwise ●, (A) collective □")
label(ax, "a")

# (b) N = 2 mode occupations + echo
ax = axs[0, 1]
mi = [M11.index((1, -2)), M11.index((1, -1))]
shots_panel(ax, N2, "occ", mi, [SER[6], SER[4]], ["N(1,−2)", "N(1,−1)"], "occ_se")
for i, (rec, state) in enumerate(N2[:1]):
    r = rec["states"][state]
    t = np.array(rec["t"])
    ax.plot(t, r["exact_echo"], color=SER[5], lw=2, label="echo |⟨ψ₀|ψ(t)⟩|²")
    sh = r["shots"]["1000"]
    ax.errorbar(t, sh["echo"], yerr=sh["echo_se"], fmt="o", ms=4, mfc=SER[5], mec=SER[5],
                ecolor=SER[5], elinewidth=1, lw=0)
ax.set_ylabel("mode occupation / echo")
ax.set_ylim(-0.03, 1.05)
ax.legend(frameon=False, fontsize=8, loc="upper right")
title(ax, "(b) L5a, N = 2, eμ: momentum-exchange signal\n(mode occupations, echo), same runs")
label(ax, "b")

# (c) N = 4
ax = axs[0, 2]
if "a4a" in R:
    recs = [(R["a4a"][0], "eemumu"), (pick(R["a4b"], "B", None, 0.4), "eeμμ")]
    ttl = "(A) collective ●, (B) pairwise □"
else:
    recs, ttl = [(pick(R["a4b"], "B", None, 0.4), "eeμμ")], "(B) pairwise ●"
shots_panel(ax, recs, "n", [0, 1, 2], [c for _, c in FLAV.values()],
            [f"n_{nm}" for nm, _ in FLAV.values()], "n_se")
ax.set_ylabel("flavor fraction n_α")
ax.set_ylim(-0.03, 0.8)
title(ax, f"(c) L5a, N = 4, eeμμ (L2a state): exact vs 1e3 shots,\nδt = 0.4: {ttl}")
label(ax, "c")

# (d) circuit fidelity vs steps
L = R.get("l5b", {})
ax = axs[1, 0]
alls = sorted([v for v in L.values() if v["fam"] == "all"], key=lambda v: -v["scale"])
for i, v in enumerate(alls):
    ax.plot([s["j"] for s in v["steps"]], [s["F"] for s in v["steps"]], "o-",
            color=SEQ[min(i + 1, len(SEQ) - 1)], lw=2, ms=4,
            label=f"s = {v['scale']:g}: p₂ = {v['p2']:.1e}, T₁ = {v['T1_10'] / 1e3:g} ms")
ax.set_yscale("log")
ax.set_ylim(3e-3, 1.1)
ax.set_xlabel("Trotter steps (δt = 0.4)")
ax.set_ylabel("circuit fidelity (trajectory mean)")
title(ax, "(d) L5b, N = 2 (B) circuit, 18 qutrits: fidelity with the\n"
          "noiseless circuit; noise = current SC qutrits × s")
ax.legend(frameon=False, fontsize=7, loc="lower left")
style(ax)
label(ax, "d")

PIPE_N = [("raw", "raw", SER[7]), ("ps", "post-selected (PS)", SER[3]), ("psro", "PS + readout inv.", SER[1]),
          ("psro_dr", "PS + readout + DR", SER[0]), ("zne_lin", "PS + readout + ZNE", SER[2])]
PIPE_O = [("raw", "raw", SER[7]), ("ps", "post-selected (PS)", SER[3]), ("ps_dr", "PS + DR", SER[0]),
          ("zne_lin", "PS + ZNE", SER[2])]
REF = "all/0.001" if "all/0.001" in L else None


def pipe_panel(ax, v, pfx, pipes, noiseless):
    for k, nm, c in pipes:
        pts = [(s["j"], s.get(pfx + k)) for s in v["steps"] if s.get(pfx + k) is not None]
        if pts:
            ax.plot(*zip(*pts), "o-", color=c, lw=2, ms=4, label=nm)
    jj = [s["j"] for s in v["steps"]]
    ax.plot(jj, noiseless, "--", color=INK, lw=1, label="noiseless circuit (Trotter)")
    ax.set_xlabel("Trotter steps (δt = 0.4)")
    ax.legend(frameon=False, fontsize=7.5)
    style(ax)


ax = axs[1, 1]
if REF:
    v = L[REF]
    pipe_panel(ax, v, "err_", PIPE_N,
               [max(np.abs(np.array(s["n_circ"]) - np.array(s["n_exact"]))) for s in v["steps"]])
    ax.plot([s["j"] for s in v["steps"]], [max(s["se"]) for s in v["steps"]], ":", color=MUTED, lw=1.5,
            label="shot noise 1σ (PS)")
    ax.legend(frameon=False, fontsize=7.5)
    title(ax, f"(e) flavor: max_α |n_α − exact|, s = {v['scale']:g} (p₂ = {v['p2']:.1e},\n"
              f"T₁ = {v['T1_10'] / 1e3:g}/{v['T1_21'] / 1e3:g} ms), {v['n_traj'] * v['spt']} shots")
ax.set_ylabel("max_α |Δn_α|")
label(ax, "e")

ax = axs[1, 2]
if REF:
    v = L[REF]
    pipe_panel(ax, v, "oerr_", PIPE_O,
               [max(np.abs(np.array(s["occ_circ"]) - np.array(s["occ_exact"]))) for s in v["steps"]])
    title(ax, f"(f) momentum: max_m |N_m − exact|, s = {v['scale']:g}")
ax.set_ylabel("max_m |ΔN_m|")
label(ax, "f")

# (g) error budget: decay rate per step
ax = axs[2, 0]
for fam, nm, c in (("all", "gates + T₁", SER[0]), ("gate", "gate errors only", SER[1]),
                   ("T1", "T₁ decay only", SER[2])):
    xs, ys = [], []
    for v in L.values():
        if v["fam"] != fam:
            continue
        F = np.array([s["F"] for s in v["steps"]])
        j = np.array([s["j"] for s in v["steps"]])
        ok = F > 0.01
        if ok.sum() >= 2:
            ys.append(-np.polyfit(j[ok], np.log(F[ok]), 1)[0])
        elif ok.sum() == 1:
            ys.append(-np.log(F[ok][0]) / j[ok][0])
        else:
            continue
        xs.append(v["scale"])
    if xs:
        o = np.argsort(xs)
        ax.plot(np.array(xs)[o], np.array(ys)[o], "o-", color=c, lw=2, ms=5, label=nm)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("noise scale s (s = 1: p₂ = 2.7e-2, T₁ = 60/30 μs)")
ax.set_ylabel("−d ln F / d(step)")
title(ax, "(g) error budget: fidelity decay per Trotter step")
ax.legend(frameon=False, fontsize=8)
style(ax)
label(ax, "g")


def usable(ax, pfx, pipes, tol, sig, ttl, lab, min_acc=0):
    """Steps until the error first exceeds tol + 2 sigma (sigma = shot noise of the
    pipeline) or fewer than ``min_acc`` shots survive post-selection."""
    for k, nm, c in pipes:
        xs, ys = [], []
        for v in sorted([v for v in L.values() if v["fam"] == "all"], key=lambda v: v["scale"]):
            n_ok = 0
            shots = v["n_traj"] * v["spt"]
            for s in v["steps"]:
                e = s.get(pfx + k)
                if e is None or e > tol + 2 * sig(s, shots) or s["accept"] * shots < min_acc:
                    break
                n_ok = s["j"]
            xs.append(v["scale"])
            ys.append(n_ok)
        if xs:
            ax.plot(xs, ys, "o-", color=c, lw=2, ms=5, label=nm)
    ax.set_xscale("log")
    ax.set_xlabel("noise scale s (p₂ = 2.7e-2·s, T₁ = 60 μs / s)")
    ax.set_ylabel(f"steps with error ≤ {tol} + 2σ(shots)")
    title(ax, ttl)
    ax.legend(frameon=False, fontsize=7.5)
    style(ax)
    label(ax, lab)


PIPE_E = [("raw", "raw", SER[7]), ("ro", "readout-corrected", SER[1]), ("dr", "DR (÷ identity-circuit echo)", SER[0])]
usable(axs[2, 1], "eerr_", PIPE_E, 0.05,
       lambda s, n: np.sqrt(max(s["echo_exact"] * (1 - s["echo_exact"]), 0.01) / n),
       "(h) usable steps, echo |⟨ψ₀|ψ(t)⟩|² (persistence);\n15 steps = t 6; runs stop when F < 0.005", "h")
usable(axs[2, 2], "oerr_", PIPE_O, 0.05,
       lambda s, n: np.sqrt(0.25 / max(s["accept"] * n, 1)),
       "(i) usable steps, momentum (max_m |ΔN_m|);\n≥ 100 post-selected shots required", "i", min_acc=100)

for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l5.{ext}"), dpi=150)
print("wrote l5.png/.pdf")
