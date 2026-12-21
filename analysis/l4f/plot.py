"""Draw l4f.png / l4f.pdf from l4f.json (run l4f.py merge first)."""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
COL = {"A": "#257de0", "B03": "#f47230", "B0": "#00b894", "F": "#d28e05"}
LAB = {"A": "(A) full", "B03": "(B) ΔE_tol=0.3", "B0": "(B) ΔE_tol=0", "F": "forward only"}
MUCOL = {0.05: "#9ecae1", 0.1: "#4292c6", 0.3: "#08519c", 1.0: "#08306b"}
NMK = {4: "o", 5: "s", 6: "^", 7: "D"}
INK, INK2 = "#191919", "#666666"
D = json.load(open(os.path.join(HERE, "l4f.json")))
rows, series = D["rows"], D["series"]


def sel(lst, **kw):
    chain = kw.pop("chain", None)
    out = [r for r in lst if all(r.get(k) == v for k, v in kw.items())]
    if chain is True:
        out = [r for r in out if r["kind"].startswith("chain")]
    elif chain is False:
        out = [r for r in out if r["kind"].startswith("rand")]
    return out


plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False})
fig, ax = plt.subplots(2, 3, figsize=(15, 8.6))


def title(a, s):
    a.set_title(s, fontsize=9, color=INK, loc="left")


# (a) S_FK(t), largest N, e/mu (solid) and all e (dashed)
a = ax[0, 0]
Nmax = max(r["N"] for r in sel(rows, mu=0.3, chain=True))
for H in ("A", "B03", "B0", "F"):
    for st, ls in (("emu", "-"), ("ee", "--")):
        s = sel(series, H=H, N=Nmax, mu=0.3, state=st, chain=True)
        if not s:
            continue
        s = s[0]
        t = np.array(s["t_fk"]); y = np.array([x["S"] for x in s["fk"]])
        m = t > 0
        a.plot(t[m], y[m], ls, color=COL[H], lw=1.3, label=LAB[H] if st == "emu" else None)
r = sel(rows, H="A", N=Nmax, mu=0.3, state="emu", chain=True)
if r:
    a.axhline(r[0]["haar"]["fk_S"], color=INK2, ls="-.", lw=0.9, label="Haar in sector")
    a.axhline(Nmax * math.log(3), color=INK2, ls=":", lw=0.9, label="N log 3")
    if "shell" in r[0]:
        a.axhline(r[0]["shell"]["fk_S"], color=COL["A"], ls=":", lw=1.2, label="energy shell, (A) e/μ")
a.set_xscale("log"); a.set_xlabel("t"); a.set_ylabel("S_FK (nats)")
title(a, f"(a) flavor|momentum entropy, N = {Nmax}, μ = 0.3: e/μ solid, all e dashed")
a.legend(fontsize=7, loc="upper left")

# (b) late S_FK minus its t = 0 value vs N, e/mu (solid) and all e (dashed); Haar - S_FK(0) dotted
a = ax[0, 1]
for H in ("A", "B03", "B0", "F"):
    for st, ls, mk in (("emu", "-", "o"), ("ee", "--", "s")):
        rr = sorted(sel(rows, H=H, mu=0.3, state=st, chain=True), key=lambda r: r["N"])
        if not rr:
            continue
        a.plot([r["N"] for r in rr], [r["fk_wlate"]["S"] - r["fk0"]["S"] for r in rr], ls, marker=mk,
               color=COL[H], ms=4, lw=1.2, label=LAB[H] if st == "emu" else None)
rr = sorted(sel(rows, H="A", mu=0.3, state="emu", chain=True), key=lambda r: r["N"])
a.plot([r["N"] for r in rr], [r["haar"]["fk_S"] - r["fk0"]["S"] for r in rr], ":", color=INK2, lw=1,
       label="Haar − S_FK(0), e/μ")
rr = sorted(sel(rows, H="A", mu=0.3, state="ee", chain=True), key=lambda r: r["N"])
a.plot([r["N"] for r in rr], [r["haar"]["fk_S"] for r in rr], ":", color=INK, lw=1, label="Haar − S_FK(0), all e")
a.set_xlabel("N"); a.set_ylabel("late S_FK − S_FK(t=0) (nats)")
title(a, "(b) growth of S_FK, μ = 0.3, t ∈ [500, 1000]")
a.legend(fontsize=7, loc="upper left")

# (c) late S_FK / energy-shell value vs N, chain states, (A) and F
a = ax[0, 2]
for H in ("A", "B03", "B0", "F"):
    for st, ls, mk in (("emu", "-", "o"), ("emt", "-.", "^"), ("ee", "--", "s")):
        rr = sorted([r for r in sel(rows, H=H, mu=0.3, state=st, chain=True) if "shell" in r], key=lambda r: r["N"])
        if not rr:
            continue
        a.plot([r["N"] for r in rr], [r["fk_wlate"]["S"] / r["shell"]["fk_S"] for r in rr], ls, marker=mk,
               color=COL[H], ms=4, lw=1.1, label=LAB[H] if st == "emu" else None)
a.axhline(1, color=INK2, lw=0.8)
a.set_xlabel("N"); a.set_ylabel("late S_FK / energy-shell value")
title(a, "(c) S_FK vs its energy shell: e/μ solid, e/μ/τ dash-dot, all e dashed")
a.legend(fontsize=7, loc="lower left")

# (d) part 1: random states, late S_mode / shell vs mu, A (filled) and F (open), per N
a = ax[1, 0]
mus = sorted({r["mu"] for r in sel(rows, chain=False)})
YCLIP = (0.55, 1.35)
for H in ("A", "F"):
    for N in sorted({r["N"] for r in sel(rows, H=H, chain=False)}):
        xs, med, lo, hi = [], [], [], []
        for mu in mus:
            v = [r["mode_wlate"]["x1"] / r["shell"]["mode_x1"] for r in sel(rows, H=H, N=N, mu=mu, chain=False)
                 if "shell" in r]
            if v:
                xs.append(mu * (1.12 if H == "F" else 0.89) * 1.025 ** (N - 5.5))
                med.append(np.median(v)); lo.append(min(v)); hi.append(max(v))
        if not xs:
            continue
        a.errorbar(xs, med, yerr=[np.array(med) - lo, np.array(hi) - med], marker=NMK.get(N, "o"), color=COL[H],
                   mfc=COL[H] if H == "A" else "white", ms=4, lw=0.9, capsize=1.5, label=f"{H}, N = {N}")
        for x, h in zip(xs, hi):
            if h > YCLIP[1]:
                a.annotate(f"↑{h:.1f}", (x, YCLIP[1]), xytext=(0, -9), textcoords="offset points",
                           fontsize=6, color=COL[H], ha="center")
a.set_ylim(*YCLIP)
a.axhline(1, color=INK2, lw=0.8)
a.set_xscale("log"); a.set_xlabel("μ"); a.set_ylabel("late S_mode / energy shell")
title(a, "(a′) random mixed-flavor states (12 per N, μ), t ∈ [500, 1000]: median, range")
a.legend(fontsize=7, ncol=2, loc="lower left")

# (e) part 1: approach in time, median S_mode / shell vs t, (A), per mu, largest random N
a = ax[1, 1]
Nr = max([r["N"] for r in sel(rows, H="A", chain=False) if r["mu"] in (0.05, 1.0)] or [0])
for mu in mus:
    ss = sel(series, H="A", N=Nr, mu=mu, chain=False)
    if not ss:
        continue
    shells = {(r["kind"], r["state"]): r["shell"]["mode_x1"] for r in sel(rows, H="A", N=Nr, mu=mu, chain=False)}
    t = np.array(ss[0]["t_mode"])
    Y = np.array([np.array(s["mode_x1"]) / shells[(s["kind"], s["state"])] for s in ss])
    m = t > 0
    a.plot(t[m] * mu, np.median(Y, axis=0)[m], color=MUCOL.get(mu, INK), lw=1.4, label=f"μ = {mu}")
    a.fill_between(t[m] * mu, Y.min(axis=0)[m], Y.max(axis=0)[m], color=MUCOL.get(mu, INK), alpha=0.12, lw=0)
a.axhline(1, color=INK2, lw=0.8)
a.set_xscale("log"); a.set_xlabel("t μ"); a.set_ylabel("S_mode / energy shell")
title(a, f"(b′) random states, (A), N = {Nr}: median and range vs t μ")
a.legend(fontsize=7, loc="lower right")

# (f) part 2: N = 8 chain states, late S_mode / shell per H and state
a = ax[1, 2]
states = ["emu", "emt", "coh", "ee"]
for j, H in enumerate(("A", "B03", "B0", "F")):
    for i, st in enumerate(states):
        r = [x for x in sel(rows, H=H, N=Nmax, mu=0.3, state=st, chain=True) if "shell" in x]
        if not r:
            continue
        r = r[0]
        x = i + (j - 1.5) * 0.18
        a.bar(x, r["mode_wlate"]["x1"] / r["shell"]["mode_x1"], width=0.17, color=COL[H],
              label=LAB[H] if i == 0 else None)
        a.plot(x, r["mode_w100"]["x1"] / r["shell"]["mode_x1"], "_", color=INK, ms=9, mew=1.5)
a.set_xticks(range(len(states))); a.set_xticklabels(["e/μ", "e/μ/τ", "(e+μ)/√2", "all e"])
a.axhline(1, color=INK2, lw=0.8)
a.set_ylabel("S_mode / own energy shell")
title(a, f"(c′) N = {Nmax}, μ = 0.3: bars t ∈ [500, 1000], ticks t ∈ [100, 200]")
a.legend(fontsize=7, loc="upper right")

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l4f.{ext}"), dpi=150)
print("wrote l4f.png/pdf")
