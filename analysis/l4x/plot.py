"""Draw l4x.png / l4x.pdf from l4x.json and parts/ (run l4x.py merge first)."""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = os.path.join(HERE, "parts")
COL = {"A": "#257de0", "B03": "#f47230", "B0": "#00b894", "F": "#d28e05"}
LAB = {"A": "(A) full", "B03": "(B) ΔE_tol=0.3", "B0": "(B) ΔE_tol=0", "F": "forward only"}
CUTMK = {"x1": "o", "lower": "s", "checker": "^", "mixA": "D", "mixB": "v"}
INK, INK2 = "#191919", "#666666"
D = json.load(open(os.path.join(HERE, "l4x.json")))
rows, spin = D["rows"], D["spin"]


def sel(**kw):
    """rows matching kw; mu = 0.3 and chain states unless asked otherwise"""
    kw.setdefault("mu", 0.3)
    chain = kw.pop("chain", True)
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())
            and (r["kind"].startswith("chain") or not chain)]


def late(r):
    return "w500" if f"S_w500" in r else "wlate"


plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False})
fig, ax = plt.subplots(2, 3, figsize=(15, 8.6))

# (a) L4a: mode entropy / Haar(sector) per cut vs N, e/mu chain state, A and F, 11 modes
a = ax[0, 0]
for H in ("A", "F"):
    for c, mk in CUTMK.items():
        xs, ys = [], []
        for r in sorted(sel(grid="g11", H=H, state="emu", tmax=1000.0), key=lambda r: r["N"]):
            w = late(r)
            ref = r["haar"][f"mode_{c}"] if H == "A" else r["haar_fwd"][f"mode_{c}"]
            xs.append(r["N"] + (0.08 if H == "F" else -0.08)); ys.append(r[f"mode_{w}"][c] / ref)
        a.plot(xs, ys, mk, ls="-" if c == "x1" else "none", color=COL[H], ms=6, mfc=COL[H] if H == "A" else "white",
               lw=1, label=f"cut {c}" if H == "A" else None)
for c in D["cuts"]:          # 20 random balanced cuts on the saved t = 1000 state: range
    if c["grid"] == "g11" and c["state"] == "emu" and c["t"] == 1000.0 and c["H"] in ("A", "F"):
        x = c["N"] + (0.08 if c["H"] == "F" else -0.08)
        a.plot([x, x], [c["rand"][0], c["rand"][2]], color=COL[c["H"]], lw=6, alpha=0.18, solid_capstyle="butt")
a.set_xlabel("N"); a.set_ylabel("late S_mode / Haar")
a.set_title("(a) cut dependence, e/μ: (A) filled, F open; bars: 20 random cuts", fontsize=9, color=INK, loc="left")
a.legend(fontsize=7, ncol=2, loc="lower right")

# (b) L4b: S_mode(t) and S(t) to t = 1000, N = 8 (or largest), e/mu, with shell references
a = ax[0, 1]
Nb = max([r["N"] for r in sel(grid="g11", H="A", tmax=1000.0)] or [0])
for H in ("A", "F"):
    fn = [f for f in os.listdir(PARTS) if f.startswith(f"g11_{H}_N{Nb}_mu0.3_t1000_chain")
          and "emu" in json.load(open(os.path.join(PARTS, f)))["states"]]
    if not fn:
        continue
    d = json.load(open(os.path.join(PARTS, fn[0])))
    r = d["states"]["emu"]
    a.plot(np.array(r["t_mode"][1:]), r["S_mode"]["x1"][1:], color=COL[H], lw=2, label=f"{LAB[H]} S_mode")
    a.plot(np.array(r["t"][1:]), r["S"][1:], color=COL[H], lw=1.2, ls="--", label=f"{LAB[H]} S")
    if "shell" in r:
        a.axhline(r["shell"]["narrow"]["mode_x1"], color=COL[H], lw=1, ls=":")
    hz = d["ref"]["haar_sector"]["mode_x1"] if H == "A" else r["haar_fwd"]["mode_x1"]
    a.axhline(hz, color=COL[H], lw=0.8, ls="-.")
a.set_xscale("log"); a.set_xlabel("t"); a.set_ylabel("entropy (nats)")
a.set_title(f"(b) N = {Nb}, e/μ, 11 modes; dotted: energy shell, dash-dot: Haar", fontsize=9, color=INK, loc="left")
a.legend(fontsize=7, loc="upper left")

# (c) L4b: late (t in [500, 1000]) mode entropy / energy-shell (sigma = 0.1) value vs N
a = ax[0, 2]
for H in ("A", "B03", "F"):
    for st, ls in (("emu", "-"), ("emt", "-."), ("ee", "--")):
        xs, ys = [], []
        for r in sorted(sel(grid="g11", H=H, state=st, tmax=1000.0), key=lambda r: r["N"]):
            if "shell" in r:
                xs.append(r["N"]); ys.append(r["mode_w500"]["x1"] / r["shell"]["narrow"]["mode_x1"])
        if xs:
            a.plot(xs, ys, "o", ls=ls, color=COL[H], ms=5, lw=1.5, label=f"{LAB[H]}, {st}")
a.axhline(1, color=INK2, lw=1, ls=":")
a.set_xlabel("N"); a.set_ylabel("late S_mode(x1) / energy-shell value")
a.set_title("(c) fraction of the energy-shell value, t ∈ [500, 1000]", fontsize=9, color=INK, loc="left")
a.legend(fontsize=7, ncol=2, loc="lower left")

# (d) L4c: 11 vs 20 modes, (A), late mode entropy / Haar(sector) and S_K / log M
a = ax[1, 0]
ST = {"ee": "#7f7f7f", "emu": "#257de0", "emt": "#8e44ad", "coh": "#00b894"}
for g, ls, mfc in (("g11", "-", None), ("g20", "--", "white")):
    for k, c in ST.items():
        xs, ys = [], []
        for r in sorted(sel(grid=g, H="A", state=k), key=lambda r: r["N"]):
            w = "w100"                         # t in [100, 200] on both grids
            xs.append(r["N"]); ys.append(r[f"mode_{w}"]["x1"] / r["haar"]["mode_x1"])
        if xs:
            a.plot(xs, ys, "o", ls=ls, color=c, mfc=mfc or c, ms=5, lw=1.4, label=f"{k}, {g[1:]} modes")
a.set_xlabel("N"); a.set_ylabel("late S_mode(x1) / Haar sector")
a.set_title("(d) grid and flavor content, (A), t ∈ [100, 200]; solid 11 modes, dashed 20", fontsize=9, color=INK, loc="left")
a.legend(fontsize=7, ncol=2)

# (e) L4d: random Slater states, fraction of Haar (A: sector, F: fwd space), late mean, x1 cut
a = ax[1, 1]
for H, dx in (("A", -0.12), ("F", 0.12), ("B03", 0.0)):
    for N in sorted({r["N"] for r in rows}):
        v = [r["mode_wlate"]["x1"] / (r["haar"]["mode_x1"] if H != "F" else r["haar_fwd"]["mode_x1"])
             for r in sel(grid="g11", H=H, N=N, chain=False) if r["kind"].startswith("rand")]
        if v:
            a.plot([N + dx] * len(v), v, "o", color=COL[H], ms=4, alpha=0.6, mfc="none")
            a.plot([N + dx], [np.median(v)], "_", color=COL[H], ms=14, mew=2.5,
                   label=LAB[H] if N == 6 else None)
a.set_xlabel("N"); a.set_ylabel("late S_mode(x1) / Haar")
a.set_title("(e) random mixed-flavor Slater states (A, B03 / sector; F / fwd space)", fontsize=9, color=INK, loc="left")
a.legend(fontsize=7, loc="lower left")

# (f) multi-angle forward spin models: late half|half entropy vs N
a = ax[1, 2]
SPC = {"beams2": ("#d28e05", "two beams"), "spread0.2": ("#f47230", "two beams ± 0.2 rad"),
       "spread0.5": ("#e05a90", "two beams ± 0.5 rad"), "beams3": ("#00b894", "3 beams"),
       "multi": ("#257de0", "N directions"), "chain": ("#191919", "chain modes (= F)")}
Ns = sorted({s["N"] for s in spin})
for key, (c, lab) in SPC.items():
    xs, ys = [], []
    for N in Ns:
        m = f"beams{N}" if key == "multi" else key
        s = [x for x in spin if x["N"] == N and x["model"] == m]
        if s:
            xs.append(N); ys.append(s[0]["S_late"])
    a.plot(xs, ys, "o-", color=c, ms=5, lw=1.5, label=lab)
a.plot(Ns, [math.log(N) for N in Ns], color=INK2, ls=":", lw=1, label="log N")
a.plot(Ns, [np.mean([x["haar"] for x in spin if x["N"] == N]) for N in Ns], color=INK2, ls="-.", lw=1, label="Haar")
a.set_xlabel("N"); a.set_ylabel("late half | half entropy")
a.set_title("(f) forward spin models, μ = 1/N, t ∈ [100, 200]", fontsize=9, color=INK, loc="left")
a.legend(fontsize=7)
for a in ax.ravel():
    if a.get_xlabel() == "N":
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l4x.{ext}"), dpi=130)
