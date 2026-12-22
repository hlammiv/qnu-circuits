"""L3k figure from sens.json:  python3 analysis/l3k/plot.py  -> l3k.png / l3k.pdf
(a) K_pf of (A) and (B) on 11 modes vs N: measured before (filled), l3k measured (open diamonds), the
    l3cd extrapolation (solid: max(K_last, bN cover)) and the data fit (dashed: least-squares a + bN
    over measured N >= 5), out to N = 32 where the 28-mode crossing sits.
(b) the scaling guess K_g(N) = K_g(4) K11(N) / K11(4) on 20 and 28 modes: measured / guess (no margin);
    the band is l3cd's 1.1 margin.
(c) crossing N (first N with FT (A) below (B), Clifford+D measured, eps 1e-3) vs a factor f on every
    modelled (A) K (f < 1: (A) K overestimated, or (B) K underestimated by 1/f); markers: the crossing
    under the other extrapolation laws."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
S = json.load(open(os.path.join(HERE, "sens.json")))
import sens  # noqa: E402

CA, CB = "#2a6fb0", "#c8553d"
COL = {"11": "#2a6fb0", "20": "#3d9970", "28": "#c8553d"}
fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.8))
new = {tuple(k.split()): v for k, v in S["l3k_measured"].items()}
extra = {(k[0], k[1], int(k[2][1:]), k[3]): (v["K"], v["n_states"], v["dt"]) for k, v in new.items()}

# (a) 11 modes
a = ax[0]
Ns = list(range(3, 33))
for tr, c in (("A", CA), ("B", CB)):
    case = f"({tr}) 11"
    a.plot(Ns, [sens.KModel(extra=extra).K(case, N) for N in Ns], "-", color=c, lw=1.6,
           label=f"({tr}) l3cd law (cover)")
    a.plot(Ns, [sens.KModel(extra=extra, law_A="lsq", law_B="lsq").K(case, N) for N in Ns], "--", color=c, lw=1.0,
           label=f"({tr}) data fit (lsq a+bN)")
    meas = sorted((k[2], v) for k, v in sens.EMP.items() if k[0] == tr and k[1] == "11" and k[3] == "pf")
    a.plot([m[0] for m in meas], [m[1] for m in meas], "o", color=c, ms=5, label=f"({tr}) measured before")
    p = sorted((k[2], v[0]) for k, v in extra.items() if k[0] == tr and k[1] == "11" and k[3] == "pf")
    if p:
        a.plot([x[0] for x in p], [x[1] for x in p], "D", mfc="none", mec=c, ms=10, mew=1.8,
               label=f"({tr}) measured, l3k")
a.axvline(11, color="0.5", lw=0.8, ls=":")
a.text(11.3, 1.2, "N = modes", fontsize=7, color="0.4")
a.set_xlabel("N")
a.set_ylabel("K (phase-fixed, max over states)")
a.set_title("(a) 11 modes: measured K and the extrapolation laws")
a.set_yscale("log")
a.set_ylim(1, 60)
a.legend(fontsize=7, loc="upper left", ncol=2)
a.grid(alpha=0.3, which="both")

# (b) scaling guess on 20 / 28 modes
a = ax[1]
a.axhspan(1.0, sens.MARGIN, color="0.85", lw=0)
a.axhline(1.0, color="k", lw=0.8)
for r in S["measured_vs_model"]:
    if r["grid"] == "11":
        continue
    y = r["K"] / r["guess_no_margin"]
    mk = "o" if r["tr"] == "A" else "s"
    a.plot(r["N"] + (-0.06 if r["tr"] == "A" else 0.06), y, mk, color=COL[r["grid"]],
           mfc="none" if r["source"] == "l3k" else COL[r["grid"]], ms=8, mew=1.6)
    a.annotate(f"({r['tr']}) {r['grid']}", (r["N"], y), textcoords="offset points", xytext=(8, -3), fontsize=7)
a.set_xlabel("N")
a.set_ylabel("measured K / scaling guess (no margin)")
a.set_title("(b) 20 / 28 modes: K_g(4) K11(N)/K11(4) vs measured")
a.set_xticks([3, 4, 5, 6])
a.set_xlim(2.5, 6.5)
a.grid(alpha=0.3)
a.text(2.6, 1.03, "l3cd margin 1.1", fontsize=7, color="0.35")

# (c) crossing vs f
a = ax[2]
for g in ("11", "20", "28"):
    cur = [(f, n) for f, n in S["curve"][g] if n is not None]
    a.step([c[0] for c in cur], [c[1] for c in cur], where="post", color=COL[g], lw=1.8, label=f"{g} modes")
a.axvline(1, color="k", lw=0.8, ls=":")
mk = {"B flat (max measured)": ("v", "(B) flat"), "A affine 1.51+0.265N": ("^", "(A) affine"),
      "data fit: a+bN least squares over measured N>=5, both": ("*", "data fit, both"),
      "A flat, B flat": ("x", "both flat")}
for name, (m, lab) in mk.items():
    v = S["scenarios"][name]["28"]["integer"]
    if v is not None:
        a.plot(1.0, v, m, color=COL["28"], ms=9, mfc="none", mew=1.5, ls="none", label=f"28: {lab} ({v})")
a.set_xscale("log")
a.set_yscale("log")
a.set_xlabel("f: factor on every modelled (A) K  (= 1/f on (B))")
a.set_ylabel("crossing N (FT (A) < (B), CD meas, eps 1e-3)")
a.set_title("(c) crossing vs K error")
a.legend(fontsize=7)
a.grid(alpha=0.3, which="both")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l3k.{ext}"), dpi=150)
