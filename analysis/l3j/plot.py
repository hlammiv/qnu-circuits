"""Plot L3j: compiled T per factor vs precision, against the fits.  Reads l3j.json."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "l3j.json")))
FIT = {"rz_meas": (4.5, 6.36), "rz_unit": (6.4, 9.70), "refl_meas": (13.6, 6.37), "refl_unit": (22.5, 9.70)}
C = {"rz_A": "#7a3fb0", "rz_B": "#1f9e89", "rz_Bsub": "#1f9e89", "refl_A": "#d9822b", "refl_B": "#b8452e",
     "refl_multi": "#8c6d1f", "rz_pilot": "#7a3fb0", "refl_pilot": "#d9822b",
     "fit": "#2a6fdb", "step": "0.25"}
LAB = {"rz_A": r"$R_Z$, (A) 11 (all)", "rz_B": r"$R_Z$, (B) 11 (sample)", "rz_Bsub": None,
       "refl_A": "reflection, (A) 11", "refl_B": "reflection, (B) 11",
       "refl_multi": "reflection, 2-/3-reflection gates", "rz_pilot": "level-14 pilot (squares)", "refl_pilot": None}

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharex=True)
d = np.logspace(-3, -11, 400)
x = -np.log10(d)
sm = R["step_model"]
ds = np.array(sorted(float(k) for k in sm))
rng = np.random.default_rng(0)
for ax, g in zip(axes, ("meas", "unit")):
    for kind, ls in (("rz", "-"), ("refl", "--")):
        a, b = FIT[f"{kind}_{g}"]
        ax.plot(x, a + b * np.log(1 / d) / np.log(3), ls, color=C["fit"], lw=1.6,
                label=f"fit, {'$R_Z$ (phase copy)' if kind == 'rz' else 'reflection (as found)'}")
    ax.plot(-np.log10(ds), [sm[f"{v:.4g}"][f"T_{g}_copy"] for v in ds], color=C["step"], lw=1.3,
            label="compiler, generic angles (step model)")
    seen = set()
    for k, c in sorted(R["compiled"].items()):
        s = c["set"]
        dl = c["delta"]
        y = [r[f"paper_T_{g}"] if s.startswith("rz") else r[f"T_{g}"] for r in c["rows"]]
        yp = [r[f"pool_T_{g}_copy"] if s.startswith("rz") else r[f"pool_T_{g}"] for r in c["rows"]]
        off = {"rz_A": -0.12, "rz_B": -0.04, "rz_Bsub": -0.04, "refl_A": 0.06, "refl_B": 0.14,
               "refl_multi": 0.22, "rz_pilot": -0.08, "refl_pilot": 0.08}[s]
        xx = -np.log10(dl) + off + rng.uniform(-0.025, 0.025, len(y))
        mk = "s" if s.endswith("pilot") else ("o" if s.startswith("rz") else "^")
        lab = LAB[s] if LAB[s] and s not in seen else None
        seen.add(s)
        ax.scatter(xx, y, s=10, marker=mk, color=C[s], alpha=0.75, lw=0, label=lab)
        ax.scatter(xx + 0.3, yp, s=10, marker=mk, facecolor="none", edgecolor=C[s], alpha=0.6, lw=0.6,
                   label=("cheapest in pool (open)" if s == "rz_A" and "pool" not in seen else None))
        if s == "rz_A":
            seen.add("pool")
        ax.plot([xx.mean() - 0.06, xx.mean() + 0.06], [np.mean(y)] * 2, color="k", lw=2)
    ax.set_xlabel(r"$\log_{10}(1/\delta)$, $\delta$ = Frobenius error per factor")
    ax.set_ylabel(f"T per factor ({'measured' if g == 'meas' else 'unitary'} gadgets)")
    ax.set_title(f"({'a' if g == 'meas' else 'b'}) {'measured' if g == 'meas' else 'unitary'} gadgets",
                 loc="left", fontsize=10)
    ax.grid(alpha=0.25)
axes[0].legend(fontsize=7, frameon=False, loc="upper left")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l3j.{ext}"), dpi=150)
print("wrote l3j.png/pdf")
