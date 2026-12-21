"""C6d figure from c6d.json: (a) per-step cost by gate kind, Z_9 x Z_9 over cyclic, (b) K per
state, (c) totals to t = 6, (d) rank-r basis-change cost per column."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "c6d.json")))
C1, C2c, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))

# (a) per-step ratio p99 / cyc at N = 4, by metric
N = "4"
cy, p9 = R["census"]["cyc ft"][N], R["census"]["p99 ft"][N]
cyn, p9n = R["census"]["cyc nt"][N], R["census"]["p99 nt"][N]
items = [("NT SUM", cyn["sum"], p9n["sum"]), ("FT T", cy["T"], p9["T"]),
         ("non-diag.\nrotations", cy["nondiag"], p9["nondiag"]),
         ("single-level\nphases", cy["single"], p9["single"]),
         ("general\ndiagonals", cy["general"], p9["general"])]
x = np.arange(len(items))
r = [b / a for _, a, b in items]
a0 = ax[0]
a0.bar(x, r, width=0.6, color=C2c)
a0.axhline(1, color=INK2, lw=0.8)
a0.axhline(161 / 55, color=INK2, lw=0.8, ls=":")
a0.text(len(items) - 0.6, 161 / 55 - 0.12, "points 161 / 55", ha="right", va="top", color=INK2, fontsize=8)
for xi, ri in zip(x, r):
    a0.text(xi, ri + 0.05, f"{ri:.2f}", ha="center", va="bottom", color=INK, fontsize=8)
a0.set_xticks(x, [i[0] for i in items], fontsize=7.5)
a0.set_ylim(0, 3.4)
a0.set_ylabel("Z9xZ9 / cyclic, per order-2 step")
a0.set_title("(a) per-step cost, N = 4, 11 modes", fontsize=9, loc="left")

# (b) K per state
a1 = ax[1]
for (key, col, lab) in (("N3", C1, "N = 3"), ("N4", C2c, "N = 4")):
    f = os.path.join(HERE, "parts", f"trot_p99_{key}_dt0.2.jsonl")
    l6 = os.path.join(HERE, "..", "l3e6", "parts", f"surv_A_11_{key}_dt0.2.jsonl")
    if not os.path.exists(f):
        continue
    p = {json.loads(s)["state"]: json.loads(s) for s in open(f)}
    c = {json.loads(s)["state"]: json.loads(s) for s in open(l6)}
    s = sorted(set(p) & set(c))
    a1.scatter([c[k]["K_phasefixed"] for k in s], [p[k]["K_phasefixed"] for k in s], s=10,
               color=col, label=lab, alpha=0.8, edgecolors="white", linewidths=0.4)
lim = [0.01, 5]
a1.plot(lim, lim, color=INK2, lw=0.8)
a1.set_xscale("log"); a1.set_yscale("log"); a1.set_xlim(lim); a1.set_ylim(lim)
a1.set_xlabel("K (phase-fixed), cyclic L = 28"); a1.set_ylabel("K, Z9xZ9 (L = 81)")
a1.legend(frameon=False, fontsize=8)
a1.set_title("(b) Trotter constant per state, dt = 0.2", fontsize=9, loc="left")

# (c) totals to t = 6, eps 1e-3
a2 = ax[2]
rows = [r_ for r_ in R["totals"]["rows"] if r_["eps"] == 1e-3]
Ns = [r_["N"] for r_ in rows]
for name, col, lab in (("cyc", C1, "cyclic Z28"), ("p99", C2c, "Z9xZ9")):
    a2.plot(Ns, [r_[f"Teq_CD_meas_{name}_compiled"] for r_ in rows], color=col, lw=2, marker="o",
            ms=4, label=lab)
a2.set_yscale("log"); a2.set_xscale("log")
a2.set_xticks([2, 4, 8, 16, 32], ["2", "4", "8", "16", "32"]); a2.minorticks_off()
a2.set_xlabel("N"); a2.set_ylabel("T-equivalents to t = 6 (eps 1e-3, Clifford+D)")
a2.legend(frameon=False, fontsize=8)
a2.set_title("(c) (A) 11 totals", fontsize=9, loc="left")

# (d) rank-r basis change, cost per special column
a3 = ax[3]
W = R["rank"]["W_rank_r"]
rs = sorted({w["r"] for w in W})
for mode, key, col, lab in (("nt", "sum", C1, "NT SUM"), ("ft", "nondiag", C2c, "FT non-diag. rotations x 5")):
    y = [np.mean([w[key] for w in W if w["r"] == r_ and w["mode"] == mode]) / r_ * (5 if mode == "ft" else 1)
         for r_ in rs]
    a3.plot(rs, y, color=col, lw=2, marker="o", ms=4, label=lab)
a3.set_ylim(0, None)
a3.set_xlabel("special columns r (11-mode register)"); a3.set_ylabel("cost per column")
a3.legend(frameon=False, fontsize=8)
a3.set_title("(d) rank-r basis change W", fontsize=9, loc="left")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"c6d.{ext}"), dpi=160)
