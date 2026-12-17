"""Plot L3cd: (a) T per gate vs precision, (b) totals to t = 6 vs N.  Reads l3cd.json."""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "l3cd.json")))
L3 = lambda e: np.log(1 / e) / np.log(3)  # noqa: E731
C = {"CD": "#2a6fdb", "CR": "#d9822b", "PG": "#5b8c3a", "A": "#7a3fb0", "B": "#1f9e89"}

fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))

eps = np.logspace(-2, -16, 200)
def cd(e, g, kind):
    if kind == "diag":
        e = e / 2
        a0, s = {"meas": (4.5, 6.36), "unit": (6.4, 9.70)}[g]
        return 2 * (a0 + s * L3(e))
    e = e / 3
    a0, s = {"meas": (13.6, 6.37), "unit": (22.5, 9.70)}[g]
    return 3 * (a0 + s * L3(e))
def cr(e, g, kind):
    k, f = (2, 2) if kind == "diag" else (3, 3)
    return k * {"meas": 4, "unit": 7}[g] * (3.20 + 10.77 * np.log10(f / e))
def pg(e, kind):
    t = 24 * np.ceil(np.log(2 * np.pi / (3 * e)) / np.log(3)) - 51
    return t if kind == "diag" else 5 * 24 * np.ceil(np.log(2 * np.pi * 5 / (3 * e)) / np.log(3)) - 5 * 51
for kind, ls in (("diag", "-"), ("nondiag", "--")):
    lab = "diagonal" if kind == "diag" else "arbitrary"
    a.fill_between(-np.log10(eps), cd(eps, "meas", kind), cd(eps, "unit", kind), color=C["CD"], alpha=0.18, lw=0)
    a.plot(-np.log10(eps), cd(eps, "meas", kind), ls, color=C["CD"], lw=2, label=f"Clifford+D, {lab}")
    a.fill_between(-np.log10(eps), cr(eps, "meas", kind), cr(eps, "unit", kind), color=C["CR"], alpha=0.18, lw=0)
    a.plot(-np.log10(eps), cr(eps, "meas", kind), ls, color=C["CR"], lw=2, label=f"Clifford+R, {lab}")
    a.plot(-np.log10(eps), pg(eps, kind), ls, color=C["PG"], lw=2, label=f"built PG, {lab}")
a.plot(-np.log10(eps), 8 * np.log(1 / eps) / np.log(6), ":", color="0.4", lw=2, label="counting line (arbitrary)")
a.set_yscale("log")
a.set_xlabel(r"$\log_{10}(1/\varepsilon)$ per gate")
a.set_ylabel("T per gate")
a.set_title("(a) T per synthesized gate", loc="left", fontsize=10)
a.legend(fontsize=7, frameon=False, ncol=1)
a.grid(alpha=0.25)

rows = [r for r in R["rows"] if r["eps"] == 1e-3]
for case, key in (("(A) 11", "A"), ("(B) 11 walk", "B")):
    rr = sorted((r for r in rows if r["case"] == case), key=lambda r: r["N"])
    N = [r["N"] for r in rr]
    lo = [r["Teq_CD_meas_Kmax"] for r in rr]
    hi = [r["Teq_CD_unit_Kmax"] for r in rr]
    b.fill_between(N, lo, hi, color=C[key], alpha=0.2, lw=0)
    b.plot(N, lo, "-o", color=C[key], ms=4, lw=2, label=f"{case[:3]} Clifford+D")
    b.plot(N, [r["Teq_CR_meas_Kmax"] for r in rr], "--", color=C[key], lw=1.5, label=f"{case[:3]} Clifford+R")
    b.plot(N, [r["Teq_PGb"] * r["n_steps_Kmax"] / r["n_steps"] for r in rr], ":", color=C[key], lw=1.5, label=f"{case[:3]} built PG")
b.set_xscale("log"); b.set_yscale("log")
b.set_xticks([2, 4, 8, 16, 32]); b.set_xticklabels(["2", "4", "8", "16", "32"])
b.set_xlabel("N"); b.set_ylabel(r"$T$-equivalents to $t=6$")
b.set_title(r"(b) totals, 11 modes, $\varepsilon=10^{-3}$, max-state K (band: unitary gadgets)", loc="left", fontsize=10)
b.legend(fontsize=7, frameon=False, ncol=2)
b.grid(alpha=0.25)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l3cd.{ext}"), dpi=150)
