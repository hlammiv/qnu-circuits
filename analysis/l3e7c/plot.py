"""Plot L3e7c: (a) per-step cost vs N, (b) cost to t = 6 at eps = 1e-3 vs N,
(A) 28 against (B) 28 (11-mode cases thin, for reference).
Reads l3e7c.json, ../l3cd/l3cd.json, ../l3/l3.json."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
E = json.load(open(os.path.join(HERE, "l3e7c.json")))
CD = json.load(open(os.path.join(HERE, "..", "l3cd", "l3cd.json")))
L3 = json.load(open(os.path.join(HERE, "..", "l3", "l3.json")))["tables"]
COL = {"A": "#7a3fb0", "B": "#1f9e89"}


def C2(N):
    return N * (N - 1) // 2


fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))

# (a) NT SUM per step: (A) 28 law + measured points, (B) 28 law; 11 modes thin
Ns = np.arange(2, 129)
law = E["law"]["nt"]["sum"]
A28 = law["a"] * Ns + law["b"] * (Ns * (Ns - 1) / 2) + law["c"]
LB = {g: L3["L3b"]["lawB_per_pair_per_register"][f"{g} 0.3"]["nt"]["sum"] for g in ("28", "11")}
P = 2 * (Ns * (Ns - 1) / 2) - Ns // 2
B28 = P * LB["28"][0] + Ns * LB["28"][1]
la = L3["L3b"]["lawA11"]["nt"]["sum"]
A11 = la["a"] * Ns + la["b"] * (Ns * (Ns - 1) / 2)
B11 = P * LB["11"][0] + Ns * LB["11"][1]
a.plot(Ns, A28, color=COL["A"], lw=2, label="(A) 28 modes")
a.plot(Ns, B28, color=COL["B"], lw=2, label="(B) 28 modes")
a.plot(Ns, A11, color=COL["A"], lw=1, ls="--", label="(A) 11 modes")
a.plot(Ns, B11, color=COL["B"], lw=1, ls="--", label="(B) 11 modes")
meas = sorted(int(n) for n in E["census"]["nt"])
a.plot(meas, [E["census"]["nt"][str(n)]["sum"] for n in meas], "o", ms=6, color=COL["A"],
       mec="white", mew=1.5, label="(A) 28 assembled census")
x = CD["A28"]["crossing"]["per_step_NT_SUM"]
if x:
    a.axvline(x, color="0.6", lw=1, ls=":")
    a.annotate(f"per-step crossing N = {x}", (x, 600), xytext=(-4, 0), ha="right", textcoords="offset points", fontsize=8, color="0.3")
a.set_xscale("log", base=2)
a.set_yscale("log")
a.set_xlabel("N")
a.set_ylabel("two-qutrit SUM gates per order-2 step")
a.set_title("(a) per Trotter step, near term", loc="left", fontsize=10)
a.legend(fontsize=7, frameon=False)
a.grid(alpha=0.25)

# (b) T-equivalents to t = 6, eps = 1e-3, Clifford+D measured, phase-fixed K, compiled census
cmp = [c for c in CD["A28"]["compare"] if c["eps"] == 1e-3]
N = [c["N"] for c in cmp]
b.plot(N, [c["Teq_CD_meas_A28"] for c in cmp], "o-", color=COL["A"], lw=2, ms=5, label="(A) 28 modes, count layers")
pw = CD.get("A_FT_pairwise_L3i2", {}).get("A28", {}).get("compare")
if pw:   # l3cd keeps the pairwise-layer (A) under A_FT_pairwise_L3i2 since the C6h adoption
    pw = [c for c in pw if c["eps"] == 1e-3]
    b.plot([c["N"] for c in pw], [c["Teq_CD_meas_A28"] for c in pw], "o:", color=COL["A"], lw=1.2, ms=3,
           label="(A) 28 modes, pairwise layers")
b.plot(N, [c["Teq_CD_meas_B28"] for c in cmp], "s-", color=COL["B"], lw=2, ms=5, label="(B) 28 modes")
r11 = {(r["case"], r["N"]): r["Teq_CD_meas_Kmax"] for r in CD["rows"] if r["eps"] == 1e-3}
b.plot(N, [r11[("(A) 11", n)] for n in N], "--", color=COL["A"], lw=1, label="(A) 11 modes")
b.plot(N, [r11[("(B) 11 walk", n)] for n in N], "--", color=COL["B"], lw=1, label="(B) 11 modes")
b.set_xscale("log", base=2)
b.set_yscale("log")
b.set_xlabel("N")
b.set_ylabel("T-equivalents to t = 6 (Clifford+D, measured)")
b.set_title(r"(b) to $t = 6$, $\varepsilon = 10^{-3}$, fault tolerant", loc="left", fontsize=10)
b.legend(fontsize=7, frameon=False)
b.grid(alpha=0.25)

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l3e7c.{ext}"), dpi=150)
print("wrote l3e7c.png/pdf")
