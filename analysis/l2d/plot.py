"""Figure for L2d: treatment (B) on the 20-mode flux and 28-mode full grids.
Reads l2d.json (``l2d.py merge``); writes l2d.png / .pdf.

  python3 analysis/l2d/plot.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "l2d.json")))
S = R["summary"]
INK, MUTED, GRIDC = "#1f1f1f", "#6b6b6b", "#e6e6e6"
GC = {"z3-flux": "#6b6b6b", "z4-flux": "#2b6cb0", "z3-full": "#d97706"}
GL = {"z3-flux": "11 flux", "z4-flux": "20 flux", "z3-full": "28 full"}
WIN = ["0.0", "0.3", "1.0"]
DTS = [0.2, 0.1, 0.05]
plt.rcParams.update({"font.size": 10})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, color=GRIDC, lw=0.6)
    ax.set_axisbelow(True)


def cost(g, dE, key, q):
    if g == "z3-flux":
        ref = S["ref11"].get(dE, {})
        m = {"N3_nt": "N3_nt", "N4_nt": "N4_nt", "N3_ft": "N3_mbu", "N4_ft": "N4_mbu"}.get(key)
        return ref.get(m, {}).get(q)
    return S["cost"].get(g, {}).get(dE, {}).get(key, {}).get(q)


fig, axs = plt.subplots(2, 3, figsize=(15, 8.4))
x = np.array([0, 0.3, 1.0])

# (a) NT SUM per order-2 step
ax = axs[0, 0]
for g in GC:
    for N, ls, mk in ((3, "-", "o"), (4, "--", "s")):
        y = [cost(g, d, f"N{N}_nt", "sum") for d in WIN]
        if any(v is not None for v in y):
            ax.plot(x, [np.nan if v is None else v for v in y], ls, marker=mk, color=GC[g], lw=2, ms=6,
                    label=f"{GL[g]}, N = {N}")
ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xlabel(r"$\Delta E_{\rm tol}$")
ax.set_ylabel("NT SUM per order-2 step")
ax.set_title("(a) near-term cost per step", loc="left")
ax.legend(frameon=False, fontsize=8, ncol=2)
style(ax)

# (b) FT per step at N = 3: T (filled) and dt-dependent rotations (open)
ax = axs[0, 1]
for g in GC:
    yT = [cost(g, d, "N3_ft", "T") for d in WIN]
    yR = [cost(g, d, "N3_ft", "rot") for d in WIN]
    if any(v is not None for v in yT):
        ax.plot(x, [np.nan if v is None else v for v in yT], "-o", color=GC[g], lw=2, ms=6, label=f"{GL[g]}: T")
        ax.plot(x, [np.nan if v is None else v for v in yR], "--o", color=GC[g], lw=1.5, ms=6, mfc="white",
                label=f"{GL[g]}: rotations")
ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xlabel(r"$\Delta E_{\rm tol}$")
ax.set_ylabel("per order-2 step, N = 3 (MBU, walk)")
ax.set_title("(b) fault-tolerant cost per step", loc="left")
ax.legend(frameon=False, fontsize=8, ncol=2)
style(ax)

# (c) err_A(6) vs dt, dE_tol = 0.3, layers-cyclic
ax = axs[0, 2]
for g in GC:
    for N, ls, mk in ((3, "-", "o"), (4, "--", "s")):
        tr = S["trotter"].get(f"{g}_N{N}_0.3", {}).get("layers-cyclic")
        if tr:
            ax.plot(DTS, tr["errA6"], ls, marker=mk, color=GC[g], lw=2, ms=6, label=f"{GL[g]}, N = {N}")
d = np.array(DTS)
ax.plot(d, 0.12 * d ** 2, ":", color=MUTED, lw=1)
ax.text(0.06, 0.12 * 0.06 ** 2 * 0.6, r"$\propto\delta t^2$", color=MUTED, fontsize=9)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(r"$\delta t$")
ax.set_ylabel(r"err$_A(t=6)$ vs exact $H_{\rm eff}$")
ax.set_title(r"(c) Trotter error, $\Delta E_{\rm tol}=0.3$", loc="left")
ax.legend(frameon=False, fontsize=8)
style(ax)

# (d) leak vs t, N = 4 layers-cyclic, dt = 0.1, dE_tol = 0.3
ax = axs[1, 0]
for g in GC:
    for N, ls in ((4, "-"), (3, ":")):
        tr = R.get("trotter", {}).get(f"{g}_N{N}_0.3")
        if tr and "layers-cyclic/0.1" in tr["runs"]:
            ls_ = tr["runs"]["layers-cyclic/0.1"]["leak_series"]
            ax.plot(0.1 * np.arange(1, len(ls_) + 1), ls_, ls, color=GC[g], lw=1.6, label=f"{GL[g]}, N = {N}")
ax.set_yscale("log")
ax.set_xlabel("t")
ax.set_ylabel(r"leak $\|(1-P_A)\psi\|$ (max over states)")
ax.set_title(r"(d) leak, layers-cyclic, $\delta t=0.1$, $\Delta E_{\rm tol}=0.3$", loc="left")
ax.legend(frameon=False, fontsize=8)
style(ax)

# (e) exact S(t), N = 4 eeee: (A) and (B) 0.3 on the three grids
ax = axs[1, 1]
for g in GC:
    ex = R.get("exact", {}).get(f"{g}_N4")
    if not ex:
        continue
    t = np.array(ex["t"])
    ax.plot(t, [r["S"] for r in ex["runs"]["A"]["series"]["eeee"]], "-", color=GC[g], lw=2, label=f"{GL[g]}: (A)")
    ax.plot(t, [r["S"] for r in ex["runs"]["B0.3"]["series"]["eeee"]], "--", color=GC[g], lw=1.6,
            label=f"{GL[g]}: (B) 0.3")
ax.axhline(np.log(4), color=MUTED, lw=0.8, ls=":")
ax.set_xlabel("t")
ax.set_ylabel(r"$S(\rho^{(1)})$, $N=4$, $eeee$ (exact)")
ax.set_title("(e) one-body entropy: grid and window", loc="left")
ax.legend(frameon=False, fontsize=8, ncol=2)
style(ax)

# (f) window error: max_t |S_B - S_A| vs dE_tol, per grid (N = 3 eee solid, N = 4 eeee dashed)
ax = axs[1, 2]
for g in GC:
    for N, nm, ls, mk in ((3, "eee", "-", "o"), (4, "eeee", "--", "s")):
        w = S["window"].get(f"{g}_N{N}")
        if not w:
            continue
        y = [w[f"B{dd}"][nm]["dS"] for dd in WIN]
        ax.plot(x, y, ls, marker=mk, color=GC[g], lw=2, ms=6, label=f"{GL[g]}, N = {N}")
ax.set_xticks(x)
ax.set_xlabel(r"$\Delta E_{\rm tol}$")
ax.set_ylabel(r"max$_t\,|S_{\rm (B)}-S_{\rm (A)}|$ (exact)")
ax.set_title("(f) window error in the entropy", loc="left")
ax.legend(frameon=False, fontsize=8)
style(ax)

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l2d.{ext}"), dpi=150)
print("wrote l2d.png / l2d.pdf")
