"""Figure for C10: register sizes, 3D blocks and W cost, convergence vs mode count.
Reads c10.json; writes c10.png / .pdf.

  python3 analysis/c10/plot.py
"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "c10.json")))
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
FAM = {"2D-flux": ("#2a6fdb", "o", "2D flux"), "2D-full": ("#9dc8f7", "s", "2D full"),
       "3D-flux": ("#a8460f", "^", "3D flux"), "3D-full": ("#f69a6b", "D", "3D full")}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fam_of(name):
    d, _, fl = name.split("-")
    return f"{d}-{fl}"


fig, axs = plt.subplots(2, 3, figsize=(15, 8.4))

# (a) qutrits per neutrino vs modes
ax = axs[0, 0]
reg = R["registers"]
for fam, (c, mk, lb) in FAM.items():
    rows = sorted((v["M"], v["q_nu"]["balanced"], v["q_nu"]["label"], v["zmax"])
                  for k, v in reg.items() if fam_of(k) == fam)
    M = [r[0] for r in rows]
    ax.plot(M, [r[1] for r in rows], "-", color=c, marker=mk, ms=5, label=lb + " (balanced)")
    ax.plot(M, [r[2] for r in rows], ":", color=c, marker=mk, ms=5, mfc="white")
    for r in rows:
        ax.annotate(f"{r[3]}", (r[0], r[1]), textcoords="offset points", xytext=(3, 4),
                    fontsize=6, color=c)
ax.set_xscale("log")
ax.set_xlabel("modes M")
ax.set_ylabel("qutrits per neutrino (1 + d n)")
ax.set_title("(a) register size; label: $z_{\\max}$; dotted = mod-$3^n$ labels",
             loc="left", fontsize=10)
ax.legend(fontsize=7, frameon=False, loc="lower right")
style(ax)

# (b) lambda_Z spread
ax = axs[0, 1]
bl = R["blocks3d"]
show = {"2D-z3-flux": ("#2a6fdb", "2D 11 modes"), "2D-z5-flux": ("#1b4d99", "2D 35 modes"),
        "2D-z3-full": ("#9dc8f7", "2D 28 modes"), "3D-z2-flux": ("#e08a5a", "3D 10 modes"),
        "3D-z3-flux": ("#a8460f", "3D 47 modes"), "3D-z2-full": ("#f6c19b", "3D 32 modes"),
        "3D-z3-full": ("#6e2c09", "3D 122 modes")}
for k, (c, lb) in show.items():
    if k not in bl:
        continue
    lam = np.array(bl[k]["lam_sorted"])
    ax.semilogy(np.arange(1, len(lam) + 1) / len(lam), lam, "-", color=c, lw=1.4,
                label=f"{lb} ({bl[k]['n_distinct_lam']} distinct)")
ax.set_xlabel("non-null Z blocks, rank / count")
ax.set_ylabel(r"$\lambda_{\mathbf{Z}}$")
ax.set_title(r"(b) $\lambda_{\mathbf{Z}}$ spread (sorted)", loc="left", fontsize=10)
ax.legend(fontsize=7, frameon=False, loc="upper left")
style(ax)

# (c) W cost vs tree points
ax = axs[0, 2]
wb = R.get("wbuild", {})
pts = np.array([v["points"] for v in wb.values()])
sums = np.array([v["sum"] for v in wb.values()])
for k, v in wb.items():
    c, mk, _ = FAM[fam_of(k)]
    ax.loglog(v["points"], v["sum"], mk, color=c, ms=7)
    ax.annotate(f"{v['M']}", (v["points"], v["sum"]), textcoords="offset points",
                xytext=(5, -3), fontsize=7, color=c)
if len(pts):
    a = float(np.sum(pts * sums) / np.sum(pts * pts))
    xx = np.array([50, 3e4])
    ax.loglog(xx, a * xx, "--", color=MUTED, lw=0.9)
    ax.text(xx[1] * 0.5, a * xx[1] * 0.5 * 0.55, f"SUM = {a:.2f} x points", color=MUTED,
            fontsize=8, ha="right")
for k, v in bl.items():
    if k.startswith("3D") and k not in wb:
        ax.axvline(v["tree_points_default"], color=FAM[fam_of(k)][0], lw=0.8, ls=":")
        ax.text(v["tree_points_default"], 60, f" {v['M']}", fontsize=7, rotation=90,
                color=FAM[fam_of(k)][0], va="bottom")
ax.set_xlabel("mux-tree points (Z, prefix)")
ax.set_ylabel("W SUM count (C5 mux, (A))")
ax.set_title("(c) W cost, built + checked; dotted: 3D grids not built", loc="left", fontsize=10)
for fam, (c, mk, lb) in FAM.items():
    ax.plot([], [], mk, color=c, label=lb)
ax.legend(fontsize=7, frameon=False, loc="upper left")
style(ax)

# (d), (e): convergence
dyn = {**R["dynamics"], **R.get("dynamics3d", {})}


def series(N, mu, fam):
    rows = sorted((v["zmax"], v) for k, v in dyn.items()
                  if v["N"] == N and abs(v["mu"] - mu) < 1e-12 and v["family"] == fam)
    return [r[1] for r in rows]


def errors(N, mu, fam):
    s = series(N, mu, fam)
    ref = np.array(s[-1]["obs"])
    return [(v["M"], float(np.max(np.abs(np.array(v["obs"]) - ref))), v) for v in s[:-1]]


ax = axs[1, 0]
s = series(2, 0.05, "2D-full")
cm = plt.get_cmap("Blues")
for i, v in enumerate(s):
    ax.plot(v["t"], v["obs"], color=cm(0.35 + 0.65 * i / max(1, len(s) - 1)), lw=1.3,
            label=f"$z_{{\\max}}={v['zmax']}$ (M={v['M']})")
s3 = series(2, 0.05, "3D-full")
if s3:
    ax.plot(s3[-1]["t"], s3[-1]["obs"], "--", color="#a8460f", lw=1.2,
            label=f"3D full $z_{{\\max}}={s3[-1]['zmax']}$ (M={s3[-1]['M']})")
ax.set_xlabel("t  (units L/2π)")
ax.set_ylabel(r"$\langle n_{e,\mathbf{z}_a}\rangle$")
ax.set_title(r"(d) N=2, $\mu=0.05$: $\nu_e$ at $\mathbf{z}_a=(1,0)$, 2D full grids",
             loc="left", fontsize=10)
ax.legend(fontsize=7, frameon=False, loc="lower left")
style(ax)

ax = axs[1, 1]
for fam, (c, mk, lb) in FAM.items():
    for N, ls in ((2, "-"), (3, "--")):
        for mu, alpha in ((0.05, 1.0), (0.3, 0.45)):
            e = errors(N, mu, fam)
            if not e:
                continue
            ax.loglog([x[0] for x in e], [max(x[1], 1e-6) for x in e], ls, color=c, marker=mk,
                      ms=4, alpha=alpha)
for fam, (c, mk, lb) in FAM.items():
    ax.plot([], [], "-", color=c, marker=mk, label=lb)
ax.plot([], [], "-", color=MUTED, label="N=2")
ax.plot([], [], "--", color=MUTED, label="N=3")
ax.plot([], [], "-", color=MUTED, alpha=0.45, label=r"faint: $\mu=0.3$")
ax.set_xlabel("modes M")
ax.set_ylabel(r"max$_t$ |O - O(largest grid of family)|")
ax.set_title(r"(e) convergence in $z_{\max}$ (solid $\mu=0.05$)", loc="left", fontsize=10)
ax.legend(fontsize=7, frameon=False, loc="lower left", ncol=2)
style(ax)

ax = axs[1, 2]
for fam, (c, mk, lb) in FAM.items():
    e = errors(2, 0.05, fam)
    if not e:
        continue
    ax.semilogy([x[2]["q_nu_bal"] * 2 for x in e], [max(x[1], 1e-6) for x in e], "",
                color=c, marker=mk, ms=6, label=lb + " (balanced)")
    ax.semilogy([x[2]["q_nu_label"] * 2 + 0.25 for x in e], [max(x[1], 1e-6) for x in e], "",
                color=c, marker=mk, ms=6, mfc="white")
ax.set_xlabel("register qutrits for N=2 (2 x (1 + d n))")
ax.set_ylabel(r"max$_t$ error, N=2, $\mu=0.05$")
ax.set_title("(f) qutrits vs accuracy (open: mod-$3^n$ labels, shifted)", loc="left",
             fontsize=10)
ax.legend(fontsize=7, frameon=False)
style(ax)

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"c10.{ext}"), dpi=150)
print("wrote c10.png/.pdf")
