"""C6e3: figure c6e3.png / .pdf and the tables of RESULTS.md from c6e3.json.

  python3 analysis/c6e3/plot.py
"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "c6e3.json")))
RUNS = D["runs"]
PW = D.get("pw", {})
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK2 = "#1f1f1f", "#6b6b6b"


def sel(**kw):
    return [r for r in RUNS if all(r[k] == v for k, v in kw.items())]


def mean_over_seeds(rs, f):
    return float(np.sqrt(np.mean([f(r) ** 2 for r in rs]))) if rs else float("nan")


BASE = dict(comps="all", eps=1e-5)


def coef(N, order, dt, model, sharing, what="leak", comps="all", eps=1e-5):
    """rms over seeds of the quantity at t = 6, divided by eps."""
    rs = sel(N=N, order=order, dt=dt, model=model, sharing=sharing, comps=comps, eps=eps)
    if not rs:
        return float("nan"), 0
    f = (lambda r: r["leak"][-1]) if what == "leak" else (lambda r: r["dev"][-1])
    return mean_over_seeds(rs, f) / eps, len(rs)


def slope(leak, dt):
    """log-log slope of leak(step) over steps 5..end."""
    j = np.arange(1, len(leak) + 1)
    m = j >= 5
    return float(np.polyfit(np.log(j[m]), np.log(np.maximum(leak, 1e-300)[m]), 1)[0])


# ---------------------------------------------------------------- tables
def tables():
    print("\n### leak(t=6)/eps and dev(t=6)/eps (rms over seeds), comps=all, eps=1e-5")
    print("| N | order | dt | model | sharing | seeds | leak/eps | dev/eps | trotter err | "
          "slope | eps* leak=1e-3 | eps* dev=trotter |")
    print("|---" * 12 + "|")
    rows = []
    for N in (2, 3):
        for order in (1, 2):
            for dt in (0.2, 0.1):
                for model in ("angle", "unitary"):
                    for sh in ("det", "reg", "fresh"):
                        rs = sel(N=N, order=order, dt=dt, model=model, sharing=sh, **BASE)
                        if not rs:
                            continue
                        lc, n = coef(N, order, dt, model, sh)
                        dc, _ = coef(N, order, dt, model, sh, "dev")
                        tr = rs[0]["trotter"][-1]
                        sl = np.mean([slope(r["leak"], dt) for r in rs]) if lc > 1e-6 else float("nan")
                        rows.append((N, order, dt, model, sh, n, lc, dc, tr, sl))
                        e1 = 1e-3 / lc if lc > 1e-6 else float("inf")
                        e2 = tr / dc
                        print(f"| {N} | {order} | {dt} | {model} | {sh} | {n} | {lc:.3g} | {dc:.3g} | "
                              f"{tr:.3g} | {sl:.2f} | {e1:.2g} | {e2:.2g} |")
    print("\n### unphysical-code part of the leak at t = 6 (N = 2, eps 1e-5, rms): leak_unphys/eps")
    for order in (1, 2):
        for model in ("angle", "unitary"):
            for sh in ("det", "reg", "fresh"):
                rs = [r for r in sel(N=2, order=order, dt=0.2, model=model, sharing=sh, **BASE)
                      if r.get("leak_unphys")]
                if rs:
                    u = mean_over_seeds(rs, lambda r: r["leak_unphys"][-1]) / 1e-5
                    umax = max(max(r["leak_unphys"]) for r in rs) / 1e-5
                    print(f"order {order} {model} {sh}: {u:.3g} (max over t {umax:.3g})")
    print("\n### components (reg, eps=1e-5, dt=0.2): leak(6)/eps, dev(6)/eps")
    for N in (2, 3):
        for order in (1, 2):
            for model in ("angle", "unitary"):
                out = []
                for comp in ("W", "T", "U", "D", "all"):
                    lc, n = coef(N, order, 0.2, model, "reg", comps=comp)
                    dc, _ = coef(N, order, 0.2, model, "reg", "dev", comps=comp)
                    if n:
                        out.append(f"{comp}: {lc:.3g} / {dc:.3g} (n={n})")
                if out:
                    print(f"N={N} order={order} {model}: " + "; ".join(out))
    print("\n### linearity (N, order 2, dt 0.2, angle, seed 0): eps -> leak(6)/eps, dev(6)/eps")
    for N in (2, 3):
        for sh in ("reg", "fresh"):
            pts = sorted((r["eps"], r["leak"][-1] / r["eps"], r["dev"][-1] / r["eps"])
                         for r in sel(N=N, order=2, dt=0.2, model="angle", sharing=sh,
                                      comps="all", seed=0) if r["eps"] > 0)
            print(N, sh, [(f"{e:.0e}", f"{a:.3g}", f"{b:.3g}") for e, a, b in pts])
    print("\n### pairwise product leak at t = 6 (order 2, default cycle)")
    for k, v in PW.items():
        print(k, f"{v[-1]:.3g}", "max", f"{max(v):.3g}")
    for k in ("gate",):
        if k in D:
            print("\n### gate-level cross-check")
            for r in D[k]:
                print(r)
    g = [r["n_gates"] for r in RUNS if r.get("n_gates")]
    if g:
        print("\n### synthesized gates per register per step (fresh runs)")
        seen = set()
        for r in RUNS:
            if r.get("n_gates") and (r["N"], r["order"], r["dt"]) not in seen:
                seen.add((r["N"], r["order"], r["dt"]))
                print(r["N"], r["order"], r["dt"], {k: round(v, 1) for k, v in r["n_gates"].items()},
                      "total", round(sum(r["n_gates"].values()), 1))
    return rows


rows = tables()

# ---------------------------------------------------------------- figure
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, ax = plt.subplots(2, 2, figsize=(9.2, 7.0))

# (a) leak vs step, N = 3 (and N = 2 thin), order 2, dt 0.2, eps 1e-5
a = ax[0, 0]
curves = [("reg", "angle", C[0], "static per register, angle"),
          ("reg", "unitary", C[1], "static per register, nearby unitary"),
          ("fresh", "angle", C[2], "fresh per gate, angle"),
          ("fresh", "unitary", C[3], "fresh per gate, nearby unitary")]
for sh, model, col, lab in curves:
    for N, lw, alpha in ((3, 2.0, 1.0), (2, 1.0, 0.45)):
        rs = sel(N=N, order=2, dt=0.2, model=model, sharing=sh, comps="all", eps=1e-5, seed=0)
        if rs:
            lk = np.array(rs[0]["leak"])
            a.plot(np.arange(1, len(lk) + 1), lk, color=col, lw=lw, alpha=alpha,
                   label=lab if N == 3 else None)
for key, ls, lab in (("N3_A_dt0.2", "--", "pairwise product (A), N = 3, no synthesis error"),):
    if key in PW:
        lk = np.array(PW[key])
        a.plot(np.arange(1, len(lk) + 1), lk, color=INK2, ls=ls, lw=1.2, label=lab)
j = np.arange(1, 31)
a.plot(j, 2e-4 * j, color=INK2, lw=0.6, ls=":")
a.plot(j, 2e-4 * np.sqrt(j), color=INK2, lw=0.6, ls=":")
a.text(30, 2e-4 * 30, " ∝ steps", color=INK2, va="center", fontsize=7)
a.text(30, 2e-4 * np.sqrt(30), " ∝ √steps", color=INK2, va="center", fontsize=7)
a.set_xscale("log")
a.set_yscale("log")
a.set_xlim(1, 45)
a.set_xlabel("Trotter steps (δt = 0.2; 30 steps = t 6)")
a.set_ylabel("leak ‖(1 − P_A) ψ‖")
a.set_title("(a) leak vs steps, order 2, ε = 1e-5 per gate\nthick N = 3, thin N = 2; "
            "deterministic compile: leak ≤ 1e-13", fontsize=8, loc="left")
a.legend(fontsize=6.5, frameon=False, loc="lower right")

# (b) linearity in eps (N = 2, order 2, dt 0.2, angle, seed 0)
b = ax[0, 1]
for sh, col, lab in (("reg", C[0], "static per register"), ("fresh", C[2], "fresh per gate")):
    for N, mk in ((2, "o"), (3, "s")):
        rs = sorted([r for r in sel(N=N, order=2, dt=0.2, model="angle", sharing=sh, comps="all",
                                    seed=0) if r["eps"] > 0], key=lambda r: r["eps"])
        if not rs:
            continue
        e = np.array([r["eps"] for r in rs])
        b.plot(e, [r["leak"][-1] for r in rs], marker=mk, ms=4, color=col, lw=1.5,
               label=f"leak, {lab}, N={N}")
        b.plot(e, [r["dev"][-1] for r in rs], marker=mk, ms=4, color=col, lw=1.0, ls="--",
               mfc="white", label=f"synthesis error, {lab}, N={N}")
tr = sel(N=2, order=2, dt=0.2, comps="all")
if tr:
    b.axhline(tr[0]["trotter"][-1], color=INK2, lw=0.8, ls=":")
    b.text(1.1e-6, tr[0]["trotter"][-1] * 1.15, "Trotter error, N = 2, δt = 0.2", color=INK2,
           fontsize=7)
b.set_xscale("log")
b.set_yscale("log")
b.set_xlabel("ε per synthesized gate (angle model)")
b.set_ylabel("at t = 6")
b.set_title("(b) leak and synthesis error at t = 6 vs ε (order 2, δt = 0.2)", fontsize=8,
            loc="left")
b.legend(fontsize=6, frameon=False, loc="lower right")

# (c) components
c = ax[1, 0]
comps = ["W", "T", "U", "D", "all"]
groups = [(2, 1, "N = 2, order 1"), (2, 2, "N = 2, order 2"), (3, 2, "N = 3, order 2")]
w = 0.26
for gi, (N, order, lab) in enumerate(groups):
    v = [coef(N, order, 0.2, "angle", "reg", comps=k)[0] for k in comps]
    x = np.arange(len(comps)) + (gi - 1) * w
    c.bar(x, v, width=w - 0.03, color=C[gi], label=lab)
c.set_xticks(np.arange(len(comps)))
c.set_xticklabels(["W, W†", "T₁†", "U_g", "D (pair phases)", "all"])
c.set_yscale("log")
c.set_ylabel("leak(t = 6) / ε")
c.set_title("(c) leak by error source (static per register, angle, δt = 0.2)", fontsize=8,
            loc="left")
c.legend(fontsize=6.5, frameon=False)

# (d) required precision
d = ax[1, 1]
labels, e_leak, e_dev = [], [], []
for (N, order, dt, model, sh, n, lc, dc, tr_, sl) in rows:
    if sh == "det" or dt != 0.2:
        continue
    labels.append(f"N={N} o{order} {sh} {model[:3]}")
    e_leak.append(1e-3 / lc)
    e_dev.append(tr_ / dc)
y = np.arange(len(labels))
d.scatter(e_leak, y, color=C[0], s=18, label="leak(t = 6) = 1e-3", zorder=3)
d.scatter(e_dev, y, color=C[1], s=18, marker="D", label="synthesis error = Trotter error (t = 6)",
          zorder=3)
d.set_yticks(y)
d.set_yticklabels(labels, fontsize=6.5)
d.set_xscale("log")
d.set_xlabel("required ε per synthesized gate")
d.set_title("(d) per-gate precision for δt = 0.2, t = 6 (linear in ε)", fontsize=8, loc="left")
d.grid(axis="x", color="#e5e5e5", lw=0.6)
d.legend(fontsize=6.5, frameon=False, loc="lower right")

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"c6e3.{ext}"), dpi=160)
print("wrote c6e3.png/.pdf")
