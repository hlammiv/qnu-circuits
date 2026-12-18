"""L3e6 summary: parts/surv_*.jsonl (+ the (B) 11-mode N = 5-7 runs of analysis/l3e5) ->
l3e6.json (max over states, dt = 0.1 spot checks, predictor ranks, fits) and l3e6.png / .pdf.

  python3 analysis/l3e6/summary.py
"""
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..")
NSTATES = {("11", 3): 165, ("11", 4): 330, ("11", 5): 462, ("11", 6): 462, ("11", 7): 330,
           ("20", 4): 4845, ("28", 4): 20475}


def fmt(m):
    return ";".join(f"{a},{b}" for a, b in sorted(map(tuple, m)))


# ---------------------------------------------------------------- load
runs = {}          # (tr, grid, N, dt) -> {state: rec}
for fn in glob.glob(os.path.join(HERE, "parts", "surv_*.jsonl")):
    tr, g, N, dt = re.match(r"surv_([AB])_(\d+)_N(\d+)_dt([\d.]+)\.jsonl", os.path.basename(fn)).groups()
    d = runs.setdefault((tr, g, int(N), float(dt)), {})
    for line in open(fn):
        r = json.loads(line)
        d[r["state"]] = r
for fn in glob.glob(os.path.join(AN, "l3e5", "parts", "prod_N*_layers-cyclic_dt*.json")):
    if "drop" in fn:
        continue
    r = json.load(open(fn))
    key = ("B", "11", r["N"], r["dt"])
    st = fmt(r["modes"])
    runs.setdefault(key, {}).setdefault(st, dict(state=st, modes=r["modes"], Z=r["Z"], K=r["K"],
                                                 K_phasefixed=r["K_phasefixed"], leak=r["leak"],
                                                 source="analysis/l3e5"))


_L6 = []


def L6():
    """analysis/l3e6/l3e6.py, imported on first use (predictors for the analysis/l3e5 records)."""
    if not _L6:
        import importlib.util
        spec = importlib.util.spec_from_file_location("l3e6", os.path.join(HERE, "l3e6.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _L6.append(mod)
    return _L6[0]


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


table = []
for (tr, g, N, dt), d in sorted(runs.items()):
    if dt != 0.2:
        continue
    recs = list(d.values())
    row = dict(treatment=tr, grid=g, N=N, n_states=len(recs), n_all=NSTATES.get((g, N)),
               exhaustive=len(recs) == NSTATES.get((g, N)))
    for kind, key in (("raw", "K"), ("pf", "K_phasefixed")):
        Ks = np.array([r[key] for r in recs])
        best = recs[int(Ks.argmax())]
        chk = runs.get((tr, g, N, 0.1), {}).get(best["state"])
        row[kind] = dict(max=float(Ks.max()), median=float(np.median(Ks)), state=best["state"],
                         other=best["K_phasefixed" if kind == "raw" else "K"],
                         dt01=chk[key] if chk else None)
        # every dt run for this (treatment, grid, N): the K used is the max over all states and dt
        byd = {}
        for (t_, g_, N_, dt_), d_ in runs.items():
            if (t_, g_, N_) == (tr, g, N):
                b_ = max(d_.values(), key=lambda r: r[key])
                byd[dt_] = dict(n_states=len(d_), max=b_[key], state=b_["state"])
        top = max(byd.values(), key=lambda x: x["max"])
        row[kind]["by_dt"] = {str(k): v for k, v in sorted(byd.items(), reverse=True)}
        row[kind]["used"] = top["max"]
        row[kind]["used_state"] = top["state"]
        row[kind]["used_state_vs_dt"] = {str(dt_): d_[top["state"]][key] for (t_, g_, N_, dt_), d_ in
                                         sorted(runs.items(), reverse=True)
                                         if (t_, g_, N_) == (tr, g, N) and top["state"] in d_}
    if len(recs) > 20:
        for r in recs:
            if "lam" not in r:
                r.update(L6().predictors(g, [tuple(z) for z in r["modes"]]))
        keys = ["lam", "F", "lamA", "FA"]
        if g == "11":   # variance of the bare interaction in the initial state (the (A) predictor)
            recs.sort(key=lambda r: tuple(r["Z"]))
            for r, v in zip(recs, L6().var_V(g, N, [[tuple(z) for z in r["modes"]] for r in recs])):
                r["varV"] = v
            keys.append("varV")
        row["spearman"] = {p: dict(raw=spearman([r[p] for r in recs], [r["K"] for r in recs]),
                                   pf=spearman([r[p] for r in recs], [r["K_phasefixed"] for r in recs]))
                           for p in keys}
    table.append(row)


def get(tr, g, N, kind):
    for r in table:
        if (r["treatment"], r["grid"], r["N"]) == (tr, g, N):
            return r[kind]["used"]
    return None


# ---------------------------------------------------------------- fits on 11 modes, N = 5..7
fits = {}
for tr in ("A", "B"):
    for kind in ("raw", "pf"):
        Ns = np.array([N for N in (5, 6, 7) if get(tr, "11", N, kind) is not None], float)
        if len(Ns) < 2:
            continue
        Ks = np.array([get(tr, "11", int(N), kind) for N in Ns])
        b_ls = float((Ks * Ns).sum() / (Ns * Ns).sum())
        b_cov = float((Ks / Ns).max())
        b_aff, a_aff = np.polyfit(Ns, Ks, 1)
        a_cov = float((Ks - b_aff * Ns).max())
        fits[f"{tr}_{kind}"] = dict(
            N=Ns.astype(int).tolist(), K=Ks.tolist(),
            bN_least_squares=dict(b=b_ls, max_rel_resid=float(np.abs(b_ls * Ns / Ks - 1).max())),
            bN_cover=dict(b=b_cov),
            a_bN_least_squares=dict(a=float(a_aff), b=float(b_aff)),
            a_bN_cover=dict(a=a_cov, b=float(b_aff), note="least-squares slope, intercept raised to cover"))
res = dict(conventions=dict(mu=0.3, dm21=0.3, dm31=1.0, t=6, order=2, dt=0.2, B="dE_tol 0.3, pairwise layers-cyclic",
                            A="collective kg, err incl. weight outside Z",
                            K_phasefixed="min over one global phase of the error norm / dt^2",
                            max_used="max over all states and all dt run (dt = 0.2 survey; dt = 0.1, 0.05, 0.025 spot checks / re-surveys)"),
           table=table, fits=fits)
json.dump(res, open(os.path.join(HERE, "l3e6.json"), "w"), indent=1)
for r in table:
    print(r["treatment"], r["grid"], r["N"], f"{r['n_states']}/{r['n_all']}",
          "raw max %.3f (dt0.1 %s) | pf max %.3f (dt0.1 %s)" % (r["raw"]["max"], r["raw"]["dt01"], r["pf"]["max"],
                                                              r["pf"]["dt01"]),
          r["raw"]["state"], "|", r["pf"]["state"], r.get("spearman", ""))
print(json.dumps(fits, indent=0))

# ---------------------------------------------------------------- figure
INK, MUTED, GRIDC = "#191919", "#666666", "#e6e6e6"
COL = {"A": "#257de0", "B": "#f47230"}
plt.rcParams.update({"font.size": 9})
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6))
rng = np.random.default_rng(0)
for ax, kind, key, title in ((axs[0], "pf", "K_phasefixed", "(a) phase-fixed K (headline)"),
                             (axs[1], "raw", "K", "(b) raw K = err_A / δt²")):
    for tr, dx in (("A", -0.17), ("B", 0.17)):
        for (t_, g, N, dt), d in sorted(runs.items()):
            if t_ != tr or g != "11" or dt != 0.2:
                continue
            y = np.array([r[key] for r in d.values()])
            ax.scatter(N + dx + rng.uniform(-0.1, 0.1, len(y)), y, s=6, color=COL[tr], alpha=0.35, lw=0)
        Ns = sorted({N for (t_, g, N, dt) in runs if t_ == tr and g == "11" and dt == 0.2})
        ax.plot([N + dx for N in Ns], [get(tr, "11", N, kind) for N in Ns], color=COL[tr], lw=2,
                marker="o", ms=5, label=f"({tr}) max over states, 11 modes")
        f = fits.get(f"{tr}_{kind}")
        if f:
            xs = np.array([3, 7.4])
            ax.plot(xs, f["bN_cover"]["b"] * xs, color=COL[tr], lw=1, ls=":",
                    label=f"({tr}) cover K = {f['bN_cover']['b']:.2f} N")
        for g, mk in (("20", "s"), ("28", "^")):
            v = get(tr, g, 4, kind)
            if v is not None:
                ex = [r["exhaustive"] for r in table if (r["treatment"], r["grid"], r["N"]) == (tr, g, 4)][0]
                ax.scatter(4 + dx, v, marker=mk, s=40, facecolor="white", edgecolor=COL[tr], lw=1.5, zorder=3,
                           label=f"({tr}) N = 4, {g} modes ({'all states' if ex else 'sampled'})")
    if kind == "raw":   # the (B) K(4) the L3c / l3cd totals used (two hand-picked states per grid)
        for v, g in ((0.577, "11"), (0.410, "20"), (0.609, "28")):
            ax.scatter(4.17, v, marker="x", s=30, color=INK, zorder=4)
        ax.annotate("L3c (B) K(4),\n11 / 20 / 28 modes", (4.25, 0.5), fontsize=6.5, color=INK, va="center")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 300)
    ax.set_xlabel("N")
    ax.set_ylabel("K = err / δt²")
    ax.set_title(title, fontsize=9, loc="left", color=INK)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.grid(True, color=GRIDC, lw=0.6)
    ax.set_axisbelow(True)
axs[0].legend(frameon=False, fontsize=6, loc="lower right", ncol=2)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l3e6.{ext}"), dpi=150)
