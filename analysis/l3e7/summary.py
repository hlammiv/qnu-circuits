"""L3e7 summary: analysis/l3e6 + l3e7 surv records (+ the (B) 11-mode analysis/l3e5 runs) ->
l3e7.json (max over states and delta-t, coverage, maximiser by delta-t, predictor checks, the
grid-scaling test) and l3e7.png / .pdf.

  python3 analysis/l3e7/summary.py
"""
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l3e7 as L  # noqa: E402

runs = L.records()
KEYS = (("pf", "K_phasefixed"), ("raw", "K"))
L6 = {   # the l3e6 RESULTS table (used values): (tr, grid, N) -> (pf, raw)
    ("A", "11", 3): (2.15, 2.96), ("A", "11", 4): (2.41, 4.05), ("A", "11", 5): (2.83, 4.72),
    ("A", "11", 6): (3.04, 5.28), ("A", "11", 7): (3.36, 5.24), ("A", "20", 4): (10.93, 14.61),
    ("B", "11", 3): (2.04, 2.40), ("B", "11", 4): (7.18, 8.84), ("B", "11", 5): (5.74, 10.91),
    ("B", "11", 6): (5.83, 19.16), ("B", "11", 7): (5.31, 23.87), ("B", "20", 4): (23.72, 28.79),
    ("B", "28", 4): (104.7, 118.6)}


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


_orb = {}


def orbit_info(g, N):
    if (g, N) not in _orb:
        _orb[(g, N)] = {L.X.fmt(k): v for k, v in L.orbits(g, N).items()}
    return _orb[(g, N)]


table = []
cases = sorted({(t, g, N) for (t, g, N, dt) in runs})
for tr, g, N in cases:
    byd = {dt: d for (t_, g_, N_, dt), d in runs.items() if (t_, g_, N_) == (tr, g, N)}
    allst = set().union(*byd.values())
    n_all = math.comb(len(L.X.modes_of(g)), N)
    orb = orbit_info(g, N)
    orb_run = {L.X.fmt(L.canon(g, L.X.parse(s))) for s in allst}
    # survey dt: the dt with the most states
    sdt = max(byd, key=lambda dt: len(byd[dt]))
    row = dict(treatment=tr, grid=g, N=N, survey_dt=sdt, n_states_run=len(allst), n_states_survey=len(byd[sdt]),
               n_all=n_all, n_orbits_run=len(orb_run), n_orbits_all=len(orb),
               states_covered=len(allst) if tr == "A" else int(sum(orb[o] for o in orb_run)))
    row["exhaustive"] = row["states_covered"] == n_all
    for kind, key in KEYS:
        best = max(((dt, s, r[key]) for dt, d in byd.items() for s, r in d.items()), key=lambda t: t[2])
        sbest = max(byd[sdt].values(), key=lambda r: r[key])
        st = best[1]
        img = {L.X.fmt(sorted(op(z) for z in L.X.parse(st))) for op in L.group(g)} if tr == "B" else {st}
        vs = {}
        for dt, d in sorted(byd.items(), reverse=True):
            v = [d[s][key] for s in img if s in d]
            if v:
                vs[str(dt)] = max(v)
        row[kind] = dict(used=best[2], used_dt=best[0], err_at_used=best[2] * best[0] ** 2,
                         saturated=best[2] * best[0] ** 2 > 0.5 and len(vs) < 2,
                         used_state=st, used_state_vs_dt=vs,
                         survey_max=sbest[key], survey_max_state=sbest["state"],
                         l3e6=L6.get((tr, g, N), (None, None))[0 if kind == "pf" else 1])
    # predictor checks per dt with > 30 states (orbit representatives for (B)): Spearman with K and the
    # predictor rank (among all orbits) of that dt's maximiser
    fn = os.path.join(L.STATES, f"pred_{g}_N{N}.jsonl")
    P = {json.loads(line)["state"]: json.loads(line) for line in open(fn)} if os.path.exists(fn) else {}
    row["predictors"] = {}
    for dt, d in sorted(byd.items(), reverse=True):
        recs = list(d.values())
        if len(recs) <= 30 or not P:
            continue
        sp = {}
        for p in ("lam", "F", "varV"):
            cs = [L.X.fmt(L.canon(g, L.X.parse(r["state"]))) for r in recs]
            if any(p not in P.get(c, {}) for c in cs):
                continue
            xs = [P[c][p] for c in cs]
            allv = np.array([q[p] for q in P.values()])
            ent = {kind: spearman(xs, [r[k] for r in recs]) for kind, k in KEYS}
            for kind, k in KEYS:
                i = int(np.argmax([r[k] for r in recs]))
                ent[f"rank_of_{kind}_max"] = int((allv > xs[i]).sum()) + 1
            sp[p] = ent
        row["predictors"][str(dt)] = dict(n=len(recs), **sp)
    table.append(row)


def get(tr, g, N, kind):
    for r in table:
        if (r["treatment"], r["grid"], r["N"]) == (tr, g, N):
            return r[kind]["used"]
    return None


# ---------------------------------------------------------------- scaling test
scaling = []
for tr in ("A", "B"):
    for g in ("20", "28"):
        for N in (3, 5, 6, 7):
            for kind, _ in KEYS:
                m, k11, k11_4, kg4 = get(tr, g, N, kind), get(tr, "11", N, kind), get(tr, "11", 4, kind), get(tr, g, 4, kind)
                if None in (m, k11, k11_4, kg4):
                    continue
                pr = k11 * kg4 / k11_4
                scaling.append(dict(treatment=tr, grid=g, N=N, kind=kind, measured=m, predicted=pr, ratio=m / pr))

# ---------------------------------------------------------------- fits on 11 modes, N = 5..7 (as l3e6)
fits = {}
for tr in ("A", "B"):
    for kind, _ in KEYS:
        Ns = np.array([N for N in (5, 6, 7) if get(tr, "11", N, kind) is not None], float)
        Ks = np.array([get(tr, "11", int(N), kind) for N in Ns])
        b_aff, a_aff = np.polyfit(Ns, Ks, 1)
        fits[f"{tr}_{kind}"] = dict(N=Ns.astype(int).tolist(), K=Ks.tolist(),
                                    bN_least_squares=float((Ks * Ns).sum() / (Ns * Ns).sum()),
                                    bN_cover=float((Ks / Ns).max()), a_bN_least_squares=[float(a_aff), float(b_aff)],
                                    a_bN_cover=[float((Ks - b_aff * Ns).max()), float(b_aff)])

res = dict(conventions=dict(mu=0.3, dm21=0.3, dm31=1.0, t=6, order=2, B="dE_tol 0.3, pairwise layers-cyclic",
                            A="collective kg, err incl. weight outside Z",
                            K_phasefixed="min over one global phase of the error norm / dt^2",
                            used="max over all states and all dt run",
                            symmetry="(B) K is invariant under the grid point group (checked to 1e-8); (B) surveys "
                                     "run one state per orbit, states_covered counts the orbit members. (A) is not "
                                     "invariant (its factor order is not), so (A) counts states run."),
           table=table, scaling=scaling, fits=fits)
json.dump(res, open(os.path.join(HERE, "l3e7.json"), "w"), indent=1)
for r in table:
    print(r["treatment"], r["grid"], r["N"], f"run {r['n_states_run']} cover {r['states_covered']}/{r['n_all']}",
          f"orbits {r['n_orbits_run']}/{r['n_orbits_all']} sdt {r['survey_dt']}",
          "| pf %.3f (l3e6 %s) dt %s %s %s" % (r["pf"]["used"], r["pf"]["l3e6"], r["pf"]["used_dt"], r["pf"]["used_state"],
                                             r["pf"]["used_state_vs_dt"]),
          "| raw %.3f (l3e6 %s) dt %s %s %s" % (r["raw"]["used"], r["raw"]["l3e6"], r["raw"]["used_dt"],
                                              r["raw"]["used_state"], r["raw"]["used_state_vs_dt"]),
          r.get("predictors", ""))
for s in scaling:
    print("scaling", s)
print(json.dumps(fits))

# ---------------------------------------------------------------- figure
INK, GRIDC = "#191919", "#e6e6e6"
COL = {"A": "#257de0", "B": "#f47230"}
plt.rcParams.update({"font.size": 9})
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8))
rng = np.random.default_rng(0)
for ax, (kind, key), title in zip(axs, KEYS, ("(a) phase-fixed K (headline)", "(b) raw K = err_A / δt²")):
    for tr, dx in (("A", -0.17), ("B", 0.17)):
        for (t_, g, N, dt), d in sorted(runs.items()):
            if t_ != tr or g != "11" or dt != 0.2:
                continue
            y = np.array([r[key] for r in d.values()])
            ax.scatter(N + dx + rng.uniform(-0.1, 0.1, len(y)), y, s=5, color=COL[tr], alpha=0.3, lw=0)
        for g, mk, ls in (("11", "o", "-"), ("20", "s", "--"), ("28", "^", ":")):
            Ns = sorted({r["N"] for r in table if (r["treatment"], r["grid"]) == (tr, g)})
            if not Ns:
                continue
            ys = [get(tr, g, N, kind) for N in Ns]
            ex = [[r["exhaustive"] for r in table if (r["treatment"], r["grid"], r["N"]) == (tr, g, N)][0] for N in Ns]
            ax.plot([N + dx for N in Ns], ys, color=COL[tr], lw=1.8 if g == "11" else 1.2, ls=ls, zorder=2,
                    label=f"({tr}) {g} modes")
            for N, y, e in zip(Ns, ys, ex):
                ax.scatter(N + dx, y, marker=mk, s=30, color=COL[tr] if e else "white", edgecolor=COL[tr],
                           lw=1.3, zorder=3)
                row = [r for r in table if (r["treatment"], r["grid"], r["N"]) == (tr, g, N)][0]
                if row[kind]["saturated"]:      # only a saturated delta-t run: a lower bound
                    ax.annotate("", (N + dx, y * 2.2), (N + dx, y * 1.15), zorder=3,
                                arrowprops=dict(arrowstyle="->", color=COL[tr], lw=1.2))
        for s in scaling:
            if s["treatment"] == tr and s["kind"] == kind:
                ax.scatter(s["N"] + dx, s["predicted"], marker="x", s=28, color=INK, lw=1, zorder=4)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 3000)
    ax.set_xlabel("N")
    ax.set_ylabel("K = err / δt²")
    ax.set_title(title, fontsize=9, loc="left", color=INK)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.grid(True, color=GRIDC, lw=0.6)
    ax.set_axisbelow(True)
axs[0].scatter([], [], marker="x", color=INK, label="scaling guess K_11(N) K_g(4) / K_11(4)")
axs[0].legend(frameon=False, fontsize=6, loc="lower right", ncol=2)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"l3e7.{ext}"), dpi=150)
