"""L3j merge: compiled T counts vs the fits, the generic step model, revised totals.

Reads L3J_WORK/res_*.json (l3j.py run), angles.json (census.py), the compiler's own
generic prescribed-angle data CLIFFORD_D_DIR/prescribed_best/pfcosts_l{L}.csv (500 angles
per level; only per-level summaries are kept), analysis/l3cd/l3cd.json and
analysis/l3/l3.json.  Writes l3j.json (numbers only).
"""
import csv
import glob
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..")
OUT = os.path.join(HERE, "l3j.json")
FIT = {"rz_meas": (4.5, 6.36), "rz_unit": (6.4, 9.70), "refl_meas": (13.6, 6.37), "refl_unit": (22.5, 9.70)}
D4 = {"meas": 4, "unit": 7}
DELTAS = (1e-4, 1e-6, 1e-8)
LEVELS = (2, 4, 6, 8, 10, 12, 14, 16)


def L3(e):
    return math.log(1 / e, 3)


def fit(kind, e):
    a, b = FIT[kind]
    return a + b * L3(e)


def stats(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), mean=float(x.mean()), sd=float(x.std()), min=float(x.min()), max=float(x.max()))


def load_runs(W):
    runs = []
    for p in sorted(glob.glob(os.path.join(W, "res_*.json"))):
        d = json.load(open(p))
        m = d.pop("_meta", None)
        if m is None or m["tag"].startswith("test"):
            continue
        runs.append((m, d))
    return runs


def per_target(runs):
    """{(set, delta): {i: record at the lowest level with a hit}} plus the levels tried."""
    out, tried = {}, {}
    for m, d in runs:
        key = (m["set"], m["delta"])
        tried.setdefault(key, set()).add(m["level"])
        for i, r in d.items():
            if not r.get("n_dec"):
                continue
            cur = out.setdefault(key, {}).get(i)
            if cur is None or r["level"] < cur["level"]:
                out[key][i] = r
    return out, tried


def generic_levels(U):
    """Per level: best-eps quantiles and mean T (paper protocol) of the compiler's 500 generic angles."""
    g = {}
    for L in LEVELS:
        p = os.path.join(U, "prescribed_best", f"pfcosts_l{L}.csv")
        if not os.path.exists(p):
            continue
        r = list(csv.DictReader(open(p)))
        e = np.array([float(x["eps"]) for x in r])
        g[L] = dict(n=len(r), eps_sorted=sorted(float(x) for x in e),
                    eps_min=float(e.min()), eps_med=float(np.median(e)), eps_max=float(e.max()),
                    **{c: float(np.mean([float(x[c]) for x in r])) for c in
                       ("T_meas_copy", "T_unit_copy", "T_meas", "T_unit", "T_meas_bestK", "T_unit_bestK")},
                    **{c + "_sd": float(np.std([float(x[c]) for x in r])) for c in ("T_meas_copy", "T_unit_copy")})
    return g


def step_model(g, delta, col):
    """Expected T at Frobenius delta: lowest level whose best eps <= delta (empirical
    per-level CDF, independent levels), mean T of that level."""
    left, tot = 1.0, 0.0
    for L in sorted(g):
        es = g[L]["eps_sorted"]
        p = np.searchsorted(es, delta, side="right") / len(es)
        tot += left * p * g[L][col]
        left *= 1 - p
        if left < 1e-12:
            return tot
    return float("nan")


def main():
    W = os.environ.get("L3J_WORK")
    U = os.environ.get("CLIFFORD_D_DIR")
    R = json.load(open(OUT))
    A = json.load(open(os.path.join(HERE, "angles.json")))
    if W:
        runs = load_runs(W)
        best, tried = per_target(runs)
        comp = dict(R.get("compiled", {}))  # keep entries whose res files are gone (δ=1e-4 run)
        for (tset, delta), recs in best.items():
            T = R["targets"][tset]
            rows = []
            for i, r in sorted(recs.items(), key=lambda kv: int(kv[0])):
                row = dict(i=int(i), level=r["level"], eps=r["best_eps"], n_pool=r["n_pool"], n_dec=r["n_dec"],
                           T_meas=r["best"]["T_meas"], T_unit=r["best"]["T_unit"],
                           pool_T_meas=r["pool_T_meas"], pool_T_unit=r["pool_T_unit"],
                           s_analyze=r["s_analyze"], s_search_group=r["s_search_group"],
                           n_group=r["n_group"], threads=r["threads"])
                row["target"] = T[int(i)] if tset.startswith("rz") else \
                    {k: T[int(i)][k] for k in ("c1sq", "c3sq", "theta", "eta", "uses")}
                for k in ("paper_T_meas", "paper_T_unit", "pool_T_meas_copy", "pool_T_unit_copy"):
                    if k in r:
                        row[k] = r[k]
                rows.append(row)
            n_t = len(T)
            kind = "rz" if tset.startswith("rz") else "refl"
            c = dict(set=tset, delta=delta, levels_tried=sorted(tried[(tset, delta)]), n_targets=n_t,
                     n_found=len(rows), levels_used={str(L): sum(1 for r in rows if r["level"] == L)
                                                     for L in sorted({r["level"] for r in rows})},
                     rows=rows)
            for g in ("meas", "unit"):
                f_d = fit(f"{kind}_{g}", delta)
                act = [r[f"paper_T_{g}"] if kind == "rz" else r[f"T_{g}"] for r in rows]
                pool = [r[f"pool_T_{g}_copy"] if kind == "rz" else r[f"pool_T_{g}"] for r in rows]
                f_e = [fit(f"{kind}_{g}", r["eps"]) for r in rows]
                c[g] = dict(fit_at_delta=f_d, actual=stats(act), pool=stats(pool),
                            actual_minus_fit_delta=stats(np.array(act) - f_d),
                            actual_minus_fit_eps=stats(np.array(act) - np.array(f_e)),
                            pool_minus_fit_delta=stats(np.array(pool) - f_d),
                            ratio_actual_fit=float(np.mean(act) / f_d), ratio_pool_fit=float(np.mean(pool) / f_d))
                if kind == "rz":
                    asis = [r[f"T_{g}"] for r in rows]
                    c[g]["as_is_best_eps"] = stats(asis)
            comp[f"{tset} {delta:g}"] = c
        R["compiled"] = comp
        R["timing"] = {**R.get("timing", {}), **{m["tag"]: dict(level=m["level"], delta=m["delta"], set=m["set"],
                                      search_s=sum(r["s_search_group"] for r in
                                                   {r["s_search_group"]: r for r in d.values()}.values()),
                                      analyze_s=sum(r.get("s_analyze", 0) for r in d.values()),
                                      threads=next(iter(d.values()))["threads"], n=len(d))
                       for m, d in runs}}
    if U:
        g = generic_levels(U)
        R["generic_levels"] = {str(L): {k: v for k, v in x.items() if k != "eps_sorted"} for L, x in g.items()}
        sm = {}
        for d in sorted(set(DELTAS) | {3e-9, 1e-10} | {10 ** (-k / 40) for k in range(80, 441)}):
            sm[f"{d:.4g}"] = {c: step_model(g, d, c) for c in ("T_meas_copy", "T_unit_copy", "T_meas", "T_unit")}
        R["step_model"] = sm
        R["_generic_eps"] = {str(L): x["eps_sorted"][::5] for L, x in g.items()}
    json.dump(R, open(OUT, "w"), indent=1)
    if "step_model" in R and "compiled" in R:
        extras(R)
    if "step_model" in R:
        totals(R, A)
    json.dump(R, open(OUT, "w"), indent=1)
    report(R)


# ============================================================================ extras
def extras(R):
    """Step model at each compiled delta, per-level comparison with the generic data,
    multi-reflection gate sums, the level-14 pilot and the level-16 extrapolation."""
    G = R["generic_levels"]
    comp = R["compiled"]
    for k, c in comp.items():
        kind = "rz" if c["set"].startswith("rz") else "refl"
        d = c["delta"]
        for g in ("meas", "unit"):
            col = f"T_{g}_copy" if kind == "rz" else f"T_{g}"
            c[g]["step_model_at_delta"] = gstep(R, d, col) if not c["set"].endswith("pilot") else None
            bylev = {}
            for r in c["rows"]:
                bylev.setdefault(str(r["level"]), []).append(r[f"paper_T_{g}"] if kind == "rz" else r[f"T_{g}"])
            c[g]["by_level"] = {L: dict(n=len(v), mean=float(np.mean(v)),
                                        generic_mean=G[L][col] if L in G else None) for L, v in bylev.items()}
    # multi-reflection gates: sum over their k reflections at the same delta
    multi = {}
    for k, c in comp.items():
        if c["set"] != "refl_multi":
            continue
        T = R["targets"]["refl_multi"]
        byg = {}
        for r in c["rows"]:
            p = T[r["i"]]
            byg.setdefault(p["gate"], dict(k=p["k"], uses=p["uses"], rows=[]))["rows"].append(r)
        rz = comp.get(f"rz_A {c['delta']:g}")
        out = {}
        for gname, x in byg.items():
            if len(x["rows"]) != x["k"]:
                continue
            e = dict(k=x["k"], uses=x["uses"], levels=[r["level"] for r in x["rows"]],
                     eps_sum=float(sum(r["eps"] for r in x["rows"])))
            for g in ("meas", "unit"):
                e[f"T_{g}"] = float(sum(r[f"T_{g}"] for r in x["rows"]))
                e[f"pool_T_{g}"] = float(sum(r[f"pool_T_{g}"] for r in x["rows"]))
                if rz:
                    e[f"model_{g}"] = x["k"] * R["refl_over_rz_measured"][g] * rz[g]["actual"]["mean"]
            out[gname] = e
        per = {g: [r[f"T_{g}"] for r in c["rows"]] for g in ("meas", "unit")}
        multi[k] = dict(gates=out, per_reflection={g: stats(v) for g, v in per.items()},
                        ratio_to_model={g: float(np.mean([e[f"T_{g}"] / e[f"model_{g}"] for e in out.values()
                                                          if f"model_{g}" in e])) for g in ("meas", "unit")
                                        if any(f"model_{g}" in e for e in out.values())})
    R["multi_reflection"] = multi
    # level 16 from level increments of the generic data
    if "14" in G and "16" in G:
        R["level16_extrapolation"] = {g: dict(generic_L14=G["14"][f"T_{g}_copy"], generic_L16=G["16"][f"T_{g}_copy"],
                                              increment=G["16"][f"T_{g}_copy"] - G["14"][f"T_{g}_copy"],
                                              fit_1e10=fit(f"rz_{g}", 1e-10))
                                      for g in ("meas", "unit")}


# ============================================================================ totals
def gstep(R, delta, col):
    g = {int(L): dict(x, eps_sorted=R["_generic_eps"][L]) for L, x in R["generic_levels"].items()}
    return step_model(g, delta, col)


def totals(R, A):
    l3cd = {(r["case"], r["N"], r["eps"]): r for r in json.load(open(os.path.join(AN, "l3cd", "l3cd.json")))["rows"]}
    ext = {r["N"]: r for r in json.load(open(os.path.join(AN, "l3", "l3.json")))["tables"]["L3b"]["rows"]}
    cases = {"(B) 11 walk": "B11 N4", "(B) 20": "B20 N4", "(A) 11": "A11 N4"}
    out = []
    # reflection / R_Z per-level ratio, measured (as found vs. paper protocol) at our deltas
    comp = R.get("compiled", {})
    rr = {}
    for g in ("meas", "unit"):
        num = [comp[k][g]["actual"]["mean"] for k in comp if k.startswith("refl_A")]
        den = [comp[k.replace("refl_A", "rz_A")][g]["actual"]["mean"] for k in comp if k.startswith("refl_A")
               and k.replace("refl_A", "rz_A") in comp]
        rr[g] = float(np.mean(num) / np.mean(den)) if num and den and len(num) == len(den) else 1.0
    R["refl_over_rz_measured"] = rr
    for case, ck in cases.items():
        c = A[ck]
        n_rz = sum(c["rz_per_step"].values())
        n_ref = sum(int(k) * v for k, v in c["nondiag_refl_per_step"].items())
        for eps in (1e-3, 1e-2):
            r = l3cd[(case, 4, eps)]
            n = r["n_steps_Kmax"]
            prepT = ext[4]["antisym"]["T"]
            old_rz, old_ref = 2 * (r["single"] + r["general"]), 3 * r["nondiag"]
            row = dict(case=case, N=4, eps=eps, n_steps=n, old_factors=old_rz + old_ref,
                       new_factors=n_rz + n_ref, n_rz=n_rz, n_refl=n_ref)
            for g in ("meas", "unit"):
                d_old = eps / (n * (old_rz + old_ref))
                d_new = eps / (n * (n_rz + n_ref))
                base = r["T_exact"] + D4[g] * r["zeta9"]
                fit_old = base + old_rz * fit(f"rz_{g}", d_old) + old_ref * fit(f"refl_{g}", d_old)
                fit_new = base + c["one_rz_residual_T_per_step"][g] + n_rz * fit(f"rz_{g}", d_new) \
                    + n_ref * fit(f"refl_{g}", d_new)
                t_rz = gstep(R, d_new, f"T_{g}_copy")
                t_ref = gstep(R, d_new, f"T_{g}_copy") * rr[g]
                act_new = base + c["one_rz_residual_T_per_step"][g] + n_rz * t_rz + n_ref * t_ref
                row.update({f"delta_old": d_old, "delta_new": d_new,
                            f"Teq_l3cd_{g}": r[f"Teq_CD_{g}_Kmax"],
                            f"Teq_fit_oldcensus_{g}": n * fit_old + prepT,
                            f"Teq_fit_newcensus_{g}": n * fit_new + prepT,
                            f"Teq_compiled_newcensus_{g}": n * act_new + prepT,
                            f"T_rz_step_model_{g}": t_rz, f"T_rz_fit_{g}": fit(f"rz_{g}", d_new),
                            f"T_refl_used_{g}": t_ref})
            out.append(row)
    R["totals_N4"] = out


def report(R):
    for k, c in R.get("compiled", {}).items():
        m, u = c["meas"], c["unit"]
        print(f"{k:16s} found {c['n_found']}/{c['n_targets']} levels {c['levels_used']}  "
              f"meas: fit(delta) {m['fit_at_delta']:.1f} actual {m['actual']['mean']:.1f}+-{m['actual']['sd']:.1f} "
              f"[{m['actual']['min']:.0f},{m['actual']['max']:.0f}] pool {m['pool']['mean']:.1f}  "
              f"unit: fit {u['fit_at_delta']:.1f} actual {u['actual']['mean']:.1f} pool {u['pool']['mean']:.1f}")
    for k in ("1e-04", "1e-06", "1e-08", "3e-09", "1e-10"):
        for kk, v in R.get("step_model", {}).items():
            if abs(float(kk) - float(k)) < 1e-3 * float(k):
                print(f"step model {k}: {v}  fit meas {fit('rz_meas', float(k)):.1f} unit {fit('rz_unit', float(k)):.1f}")
    for r in R.get("totals_N4", []):
        print(f"{r['case']:12s} eps {r['eps']:g} n {r['n_steps']} factors {r['old_factors']:.0f}->{r['new_factors']:.0f} "
              f"delta {r['delta_old']:.2g}->{r['delta_new']:.2g}  meas: l3cd {r['Teq_l3cd_meas']:.3g} "
              f"fit/old {r['Teq_fit_oldcensus_meas']:.3g} fit/new {r['Teq_fit_newcensus_meas']:.3g} "
              f"compiled/new {r['Teq_compiled_newcensus_meas']:.3g} | unit l3cd {r['Teq_l3cd_unit']:.3g} "
              f"compiled/new {r['Teq_compiled_newcensus_unit']:.3g}")


if __name__ == "__main__":
    main()
