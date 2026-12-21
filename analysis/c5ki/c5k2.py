"""C5k2: a wider FT-priced pair-term search, and classical tree levels without V gates.

  python3 analysis/c5ki/c5k2.py <section> [--grid=z3-full] [--dE=0.3|none] [--cl=0|1]
                                [--K=10] [--starts=c5k,base,greedy] [--sweeps=4]

Run from the qnu-circuits root.  Grids, options, FT builds, the census and the
FT price (T-eq, Clifford+D measured, L3cd compiled-census ratios, delta of the
grid's (B) row at N = 4, eps = 1e-3) are those of analysis/c5ki/c5ki.py, whose
helpers are imported (with the committed analysis/l3cd/l3cd.json, so prices
are comparable with c5ki.json).  Baseline and C5k pair terms: c5ki.json.

New lever (--cl=1): ``tree_classical=True`` (qnu.muxw.build_tree
``classical``): a tree level whose R01 / R12 angles are 0 or pi on every point
is a classical step, t += h(c) or t -> -t iff g(c) = 1 with h, g F_3
polynomials of degree <= 2 (exact Clifford+T, 3 T per square, 12 T per
controlled negation), instead of V^dag (line walk) V.

Sections
  lever    the C5k spec of every window rebuilt with tree_classical (FT census,
           price; checked on all physical columns).
  cands    per layer, every z1 order x fit ('best', 'rank', 'best_rot') tree
           priced alone (FT census, with --cl), as c5ki 'cands' but with the
           current best_rot (exactness filter 1e-11 applied before pricing).
  descent  coordinate descent on the FT price of the whole pair term over the
           pair-level fit {best, best_rot} and, per layer, the --K cheapest
           distinct candidates (by tree price, duplicates by FT census
           dropped), from several starts: c5k (the C5k spec), base (the
           baseline spec), greedy (the cheapest tree per layer); one shared
           evaluation cache; sweeps until nothing changes.
  pair     the best descent spec rebuilt, checked on all physical columns
           (t = 0.37), FT and NT census, pieces.
  totals   L3cd totals with the C5k pair term (l3cd's B_FT_C5k values; its headline
           since the C5k2 adoption is C5k2) re-priced with the per-pair-term change
           C5k2 - C5k (as c5ki 'totals').
  merge    parts2/*.json -> c5k2.json.
Bulky outputs in parts2/ (not committed).
"""
import importlib.util
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

_argv = sys.argv
sys.argv = [os.path.join(HERE, "c5ki.py")] + [a for a in _argv[1:] if a.startswith("--")]
_spec = importlib.util.spec_from_file_location("c5ki", os.path.join(HERE, "c5ki.py"))
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)
sys.argv = _argv

from qnu import muxw as MW, pairterm as PTm  # noqa: E402

PARTS = os.path.join(HERE, "parts2")
OUT = os.path.join(HERE, "c5k2.json")
C5KI = json.load(open(os.path.join(HERE, "c5ki.json")))
args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = C.opts
T0 = time.time()
log, dump, load, price, cen, cen_ft = C.log, C.dump, C.load, C.price, C.cen, C.cen_ft
WINDOWS = [("z3-flux", 0.3), ("z3-flux", 0.0), ("z3-flux", 1.0), ("z3-flux", None),
           ("z4-flux", 0.3), ("z4-flux", 0.0), ("z4-flux", 1.0), ("z4-flux", None),
           ("z3-full", 0.3), ("z3-full", None)]


def ctag(cl):
    return "_cl" if cl else ""


def build(M, g, dE, spec, frame, *, ft=True, pfit="best", cl=False):
    o = C.base_opts(g)
    o["fit"] = pfit
    if ft:
        o.update(adder="ours_ft", ft_opt="mbu", **C.S_FT)
    if cl:
        o["tree_classical"] = True
    return MW.pair_term_mux2(M, C.P, C.T_PAIR, dE_tol=dE, tree_spec=C.ts(spec),
                             z1_frame=frame or None, **o)


def c5ki_pair(g, dE):
    return C5KI[f"pair_{g}_{C.dtag(dE)}"]


def verify(PT, M, dE):
    v = PTm.verify_pair_term(PT, M, C.P, C.T_PAIR, dE_tol=dE)
    assert v["max_err"] < 1e-11 and v["max_leak"] < 1e-24, v
    return dict(max_err=float(v["max_err"]), max_leak=float(v["max_leak"]), n_cols=9 * len(M) ** 2)


def record(PT, g, M, dE, spec, pfit, frame, cl, t0):
    c = cen_ft(PT.circuit)
    r = dict(c, price=price(c, g), spec=spec, pfit=pfit, frame=frame, cl=cl, qutrits=PT.layout.k,
             pieces={k: cen_ft(v) for k, v in PT.pieces.items()},
             classical_levels=[[n for n, *_ in ti.lines if "C" in n] for ti in PT.info["tree"]])
    r.update(verify(PT, M, dE))
    r["nt"] = cen(build(M, g, dE, spec, frame, ft=False, pfit=pfit, cl=cl).circuit)
    r["s"] = round(time.time() - t0, 1)
    return r


# ============================================================================ lever
def sec_lever():
    MW.set_omp_engine("fft")
    sel = opts.get("grid")
    for g, dE in WINDOWS:
        if sel and g not in sel.split(","):
            continue
        fn = os.path.join(PARTS, f"lever_{g}_{C.dtag(dE)}.json")
        if load(fn):
            continue
        M = C.modes_of(g)
        r0 = c5ki_pair(g, dE)["C5k"]
        t0 = time.time()
        PT = build(M, g, dE, r0["spec"], r0["frame"], pfit=r0["pfit"], cl=True)
        r = record(PT, g, M, dE, r0["spec"], r0["pfit"], r0["frame"], True, t0)
        r["c5k_price"] = r0["price"]
        dump(r, fn)
        log("lever", g, dE, {k: r[k] for k in ("T", "single", "general", "nondiag", "zeta9")},
            f"price {r0['price']:.0f} -> {r['price']:.0f} ({r['price'] / r0['price']:.3f})",
            "err", r["max_err"], f"{r['s']:.0f}s")


# ============================================================================ cands
def sec_cands():
    g, dE = opts["grid"], C.dE_of(opts["dE"])
    cl = opts.get("cl", "0") == "1"
    MW.set_omp_engine("fft")
    M = C.modes_of(g)
    tables = []
    orig = MW.flag_tree_search

    def search(terms, layout, rows, *, fits=None, extra=None, **kw):
        T, ti, fl, tab = orig(terms, layout, rows, fits=C.FITS, extra=extra, **kw)
        for r in tab:
            Tc, _ = MW.build_tree(terms, layout, list(r["order"]), fit=r["fit"], **kw)
            c = cen(Tc)
            r.update(ft={k: c[k] for k in ("single", "general", "nondiag", "zeta9", "T")},
                     tree_price=2 * price(c, g))
        tables.append(tab)
        return T, ti, fl, tab
    MW.flag_tree_search = search
    t0 = time.time()
    o = C.base_opts(g)
    if cl:
        o["tree_classical"] = True
    MW.pair_term_mux2(M, C.P, C.T_PAIR, dE_tol=dE, order="flag", **o)
    MW.flag_tree_search = orig
    rec = dict(grid=g, dE=dE, cl=cl, tables=tables, s=round(time.time() - t0, 1))
    dump(rec, os.path.join(PARTS, f"cands_{g}_{C.dtag(dE)}{ctag(cl)}.json"))
    log("cands", g, dE, cl, "layers", len(tables), f"{rec['s']:.0f}s")


# ============================================================================ descent
def sec_descent():
    g, dE = opts["grid"], C.dE_of(opts["dE"])
    cl = opts.get("cl", "0") == "1"
    MW.set_omp_engine("fft")
    M = C.modes_of(g)
    K = int(opts.get("K", "10"))
    n_sw = int(opts.get("sweeps", "4"))
    starts = opts.get("starts", "c5k,base,greedy").split(",")
    cd = load(os.path.join(PARTS, f"cands_{g}_{C.dtag(dE)}{ctag(cl)}.json"))
    pr = c5ki_pair(g, dE)
    fr = pr["C5k"]["frame"]
    fn = os.path.join(PARTS, f"descent_{g}_{C.dtag(dE)}{ctag(cl)}.json")
    rec = load(fn) or dict(grid=g, dE=dE, cl=cl, K=K, frame=fr, evals={}, runs={})
    ev = rec["evals"]

    def full(spec, pf):
        key = json.dumps([spec, pf])
        if key not in ev:
            t0 = time.time()
            c = cen_ft(build(M, g, dE, spec, fr, pfit=pf, cl=cl).circuit)
            ev[key] = dict(c, price=price(c, g), s=round(time.time() - t0, 1))
            dump(rec, fn)
        e = ev[key]
        return (round(e["price"], 3), e["T"], e["sum"])

    cands = []
    for tab in cd["tables"]:
        seen, keep = set(), []
        for r in sorted(tab, key=lambda r: (r["tree_price"], r["obj"])):
            key = json.dumps(r["ft"], sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            keep.append([list(r["order"]), r["fit"]])
            if len(keep) == K:
                break
        cands.append(keep)
    init = {"c5k": ([list(x) for x in pr["C5k"]["spec"]], pr["C5k"]["pfit"]),
            "base": ([list(x) for x in pr["baseline"]["spec"]], "best"),
            "greedy": ([c[0] for c in cands], "best_rot")}
    for st in starts:
        if rec["runs"].get(st, {}).get("done"):
            continue
        cur, pf = init[st]
        cur = [list(x) for x in cur]
        run = dict(start_spec=[list(x) for x in cur], start_pfit=pf, start=full(cur, pf), sweeps=[])
        log("descent", g, dE, cl, st, "start", run["start"])
        for sweep in range(n_sw):
            changed = False
            for pf2 in ("best", "best_rot"):
                if full(cur, pf2) < full(cur, pf):
                    pf, changed = pf2, True
            for j, opts_j in enumerate(cands):
                opts_j = list(opts_j)
                if cur[j] not in opts_j:
                    opts_j.insert(0, cur[j])
                best = (full(cur, pf), cur[j])
                for oj in opts_j:
                    sp = [list(x) for x in cur]
                    sp[j] = oj
                    v = full(sp, pf)
                    if v < best[0]:
                        best = (v, oj)
                if best[1] != cur[j]:
                    cur[j], changed = best[1], True
                log("descent", g, dE, cl, st, "sweep", sweep, "layer", j, best[0], "evals", len(ev))
            run["sweeps"].append(dict(spec=[list(x) for x in cur], pfit=pf, v=full(cur, pf)))
            rec["runs"][st] = run
            dump(rec, fn)
            if not changed:
                break
        run.update(spec=cur, pfit=pf, v=full(cur, pf), done=True)
        rec["runs"][st] = run
        dump(rec, fn)
        log("descent", g, dE, cl, st, run["start"], "->", run["v"], cur, pf)
    best = min((r for r in rec["runs"].values() if r.get("done")), key=lambda r: r["v"])
    rec.update(spec=best["spec"], pfit=best["pfit"], v=best["v"], n_evals=len(ev), done=True)
    dump(rec, fn)


# ============================================================================ pair
def sec_pair():
    g, dE = opts["grid"], C.dE_of(opts["dE"])
    cl = opts.get("cl", "0") == "1"
    MW.set_omp_engine("fft")
    M = C.modes_of(g)
    ds = load(os.path.join(PARTS, f"descent_{g}_{C.dtag(dE)}{ctag(cl)}.json"))
    fn = os.path.join(PARTS, f"pair_{g}_{C.dtag(dE)}{ctag(cl)}.json")
    if load(fn):
        return
    t0 = time.time()
    PT = build(M, g, dE, ds["spec"], ds["frame"], pfit=ds["pfit"], cl=cl)
    r = record(PT, g, M, dE, ds["spec"], ds["pfit"], ds["frame"], cl, t0)
    dump(r, fn)
    r0 = c5ki_pair(g, dE)
    log("pair", g, dE, cl, {k: r[k] for k in ("sum", "T", "single", "general", "nondiag", "zeta9")},
        f"price {r['price']:.0f} (C5k {r0['C5k']['price']:.0f}, baseline {r0['baseline']['price']:.0f})",
        "err", r["max_err"], "NT", r["nt"]["sum"], f"{r['s']:.0f}s")


# ============================================================================ totals
FTK = ("T", "single", "general", "nondiag", "zeta9")


def final(g, dE):
    """The cheapest checked pair term of a window: C5k (c5ki.json; no change)
    or a C5k2 one (pair_* and lever_*)."""
    k5 = dict(c5ki_pair(g, dE)["C5k"], cl=False)
    cs = [(k5["price"], "C5k", k5)]
    for f in glob.glob(os.path.join(PARTS, f"pair_{g}_{C.dtag(dE)}*.json")) + \
            glob.glob(os.path.join(PARTS, f"lever_{g}_{C.dtag(dE)}.json")):
        r = load(f)
        cs.append((r["price"], os.path.basename(f)[:-5], r))
    return min(cs, key=lambda x: x[0]) if cs else None


def sec_totals():
    """L3cd rows with the C5k pair term (the l3cd headline when C5k2 ran, kept there under
    B_FT_C5k since the C5k2 adoption) re-priced with the per-pair-term change C5k2 - C5k; the
    pre-C5k totals (B_FT_preC5k) are quoted for the ratio against the baseline."""
    rows = []
    for g in C.GRIDS:
        fin = final(g, 0.3)
        if fin is None:
            continue
        k5 = c5ki_pair(g, 0.3)["C5k"]
        d = {k: fin[2][k] - k5[k] for k in FTK}
        for r in C.L3J["rows"]:
            if r["case"] != C.L3CASE[g] or r["eps"] != 1e-3:
                continue
            r = dict(r, **r.get("B_FT_C5k", {}))
            N = r["N"]
            npair = 2 * (N * (N - 1) // 2) - N // 2
            ft0 = dict(T=r["T_exact"], single=r["single"], general=r["general"],
                       nondiag=r["nondiag"], zeta9=r["zeta9"])
            ft1 = {k: ft0[k] + npair * d[k] for k in ft0}
            corr = C.L3J["census_corr"][r["case"]]
            prepT = r["Teq_CD_meas_Kmax"] - r["n_steps_Kmax"] * C.L3CD.price(
                ft0, r["n_steps_Kmax"], 0, 1e-3, "CD", "meas", corr)["step"]
            row = dict(case=r["case"], N=N, eps=1e-3, n_steps=r["n_steps_Kmax"], pairs_per_step=npair,
                       variant=fin[1], delta_pair=d)
            for m, gd in (("CD", "meas"), ("CD", "unit"), ("CR", "meas")):
                p0 = C.L3CD.price(ft0, r["n_steps_Kmax"], prepT, 1e-3, m, gd, corr)
                p1 = C.L3CD.price(ft1, r["n_steps_Kmax"], prepT, 1e-3, m, gd, corr)
                pre = r.get("B_FT_preC5k", {}).get(f"Teq_{m}_{gd}_Kmax")
                row[f"{m}_{gd}"] = dict(preC5k=pre, C5k=p0["total"], C5k2=p1["total"],
                                        ratio_vs_C5k=p1["total"] / p0["total"],
                                        ratio_vs_preC5k=(p1["total"] / pre) if pre else None)
            assert abs(row["CD_meas"]["C5k"] / r["Teq_CD_meas_Kmax"] - 1) < 1e-9
            rows.append(row)
            if N in (3, 4, 8, 16):
                x = row["CD_meas"]
                log("totals", r["case"], N, fin[1], f"pre {x['preC5k']:.3e} C5k {x['C5k']:.3e} "
                    f"C5k2 {x['C5k2']:.3e} ({x['ratio_vs_C5k']:.3f} / {x['ratio_vs_preC5k']:.3f})")
    dump(dict(rows=rows), os.path.join(PARTS, "totals.json"))


# ============================================================================ merge
def sec_merge():
    parts = {os.path.basename(f)[:-5]: json.load(open(f))
             for f in sorted(glob.glob(os.path.join(PARTS, "*.json")))}
    slim = {}
    for k, v in parts.items():
        if k.startswith("cands_"):
            v = {kk: vv for kk, vv in v.items() if kk != "tables"} | {
                "n_candidates": [len(t) for t in v["tables"]]}
        if k.startswith("descent_"):
            v = {kk: vv for kk, vv in v.items() if kk != "evals"} | {"n_evals": len(v["evals"])}
        slim[k] = v
    summ = {}
    for g, dE in WINDOWS:
        fin = final(g, dE)
        if fin is None:
            continue
        r0 = c5ki_pair(g, dE)
        summ[f"{g}/{C.dtag(dE)}"] = dict(
            variant=fin[1], baseline=r0["baseline"]["price"], c5k=r0["C5k"]["price"], c5k2=fin[0],
            c5k2_over_c5k=fin[0] / r0["C5k"]["price"], c5k2_over_baseline=fin[0] / r0["baseline"]["price"],
            census={k: fin[2][k] for k in FTK + ("sum",)}, nt_sum=fin[2]["nt"]["sum"],
            max_err=fin[2]["max_err"], spec=fin[2]["spec"], pfit=fin[2]["pfit"], cl=fin[2]["cl"])
    slim["summary"] = summ
    dump(slim, OUT)
    log("merge", len(slim), "parts")


SECTIONS = {"lever": sec_lever, "cands": sec_cands, "descent": sec_descent, "pair": sec_pair,
            "totals": sec_totals, "merge": sec_merge}
for a in args:
    SECTIONS[a]()
log("done", args)
