"""C5k / C5i: fault-tolerant cost of the pair-term state preparation W.

  python3 analysis/c5ki/c5ki.py <section> [--grid=z3-flux] [--dE=0.3|none] [--K=6] [--N=3,4]

Run from the qnu-circuits root.  Grids: z3-flux (11 modes, sym 'y', wrapped Z
label, as C10g / C10h), z4-flux (20 modes, same), z3-full (28 modes, sym 'xy',
balanced label, as L2d).  --dE=none is treatment (A) (one layer, no window).
Params(mu=0.3, dm21=0.3, dm31=1.0).  Pair options as C5j / L2d / C10g
(fit 'best', flag 'support', junction, inactive 'auto').  FT builds use
adder 'ours_ft', ft_opt 'mbu' (L1c2); census as C10h (merge_1q on the
executed MBU branch, both branches checked equal).

FT price of a pair term (the objective of C5k; T-equivalents, Clifford+D
measured, the compiled-census ratios of L3cd for the grid, delta of the (B)
row of that grid at N = 4, eps = 1e-3 in analysis/l3cd/l3cd.json):
  T + 4 (zeta9 + z9/diag * n_diag) + rz * 2 n_diag * t_RZ(delta) + ref * 3 nondiag * t_refl(delta)
with n_diag = single + general.

Sections
  fft      C5i: OMP engine 'dense' (default) vs 'fft' (qnu.muxw.set_omp_engine):
           the baseline FT spec built (NT) with both, op-by-op identity and
           time; on 11 modes also the whole flag-aware search tables
           (order='flag') compared candidate by candidate; on 28 modes the
           L2d flag search rerun with 'fft' (L2d's dense time is recorded).
  cands    C5k: per layer, every z1 order x fit ('best', 'rank', 'best_rot')
           tree with its FT census (the C5j flag-aware search, run with the
           extra fit; the pair term it builds is the usual NT choice).
  descent  C5k: coordinate descent on the FT price of the whole pair term
           (S as chosen below), over the pair-level fit (Phi, D_j: 'best',
           'best_rot') and, per layer, the --K cheapest candidates of `cands`
           by tree price.  Start: the baseline FT spec.
  pair     the FT ladder per window: baseline (C10g / L2d FT choice) ->
           + ft_negate -> + ft_lookup (exact Clifford+T sign lookup) ->
           + descent spec; every new circuit checked against U_pair_rank1 on
           all physical columns (t = 0.37); NT census of the same specs.
  phi      C5i: Phi^dag / S junction: the Phi fit in the canonical frame of S
           (flag trits as extra variables) vs the original frame, NT SUM of
           the walk; S's lookup / negation SUM per side.
  step     assembled order-2 FT step (assembly_b, layers-cyclic, dt 0.1, walk
           kinetic) with the final FT pair options for --N; 11 modes N = 3
           checked against PairwiseProduct (3 steps, two Slater states).
  totals   L3cd totals re-priced with the per-pair-term change (exactly
           additive: 2 C(N,2) - floor(N/2) pair terms per step).
  merge    parts/*.json -> c5ki.json.
Bulky outputs in parts/ (not committed).
"""
import copy
import glob
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from qnu import grid, hamiltonians as HM, muxw as MW, pairterm as PTm  # noqa: E402
from qnu import twirl as TW, assembly as AY, assembly_b as AB, ftmbu as FM  # noqa: E402

PARTS = os.path.join(HERE, "parts")
OUT = os.path.join(HERE, "c5ki.json")
AN = os.path.join(ROOT, "analysis")
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
GRIDS = {"z3-flux": (3, True), "z4-flux": (4, True), "z3-full": (3, False)}
LBL = {"z3-flux": "11", "z4-flux": "20", "z3-full": "28"}
L3CASE = {"z3-flux": "(B) 11 walk", "z4-flux": "(B) 20", "z3-full": "(B) 28"}
T_PAIR = 0.37
DT_STEP = 0.1
FITS = ("best", "rank", "best_rot")
KEYS = ("sum", "depth2", "T", "t_depth", "single", "general", "nondiag", "zeta9", "rot", "fix",
        "units_ii")
S_FT = dict(ft_negate=True, ft_lookup=True)

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "") for a in sys.argv[1:]
            if a.startswith("--"))
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def dump(obj, fn):
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    with open(fn + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(fn + ".tmp", fn)


def load(fn):
    return json.load(open(fn)) if os.path.exists(fn) else None


def modes_of(g):
    return [tuple(z) for z in grid.modes(*GRIDS[g])]


def base_opts(g):
    if g == "z3-full":   # as L2d (balanced label = C10g's wrapped (3, 3))
        return dict(sym="xy", fit="best", flag="support", junction=True, inactive="auto")
    return dict(sym="y", fit="best", flag="support", junction=True, inactive="auto",
                z_label="wrapped")


def dE_of(s):
    return None if s in ("none", "None") else float(s)


def dtag(dE):
    return "A" if dE is None else f"{dE}"


def cen(C, merge=True):
    c = TW.census(TW.merge_1q(C) if merge else C)
    out = {k: int(c[k]) for k in KEYS}
    out["nrot"] = out["single"] + out["general"] + out["nondiag"]
    return out


def cen_ft(C):
    c1, c2 = cen(FM.realize(C, 1)), cen(FM.realize(C, 2))
    assert c1["T"] == c2["T"] and c1["sum"] == c2["sum"], (c1, c2)
    return c1


# ---------------------------------------------------------------- FT price (L3cd rules)
def _l3cd():
    spec = importlib.util.spec_from_file_location("l3cd_mod", os.path.join(AN, "l3cd", "l3cd.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


L3CD = _l3cd()
L3J = json.load(open(os.path.join(AN, "l3cd", "l3cd.json")))


def pre_c5k(r):
    """An l3cd (B) row with its FT values before the C5k adoption (kept there under B_FT_preC5k)."""
    return dict(r, **r.get("B_FT_preC5k", {}))


def grid_delta(g):
    r = [x for x in L3J["rows"] if x["case"] == L3CASE[g] and x["N"] == 4 and x["eps"] == 1e-3][0]
    return pre_c5k(r)["delta_CD_meas"]


def price(c, g):
    """FT price (T-eq) of a census c on grid g (module docstring)."""
    cr = L3J["census_corr"][L3CASE[g]]
    t_rz, t_ref = L3CD.per_factor("CD", "meas", grid_delta(g))
    nd = c["single"] + c["general"]
    return (c["T"] + 4 * (c["zeta9"] + cr["z9_per_diag"] * nd) + cr["rz"] * 2 * nd * t_rz
            + cr["ref"] * 3 * c["nondiag"] * t_ref)


# ---------------------------------------------------------------- baseline specs
def baseline(g, dE):
    """(FT spec, frame, recorded census) of the L3 / C10g / L2d FT choice;
    (A): the NT flag-search choice from `cands`."""
    if dE is None:
        c = load(os.path.join(PARTS, f"cands_{g}_A.json"))
        return c["nt_spec"], None, None
    if g == "z3-full":
        pr = json.load(open(os.path.join(AN, "l2d", "parts", f"pair_{g}_{dE}.json")))
        k = min((k for k in pr if k.endswith("/ft")), key=lambda k: (pr[k]["T"], pr[k]["units_ii"]))
        return pr[k]["spec"], None, pr[k]
    j = json.load(open(os.path.join(AN, "c10g", "c10g.json")))
    v = j["summary"]["pair"][f"{g}/{dE}/ft"]["wrapped"]["variant"]
    r = j["parts"][f"pair_{g}_{dE}.json"][f"{v}/ft/wrapped"]
    return r["spec"], r["frame"], r


def ts(sp):
    return [(tuple(o), f) for o, f in sp]


# ---------------------------------------------------------------- tree cache
_BT = MW.build_tree
_TCACHE: dict = {}


def _tkey(terms, layout, order, kw):
    tk = tuple((tuple(t.zcode), tuple(map(tuple, t.codes)), np.round(np.asarray(t.amps), 12).tobytes(),
                tuple(t.ref)) for t in terms)
    lk = (tuple(layout.z1), tuple(layout.Z), tuple(layout.anc), layout.k)
    kk = tuple(sorted((a, tuple(b) if isinstance(b, (list, tuple)) else b) for a, b in kw.items()))
    return (tk, lk, None if order is None else tuple(order), kk)


def build_tree_cached(terms, layout, order=None, **kw):
    if isinstance(order, str):
        return _BT(terms, layout, order, **kw)
    key = _tkey(terms, layout, order, kw)
    if key not in _TCACHE:
        _TCACHE[key] = _BT(terms, layout, order, **kw)
    return copy.deepcopy(_TCACHE[key])


MW.build_tree = build_tree_cached


def build(M, g, dE, spec, frame, *, ft=True, s_ft=True, pfit="best", t=T_PAIR):
    o = base_opts(g)
    o["fit"] = pfit
    if ft:
        o.update(adder="ours_ft", ft_opt="mbu")
        if s_ft and o.get("sym"):
            o.update(S_FT)
    return MW.pair_term_mux2(M, P, t, dE_tol=dE, tree_spec=ts(spec), z1_frame=frame or None, **o)


# ============================================================================ fft
def sec_fft():
    g = opts.get("grid", "z3-flux")
    dE = 0.3
    M = modes_of(g)
    spec, fr, _ = baseline(g, dE)
    fn = os.path.join(PARTS, f"fft_{g}.json")
    rec = load(fn) or {}
    circ = {}
    for eng in ("dense", "fft"):
        MW.set_omp_engine(eng)
        _TCACHE.clear()
        t0 = time.time()
        PT = MW.pair_term_mux2(M, P, T_PAIR, dE_tol=dE, tree_spec=ts(spec), z1_frame=fr or None,
                               **base_opts(g))
        rec[f"build_{eng}_s"] = round(time.time() - t0, 1)
        rec[f"build_{eng}_sum"] = cen(PT.circuit)["sum"]
        circ[eng] = PT.circuit.ops
        log("fft", g, eng, rec[f"build_{eng}_s"], "s", rec[f"build_{eng}_sum"])
    a, b = circ["dense"], circ["fft"]
    rec["build_identical"] = bool(len(a) == len(b) and all(
        x.targets == y.targets and x.controls == y.controls and np.allclose(x.U, y.U, atol=1e-9)
        for x, y in zip(a, b)))
    dump(rec, fn)
    if g == "z3-flux":   # whole flag search, candidate by candidate
        tabs = {}
        for eng in ("dense", "fft"):
            MW.set_omp_engine(eng)
            _TCACHE.clear()
            t0 = time.time()
            PT = MW.pair_term_mux2(M, P, T_PAIR, dE_tol=dE, order="flag", **base_opts(g))
            rec[f"search_{eng}_s"] = round(time.time() - t0, 1)
            tabs[eng] = [ti.extra["search"] for ti in PT.info["tree"]]
            rec[f"search_{eng}_spec"] = [list(ti.extra["spec"]) for ti in PT.info["tree"]]
            log("fft search", eng, rec[f"search_{eng}_s"], "s")
        same = all(json.dumps(x, default=float) == json.dumps(y, default=float)
                   for x, y in zip(tabs["dense"], tabs["fft"]))
        rec["search_tables_identical"] = bool(same and len(tabs["dense"]) == len(tabs["fft"]))
        rec["search_n_candidates"] = sum(len(t) for t in tabs["fft"])
    if g == "z3-full":   # L2d's flag search with the fft engine (dense time from L2d)
        MW.set_omp_engine("fft")
        _TCACHE.clear()
        t0 = time.time()
        PT = MW.pair_term_mux2(M, P, T_PAIR, dE_tol=dE, order="flag", **base_opts(g))
        rec["search_fft_s"] = round(time.time() - t0, 1)
        rec["search_fft_spec"] = [list(ti.extra["spec"]) for ti in PT.info["tree"]]
        l2 = json.load(open(os.path.join(AN, "l2d", "parts", f"search_{g}_{dE}_flag.json")))
        rec["search_dense_s_l2d"] = l2["s"]
        rec["search_same_spec_as_l2d"] = rec["search_fft_spec"] == l2["spec"]
        log("fft search 28", rec["search_fft_s"], "s, same spec as L2d:", rec["search_same_spec_as_l2d"])
    dump(rec, fn)
    log("fft", g, rec)


# ============================================================================ cands
def sec_cands():
    g, dE = opts["grid"], dE_of(opts["dE"])
    MW.set_omp_engine("fft")
    M = modes_of(g)
    tables = []
    orig = MW.flag_tree_search

    def search(terms, layout, rows, *, fits=None, extra=None, **kw):
        T, ti, fl, tab = orig(terms, layout, rows, fits=FITS, extra=extra, **kw)
        for r in tab:   # FT census of every candidate tree (cached builds)
            Tc, _ = MW.build_tree(terms, layout, list(r["order"]), fit=r["fit"], **kw)
            c = cen(Tc)
            r.update(ft={k: c[k] for k in ("single", "general", "nondiag", "zeta9", "T")},
                     tree_price=2 * price(c, g))
        tables.append(tab)
        return T, ti, fl, tab
    MW.flag_tree_search = search
    t0 = time.time()
    PT = MW.pair_term_mux2(M, P, T_PAIR, dE_tol=dE, order="flag", **base_opts(g))
    MW.flag_tree_search = orig
    nt_spec = [list(ti.extra["spec"]) for ti in PT.info["tree"]]
    rec = dict(grid=g, dE=dE, nt_spec=nt_spec, nt=cen(PT.circuit), tables=tables,
               s=round(time.time() - t0, 1))
    dump(rec, os.path.join(PARTS, f"cands_{g}_{dtag(dE)}.json"))
    log("cands", g, dE, "layers", len(tables), "NT spec", nt_spec, f"{rec['s']:.0f}s")


# ============================================================================ descent
def sec_descent():
    g, dE = opts["grid"], dE_of(opts["dE"])
    MW.set_omp_engine("fft")
    M = modes_of(g)
    K = int(opts.get("K", "6"))
    cd = load(os.path.join(PARTS, f"cands_{g}_{dtag(dE)}.json"))
    spec0, fr, _ = baseline(g, dE)
    fn = os.path.join(PARTS, f"descent_{g}_{dtag(dE)}.json")
    rec = load(fn) or dict(grid=g, dE=dE, K=K, frame=fr, evals={}, sweeps=[])
    ev = rec["evals"]

    def full(spec, pf):
        key = json.dumps([spec, pf])
        if key not in ev:
            t0 = time.time()
            c = cen_ft(build(M, g, dE, spec, fr, pfit=pf).circuit)
            ev[key] = dict(c, price=price(c, g), s=round(time.time() - t0, 1))
            dump(rec, fn)
        e = ev[key]
        return (round(e["price"], 3), e["T"], e["sum"])

    cur, pf = [list(x) for x in spec0], "best"
    start = full(cur, pf)
    log("descent", g, dE, "start", start)
    for sweep in range(3):
        changed = False
        for pf2 in ("best", "best_rot"):
            if full(cur, pf2) < full(cur, pf):
                pf, changed = pf2, True
        for j, tab in enumerate(cd["tables"]):
            cands = sorted(tab, key=lambda r: (r["tree_price"], r["obj"]))[:K]
            opts_j = [[list(r["order"]), r["fit"]] for r in cands]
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
            log("descent", g, dE, "sweep", sweep, "layer", j, best[0], "evals", len(ev))
        rec["sweeps"].append(dict(spec=[list(x) for x in cur], pfit=pf, v=full(cur, pf)))
        dump(rec, fn)
        if not changed:
            break
    rec.update(start_spec=spec0, start=start, spec=cur, pfit=pf, v=full(cur, pf), done=True)
    dump(rec, fn)
    log("descent", g, dE, start, "->", rec["v"], cur, pf)


# ============================================================================ pair
def sec_pair():
    g, dE = opts["grid"], dE_of(opts["dE"])
    MW.set_omp_engine("fft")
    M = modes_of(g)
    spec0, fr, rec0 = baseline(g, dE)
    ds = load(os.path.join(PARTS, f"descent_{g}_{dtag(dE)}.json"))
    fn = os.path.join(PARTS, f"pair_{g}_{dtag(dE)}.json")
    out = load(fn) or {}
    sym = bool(base_opts(g).get("sym"))
    ladder = [("baseline", spec0, "best", dict(s_ft=False))]
    if sym:
        ladder += [("negate", spec0, "best", dict(s_ft=False, neg=True)),
                   ("negate+lookup", spec0, "best", dict(s_ft=True))]
    if ds and ds.get("done"):
        ladder.append(("C5k", ds["spec"], ds["pfit"], dict(s_ft=True)))
    for name, spec, pf, o in ladder:
        if name in out:
            continue
        t0 = time.time()
        if o.get("neg"):
            bo = dict(base_opts(g), fit=pf, adder="ours_ft", ft_opt="mbu", ft_negate=True)
            PT = MW.pair_term_mux2(M, P, T_PAIR, dE_tol=dE, tree_spec=ts(spec), z1_frame=fr or None, **bo)
        else:
            PT = build(M, g, dE, spec, fr, pfit=pf, s_ft=o["s_ft"])
        c = cen_ft(PT.circuit)
        r = dict(c, price=price(c, g), spec=spec, pfit=pf, frame=fr, qutrits=PT.layout.k,
                 pieces={k: cen_ft(v) for k, v in PT.pieces.items()})
        if rec0 is not None and name == "baseline":
            r["matches_record"] = all(c[k] == rec0[k] for k in ("sum", "T", "single", "general", "nondiag"))
        if name != "baseline" or rec0 is None:
            v = PTm.verify_pair_term(PT, M, P, T_PAIR, dE_tol=dE)
            assert v["max_err"] < 1e-11 and v["max_leak"] < 1e-24, (g, dE, name, v)
            r.update(max_err=float(v["max_err"]), max_leak=float(v["max_leak"]), n_cols=9 * len(M) ** 2)
        PTn = build(M, g, dE, spec, fr, ft=False, pfit=pf)   # NT census of the same spec
        r["nt"] = cen(PTn.circuit)
        r["s"] = round(time.time() - t0, 1)
        out[name] = r
        dump(out, fn)
        log("pair", g, dE, name, {k: r[k] for k in ("sum", "T", "single", "general", "nondiag", "zeta9")},
            "price", round(r["price"]), "err", r.get("max_err", "-"), "NT", r["nt"]["sum"], f"{r['s']:.0f}s")


# ============================================================================ phi
def sec_phi():
    """Phi fitted in S's canonical frame (flags as extra variables) vs the
    original frame (as built), NT SUM of the walk (rank and OMP 'best' fits)."""
    from qnu import stateprep as SP
    g, dE = opts["grid"], dE_of(opts.get("dE", "0.3"))
    MW.set_omp_engine("fft")
    M = modes_of(g)
    spec, fr, _ = baseline(g, dE)
    cap = {}
    orig = MW.fit_phase

    def fp(groups, layout, **kw):
        cap["groups"], cap["layout"] = groups, layout
        return orig(groups, layout, **kw)
    MW.fit_phase = fp
    o = base_opts(g)
    PT = MW.pair_term_mux2(M, P, T_PAIR, dE_tol=dE, tree_spec=ts(spec), z1_frame=fr or None, **o)
    MW.fit_phase = orig
    L = PT.layout
    n = grid.n_trits_needed(M)
    nZ = PTm.wrapped_z_trits(M) if o.get("z_label") == "wrapped" else None
    zc = PTm.zcode_fn("ours", n, nZ=nZ)
    axes = o["sym"]
    pts, vals, grp = MW.phase_targets(cap["groups"])
    vals = np.angle(np.exp(1j * np.array(vals)))
    # original frame: the leaves of every term (terms carry the original Z)
    zp, z1p = [], []
    for terms, _ in cap["groups"]:
        for t in terms:
            for c in t.codes:
                zp.append(t.Z)
                z1p.append(tuple(c))
    m0 = len(L.Z) + len(L.z1)

    def walk_cost(points, values, groups, m):
        best = None
        cands = [SP.fit_sparse_fourier(points, values, m, groups=groups)]
        for w in range(1, min(m, 6) + 1):
            try:
                cands.append(MW.fit_fourier_omp(points, values, m, groups=groups, max_weight=w))
            except RuntimeError:
                pass
        for th, sup in cands:
            C = SP.diagonal_walk(th, list(range(m)), m)
            s = TW.census(C)["sum"]
            best = s if best is None else min(best, s)
        return best
    orig_cost = walk_cost(pts, vals, grp, m0)
    # canonical frame: Z -> canon Z, z1_a trits negated where Z_a < 0, flag f_a
    nz1c = len(L.z1) // 2
    cpts = []
    for Z, z1 in zip(zp, z1p):
        Zc, z1c, fl_ = list(Z), list(z1), []
        for ax in axes:
            a = {"x": 0, "y": 1}[ax]
            neg = Z[a] < 0
            fl_.append(int(neg))
            if neg:
                Zc[a] = -Zc[a]
                for i in range(a * nz1c, (a + 1) * nz1c):
                    z1c[i] = (-z1c[i]) % 3
        cpts.append(tuple(zc(tuple(Zc))) + tuple(z1c) + tuple(fl_))
    assert len(set(cpts)) == len(cpts), "canonical points collide"
    can_cost = walk_cost(cpts, vals, grp, m0 + len(axes))
    pcs = {k: cen(v)["sum"] for k, v in PT.pieces.items()}
    rec = dict(grid=g, dE=dE, n_points=len(pts), phi_walk_original=orig_cost,
               phi_walk_canonical=can_cost, pieces_nt=pcs)
    # S's lookup alone (NT)
    blocks = SP.Wt.z_blocks(M)
    look = []
    for ax in axes:
        comp = {"x": 0, "y": 1}[ax]
        Zw = L.Zx if comp == 0 else L.Zy
        off = 0 if comp == 0 else len(L.Zx)
        codes = {tuple(zc(b.Z))[off:off + len(Zw)]: int(b.Z[comp] < 0) for b in blocks}
        vary = [i for i in range(len(Zw)) if len({c[i] for c in codes}) > 1]
        tab = {tuple(c[i] for i in vary): v for c, v in codes.items()}
        look.append(cen(MW.shift_lookup([Zw[i] for i in vary], tab, L.add_anc[0], L.k))["sum"])
    rec["S_lookup_sum_per_side"] = look
    dump(rec, os.path.join(PARTS, f"phi_{g}_{dtag(dE)}.json"))
    log("phi", rec)


# ============================================================================ step
LO = {3: [(1, -1), (1, 1), (2, 0)], 4: [(1, -1), (1, 0), (1, 1), (3, 0)]}


def final_ft(g, dE):
    pr = load(os.path.join(PARTS, f"pair_{g}_{dtag(dE)}.json"))
    name = min(pr, key=lambda k: pr[k]["price"])
    return name, pr[name]


def sec_step():
    g = opts["grid"]
    MW.set_omp_engine("fft")
    M = modes_of(g)
    dE = dE_of(opts.get("dE", "0.3"))
    for N in [int(x) for x in opts.get("N", "3,4").split(",")]:
        fn = os.path.join(PARTS, f"step_{g}_N{N}_{dtag(dE)}.json")
        out = load(fn) or {}
        for name in ("baseline", "final"):
            if name in out:
                continue
            if name == "baseline":
                spec, fr, _ = baseline(g, dE)
                po = dict(base_opts(g), tree_spec=ts(spec), z1_frame=fr or None, ft_opt="mbu")
                var = "baseline"
            else:
                var, r = final_ft(g, dE)
                po = dict(base_opts(g), tree_spec=ts(r["spec"]), z1_frame=r["frame"] or None,
                          ft_opt="mbu", fit=r["pfit"])
                if var != "baseline":
                    po.update(ft_negate=True)
                    if var != "negate":
                        po.update(ft_lookup=True)
            t0 = time.time()
            asm = AB.build_assembly_b(M, P, N, DT_STEP, dE, mode="ft", pair_design="mux2", pair_opts=po)
            c = AB.census_per_step(asm)
            c2 = AB.census_per_step(asm, branch=2)
            assert c2["per_step"]["T"] == c["per_step"]["T"]
            rec = dict(variant=var, per_step={k: c["per_step"][k] for k in KEYS}, qutrits=asm.k,
                       pairs_per_step=asm.info["pairs_per_step"])
            rec["price"] = price(rec["per_step"], g)
            if name == "final" and g == "z3-flux" and N == 3:
                zi = {z: i for i, z in enumerate(M)}
                orb = tuple(sorted(zi[z] for z in LO[N]))
                orb2 = tuple(sorted(orb[:-1] + (len(M) + orb[-1],)))
                psi0 = np.stack([AY.slater_state(o, 3 * len(M)) for o in (orb, orb2)], 1)
                ns = 3
                rr = AB.run_compiled(asm, ns, rows0=AB.sorted_rows_b(asm, [orb, orb2]))
                cl = AB.classical_states(asm, psi0, ns)
                rec["compiled_vs_classical"] = max(float(np.abs(rr["states"][j] - cl[j]).max())
                                                   for j in range(ns + 1))
                rec["piece_leak"] = float(rr["piece_leak"])
                assert rec["compiled_vs_classical"] < 1e-11 and rr["piece_leak"] < 1e-24, rec
            rec["s"] = round(time.time() - t0, 1)
            out[name] = rec
            dump(out, fn)
            log("step", g, N, name, var, {k: rec["per_step"][k] for k in ("sum", "T", "single",
                                                                         "general", "nondiag")},
                "err", rec.get("compiled_vs_classical", "-"), f"{rec['s']:.0f}s")


# ============================================================================ totals
def sec_totals():
    """L3cd rows (Kmax, compiled census, CD meas / unit, CR meas) re-priced with
    the per-pair-term FT change of the final variant at dE_tol = 0.3."""
    rows = []
    for g in GRIDS:
        pr = load(os.path.join(PARTS, f"pair_{g}_0.3.json"))
        if not pr:
            continue
        name, fin = final_ft(g, 0.3)
        b = pr["baseline"]
        d = {k: fin[k] - b[k] for k in ("T", "single", "general", "nondiag", "zeta9")}
        for r in L3J["rows"]:
            if r["case"] != L3CASE[g] or r["eps"] != 1e-3:
                continue
            r = pre_c5k(r)
            N = r["N"]
            npair = 2 * (N * (N - 1) // 2) - N // 2
            ft0 = dict(T=r["T_exact"], single=r["single"], general=r["general"],
                       nondiag=r["nondiag"], zeta9=r["zeta9"])
            ft1 = {k: ft0[k] + npair * d[k] for k in ft0}
            prepT = r["Teq_CD_meas_Kmax"] - r["n_steps_Kmax"] * L3CD.price(
                ft0, r["n_steps_Kmax"], 0, 1e-3, "CD", "meas", L3J["census_corr"][r["case"]])["step"]
            row = dict(case=r["case"], N=N, eps=1e-3, n_steps=r["n_steps_Kmax"], pairs_per_step=npair,
                       variant=name, delta_pair=d)
            for m, gd in (("CD", "meas"), ("CD", "unit"), ("CR", "meas")):
                p0 = L3CD.price(ft0, r["n_steps_Kmax"], prepT, 1e-3, m, gd, L3J["census_corr"][r["case"]])
                p1 = L3CD.price(ft1, r["n_steps_Kmax"], prepT, 1e-3, m, gd, L3J["census_corr"][r["case"]])
                row[f"{m}_{gd}"] = dict(before=p0["total"], after=p1["total"],
                                        ratio=p1["total"] / p0["total"],
                                        step_before=p0["step"], step_after=p1["step"])
            assert abs(row["CD_meas"]["before"] / r["Teq_CD_meas_Kmax"] - 1) < 1e-9, (row, r["Teq_CD_meas_Kmax"])
            rows.append(row)
            if N in (3, 4, 8, 16):
                log("totals", r["case"], N, name, f"{row['CD_meas']['before']:.3e} -> "
                    f"{row['CD_meas']['after']:.3e} ({row['CD_meas']['ratio']:.3f})")
    dump(dict(rows=rows), os.path.join(PARTS, "totals.json"))


# ============================================================================ merge
def sec_merge():
    parts = {os.path.basename(f)[:-5]: json.load(open(f))
             for f in sorted(glob.glob(os.path.join(PARTS, "*.json")))}
    slim = {}
    for k, v in parts.items():
        if k.startswith("cands_"):
            v = {kk: vv for kk, vv in v.items() if kk != "tables"}
        if k.startswith("pair_"):   # FT price by piece group (for the figure)
            g = k.split("_")[1]
            for r in v.values():
                acc = {}
                for name, c in r["pieces"].items():
                    gr = ("trees" if name.startswith("T") else "Phi" if name.startswith("Phi")
                          else "S" if name.startswith("S") else "other")
                    a = acc.setdefault(gr, {kk: 0 for kk in ("T", "single", "general", "nondiag", "zeta9")})
                    for kk in a:
                        a[kk] += c[kk]
                r["groups"] = {gr: dict(a, share=price(a, g)) for gr, a in acc.items()}
                for gr in ("trees", "Phi", "S", "other"):
                    r["groups"].setdefault(gr, dict(share=0.0))
        if k.startswith("descent_"):
            v = {kk: vv for kk, vv in v.items() if kk != "evals"} | {"n_evals": len(v["evals"])}
        slim[k] = v
    dump(slim, OUT)
    log("merge", len(slim), "parts")


SECTIONS = {"fft": sec_fft, "cands": sec_cands, "descent": sec_descent, "pair": sec_pair,
            "phi": sec_phi, "step": sec_step, "totals": sec_totals, "merge": sec_merge}
for a in args:
    SECTIONS[a]()
log("done", args)
