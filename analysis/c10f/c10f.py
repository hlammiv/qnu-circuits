"""C10f: is z_max = 4 worth it?  Cost of the (A) and (B) Trotter steps against
the truncation error, on the 2D flux and full grids, z_max = 2..5.

    python3 analysis/c10f/c10f.py <section> [<section> ...] [--grids=z4-flux,z4-full]
                                  [--dE=0.3,0.0,1.0] [--case=<key>] [--seeds=3] [--best]
                                  [--modes=nt,ft] [--max_gb=30]

Run from the qnu-circuits root.  Results are merged into analysis/c10f/c10f.json
(under a file lock, so sections can run in parallel processes).

Sections
  pair     (B) pair term (qnu.muxw.pair_term_mux2) per grid and dE_tol:
           'nt'   adder 'ours', sym 'y' (flux) / 'xy' (full), rank fits;
           'ft'   adder 'ours_ft', ft_opt 'mbu' (L1c2), same options, census on
                  the executed branch (both branches checked equal in T);
           'nt best' fit='best', order='search' (the C5w setting; by default
                  only on M <= 12; --best runs only this variant, e.g. on
                  20 / 28 modes: 8 / 27 min per pair term).
           Pool ancillas: 4 for n = 2, 6 for n = 3 (z_max = 5).
           Every circuit is checked against U_pair_rank1 on all physical
           columns (M <= 12) or on 300 random columns (exact incl. global
           phase, leak 0).  Plus the kinetic 'walk' diagonal on one register.
  stepb    assembled (B) step (qnu.assembly_b, order 2, layers-cyclic,
           dt = 0.1), N = 3, dE_tol = 0.3, NT and FT (mbu + walk kinetic), on the
           grids given: per-step census vs the formula 5 x pair + 3 x kinetic,
           and the compiled circuit vs PairwiseProduct (3 steps).
  wsearch  C6c-style search (qnu.twirl_opt.search_W) for the (A) basis change
           W on grids without a C6c preset; --seeds random seeds (noise 0.1,
           0.3) + the deterministic greedy, both column orders.
  twirl    (A) collective step per grid: exhaustive lattice index, twirl L,
           W (searched > C6c preset > build_W_opt default), per-register point
           cost, point cost at N = 2, 3, 4 and the fit a N + b C(N,2); checks:
           W columns (inside build_W_opt), one point vs the exact group
           exponentials at N = 2 on sampled inputs (NT and FT).
  stepa    assembled (A) order-2 step at N = 3 (kg ordering, walk kinetic,
           census after merge_1q as in C6c) on the grids given.
  ref3d    one 3D N = 3 reference evolution left open by C10 (--case=key, e.g.
           N3-mu0.3-3D-full-z4), same observable and setup as c10.dynamics.
  combine  error vs gates per Trotter step (reads analysis/c10/c10.json).
"""
import fcntl
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from qnu import grid, hamiltonians as HM, muxw as MW, pairterm as PTm  # noqa: E402
from qnu import twirl as TW, twirl_opt as TO, assembly as AY, assembly_b as AB  # noqa: E402
from qnu import kinetic as KN, ftmbu as FM  # noqa: E402

OUT = os.path.join(HERE, "c10f.json")
LOCK = os.path.abspath(__file__)        # flock on this script: no extra lock file
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
T_PAIR = 0.37
DT = 0.1
GRIDS = {f"z{z}-{'flux' if fl else 'full'}": (z, fl) for z in (2, 3, 4, 5) for fl in (True, False)}
KEYS = ("sum", "depth2", "T", "t_depth", "single", "general", "nondiag", "zeta9", "rot", "units_ii")

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "") for a in sys.argv[1:]
            if a.startswith("--"))


def log(*a):
    print(*a, flush=True)


def load():
    if os.path.exists(OUT):
        with open(OUT) as fh:
            return json.load(fh)
    return {}


def put(section, key, val):
    """Merge res[section][key] = val into c10f.json under an exclusive lock."""
    with open(LOCK) as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        res = load()
        res.setdefault(section, {})[key] = val
        tmp = OUT + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(res, fh, indent=1, sort_keys=True, default=float)
        os.replace(tmp, OUT)


def cen(C, merge=True):
    c = TW.census(TW.merge_1q(C) if merge else C)
    out = {k: int(c[k]) for k in KEYS}
    out["nrot"] = out["single"] + out["general"] + out["nondiag"]   # synthesized rotations
    return out


def sel_grids(default):
    g = opts.get("grids")
    return g.split(",") if g else list(default)


def n_pool_of(n):
    """Pool ancillas: 4 (the C5w default) for n = 2; the flavor stage needs 2n
    for n = 3 (z_max = 5)."""
    return max(4, 2 * n)


def sym_of(flux):
    return "y" if flux else "xy"


# ----------------------------------------------------------------------------- (B)
def pair_section():
    windows = [float(x) for x in opts.get("dE", "0.3,0.0,1.0").split(",")]
    for g in sel_grids(GRIDS):
        z, fl = GRIDS[g]
        M = grid.modes(z, fl)
        n = grid.n_trits_needed(M)
        # kinetic walk diagonal on one register
        t0 = time.time()
        D = KN.kinetic_diag(M, P, DT, n, design="walk", k=1 + 2 * n)
        put("kinetic", g, dict(cen(D, merge=False), s=round(time.time() - t0, 1)))
        variants = [("nt", dict(fit="rank")), ("ft", dict(fit="rank", adder="ours_ft",
                                                          ft_opt="mbu"))]
        if len(M) <= 12 or "best" in opts:
            variants.append(("nt best", dict(fit="best", order="search")))
        if "best" in opts:                  # --best: only the fit='best' variant
            variants = variants[-1:]
        ncol = 9 * len(M) ** 2
        cols = None if len(M) <= 12 else np.sort(
            np.random.default_rng(0).choice(ncol, size=300, replace=False))
        for dE in windows:
            for name, kw in variants:
                t0 = time.time()
                PT = MW.pair_term_mux2(M, P, T_PAIR, dE_tol=dE, sym=sym_of(fl),
                                       n_pool=n_pool_of(n), **kw)
                tb = time.time() - t0
                r = PTm.verify_pair_term(PT, M, P, T_PAIR, dE_tol=dE, cols=cols)
                assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24, (g, dE, name, r)
                if kw.get("ft_opt") == "mbu":
                    c = cen(FM.realize(PT.circuit, 1))
                    c2 = cen(FM.realize(PT.circuit, 2))
                    assert c["T"] == c2["T"], (c, c2)
                else:
                    c = cen(PT.circuit)
                rec = dict(c, max_err=float(r["max_err"]), max_leak=float(r["max_leak"]),
                           n_cols=ncol if cols is None else len(cols), M=len(M),
                           n_terms=len(PT.pieces) if hasattr(PT, "pieces") else None,
                           build_s=round(tb, 1), s=round(time.time() - t0, 1))
                put("pair", f"{g}/{dE}/{name}", rec)
                log("pair", g, dE, name, {k: c[k] for k in ("sum", "T", "rot", "units_ii")},
                    f"err {r['max_err']:.1e}", f"{time.time() - t0:.0f}s")


def stepb_section():
    dE = float(opts.get("dE", "0.3"))
    N = 3
    for g in sel_grids(["z3-flux", "z4-flux"]):
        z, fl = GRIDS[g]
        M = [tuple(m) for m in grid.modes(z, fl)]
        zi = {m: i for i, m in enumerate(M)}
        lo3 = sorted([zi[(1, -1)], zi[(1, 1)], zi[(2, 0)]])
        orbs = [tuple(lo3), (lo3[0], lo3[1], len(M) + lo3[2])]
        for name, mode, po in (("nt", "nt", dict(fit="rank", sym=sym_of(fl))),
                               ("ft", "ft", dict(fit="rank", sym=sym_of(fl), ft_opt="mbu"))):
            t0 = time.time()
            asm = AB.build_assembly_b(M, P, N, DT, dE, mode=mode, pair_design="mux2",
                                      n_pool=n_pool_of(grid.n_trits_needed(M)),
                                      pair_opts=po, kinetic_design="walk")
            c = AB.census_per_step(asm)
            rec = {"per_step": {k: int(c["per_step"][k]) for k in KEYS}, "qutrits": asm.k}
            rows0 = AB.sorted_rows_b(asm, orbs)
            psi0 = np.stack([AY.slater_state(o, 3 * len(M)) for o in orbs], 1)
            r = AB.run_compiled(asm, 3, rows0=rows0)
            cl = AB.classical_states(asm, psi0, 3)
            rec["compiled_vs_classical"] = max(float(np.abs(r["states"][j] - cl[j]).max())
                                               for j in range(4))
            rec["piece_leak"] = float(r["piece_leak"])
            assert rec["compiled_vs_classical"] < 1e-11 and r["piece_leak"] < 1e-24, rec
            rec["s"] = round(time.time() - t0, 1)
            put("stepb", f"{g}/{dE}/{name}", rec)
            log("stepb", g, dE, name, rec)


# ----------------------------------------------------------------------------- (A)
def _W_for(tw, g, mode):
    res = load()
    s = res.get("wsearch", {}).get(f"{g}/{mode}")
    if s is not None:
        kw = dict(c1=tuple(s["c1"]), c2=tuple(s["c2"]), col_order=list(s["col_order"]))
        seed = s["seed"]
        return TO.build_W_opt(tw, mode, seed=seed, noise=0.0 if seed is None else s["noise"],
                              **kw), "search"
    src = "preset" if (tw.M, mode) in TO.PRESETS else "default"
    return TO.preset_W(tw, mode), src


def wsearch_section():
    ns = int(opts.get("seeds", "3"))
    for g in sel_grids(["z2-flux", "z2-full", "z4-flux", "z4-full"]):
        z, fl = GRIDS[g]
        tw = TW.build_twirl(grid.modes(z, fl))
        for mode in opts.get("modes", "nt,ft").split(","):
            t0 = time.time()
            seeds = [None] + list(range(ns))
            Wd, tab = TO.search_W(tw, mode, seeds=seeds, noise=(0.1, 0.3),
                                  col_orders=((0, 1), (1, 0)))
            b = tab[0]
            c = TO.register_cost(tw, Wd, mode)
            put("wsearch", f"{g}/{mode}", dict(score=b[0], c1=list(b[1]), c2=list(b[2]),
                                               seed=b[3], noise=b[4], col_order=list(b[5]),
                                               n_built=len(tab), seeds=ns,
                                               point={k: int(c["point"][k]) for k in
                                                      ("sum", "T", "units_ii")},
                                               s=round(time.time() - t0, 1)))
            log("wsearch", g, mode, b, f"{time.time() - t0:.0f}s")


def twirl_section():
    for g in sel_grids(GRIDS):
        z, fl = GRIDS[g]
        M = grid.modes(z, fl)
        t0 = time.time()
        idx, lat = TW.min_lattice_index(M)
        tw = TW.build_twirl(M)
        rec = dict(M=len(M), n_nonnull=int(tw.n_labels), min_index=int(idx), L=int(tw.L),
                   n_lattices=len(lat), a=[int(x) for x in tw.a])
        for mode in ("nt", "ft"):
            Wd, src = _W_for(tw, g, mode)
            rc = TO.register_cost(tw, Wd, mode)
            pts = {}
            for N in (2, 3, 4):
                C, _, _ = TO.point_circuit_opt(tw, P, DT, N, mode, Wd=Wd)
                pts[N] = cen(C)
            fit = {}
            for key in ("sum", "T", "units_ii", "nrot"):
                b = (pts[3][key] - 1.5 * pts[2][key]) / 1.5
                a = (pts[2][key] - b) / 2
                fit[key] = dict(a=a, b=b, N4_ok=bool(abs(4 * a + 6 * b - pts[4][key]) < 1e-9))
            n_in = 200 if len(M) <= 35 else 60
            v = TO.verify_point_opt(tw, P, 0.9, 2, mode, Wd=Wd, n_inputs=n_in, seed=1)
            assert v["max_err"] < 1e-10 and v["max_leak"] < 1e-20, (g, mode, v)
            rec[mode] = dict(W_source=src, W_col_err=float(Wd.info["col_err"]),
                             W_steps=len(Wd.steps), n_anc=int(Wd.n_anc),
                             register_point={k: int(rc["point"][k]) for k in
                                             ("sum", "T", "units_ii")},
                             W={k: int(rc["W"][k]) for k in ("sum", "T")},
                             points={str(k): v_ for k, v_ in pts.items()}, fit=fit,
                             verify_N2=dict(max_err=float(v["max_err"]),
                                            max_leak=float(v["max_leak"]), n_inputs=n_in))
            log("twirl", g, mode, src, "L", tw.L, "point N3", pts[3]["sum"], pts[3]["T"],
                f"verify {v['max_err']:.1e}", f"{time.time() - t0:.0f}s")
        rec["s"] = round(time.time() - t0, 1)
        put("twirl", g, rec)


def stepa_section():
    N = 3
    for g in sel_grids(["z2-flux", "z2-full", "z3-flux", "z3-full", "z4-flux"]):
        z, fl = GRIDS[g]
        M = grid.modes(z, fl)
        tw = TW.build_twirl(M)
        n = grid.n_trits_needed(M)
        for mode in ("nt", "ft"):
            t0 = time.time()
            Wd, src = _W_for(tw, g, mode)
            L = TW.make_layout(N, n, max(Wd.n_anc, 2 * n - 1))
            bodies = AY.point_bodies(tw, P, DT, N, mode, 2, Wd, L, "kg")
            bodies = {k: TO.fuse_sums(v) for k, v in bodies.items()}
            C = AY._kin(tw, P, DT, L, "walk", KN.find_walk(tw.modes, n))
            for _ in range(tw.L - 1):
                C.extend(bodies["fwd"])
            C.extend(bodies["mid"])
            for _ in range(tw.L - 1):
                C.extend(bodies["bwd"])
            c = cen(C)
            put("stepa", f"{g}/{mode}", dict(c, qutrits=L.k, L=tw.L, W_source=src,
                                             s=round(time.time() - t0, 1)))
            log("stepa", g, mode, c, f"{time.time() - t0:.0f}s")


# ----------------------------------------------------------------------------- 3D refs
def ref3d_section():
    sys.path.insert(0, os.path.join(ROOT, "analysis", "c10"))
    import c10 as C10  # noqa: E402
    from scipy.sparse.linalg import expm_multiply
    from qnu import nbody, truncation as T
    key = opts["case"]                      # e.g. N3-mu0.3-3D-full-z4
    Ns, mus, _, fam, zs = key.split("-")
    N, mu, zmax, fl = int(Ns[1:]), mus[2:], int(zs[1:]), fam == "flux"
    Pm = C10.PARAMS[mu]
    ts = np.linspace(0, C10.TMAX[mu], C10.NT)
    ml = grid.modes(zmax, fl, d=3)
    init = C10.INIT[N]
    t0 = time.time()
    M = len(ml)
    idx = {zz: i for i, zz in enumerate(ml)}
    init = [(a, tuple(zz) + (0,)) for a, zz in init]
    orbs = sorted(a * M + idx[zz] for a, zz in init)
    Z = tuple(sum(zz[c] for _, zz in init) for c in range(3))
    H, S = nbody.sector_H(ml, Pm, N, Z, max_bytes=int(opts.get("max_gb", "30")) * 2**30)
    log("ref3d", key, "dim", S.dim, "nnz", H.nnz, f"{time.time() - t0:.0f}s")
    psi = np.zeros(S.dim, complex)
    psi[S.index(orbs)] = 1.0
    occ = S.occ.astype(np.int64)
    n_e_a = (occ == idx[init[0][1]]).sum(1)
    fwd = np.all(np.isin(occ % M, [idx[zz] for _, zz in init]), axis=1)
    psis = expm_multiply(-1j * H.tocsc(), psi, start=ts[0], stop=ts[-1], num=len(ts),
                         endpoint=True)
    p = np.abs(psis) ** 2
    obs, fw = p @ n_e_a, p @ fwd
    plan = T.register_plan(ml)
    rec = dict(N=N, mu=float(mu), family=f"3D-{fam}", zmax=zmax, M=M, dim=int(S.dim),
               nnz=int(H.nnz), t=ts.tolist(), obs=obs.tolist(), fwd=fw.tolist(),
               q_nu_bal=int(plan["q_nu"]["balanced"]), seconds=round(time.time() - t0, 1))
    put("ref3d", key, rec)
    log("ref3d", key, f"O(T)={obs[-1]:.4f}", rec["seconds"])


# ----------------------------------------------------------------------------- combine
def combine_section():
    res = load()
    c10 = json.load(open(os.path.join(ROOT, "analysis", "c10", "c10.json")))
    dyn = dict(c10["dynamics"])
    dyn.update(c10.get("dynamics3d", {}))
    dyn.update(res.get("ref3d", {}))
    out = {}
    # truncation error vs the family's largest grid
    for N in (2, 3):
        for mu in ("0.05", "0.3"):
            for fam in ("2D-flux", "2D-full", "3D-flux", "3D-full"):
                ks = sorted([k for k in dyn if k.startswith(f"N{N}-mu{mu}-{fam}-z")],
                            key=lambda k: int(k.rsplit("z", 1)[1]))
                if len(ks) < 2:
                    continue
                ref = np.array(dyn[ks[-1]]["obs"])
                errs = {}
                for k in ks[:-1]:
                    errs[k.rsplit("-", 1)[1]] = float(np.abs(np.array(dyn[k]["obs"]) - ref).max())
                out[f"N{N}-mu{mu}-{fam}"] = dict(ref=ks[-1].rsplit("-", 1)[1], err=errs,
                                                 ref_M=dyn[ks[-1]]["M"])
    # cost per order-2 step at N = 3
    # (B): 5 pair terms + 3 kinetic diagonals (checked against assembled steps in 'stepb')
    # (A): the assembled step ('stepa') where built, else 2 L x point(N = 3) (+ kinetic)
    def nrot(c):
        return c["single"] + c["general"] + c["nondiag"]
    cost = {}
    kin = res.get("kinetic", {})
    for g in GRIDS:
        row = {"M": len(grid.modes(*GRIDS[g]))}
        for dE in ("0.3", "0.0", "1.0"):
            pr = res.get("pair", {})
            nt, ft, best = (pr.get(f"{g}/{dE}/{v}") for v in ("nt", "ft", "nt best"))
            if nt is None or g not in kin:
                continue
            kc = kin[g]
            r = dict(pair_nt_sum=nt["sum"], nt_sum=5 * nt["sum"] + 3 * kc["sum"],
                     nt_depth2=5 * nt["depth2"] + 3 * kc["depth2"])
            if best:
                r.update(pair_nt_sum_best=best["sum"], nt_sum_best=5 * best["sum"] + 3 * kc["sum"])
            if ft:
                r.update(pair_ft_T=ft["T"], ft_T=5 * ft["T"] + 3 * kc["T"],
                         ft_sum=5 * ft["sum"] + 3 * kc["sum"],
                         ft_units=5 * ft["units_ii"] + 3 * kc["units_ii"],
                         ft_nrot=5 * nrot(ft) + 3 * nrot(kc))
            row[f"B{dE}"] = r
        tw = res.get("twirl", {}).get(g)
        if tw is not None:
            row["L"] = tw["L"]
            for mode in ("nt", "ft"):
                st = res.get("stepa", {}).get(f"{g}/{mode}")
                if st is not None:
                    row[f"A_{mode}"] = dict(sum=st["sum"], T=st["T"], units=st["units_ii"],
                                            nrot=nrot(st), depth2=st["depth2"], built=True)
                else:
                    f = tw[mode]["fit"]
                    pt = {k: f[k]["a"] * 3 + f[k]["b"] * 3 for k in ("sum", "T", "units_ii", "nrot")}
                    row[f"A_{mode}"] = dict(sum=2 * tw["L"] * pt["sum"], T=2 * tw["L"] * pt["T"],
                                            units=2 * tw["L"] * pt["units_ii"],
                                            nrot=2 * tw["L"] * pt["nrot"], built=False)
        cost[g] = row
    put("combine", "errors", out)
    put("combine", "cost_N3", cost)
    for k, v in out.items():
        log(k, v)
    for g, v in cost.items():
        log(g, v)


SECTIONS = dict(pair=pair_section, stepb=stepb_section, wsearch=wsearch_section,
                twirl=twirl_section, stepa=stepa_section, ref3d=ref3d_section,
                combine=combine_section)

if __name__ == "__main__":
    for s in args:
        t0 = time.time()
        SECTIONS[s]()
        log(f"[{s}] {time.time() - t0:.1f} s")
