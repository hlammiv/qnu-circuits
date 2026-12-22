"""C10i: the circuit builders on 3D grids (stateprep, pair term, twirl).

  python3 analysis/c10i/c10i.py <section> [--grid=g] [--N=3,4] [--mode=nt,ft] [--verify=0|1]

Run from the qnu-circuits root.  Each call writes analysis/c10i/parts/<section>_<key>.json;
``merge`` collects them into analysis/c10i/c10i.json and prints the tables.
Params(mu=0.3, dm21=0.3, dm31=1.0) as c10g / L2d.

Grids (3D first; 2D comparators of similar mode count):
  3d-z2-flux  10 modes (c10's first 3D target)        vs  2d-z3-flux  11 modes
  3d-z2-full  32 modes (twirl label / L only)          vs  2d-z3-full  28 modes

Sections
  twirl   non-null Z, the exhaustive 3D lattice search (min index, groups of
          Z^3/K; 3-power indices), the cyclic label, the G reconstruction and
          the antisymmetric-space H check (qnu.twirl, 3D additions).
  wsearch (A) basis change W: qnu.twirl_opt.search_W over every special-code
          pair differing in one trit x seeds (NT: SUM, FT: T + 2 units_ii of
          one point per register).  2D: the C6c preset (twirl_opt.preset_W).
  stepA   (A) assembled order-2 step (dt = 0.1, C6c W, fuse, walk kinetic),
          census per step (K(dt) + 2L - 1 points) for --N; --verify=1: N = 3,
          the compiled circuit (prep, frames, 2 steps) vs the classical
          collective product on Slater states, leak, antisymmetry.
  pairB   (B) pair term (qnu.muxw.pair_term_mux2, dE_tol = 0.3, sym, fit
          'best', flag 'support', junction, inactive 'auto', wrapped Z label;
          tree order None or 'search', the cheaper kept), NT and FT (adder
          'ours_ft', ft_opt 'mbu', ft_negate, ft_lookup, tree_classical),
          checked against U_pair_rank1 on all (3M)^2 physical columns.
  stepB   (B) assembled order-2 step (qnu.assembly_b, layers-cyclic, dt = 0.1,
          walk kinetic) with the pairB choices, census per step for --N;
          --verify=1: N = 3, compiled vs PairwiseProduct over 3 steps.
  ref     3D z2 flux, N = 3, mu = 0.3: c10's initial state (nu_e (1,0,0),
          nu_mu (1,1,0), nu_tau (1,-1,0)) and observable <n_{e, z_a}>; the
          gate-level (A) circuit (8 order-2 steps, dt = 0.125) vs the
          classical collective product, and the classical product (dt =
          0.125, 0.0625, 80 / 160 steps) vs c10's exact 3D N = 3 curve.
  merge   parts/*.json -> c10i.json and the tables.

FT T-eq per step: analysis/l3cd conventions (Clifford+D, measured gadgets,
model census, per-factor error delta = 1e-10, as l3cd's per-step comparisons):
T + 4 zeta9 + 2 (single + general) t_RZ + 3 nondiag t_refl,
t_RZ = 4.5 + 6.36 log3(1/delta), t_refl = 13.6 + 6.37 log3(1/delta).
"""
import glob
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
from qnu import twirl as TW, twirl_opt as TO, assembly as AY, assembly_b as AB  # noqa: E402
from qnu import ftmbu as FM, evolution as EV, qutrit_sim as qs  # noqa: E402

PARTS = os.path.join(HERE, "parts")
OUT = os.path.join(HERE, "c10i.json")
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
GRIDS = {"3d-z2-flux": (2, True, 3), "2d-z3-flux": (3, True, 2),
         "3d-z2-full": (2, False, 3), "2d-z3-full": (3, False, 2)}
PAIR_OF = {"3d-z2-flux": "2d-z3-flux", "3d-z2-full": "2d-z3-full"}
DE = 0.3
T_PAIR = (0.37, 2.1)
DT = 0.1
KEYS = ("sum", "depth2", "T", "t_depth", "single", "general", "nondiag", "zeta9", "rot", "fix",
        "units_ii")

# l3cd pricing (Clifford+D, measured gadgets); per-factor delta of l3cd's per-step comparison
RZ_MEAS, REFL_MEAS, D4_MEAS, DELTA = (4.5, 6.36), (13.6, 6.37), 4, 1e-10

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "") for a in sys.argv[1:]
            if a.startswith("--"))
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def dump(obj, name):
    os.makedirs(PARTS, exist_ok=True)
    fn = os.path.join(PARTS, name)
    with open(fn + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(fn + ".tmp", fn)


def part(name):
    fn = os.path.join(PARTS, name)
    return json.load(open(fn)) if os.path.exists(fn) else None


def modes_of(g):
    zmax, fl, d = GRIDS[g]
    return [tuple(int(c) for c in z) for z in grid.modes(zmax, fl, d=d)]


def teq(c):
    """FT T-equivalents of one census (l3cd, CD measured, model census, delta)."""
    l3 = math.log(1 / DELTA, 3)
    t_rz = RZ_MEAS[0] + RZ_MEAS[1] * l3
    t_ref = REFL_MEAS[0] + REFL_MEAS[1] * l3
    return float(c["T"] + D4_MEAS * c["zeta9"] + 2 * (c["single"] + c["general"]) * t_rz
                 + 3 * c["nondiag"] * t_ref)


def cen(C, merge=True):
    c = TW.census(TW.merge_1q(C) if merge else C)
    out = {k: int(c[k]) if float(c[k]).is_integer() else float(c[k]) for k in KEYS}
    out["nrot"] = out["single"] + out["general"] + out["nondiag"]
    return out


def ncen(c):
    out = {k: (int(c[k]) if float(c[k]).is_integer() else float(c[k])) for k in KEYS}
    out["nrot"] = out["single"] + out["general"] + out["nondiag"]
    return out


def sym_of(g):
    zmax, fl, d = GRIDS[g]
    if d == 2:
        return "y" if fl else "xy"
    return "yz" if fl else "xyz"


def twirl_of(g):
    M = modes_of(g)
    rec = (part("twirl.json") or {}).get(g)
    if rec is not None:
        return TW.build_twirl(M, a=rec["a"], L=rec["L"])
    return TW.build_twirl(M)


# ============================================================================ twirl
def sec_twirl():
    for g in opts.get("grid", "3d-z2-flux,2d-z3-flux,3d-z2-full").split(","):
        M = modes_of(g)
        d = GRIDS[g][2]
        t0 = time.time()
        _, labs = TW.nonnull_labels(M)
        rec = dict(M=len(M), d=d, n_nonnull=len(labs), n=grid.n_trits_needed(M))
        if d == 3:
            a, L = TW.find_label_3d(M)
        else:
            a, L = TW.find_label(M)
        rec.update(a=[int(x) for x in a], L=int(L), s_label=round(time.time() - t0, 1))
        log("twirl", g, "cyclic L", L, list(a))
        if d == 2:
            idx, res = TW.min_lattice_index(M)
            rec.update(min_index=idx, n_lattices=len(res))
        elif opts.get("lattice", "1") == "1" and len(labs) <= 60:
            idx, res = TW.min_lattice_index_3d(M)
            groups = sorted({TW.lattice_invariants(h) for h in res})
            rec.update(min_index=idx, n_lattices=len(res),
                       groups=[[int(x) for x in gg if x > 1] for gg in groups],
                       hnf_example=[list(map(int, r)) for r in res[0]])
            p3 = {}
            for k3 in (27, 81, 243):
                r3 = TW.lattices_3d(M, k3)
                if r3:
                    p3[str(k3)] = sorted([[int(x) for x in gg if x > 1] for gg in
                                          {TW.lattice_invariants(h) for h in r3}])
                    break
            rec["three_power"] = p3
            log("twirl", g, "min index", idx, rec["groups"], "3-power", p3)
        tw = TW.build_twirl(M, a=a, L=L)
        if 9 * len(M) ** 2 <= 4096:
            chk = TW.check_reconstruction(tw, P)
        else:
            G, Gr = TW.mom_G(M), TW.reconstruct_G(tw)
            chk = {"max_err_G": float(np.abs(Gr - G).max()), "max_G": float(np.abs(G).max())}
        rec.update(recon=chk, det=tw.det, weight=tw.weight, s=round(time.time() - t0, 1))
        log("twirl", g, rec)
        out = part("twirl.json") or {}   # re-read: other jobs may have added grids
        out[g] = rec
        dump(out, "twirl.json")


# ============================================================================ W search
def sec_wsearch():
    g = opts.get("grid", "3d-z2-flux")
    tw = twirl_of(g)
    out = part(f"wsearch_{g}.json") or {}
    for mode in opts.get("mode", "nt,ft").split(","):
        t0 = time.time()
        if GRIDS[g][2] == 2:
            Wd = TO.preset_W(tw, mode)
            best = dict(source="preset", c1=list(Wd.c1), c2=list(Wd.c2))
        else:
            seeds = [None] + list(range(int(opts.get("seeds", "4"))))
            Wd, table = TO.search_W(tw, mode, seeds=seeds, noise=[0.1, 0.3],
                                    procs=int(opts.get("procs", "1")))
            v, c1, c2, s, nz, co = table[0]
            metric = (lambda c: c["sum"]) if mode == "nt" else (lambda c: c["T"] + 2 * c["units_ii"])
            W0 = TO.build_W_opt(tw, mode)
            best = dict(source="search_W", c1=list(c1), c2=list(c2), seed=s, noise=nz,
                        col_order=list(co), n_tried=len(table), metric=v,
                        default_metric=metric(TO.register_cost(tw, W0, mode)["point"]))
        rc = TO.register_cost(tw, Wd, mode)
        best.update(point=ncen(rc["point"]), W=ncen(rc["W"]), flags=ncen(rc["flags"]),
                    W_steps=rc["W_steps"], n_anc=rc["n_anc"],
                    flag_ctrls=Wd.info.get("flag_ctrls"), s=round(time.time() - t0, 1))
        out[mode] = best
        dump(out, f"wsearch_{g}.json")
        log("wsearch", g, mode, best)


def W_of(g, tw, mode):
    if GRIDS[g][2] == 2:
        return TO.preset_W(tw, mode)
    b = (part(f"wsearch_{g}.json") or {}).get(mode)
    if b is None:
        raise RuntimeError(f"run wsearch --grid={g} first")
    s = b["seed"]
    return TO.build_W_opt(tw, mode, c1=b["c1"], c2=b["c2"], seed=s,
                          noise=0.0 if s is None else b["noise"], col_order=b["col_order"])


# ============================================================================ (A) step
def asm_A(g, tw, N, mode, order=2, dt=DT):
    """build_assembly for N = 2, 3; for N >= 4 the same parts without prep (the
    antisymmetrizer circuit of qnu.assembly exists for N = 2, 3 only)."""
    M = tw.modes
    Wd = W_of(g, tw, mode)
    if N <= 3:
        return AY.build_assembly(M, P, N, dt, order=order, mode=mode, tw=tw, Wd=Wd, fuse=True)
    from qnu import kinetic as KN, antisym as AS
    n = grid.n_trits_needed(M)
    d = GRIDS[g][2]
    L = TW.make_layout(N, n, max(Wd.n_anc, d * n - 1), d=d) if d == 3 else \
        TW.make_layout(N, n, max(Wd.n_anc, 2 * n - 1))
    walk = KN.find_walk(M, n)
    kin_full = AY._kin(tw, P, dt, L, "walk", walk)
    kin_half = AY._kin(tw, P, dt / 2, L, "walk", walk)
    bodies = AY.point_bodies(tw, P, dt, N, mode, order, Wd, L)
    bodies = {k_: TO.fuse_sums(B) for k_, B in bodies.items()}
    fin, fout = AY.frame_circuits(tw, P, L)
    return AY.Assembly(tw, P, N, mode, order, dt, L, Wd, AS.RegSpec(n, d), qs.Circuit(L.k),
                       fin, fout, kin_full, kin_half, bodies, "walk",
                       {"points_per_step": 2 * tw.L - 1, "fuse": True})


def sec_stepA():
    g = opts.get("grid", "3d-z2-flux")
    tw = twirl_of(g)
    M = tw.modes
    verify = opts.get("verify", "0") == "1"
    for N in [int(x) for x in opts.get("N", "3,4").split(",")]:
        out = part(f"stepA_{g}_N{N}.json") or {}
        for mode in opts.get("mode", "nt,ft").split(","):
            if mode in out and not (verify and N == 3 and "verify" not in out[mode]):
                continue
            t0 = time.time()
            asm = asm_A(g, tw, N, mode)
            cp = AY.census_parts(asm)
            rec = dict(per_step=ncen(cp["step"]), kinetic=ncen(cp["kinetic"]),
                       point_fwd=ncen(cp["point:fwd"]), L=tw.L, points=2 * tw.L - 1,
                       qutrits=asm.k, W_steps=len(asm.Wd.steps))
            rec["per_step"]["Teq"] = teq(rec["per_step"])
            if verify and N == 3:
                n_sp = 3 * len(M)
                orbs = [(1, 2, 3), (0, len(M) + 4, 2 * len(M) + 7)]
                res = AY.run_evolution(asm, 2, rows0=AY.sorted_rows(asm, orbs))
                psi0 = np.stack([AY.slater_state(o, n_sp) for o in orbs], 1)
                errs, leaks, anti = [], [], []
                for j in (1, 2):
                    ref = EV.trotter_evolve_collective(M, P, 3, psi0, DT * j, j, 2, twirl=tw)
                    o_ = res["states"][j]
                    errs.append(float(np.abs(o_ - ref).max()))
                    leaks.append(float(res["leak"][j].max()))
                    anti.append(float(np.abs(o_ - EV.apply_antisymmetrizer(o_, n_sp, 3)).max()))
                rec["verify"] = dict(max_err=max(errs), max_leak=max(leaks), max_antisym=max(anti),
                                     prep_leak=float(np.max(res["prep_leak"])), steps=2,
                                     orbitals=orbs)
                assert max(errs) < 1e-10 and max(leaks) < 1e-20, rec["verify"]
            rec["s"] = round(time.time() - t0, 1)
            out[mode] = rec
            dump(out, f"stepA_{g}_N{N}.json")
            log("stepA", g, N, mode, {k: rec["per_step"][k] for k in ("sum", "depth2", "T", "nrot", "Teq")},
                "qutrits", asm.k, rec.get("verify", ""), f"{rec['s']:.0f}s")


# ============================================================================ (B) pair term
def base_opts(g):
    o = dict(sym=sym_of(g), fit="best", flag="support", junction=True, inactive="auto",
             z_label="wrapped")
    if not GRIDS[g][1]:
        o.pop("z_label")
    return o


FT_OPTS = dict(adder="ours_ft", ft_opt="mbu", ft_negate=True, ft_lookup=True, tree_classical=True)


class _Cache(dict):
    """W_cache shared by the native and the Clifford+T adder (as c10g)."""
    @staticmethod
    def _k(key):
        key = list(key)
        if key[3] == "ours_ft":
            key[3] = "ours"
        return tuple(key)

    def __contains__(self, key):
        return dict.__contains__(self, self._k(key))

    def __getitem__(self, key):
        return dict.__getitem__(self, self._k(key))

    def __setitem__(self, key, v):
        dict.__setitem__(self, self._k(key), v)


CACHE = _Cache()


def cen_branches(C):
    c1, c2 = cen(FM.realize(C, 1)), cen(FM.realize(C, 2))
    assert c1["T"] == c2["T"] and c1["sum"] == c2["sum"], (c1, c2)
    return c1


def _engine(g):
    """FFT OMP engine on 2D grids (same circuits op for op, faster); dense on 3D
    grids, where the size-3^m FFT is slower than the dense fit."""
    MW.set_omp_engine("fft" if GRIDS[g][2] == 2 else "dense")


def sec_pairB():
    g = opts.get("grid", "3d-z2-flux")
    _engine(g)
    M = modes_of(g)
    out = part(f"pairB_{g}.json") or {}
    orders = opts.get("orders", "none,search").split(",")
    for mode in opts.get("mode", "nt,ft").split(","):
        for oname in orders:
            key = f"{mode}/{oname}"
            if key in out:
                continue
            t0 = time.time()
            po = dict(base_opts(g), order=None if oname == "none" else oname)
            if mode == "ft":
                po.update(FT_OPTS)
            PT = MW.pair_term_mux2(M, P, T_PAIR[0], dE_tol=DE, W_cache=CACHE, **po)
            c = cen_branches(PT.circuit) if mode == "ft" else cen(PT.circuit)
            rec = dict(c, qutrits=PT.layout.k, opts={k: v for k, v in po.items()},
                       n_terms=PT.info["n_terms"], n_layers=PT.info["n_groups"],
                       adder=cen(PT.pieces["adder"], merge=False)["sum"],
                       spec=[ti.extra.get("spec") for ti in PT.info["tree"]])
            rec["Teq"] = teq(c)
            errs, leaks = [], []
            for tt in (T_PAIR if mode == "nt" else T_PAIR[:1]):
                if tt != T_PAIR[0]:
                    PT = MW.pair_term_mux2(M, P, tt, dE_tol=DE, W_cache=CACHE, **po)
                r = PTm.verify_pair_term(PT, M, P, tt, dE_tol=DE)
                assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24, (g, key, r)
                errs.append(float(r["max_err"]))
                leaks.append(float(r["max_leak"]))
            rec.update(max_err=max(errs), max_leak=max(leaks), n_cols=9 * len(M) ** 2,
                       times=list(T_PAIR if mode == "nt" else T_PAIR[:1]),
                       s=round(time.time() - t0, 1))
            out[key] = rec
            dump(out, f"pairB_{g}.json")
            log("pairB", g, key, {k: rec[k] for k in ("sum", "depth2", "T", "nrot", "Teq", "qutrits")},
                f"err {rec['max_err']:.1e}", f"{rec['s']:.0f}s")


def best_pair(g, mode):
    pr = part(f"pairB_{g}.json") or {}
    c = [(k.split("/")[1], r) for k, r in pr.items() if k.startswith(mode + "/")]
    kf = (lambda r: (r["sum"], r["depth2"])) if mode == "nt" else (lambda r: (r["Teq"], r["sum"]))
    return min(c, key=lambda x: kf(x[1]))


def sec_stepB():
    g = opts.get("grid", "3d-z2-flux")
    _engine(g)
    M = modes_of(g)
    verify = opts.get("verify", "0") == "1"
    for N in [int(x) for x in opts.get("N", "3,4").split(",")]:
        out = part(f"stepB_{g}_N{N}.json") or {}
        for mode in opts.get("mode", "nt,ft").split(","):
            if mode in out and not (verify and N == 3 and "verify" not in out[mode]):
                continue
            t0 = time.time()
            oname, prec = best_pair(g, mode)
            po = dict(base_opts(g), order=None if oname == "none" else oname)
            if mode == "ft":
                po.update({k: v for k, v in FT_OPTS.items() if k != "adder"})
            asm = AB.build_assembly_b(M, P, N, DT, DE, mode=mode, W_cache=CACHE,
                                      pair_design="mux2", pair_opts=po)
            c = AB.census_per_step(asm)
            if mode == "ft":
                c2 = AB.census_per_step(asm, branch=2)
                assert c2["per_step"]["T"] == c["per_step"]["T"]
            rec = dict(order=oname, per_step=ncen(c["per_step"]), qutrits=asm.k,
                       ancillas=c["ancillas"], pairs_per_step=asm.info["pairs_per_step"])
            rec["per_step"]["Teq"] = teq(rec["per_step"])
            if verify and N == 3:
                zi = {z: i for i, z in enumerate(M)}
                lo = [(1, -1, 0), (1, 1, 0), (2, 0, 0)] if GRIDS[g][2] == 3 else \
                    [(1, -1), (1, 1), (2, 0)]
                orb = tuple(sorted(zi[z] for z in lo))
                orbs = [orb, tuple(sorted(orb[:-1] + (len(M) + orb[-1],)))]
                psi0 = np.stack([AY.slater_state(o, 3 * len(M)) for o in orbs], 1)
                ns = 3
                r = AB.run_compiled(asm, ns, rows0=AB.sorted_rows_b(asm, orbs))
                cl = AB.classical_states(asm, psi0, ns)
                rec["verify"] = dict(max_err=max(float(np.abs(r["states"][j] - cl[j]).max())
                                                 for j in range(ns + 1)),
                                     piece_leak=float(r["piece_leak"]), steps=ns,
                                     orbitals=[list(o) for o in orbs])
                assert rec["verify"]["max_err"] < 1e-11 and r["piece_leak"] < 1e-24, rec
            rec["s"] = round(time.time() - t0, 1)
            out[mode] = rec
            dump(out, f"stepB_{g}_N{N}.json")
            log("stepB", g, N, mode, oname, {k: rec["per_step"][k] for k in
                                             ("sum", "depth2", "T", "nrot", "Teq")},
                "qutrits", asm.k, rec.get("verify", ""), f"{rec['s']:.0f}s")


# ============================================================================ reference
def sec_ref():
    g = "3d-z2-flux"
    M = modes_of(g)
    tw = twirl_of(g)
    c10 = json.load(open(os.path.join(ROOT, "analysis", "c10", "c10.json")))
    R = c10["dynamics"]["N3-mu0.3-3D-flux-z2"]
    ts, obs_ref = np.array(R["t"]), np.array(R["obs"])
    zi = {z: i for i, z in enumerate(M)}
    init = [(0, (1, 0, 0)), (1, (1, 1, 0)), (2, (1, -1, 0))]
    orbs = tuple(sorted(a * len(M) + zi[z] for a, z in init))
    n_sp = 3 * len(M)
    psi0 = AY.slater_state(orbs, n_sp)
    oa = zi[(1, 0, 0)]                     # orbital (e, z_a)

    def nobs(psi):
        T = np.abs(psi.reshape((n_sp,) * 3 + psi.shape[1:])) ** 2
        return 3 * T[oa].sum(axis=(0, 1))

    out = {"t": ts.tolist(), "obs_exact": obs_ref.tolist(), "dim_sector": R["dim"]}
    for dt in (0.125, 0.0625):
        nst = int(round(ts[-1] / dt))
        stride = int(round(0.125 / dt))
        Os = [1.0]
        psi = psi0.copy()
        for j in range(1, nst + 1):
            psi = EV.trotter_evolve_collective(M, P, 3, psi, dt, 1, 2, twirl=tw)
            if j % stride == 0:
                Os.append(float(nobs(psi)))
        Os = np.array(Os)
        out[f"obs_trotter_dt{dt}"] = Os.tolist()
        out[f"max_dev_dt{dt}"] = float(np.abs(Os - obs_ref).max())
        log("ref dt", dt, "max |O_trotter - O_exact|", out[f"max_dev_dt{dt}"])
    # gate level: the assembled (A) NT circuit, 8 order-2 steps of 0.125 (t = 1)
    t0 = time.time()
    asm = asm_A(g, tw, 3, "nt", order=2, dt=0.125)
    ns = int(opts.get("steps", "8"))
    res = AY.run_evolution(asm, ns, rows0=AY.sorted_rows(asm, [orbs]))
    gate, dev = [], []
    psi = psi0[:, None].copy()
    for j in range(ns + 1):
        if j:
            psi = EV.trotter_evolve_collective(M, P, 3, psi, 0.125, 1, 2, twirl=tw)
        st = res["states"][j]
        dev.append(float(np.abs(st - psi).max()))
        gate.append(float(nobs(st)[0]))
    out["gate"] = dict(steps=ns, dt=0.125, obs=gate, max_err_vs_classical=max(dev),
                       max_leak=float(max(np.max(v) for v in res["leak"].values())),
                       obs_exact=obs_ref[:ns + 1].tolist(),
                       max_dev_vs_exact=float(np.abs(np.array(gate) - obs_ref[:ns + 1]).max()),
                       s=round(time.time() - t0, 1))
    assert max(dev) < 1e-10, out["gate"]
    log("ref gate", out["gate"])
    dump(out, "ref.json")


# ============================================================================ merge
def sec_merge():
    parts = {os.path.basename(f): json.load(open(f))
             for f in sorted(glob.glob(os.path.join(PARTS, "*.json")))}
    summ = {"twirl": parts.get("twirl.json"), "W": {}, "pair": {}, "stepA": {}, "stepB": {}}
    for g in GRIDS:
        if f"wsearch_{g}.json" in parts:
            summ["W"][g] = parts[f"wsearch_{g}.json"]
        if f"pairB_{g}.json" in parts:
            for mode in ("nt", "ft"):
                try:
                    o, r = best_pair(g, mode)
                except ValueError:
                    continue
                summ["pair"][f"{g}/{mode}"] = dict(order=o, **{k: r[k] for k in (
                    "sum", "depth2", "T", "nrot", "single", "general", "nondiag", "zeta9", "Teq",
                    "qutrits", "max_err", "max_leak", "n_cols")})
        for N in (3, 4):
            for sec in ("stepA", "stepB"):
                st = parts.get(f"{sec}_{g}_N{N}.json") or {}
                for mode, r in st.items():
                    summ[sec][f"{g}/N{N}/{mode}"] = dict(
                        qutrits=r["qutrits"], verify=r.get("verify"),
                        **{k: r["per_step"][k] for k in ("sum", "depth2", "T", "nrot", "Teq")},
                        **({"L": r["L"], "points": r["points"]} if sec == "stepA" else {}))
    summ["ref"] = parts.get("ref.json")
    with open(OUT, "w") as fh:
        json.dump({"summary": summ, "parts": parts}, fh, indent=1, default=float)
    tables(summ)


def tables(s):
    print("| grid | M | non-null Z | cyclic L | min index | groups |")
    print("|---|---|---|---|---|---|")
    for g, r in (s["twirl"] or {}).items():
        print(f"| {g} | {r['M']} | {r['n_nonnull']} | {r['L']} | {r.get('min_index', '-')} | "
              f"{r.get('groups', '-')} |")
    print()
    print("| step | grid | N | NT SUM | NT depth2 | FT T | FT rotations | FT T-eq | qutrits |")
    print("|---|---|---|---|---|---|---|---|---|")
    for sec in ("stepA", "stepB"):
        for g in GRIDS:
            for N in (3, 4):
                n, f = s[sec].get(f"{g}/N{N}/nt"), s[sec].get(f"{g}/N{N}/ft")
                if not n or not f:
                    continue
                print(f"| {sec} | {g} | {N} | {n['sum']:g} | {n['depth2']:g} | {f['T']:g} | "
                      f"{f['nrot']:g} | {f['Teq']:.3g} | {n['qutrits']} |")
    print()
    print("| pair term | grid | order | SUM / T | depth2 | rotations | T-eq | qutrits | err |")
    print("|---|---|---|---|---|---|---|---|---|")
    for k, r in s["pair"].items():
        print(f"| {k} | {r['order']} | {r['sum'] if k.endswith('nt') else r['T']} | {r['depth2']} | "
              f"{r['nrot']} | {r['Teq']:.3g} | {r['qutrits']} | {r['max_err']:.1e} |")


SECTIONS = {"twirl": sec_twirl, "wsearch": sec_wsearch, "stepA": sec_stepA, "pairB": sec_pairB,
            "stepB": sec_stepB, "ref": sec_ref, "merge": sec_merge}
for a in args:
    SECTIONS[a]()
log("done", args)
