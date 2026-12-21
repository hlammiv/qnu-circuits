"""C2e: the N kinetic diagonals merged into the boundary phases of the (B)
pair terms (qnu.kinmerge), plus the C2d walk for the kinetic layers that stay
standalone.

  python3 analysis/c2de/c2e.py boundary [--grids=...] [--dE=0.3]
  python3 analysis/c2de/c2e.py step --grid=z3-flux [--N=3,4] [--dE=0.3] [--verify=1]

Run from the qnu-circuits root; each call writes analysis/c2de/parts/*.json.
Params(mu=0.3, dm21=0.3, dm31=1.0); pair terms = the C10g production choice
(wrapped Z label, existing tree specs, analysis/c2de/c2e_common.py).

Sections
  boundary  one pair term (t = 0.1): Phi^dag and Phi alone, D alone (C2 walk,
            C2d walk), and the merged diagonal for spans 'all' / 'V4' /
            'params', with and without the free forms.  Each merged diagonal
            is checked: its phase on every physical (alpha1, Z, z1) equals
            Phi's + D's (global phase included).
  step      order-2 (B) step, layers-cyclic, dt = 0.1, NT and FT (MBU):
            per-step census (one relabeling cycle, c(2R) - c(R)) of
              base    the C10g step (C2 walk kinetic),
              c2d     standalone kinetic with the C2d walk (span V4),
              c2e     kinetic merged into the pair terms (span V4),
              c2e-p   as c2e with span 'params' (structure for these Params).
            --verify=1: every variant's circuit (frames included) for 1, 2, 3
            steps vs PairwiseProduct (qnu.assembly_b.classical_states) on two
            Slater states, exact gate-level compiled simulation, leak
            (--names=, --vnames=: variants to run / to verify).
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from qnu import grid, kinetic as KN, kinmerge as KM, assembly_b as AB, assembly as AY  # noqa: E402
from qnu import twirl as TW, ftmbu as FM  # noqa: E402
import c2e_common as CC  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "") for a in sys.argv[1:]
            if a.startswith("--"))
PARTS = os.path.join(HERE, "parts")
DT = 0.1
SEARCH = dict(iters=int(opts.get("iters", "8000")), reps=int(opts.get("reps", "3")))
KEYS = ("sum", "depth2", "T", "single", "general", "nondiag", "zeta9", "units_ii")
LO = {3: [(1, -1), (1, 1), (2, 0)], 4: [(1, -1), (1, 0), (1, 1), (3, 0)]}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def dump(obj, name):
    os.makedirs(PARTS, exist_ok=True)
    fn = os.path.join(PARTS, name)
    with open(fn + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(fn + ".tmp", fn)


def load(name):
    fn = os.path.join(PARTS, name)
    return json.load(open(fn)) if os.path.exists(fn) else {}


def cen(C, merge=True):
    c = TW.census(TW.merge_1q(C) if merge else C)
    out = {k: int(c[k]) for k in KEYS}
    out["rot"] = out["single"] + out["general"] + out["nondiag"]
    return out


def check_boundary(Cm, Cphi, L, M, n, tau):
    """max |phase(Cm) - phase(Cphi) - phi_kin| over physical (alpha, Z, z1)."""
    Zw, z1w = list(L.Z), list(L.z1)
    wires = [L.a1] + Zw + z1w
    pm = CC.diag_fn(Cm, wires)
    pp = CC.diag_fn(Cphi, Zw + z1w)
    ph = KN.kinetic_phases(M, CC.P, tau)
    from qnu import stateprep as SP, pairterm as PTm
    nZ = len(Zw)
    zc = PTm.zcode_fn("ours", n, nZ=PTm.wrapped_z_trits(M))
    err = 0.0
    for m1, z1 in enumerate(M):
        c1 = tuple(SP.z1_code(z1, n))
        for z2 in M:
            Zc = tuple(zc((z1[0] + z2[0], z1[1] + z2[1])))
            for a in range(3):
                d = pm[(a,) + Zc + c1] - pp[Zc + c1] - ph[a, m1]
                err = max(err, abs(np.angle(np.exp(1j * d))))
    return err


def sec_boundary():
    grids = opts.get("grids", "z3-flux,z4-flux,z3-full").split(",")
    dEs = [float(x) for x in opts.get("dE", "0.3").split(",")]
    for g in grids:
        M = CC.modes_of(g)
        n = grid.n_trits_needed(M)
        out = load(f"boundary_{g}.json")
        for dE in dEs:
            PT, var = CC.best_pair_term(g, dE, DT, mode="nt")
            L = PT.layout
            rec = {"variant": var}
            Dc = KN.diag_walk(M, CC.P, DT, n)
            rec["D_c2"] = cen(Dc, False)
            w4 = KN.search_walk(M, n, span="V4", **SEARCH)
            rec["D_c2d_V4"] = cen(KN.diag_walk(M, CC.P, DT, n, walk=w4), False)
            wp = KN.search_walk(M, n, span="params", params=CC.P, **SEARCH)
            rec["D_c2d_params"] = cen(KN.diag_walk(M, CC.P, DT, n, walk=wp), False)
            for side in ("Phi^dag", "Phi"):
                Cphi = PT.pieces[side]
                rec[side] = cen(Cphi, False)
                rec[side + "_free_forms"] = len(KM.free_forms(Cphi, L.Z, L.z1))
                for span in ("all", "V4", "params"):
                    for uf in (False, True):
                        Cm, inf = KM.merge_boundary(Cphi, L.a1, L.Z, L.z1, M, CC.P, DT, n,
                                                    span=span, search=SEARCH, use_free=uf)
                        err = check_boundary(Cm, Cphi, L, M, n, DT)
                        assert err < 1e-9, err
                        c = cen(Cm)
                        key = f"{side}/{span}/{'free' if uf else 'nofree'}"
                        rec[key] = dict(c, **inf, err=err)
                        sep = {k: rec[side][k] + rec["D_c2"][k] for k in ("sum", "rot", "units_ii")}
                        log(g, dE, key, "merged", {k: c[k] for k in ("sum", "rot", "units_ii")},
                            "separate (C2 walk)", sep, inf, f"err {err:.1e}")
            out[str(dE)] = rec
            dump(out, f"boundary_{g}.json")


def slater(M, N):
    zi = {z: i for i, z in enumerate(M)}
    orb = tuple(sorted(zi[z] for z in LO[N]))
    orb2 = tuple(sorted(orb[:-1] + (len(M) + orb[-1],)))
    return np.stack([AY.slater_state(o, 3 * len(M)) for o in (orb, orb2)], 1)


def sec_step():
    g = opts["grid"]
    M = CC.modes_of(g)
    Ns = [int(x) for x in opts.get("N", "3,4").split(",")]
    dEs = [float(x) for x in opts.get("dE", "0.3").split(",")]
    modes_ = opts.get("modes", "nt,ft").split(",")
    verify = opts.get("verify", "0") == "1"
    names = opts.get("names", "base,c2d,c2e,c2e-p").split(",")
    vnames = set(opts.get("vnames", "base,c2d,c2e,c2e-p").split(","))
    for N in Ns:
        for dE in dEs:
            out = load(f"step_{g}_N{N}_{dE}.json")
            for mode in modes_:
                var, po = CC.pair_opts(g, dE, mode)
                psi0 = slater(M, N) if verify else None
                cl = None
                for name in names:
                    key = f"{mode}/{name}"
                    ver = verify and name in vnames
                    if key in out and (not ver or "err" in out[key]):
                        continue
                    t0 = time.time()
                    ko = dict(span="V4", **SEARCH) if name == "c2d" else None
                    asm = AB.build_assembly_b(M, CC.P, N, DT, dE, mode=mode, pair_design="mux2",
                                              pair_opts=po, kinetic_opts=ko)
                    if name.startswith("c2e"):
                        mb = KM.build_merged_b(asm, span="V4" if name == "c2e" else "params",
                                               search=SEARCH)
                        c = KM.census_merged(mb)
                        ev = mb.events(2 * len(asm.orders))
                        rec = {"standalone_K": sum(1 for e in ev if e[0] == "K"),
                               "merged_K": sum((e[4] is not None) + (e[5] is not None)
                                               for e in ev if e[0] == "P"),
                               "boundary_info": {f"{k[0]}|{k[1]}|{k[2]}": v
                                                 for k, v in mb.info.items()}}
                    else:
                        c = AB.census_per_step(asm)
                        rec = {}
                    if mode == "ft":   # the executed branch (MBU) must not matter for T
                        c2 = KM.census_merged(mb, branch=2) if name.startswith("c2e") else \
                            AB.census_per_step(asm, branch=2)
                        assert c2["per_step"]["T"] == c["per_step"]["T"]
                    rec.update(variant=var, per_step={k: c["per_step"][k] for k in KEYS})
                    rec["per_step"]["rot"] = sum(rec["per_step"][k] for k in
                                                 ("single", "general", "nondiag"))
                    if ver:
                        if cl is None:
                            cl = AB.classical_states(asm, psi0, 3)
                        errs, leak = [], 0.0
                        for ns in (1, 2, 3):
                            if name.startswith("c2e"):
                                st, lk = KM.run_merged(mb, ns, psi0)
                            else:
                                r = AB.run_compiled(asm, ns, psi0=psi0, record=[ns])
                                st, lk = r["states"][ns], r["piece_leak"]
                            errs.append(float(np.abs(st - cl[ns]).max()))
                            leak = max(leak, float(lk))
                        rec["err"], rec["piece_leak"] = max(errs), leak
                        assert rec["err"] < 1e-11 and leak < 1e-24, rec
                    rec["s"] = round(time.time() - t0, 1)
                    out[key] = rec
                    dump(out, f"step_{g}_N{N}_{dE}.json")
                    log(g, N, dE, key, {k: rec["per_step"][k] for k in ("sum", "T", "rot", "units_ii")},
                        f"err {rec.get('err', '-')}", f"{rec['s']:.0f}s")


if __name__ == "__main__":
    for a in args:
        {"boundary": sec_boundary, "step": sec_step}[a]()
    log("done", args)
