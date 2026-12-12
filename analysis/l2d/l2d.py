"""L2d: treatment (B) on the C10f production grids: the 2D flux grid
z_max = 4 (20 modes, standard) and the 2D full grid z_max = 3 (28 modes,
isotropic control).  Best (B) pair term and assembled order-2 step (NT and FT),
verified and costed, and the classical physics validation (Trotter error,
window error, CSY one-body entropies) for N = 3, 4.

  python3 analysis/l2d/l2d.py <section> [--grid=z4-flux] [--dE=0.3] [--variant=flag]
                              [--N=3] [--cols=all|<k>] [--set=l1c|mid]

Run from the qnu-circuits root.  Each call writes one part file
analysis/l2d/parts/<section>_<key>.json; ``merge`` collects them into
analysis/l2d/l2d.json.  Grids: z4-flux (20 modes), z3-full (28 modes) and
z3-flux (11 modes, comparison and
reproduction of l1c) and z2-flux (4 modes, smoke tests only).  Params(mu=0.3, dm21=0.3, dm31=1.0).

Sections
  search   one (B) pair term (qnu.muxw.pair_term_mux2, sym 'y' / 'xy', fit 'best',
           flag='support', junction=True, inactive='auto') with the tree choice
           --variant=search (C5w order search, 6-order prefilter) or
           --variant=flag (C5j flag-aware search over all 24 orders x 2 fits,
           label diagonal in the objective).  Records the per-layer
           (order, fit) choice and the NT SUM (after merge_1q).
  pair     both searched choices of one grid and window (replayed by
           tree_spec), NT (t = 0.37 and 2.1) and FT (adder 'ours_ft',
           ft_opt 'mbu', t = 0.37, census on both branches), each checked
           against U_pair_rank1 (global phase included, leak) on all physical
           columns (--cols=all, default) or k random ones.
  step     assembled step (qnu.assembly_b, order 2, layers-cyclic, dt = 0.1)
           for --N, NT with the cheapest NT pair term, FT with the fewest-T
           pair term (MBU) and the walk kinetic, plus the FT step with the
           flagsq kinetic (MBU): census per step (both MBU branches), and
           the compiled circuit (prep included) vs PairwiseProduct over 3
           steps.
  exact    exact Fock-sector evolution, t = 0..6 (step 0.1), of the initial
           states under bare H (A) and H_eff (B) at dE_tol = 0, 0.3, 1 on the
           grid: CSY one-body entropies, flavor populations, and the window
           error ||psi_B(t) - psi_A(t)||.
  trotter  pairwise Strang product (qnu.pairwise schedules) restricted to the
           product-space momentum sector (analysis/c6e2 SectorPairwise; checked
           here against qnu.pairwise.PairwiseProduct on the full product space
           for N = 3), dE_tol --dE, dt = 0.2, 0.1, 0.05 to t = 6, schedules
           layers-cyclic (N = 4) or layers-cyclic / alt / none (N = 3):
           leak after every step, err_A and observables at t = 1..6 against
           the exact H_eff evolution.
  trunc    exact S(t), S_K, S_AF, S_F and the nu_e population of single Slater
           states (TRUNC: the l1c / l2a state, a 'mid' and an 'edge' state)
           under (A) and (B) on the 11-, 20- and 28-mode grids (--N, --states).
  --set=mid (exact, trotter): the MID states instead (sector Z = (5, 0) for
           N = 3, (6, 0) for N = 4), whose dE_tol = 0.3 dynamics sees the
           20-mode grid.
  merge    parts/*.json -> l2d.json, with the summary tables.
"""
import fcntl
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
sys.path.insert(0, os.path.join(ROOT, "analysis", "c6e2"))

from qnu import grid, hamiltonians as HM, muxw as MW, pairterm as PTm  # noqa: E402
from qnu import twirl as TW, assembly as AY, assembly_b as AB, ftmbu as FM  # noqa: E402
from qnu import kinetic as KN, nbody as NB, evolution as EV, pairwise as PW  # noqa: E402
from qnu import observables as OB  # noqa: E402

PARTS = os.path.join(HERE, "parts")
OUT = os.path.join(HERE, "l2d.json")
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
GRIDS = {"z4-flux": (4, True), "z3-full": (3, False), "z3-flux": (3, True), "z2-flux": (2, True)}
WINDOWS = (0.0, 0.3, 1.0)
T_PAIR = (0.37, 2.1)
DT_STEP = 0.1
T_END = 6.0
DTS = (0.2, 0.1, 0.05)
KEYS = ("sum", "depth2", "T", "t_depth", "single", "general", "nondiag", "zeta9", "rot", "fix",
        "units_ii")
BASE = dict(fit="best", flag="support", junction=True, inactive="auto")
R2 = 1 / math.sqrt(2)
VG = np.array([[R2, -R2, 0], [R2, R2, 0], [0, 0, 1]], dtype=complex)  # |e> -> (|e>+|mu>)/sqrt2
# initial states (as l1c / l1f for N = 3 and l2a for N = 4): (momenta, flavors, gate)
LO3 = [(1, -1), (1, 1), (2, 0)]                       # Z = (4, 0)
LO4 = [(1, -1), (1, 0), (1, 1), (3, 0)]               # Z = (6, 0)
STATES = {3: {"eee": (LO3, (0, 0, 0), None), "eemu": (LO3, (0, 0, 1), None), "coh": (LO3, (0, 0, 0), VG)},
          4: {"eeee": (LO4, (0, 0, 0, 0), None), "eemumu": (LO4, (0, 1, 0, 1), None),
              "coh": (LO4, (0, 0, 0, 0), VG)}}
# --set=mid: states whose (B) dynamics at dE_tol = 0.3 reaches modes outside the
# 11-mode grid (the l1c / l2a states at dE_tol <= 0.3 do not on the 20-mode grid)
LO3M = [(1, 0), (2, -1), (2, 1)]                      # Z = (5, 0)
LO4M = [(1, -1), (1, 1), (2, -1), (2, 1)]             # Z = (6, 0)
MID = {3: {"eee": (LO3M, (0, 0, 0), None), "eemu": (LO3M, (0, 0, 1), None), "coh": (LO3M, (0, 0, 0), VG)},
       4: {"eeee": (LO4M, (0, 0, 0, 0), None), "eemumu": (LO4M, (0, 1, 0, 1), None),
           "coh": (LO4M, (0, 0, 0, 0), VG)}}
T_REC = np.round(np.arange(0, T_END + 1e-9, 0.1), 10)

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "") for a in sys.argv[1:]
            if a.startswith("--"))
T0 = time.time()
SET = opts.get("set", "l1c")
SFX = "" if SET == "l1c" else f"_{SET}"
if SET == "mid":
    STATES = MID
elif SET != "l1c":
    raise ValueError(SET)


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
    return [tuple(z) for z in grid.modes(*GRIDS[g])]


def sym_of(g):
    return "y" if GRIDS[g][1] else "xy"


def cen(C, merge=True):
    c = TW.census(TW.merge_1q(C) if merge else C)
    out = {k: int(c[k]) for k in KEYS}
    out["nrot"] = out["single"] + out["general"] + out["nondiag"]
    return out


def cen_branches(C):
    c1, c2 = cen(FM.realize(C, 1)), cen(FM.realize(C, 2))
    assert c1["T"] == c2["T"] and c1["sum"] == c2["sum"], (c1, c2)
    return c1


class _Cache(dict):
    """W_cache shared by the native and the Clifford+T adder (as analysis/c5j)."""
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


# ============================================================================ circuits
def spec_of(g, dE, variant):
    r = part(f"search_{g}_{dE}_{variant}.json")
    if r is None:
        return None
    return [(tuple(o), f) for o, f in r["spec"]]


def pair_opts(g, spec):
    return dict(BASE, sym=sym_of(g), tree_spec=spec)


def sec_search():
    g, dE, var = opts["grid"], float(opts["dE"]), opts.get("variant", "flag")
    M = modes_of(g)
    order = "flag" if var == "flag" else "search"
    t0 = time.time()
    PT = MW.pair_term_mux2(M, P, T_PAIR[0], dE_tol=dE, sym=sym_of(g), order=order, **BASE)
    spec = [list(ti.extra.get("spec") or (list(ti.order), "best")) for ti in PT.info["tree"]]
    c = cen(PT.circuit)
    rec = dict(grid=g, M=len(M), dE=dE, variant=var, spec=spec, nt=c,
               flags=[f.get("flag") for f in PT.info["flavor"]],
               label_lines=[f["lines"] for f in PT.info["flavor"]],
               n_layers=PT.info["n_groups"], s=round(time.time() - t0, 1))
    dump(rec, f"search_{g}_{dE}_{var}.json")
    log("search", g, dE, var, "SUM", c["sum"], "spec", spec, f"{rec['s']:.0f}s")


def _cols(M):
    ncol = 9 * M ** 2
    k = opts.get("cols", "all")
    if k == "all":
        return None, ncol
    k = int(k)
    return np.sort(np.random.default_rng(0).choice(ncol, size=min(k, ncol), replace=False)), ncol


def sec_pair():
    g, dE = opts["grid"], float(opts["dE"])
    M = modes_of(g)
    cols, ncol = _cols(len(M))
    out = part(f"pair_{g}_{dE}.json") or {}
    for var in ("search", "flag"):
        spec = spec_of(g, dE, var)
        if spec is None:
            log("pair: no search part for", g, dE, var)
            continue
        for mode in ("nt", "ft"):
            key = f"{var}/{mode}"
            if key in out:
                continue
            t0 = time.time()
            extra = dict(adder="ours_ft", ft_opt="mbu") if mode == "ft" else {}
            errs, leaks = [], []
            for tt in (T_PAIR if mode == "nt" else T_PAIR[:1]):
                PT = MW.pair_term_mux2(M, P, tt, dE_tol=dE, W_cache=CACHE, **pair_opts(g, spec),
                                       **extra)
                if tt == T_PAIR[0]:
                    c = cen_branches(PT.circuit) if mode == "ft" else cen(PT.circuit)
                    fl = PT.info["flavor"]
                r = PTm.verify_pair_term(PT, M, P, tt, dE_tol=dE, cols=cols)
                assert r["max_err"] < 1e-11 and r["max_leak"] < 1e-24, (g, dE, key, r)
                errs.append(float(r["max_err"]))
                leaks.append(float(r["max_leak"]))
                log("pair", g, dE, key, f"t={tt}", f"err {r['max_err']:.1e} leak {r['max_leak']:.1e}",
                    f"{time.time() - t0:.0f}s")
            out[key] = dict(c, max_err=max(errs), max_leak=max(leaks), times=list(T_PAIR if mode == "nt"
                                                                                  else T_PAIR[:1]),
                            n_cols=ncol if cols is None else len(cols), n_cols_total=ncol,
                            flag_cost=[f.get("flag") and f["flag"].get("cost") for f in fl],
                            label_sum=sum(f["d_sum"] for f in fl), spec=[list(s) for s in spec],
                            s=round(time.time() - t0, 1))
            dump(out, f"pair_{g}_{dE}.json")
            log("pair", g, dE, key, {k: c[k] for k in ("sum", "depth2", "T", "nrot", "units_ii")})


def best_variant(g, dE, mode):
    """The cheapest checked pair term: NT by SUM (then depth), FT by T (then units)."""
    pr = part(f"pair_{g}_{dE}.json") or {}
    cands = [(v, pr[f"{v}/{mode}"]) for v in ("search", "flag") if f"{v}/{mode}" in pr]
    if not cands:
        raise RuntimeError(f"no checked pair term for {g} {dE} {mode}")
    kf = (lambda r: (r["sum"], r["depth2"])) if mode == "nt" else (lambda r: (r["T"], r["units_ii"], r["sum"]))
    return min(cands, key=lambda vr: kf(vr[1]))[0]


def slater_cols(M, N, names=None):
    zi = {z: i for i, z in enumerate(M)}
    cols, orbs, gates = [], [], []
    for nm, (zs, fl, gate) in STATES[N].items():
        if names and nm not in names:
            continue
        orb = tuple(sorted(f * len(M) + zi[z] for z, f in zip(zs, fl)))
        cols.append(AY.slater_state(orb, 3 * len(M), gate, len(M)))
        orbs.append(orb)
        gates.append(gate)
    return np.stack(cols, axis=1), orbs, gates


def sec_step():
    g, N = opts["grid"], int(opts.get("N", "3"))
    dEs = [float(x) for x in opts.get("dE", "0.0,0.3,1.0").split(",")]
    M = modes_of(g)
    # verification state: the plain Slater states (no flavor gate; one build)
    names = [nm for nm, v in STATES[N].items() if v[2] is None]
    psi0, orbs, _ = slater_cols(M, N, names if N == 3 else names[:1])
    for dE in dEs:
        out = part(f"step_{g}_N{N}_{dE}.json") or {}
        vnt, vft = best_variant(g, dE, "nt"), best_variant(g, dE, "ft")
        runs = (("nt", "nt", vnt, "walk", None), ("ft", "ft", vft, "walk", None),
                ("ft-flagsq", "ft", vft, "flagsq", {"mbu": True}))
        for name, mode, var, kd, kopt in runs:
            key = f"{dE}/{name}"
            if key in out:
                continue
            t0 = time.time()
            po = pair_opts(g, spec_of(g, dE, var))
            if mode == "ft":
                po["ft_opt"] = "mbu"
            asm = AB.build_assembly_b(M, P, N, DT_STEP, dE, mode=mode, W_cache=CACHE,
                                      pair_design="mux2", pair_opts=po, kinetic_design=kd,
                                      kinetic_opts=kopt)
            c = AB.census_per_step(asm)
            if mode == "ft":
                c2 = AB.census_per_step(asm, branch=2)
                assert c2["per_step"]["T"] == c["per_step"]["T"], (c, c2)
            pt = cen(asm.pair_terms[1.0].circuit) if mode == "nt" else cen_branches(asm.pair_terms[1.0].circuit)
            kin = cen(asm.kin_circuit(1.0), merge=False)
            if kd == "flagsq":
                kin = cen(FM.realize(asm.kin_circuit(1.0), 1), merge=False)
            rec = dict(variant=var, kinetic=kd, per_step={k: c["per_step"][k] for k in KEYS},
                       offset={k: c["offset"][k] for k in ("sum", "T")}, qutrits=asm.k,
                       ancillas=c["ancillas"], pairs_per_step=asm.info["pairs_per_step"],
                       pair_term=pt, kinetic_register=kin)
            rec["per_step"]["nrot"] = sum(rec["per_step"][k] for k in ("single", "general", "nondiag"))
            log("step", g, N, key, "census", {k: rec["per_step"][k] for k in ("sum", "depth2", "T", "nrot")},
                f"{time.time() - t0:.0f}s")
            ns = 3
            rows0 = AB.sorted_rows_b(asm, orbs)
            r = AB.run_compiled(asm, ns, rows0=rows0)
            prep_err = float(np.abs(r["prep_state"] - psi0).max())
            cl = AB.classical_states(asm, psi0, ns)
            rec["compiled_vs_classical"] = max(float(np.abs(r["states"][j] - cl[j]).max())
                                               for j in range(ns + 1))
            rec["piece_leak"] = float(r["piece_leak"])
            rec["prep_err"], rec["prep_leak"] = prep_err, float(r["prep_leak"].max())
            rec["n_verify_states"], rec["verify_steps"] = psi0.shape[1], ns
            assert rec["compiled_vs_classical"] < 1e-11 and r["piece_leak"] < 1e-24, rec
            assert prep_err < 1e-11, prep_err
            del r, cl
            rec["s"] = round(time.time() - t0, 1)
            out[key] = rec
            dump(out, f"step_{g}_N{N}_{dE}.json")
            log("step", g, N, key, f"compiled vs classical {rec['compiled_vs_classical']:.1e}",
                f"piece leak {rec['piece_leak']:.1e} prep {prep_err:.1e}", f"{rec['s']:.0f}s")


# ============================================================================ physics
def sector_of(M, N):
    zi = {z: i for i, z in enumerate(M)}
    zs = STATES[N][next(iter(STATES[N]))][0]
    return tuple(int(x) for x in np.sum(zs, axis=0)), zi


def fock_init(M, N, S, states=None):
    """Sector vectors of the initial states (columns), via the first-quantized
    isometry convention (nbody.first_quantized_isometry) applied to the Slater
    states; built without the (3M)^N product space: the Slater determinant of
    orbitals phi_1..phi_N has Fock amplitude det(phi_k(o_l)) on occ o."""
    n = 3 * len(M)
    zi = {z: i for i, z in enumerate(M)}
    occ = S.occ.astype(np.int64)
    V = []
    for nm, (zs, fl, gate) in (STATES[N] if states is None else states).items():
        phis = np.zeros((N, n), complex)
        for k, (z, f) in enumerate(sorted(zip(zs, fl), key=lambda x: x[1] * len(M) + zi[x[0]])):
            e = np.zeros(3, complex)
            e[f] = 1
            if gate is not None:
                e = gate @ e
            for a in range(3):
                phis[k, a * len(M) + zi[z]] = e[a]
        A = phis[:, occ]                                      # (N, dim, N)
        v = np.linalg.det(np.transpose(A, (1, 0, 2)))
        V.append(v)
    V = np.stack(V, axis=1)
    return V / np.linalg.norm(V, axis=0)


def flavor_pops(gamma, M, N):
    d = np.real(np.diag(gamma)).reshape(3, M).sum(1)
    return (d / N).tolist()


def obs_of(gamma, M, N):
    e = OB.entropies(gamma, M)
    return dict(S=e["S"], S_K=e["S_K"], S_AF=e["S_AF"], S_F=e["S_F"], pop=flavor_pops(gamma, M, N),
                offblock=e["offblock"])


def exact_runs(M, N, dE_list):
    """{dE: (S, list of sector vectors at T_REC (dim, k))} -- dE None = bare (A)."""
    Z, _ = sector_of(M, N)
    out = {}
    for dE in dE_list:
        t0 = time.time()
        H, S = NB.sector_H(M, P, N, Z, dE_tol=dE)
        v0 = fock_init(M, N, S)
        BE = EV.BlockEvolver(H, allow_large=True)    # one block, dim <= 6.5k
        vs = [np.stack([BE.evolve(v0[:, i], t) for i in range(v0.shape[1])], axis=1) for t in T_REC]
        out[dE] = (S, vs)
        log(f"exact N={N} M={len(M)} dE={dE} Z={Z} dim={S.dim} {time.time() - t0:.0f}s")
    return out


def sec_exact():
    g, N = opts["grid"], int(opts.get("N", "3"))
    M = modes_of(g)
    names = list(STATES[N])
    ex = exact_runs(M, N, [None] + list(WINDOWS))
    S0 = ex[None][0]
    # check the Fock initial states against the product-space Slater states (small products only)
    chk = None
    if (3 * len(M)) ** N <= 2_000_000:
        psi0, _, _ = slater_cols(M, N)
        Q = NB.first_quantized_isometry(S0)
        chk = float(np.abs(Q @ ex[None][1][0] - psi0).max())
    rec = dict(grid=g, M=len(M), N=N, set=SET, Z=sector_of(M, N)[0], dim=S0.dim, t=T_REC.tolist(), states=names,
               init_check=chk, runs={})
    for dE, (S, vs) in ex.items():
        key = "A" if dE is None else f"B{dE}"
        ser = {nm: [] for nm in names}
        for v in vs:
            for i, nm in enumerate(names):
                ser[nm].append(obs_of(OB.one_body_rdm_fock(v[:, i], S), len(M), N))
        r = dict(series=ser)
        if dE is not None:   # window error vs bare (A), same sector basis
            assert np.array_equal(S.occ, S0.occ)
            r["win_err"] = {nm: [float(np.linalg.norm(v[:, i] - a[:, i])) for v, a in zip(vs, ex[None][1])]
                            for i, nm in enumerate(names)}
        rec["runs"][key] = r
    dump(rec, f"exact_{g}_N{N}{SFX}.json")
    for key, r in rec["runs"].items():
        log(key, {nm: (round(max(x["S"] for x in s), 4), round(s[-1]["S"], 4)) for nm, s in r["series"].items()},
            {nm: round(max(w), 4) for nm, w in r.get("win_err", {}).items()})


# truncation scan: one Slater state per sector (all flavor e), exact only
TRUNC = {3: {"eee": LO3, "mid": [(1, 0), (2, -1), (2, 1)], "edge": [(1, -2), (1, 2), (3, 0)]},
         4: {"eeee": LO4, "mid": [(1, -1), (1, 1), (2, -1), (2, 1)],
             "edge": [(1, -2), (1, 2), (2, 0), (3, 0)]}}
T_TR = np.round(np.arange(0, T_END + 1e-9, 0.25), 10)


def sec_trunc():
    """S(t) and flavor populations of single Slater states (all e) under (A)
    and (B) at the three windows on the 11-, 20- and 28-mode grids."""
    N = int(opts.get("N", "3"))
    nms = opts.get("states", ",".join(TRUNC[N])).split(",")
    for nm in nms:
        rec = part(f"trunc_N{N}_{nm}.json") or dict(N=N, state=nm, t=T_TR.tolist(), runs={})
        zs = TRUNC[N][nm]
        Z = tuple(int(x) for x in np.sum(zs, axis=0))
        for g in ("z3-flux", "z4-flux", "z3-full"):
            M = modes_of(g)
            if not all(z in M for z in zs):
                continue
            ref = None
            for dE in (None,) + WINDOWS:
                key = f"{nm}/{g}/{'A' if dE is None else f'B{dE}'}"
                if key in rec["runs"]:
                    continue
                t0 = time.time()
                H, S = NB.sector_H(M, P, N, Z, dE_tol=dE)
                v0 = fock_init(M, N, S, {nm: (zs, (0,) * N, None)})[:, 0]
                BE = EV.BlockEvolver(H, allow_large=True)
                vs = [BE.evolve(v0, t) for t in T_TR]
                ob = [obs_of(OB.one_body_rdm_fock(v, S), len(M), N) for v in vs]
                r = dict(Z=Z, dim=S.dim, S=[o["S"] for o in ob], S_K=[o["S_K"] for o in ob],
                         S_AF=[o["S_AF"] for o in ob], S_F=[o["S_F"] for o in ob],
                         pop_e=[o["pop"][0] for o in ob])
                if dE is None:
                    ref = vs
                else:
                    r["win_err"] = [float(np.linalg.norm(a - b)) for a, b in zip(vs, ref)]
                rec["runs"][key] = r
                dump(rec, f"trunc_N{N}_{nm}.json")
                log(f"trunc N={N} {key} dim={S.dim} S(6)={r['S'][-1]:.4f} max S {max(r['S']):.4f} "
                    f"{time.time() - t0:.0f}s")


def to_fock(F, S, v):
    """Fock-sector coordinates of P_A v (adjoint of SectorPairwise.from_sector)."""
    n, N = F.n, F.N
    w = 1 / math.sqrt(math.factorial(N))
    occ = S.occ.astype(np.int64)
    out = np.zeros((S.dim,) + v.shape[1:], dtype=complex)
    for pm in F.pw.perms:
        sg = PW.perm_sign(pm)
        codes = np.zeros(len(occ), dtype=np.int64)
        for t in pm:
            codes = codes * n + occ[:, t]
        out += sg * w * v[F.index(codes)]
    return out


class _LightPW(PW.PairwiseProduct):
    """PairwiseProduct without the dense eigh of the (3M)^2 pair matrix (8 min
    on 20 modes, about 1 h on 28 modes single-threaded): the pair factor is the
    block-exact exponential of qnu.evolution.BlockEvolver (one eigh per
    pair-momentum block); everything else (tensor ops, schedules, kinetic) is
    qnu.pairwise.PairwiseProduct unchanged."""

    def __init__(self, modes, params, N, *, dE_tol=None, kinetic=True):
        import scipy.sparse as sps
        import itertools
        self.modes, self.params, self.N = list(modes), params, N
        self.n = NF_ = 3 * len(modes)
        self.kinetic = kinetic
        self.h1 = HM.h_kin_1(modes, params).toarray()
        self.h2 = HM.H_nunu(modes, params, dE_tol=dE_tol).toarray()
        self.e1, self.v1 = np.linalg.eigh(self.h1)
        self._BEp = EV.BlockEvolver(sps.csr_matrix(self.h2), herm_tol=None)
        self.pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
        self.perms = list(itertools.permutations(range(N)))
        self.signs = [PW.perm_sign(p) for p in self.perms]
        self._cache = {}
        assert self.h1.shape == (NF_, NF_)

    def _U(self, which, tau):
        if which == "K":
            return super()._U(which, tau)
        key = (which, round(tau, 14))
        if key not in self._cache:
            U = self._BEp.U(tau)
            self._cache[key] = U.toarray() if hasattr(U, "toarray") else np.asarray(U)
        return self._cache[key]


def sec_trotter():
    import types
    import fock as FK   # analysis/c6e2
    if "dense" not in opts:   # --dense: the stock PairwiseProduct (dense eigh) everywhere
        FK.PW = types.SimpleNamespace(PairwiseProduct=_LightPW, perm_sign=PW.perm_sign)
    g, N, dE = opts["grid"], int(opts.get("N", "3")), float(opts["dE"])
    M = modes_of(g)
    names = list(STATES[N])
    Z, _ = sector_of(M, N)
    (S, vex), = exact_runs(M, N, [dE]).values()
    t0 = time.time()
    F = FK.SectorPairwise(M, P, N, Z, dE_tol=dE)
    log(f"sector product space dim {F.dim} ({time.time() - t0:.0f}s)")
    x0 = F.from_sector(S, vex[0])
    rec = dict(grid=g, M=len(M), N=N, set=SET, dE=dE, Z=Z, dim=S.dim, product_dim=F.dim, states=names, runs={})
    # SectorPairwise vs qnu.pairwise.PairwiseProduct on the full product space (N = 3)
    if N == 3:
        psi0, _, _ = slater_cols(M, N)
        assert np.abs(F.to_full(x0) - psi0).max() < 1e-12
        pw = (PW.PairwiseProduct if "dense" in opts else _LightPW)(M, P, N, dE_tol=dE)
        rec["check_pair_factor"] = "dense eigh (qnu)" if "dense" in opts else "BlockEvolver"
        chk = {}
        for cyc in ("layers-cyclic", "alt", "none"):
            ref = pw.run(psi0, 0.6, 3, order=2, cycle=cyc)
            got = F.to_full(F.run(x0, 0.6, 3, 2, cycle=cyc))
            chk[cyc] = float(np.abs(got - ref).max())
        rec["check_vs_PairwiseProduct"] = chk
        log("SectorPairwise vs PairwiseProduct (3 steps):", chk)
        del pw
    i_rec = {int(round(t)): k for k, t in enumerate(T_REC) if abs(t - round(t)) < 1e-9}
    ex_obs = {tt: [obs_of(OB.one_body_rdm_fock(vex[k][:, i], S), len(M), N) for i in range(len(names))]
              for tt, k in i_rec.items()}
    cycles = ("layers-cyclic",) if N == 4 else ("layers-cyclic", "alt", "none")
    for cyc in cycles:
        for dt in DTS:
            t1 = time.time()
            ns = int(round(T_END / dt))
            per = int(round(1 / dt))
            v = x0.copy()
            leak, rows = [], []
            for k, seq in enumerate(F.pw.schedule(ns, 2, False, cyc)):
                v = F.apply_seq(seq, dt, v)
                A = F.antisymmetrize(v)
                leak.append(np.linalg.norm(v - A, axis=0).tolist())
                if (k + 1) % per == 0:
                    tt = (k + 1) // per
                    vf = to_fock(F, S, v)                 # P_A v in Fock coordinates
                    ref = vex[i_rec[tt]]
                    row = dict(t=tt, errA=np.linalg.norm(vf - ref, axis=0).tolist(),
                               err=np.linalg.norm(v - F.from_sector(S, ref), axis=0).tolist(),
                               norm_A=np.linalg.norm(vf, axis=0).tolist())
                    ob = [obs_of(OB.one_body_rdm_fock(vf[:, i] / np.linalg.norm(vf[:, i]), S), len(M), N)
                          for i in range(len(names))]
                    for q in ("S", "S_K", "S_AF", "S_F"):
                        row["d" + q] = [o[q] - e[q] for o, e in zip(ob, ex_obs[tt])]
                    row["dpop"] = [float(np.abs(np.array(o["pop"]) - e["pop"]).max())
                                   for o, e in zip(ob, ex_obs[tt])]
                    row["S"] = [o["S"] for o in ob]
                    rows.append(row)
            lk = np.array(leak)
            rec["runs"][f"{cyc}/{dt}"] = dict(n_steps=ns, leak_series=lk.max(1).tolist(),
                                              leak_max=lk.max(0).tolist(), at_t=rows,
                                              errA_T=rows[-1]["errA"], s=round(time.time() - t1, 1))
            dump(rec, f"trotter_{g}_N{N}_{dE}{SFX}.json")
            log(f"trotter {g} N={N} dE={dE} {cyc} dt={dt}: errA(6) {max(rows[-1]['errA']):.2e} "
                f"leak max {lk.max():.2e} max|dS| {max(max(abs(x) for x in r_['dS']) for r_ in rows):.2e} "
                f"{time.time() - t1:.0f}s")


# ============================================================================ merge
def sec_merge():
    res = {"setup": dict(params=dict(mu=0.3, dm21=0.3, dm31=1.0), grids={g: len(modes_of(g)) for g in GRIDS},
                         base_pair_opts=BASE, dt_step=DT_STEP, t_pair=T_PAIR, T=T_END, dts=DTS,
                         states={N: {k: [list(map(list, v[0])), list(v[1]), v[2] is not None]
                                     for k, v in STATES[N].items()} for N in STATES})}
    for fn in sorted(glob.glob(os.path.join(PARTS, "*.json"))):
        nm = os.path.basename(fn)[:-5]
        sec, key = nm.split("_", 1)
        res.setdefault(sec, {})[key] = json.load(open(fn))
    res["summary"] = summarize(res)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    log("merged", {k: len(v) for k, v in res.items()})


def _slope(dts, ys):
    ok = [(d, y) for d, y in zip(dts, ys) if y and y > 0]
    if len(ok) < 2:
        return None
    return float(np.polyfit(np.log([d for d, _ in ok]), np.log([y for _, y in ok]), 1)[0])


def summarize(res):
    S = {"cost": {}, "trotter": {}, "window": {}, "trunc": {}, "ref11": {}}
    # --- cost tables (best checked variant per window)
    for key, pr in res.get("pair", {}).items():
        g, dE = key.rsplit("_", 1)
        row = S["cost"].setdefault(g, {}).setdefault(dE, {})
        for mode in ("nt", "ft"):
            c = [(v, pr[f"{v}/{mode}"]) for v in ("search", "flag") if f"{v}/{mode}" in pr]
            if not c:
                continue
            kf = (lambda r: (r["sum"], r["depth2"])) if mode == "nt" else (lambda r: (r["T"], r["units_ii"], r["sum"]))
            v, r = min(c, key=lambda vr: kf(vr[1]))
            row[f"pair_{mode}"] = dict(variant=v, **{k: r[k] for k in ("sum", "depth2", "T", "rot", "units_ii",
                                                                       "max_err", "n_cols")})
            row[f"pair_{mode}_all"] = {v_: {k: r_[k] for k in ("sum", "T", "rot")} for v_, r_ in c}
    for key, st in res.get("step", {}).items():
        g, Nk, _ = key.rsplit("_", 2)
        for k2, r in st.items():
            dE, name = k2.split("/")
            row = S["cost"].setdefault(g, {}).setdefault(dE, {})
            row[f"{Nk}_{name}"] = dict({k: r["per_step"][k] for k in ("sum", "depth2", "T", "rot", "units_ii")},
                                       verify=r["compiled_vs_classical"], kin=r["kinetic_register"]["sum"],
                                       kin_T=r["kinetic_register"]["T"], qutrits=r["qutrits"])
    # --- 11-mode references (C5j: c5j variant NT, best of c5j / both FT; C10f rank fits)
    try:
        c5j = json.load(open(os.path.join(ROOT, "analysis", "c5j", "c5j.json")))
        for dE in ("0.0", "0.3", "1.0"):
            ft = min((c5j["pair"][f"{dE}/ft/{v}"]["total"] for v in ("c5j", "auto+order")), key=lambda r: r["T"])
            S["ref11"][dE] = dict(pair_nt=c5j["pair"][f"{dE}/nt/c5j"]["total"], pair_ft=ft,
                                  **{f"N{N}_{m}": c5j["step"][f"N{N}/{dE}/c5j {m}"]["per_step"]
                                     for N in (3, 4) for m in ("nt", "mbu")})
    except (OSError, KeyError):
        pass
    try:
        c10f = json.load(open(os.path.join(ROOT, "analysis", "c10f", "c10f.json")))
        S["c10f_rank"] = {k: {kk: v[kk] for kk in ("sum", "T")} for k, v in c10f["pair"].items()
                          if k.split("/")[0] in ("z3-flux", "z4-flux", "z3-full")}
    except (OSError, KeyError):
        pass
    # --- Trotter error, leak
    for key, tr in res.get("trotter", {}).items():
        out = {}
        for cyc in sorted({k.split("/")[0] for k in tr["runs"]}):
            e = [max(tr["runs"][f"{cyc}/{d}"]["errA_T"]) if f"{cyc}/{d}" in tr["runs"] else None for d in DTS]
            lk = [max(tr["runs"][f"{cyc}/{d}"]["leak_max"]) if f"{cyc}/{d}" in tr["runs"] else None for d in DTS]
            dS = [max(max(abs(x) for x in r_["dS"]) for r_ in tr["runs"][f"{cyc}/{d}"]["at_t"])
                  if f"{cyc}/{d}" in tr["runs"] else None for d in DTS]
            dp = [max(max(r_["dpop"]) for r_ in tr["runs"][f"{cyc}/{d}"]["at_t"])
                  if f"{cyc}/{d}" in tr["runs"] else None for d in DTS]
            out[cyc] = dict(dt=list(DTS), errA6=e, slope=_slope(DTS, e), leak_max=lk, max_dS=dS, max_dpop=dp,
                            leak_over_err=[a / b if a and b else None for a, b in zip(lk, e)])
        out["check_vs_PairwiseProduct"] = tr.get("check_vs_PairwiseProduct")
        S["trotter"][key] = out
    # --- window error (B vs A, exact) and observables
    for key, ex in res.get("exact", {}).items():
        A = ex["runs"]["A"]["series"]
        w = {}
        for k2, r in ex["runs"].items():
            if k2 == "A":
                continue
            w[k2] = {nm: dict(state=max(r["win_err"][nm]),
                              dS=max(abs(a["S"] - b["S"]) for a, b in zip(r["series"][nm], A[nm])),
                              dS_AF=max(abs(a["S_AF"] - b["S_AF"]) for a, b in zip(r["series"][nm], A[nm])),
                              dpop=max(max(abs(x - y) for x, y in zip(a["pop"], b["pop"]))
                                       for a, b in zip(r["series"][nm], A[nm])))
                     for nm in r["series"]}
        w["S_exact"] = {k2: {nm: dict(S_max=max(x["S"] for x in s), S6=s[-1]["S"], S_AF6=s[-1]["S_AF"],
                                      S_F6=s[-1]["S_F"], pop6=s[-1]["pop"])
                             for nm, s in r["series"].items()} for k2, r in ex["runs"].items()}
        S["window"][key] = w
    # --- truncation: max_t |S_g - S_11| and |S_20 - S_28|
    for key, tr in res.get("trunc", {}).items():
        runs = tr["runs"]
        nm = tr["state"]
        out = {}
        for h in ("A", "B0.0", "B0.3", "B1.0"):
            s = {g: np.array(runs[f"{nm}/{g}/{h}"]["S"]) for g in ("z3-flux", "z4-flux", "z3-full")
                 if f"{nm}/{g}/{h}" in runs}
            pe = {g: np.array(runs[f"{nm}/{g}/{h}"]["pop_e"]) for g in s}
            d = {}
            for a, b in (("z4-flux", "z3-flux"), ("z3-full", "z3-flux"), ("z4-flux", "z3-full")):
                if a in s and b in s:
                    d[f"{a}-{b}"] = dict(dS=float(np.abs(s[a] - s[b]).max()), dpop_e=float(np.abs(pe[a] - pe[b]).max()))
            d["S6"] = {g: float(v[-1]) for g, v in s.items()}
            d["dims"] = {g: runs[f"{nm}/{g}/{h}"]["dim"] for g in s}
            if h != "A":
                d["win_state"] = {g: max(runs[f"{nm}/{g}/{h}"]["win_err"]) for g in s}
                d["win_dS"] = {g: float(np.abs(s[g] - np.array(runs[f"{nm}/{g}/A"]["S"])).max()) for g in s}
            out[h] = d
        S["trunc"][key] = out
    return S


SECTIONS = dict(trunc=sec_trunc, search=sec_search, pair=sec_pair, step=sec_step, exact=sec_exact, trotter=sec_trotter,
                merge=sec_merge)

if __name__ == "__main__":
    for s in args:
        SECTIONS[s]()
    log("done")
