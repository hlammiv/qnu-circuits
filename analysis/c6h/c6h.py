"""C6h: (1) the count-register pair layer of the collective (A) step; (2) (B) at
dE_tol = 0 as a collective step.

Sections (run from the qnu-circuits root; each writes parts/<section>*.json):
  layer    count layer (qnu.countpair.count_layer) against the exact symmetric pair phase on
           every flag configuration (N <= 7) or 3000 random ones plus the extremes (N up to 60),
           g = 0, 1, 2, NT and FT (FT: deferred MBU form, simulated as a unitary); and the
           per-layer census of the count layer and of the pairwise layer vs N (N = 2 .. 256;
           FT on the executed MBU branch, both branches checked equal; one-body flag phases
           excluded, they merge into the U frames in a step)
  point    one twirl point with count layers (11 modes, C6c preset W) against
           qnu.twirl.point_target_apply: N = 2 all 1089 inputs, N = 3 all 1331 momentum
           triples (random flavours), NT (SUM-fused) and FT (deferred MBU); leak = weight on
           unphysical codes, dirty ancillas or dirty count wires
  small    the assembled circuit (antisymmetrizer, frames, kinetic, 3 steps, dt 0.3) on the
           4-mode grid, N = 3, orders 1 and 2, NT and FT, count layers, against the classical
           collective product; also (B) at dE_tol = 0 (pairwise and count layers)
  census   whole order-2 step census (11 modes, C6c W, fused, merged; FT realized) with
           pairwise and count layers at N = 2, 3, 4: checks the per-layer substitution law
  b0label  (B) at dE_tol = 0: twirl length L on 11 / 20 modes, G reconstruction
  b0point  (B0) twirl point against point_target_apply (11 modes; N = 2 all, N = 3 triples)
  b0asm    (B0) assembled NT order-2 circuit (C6c W) on 11 modes, N = 2 and 3, 2 steps at
           dt 0.2, against the classical collective product (product-support simulator)
  b0sweep  (B0) shared-W junctions (the L3i2 beam search, analysis/l3i/l3i2.py internals) on
           --grid=11|20 [--nj=<junctions>]
  b0step   (B0) step census at N = 2, 3: NT (C6c W) and FT shared W (11 modes) / FT C6c W
  b0verify (B0) FT shared-W assembled circuit vs the classical product, 11 modes, N = 2
  kb0      Trotter constants at dE_tol = 0: --tr=P (pairwise Strang, layers-cyclic) or C
           (collective, kg) --grid --N --dt [--states=all|top:<n>]
  totals   cost tables, crossovers -> c6h.json, c6h.out

Run as (server):
  OMP_NUM_THREADS=3 nice -n 10 python3 -W ignore analysis/c6h/c6h.py layer
"""
import copy
import dataclasses
import importlib.util
import itertools
import json
import math
import os
import pickle
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
AN = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
PARTS = os.path.join(HERE, "parts")
SCR = os.path.join(HERE, "scratch")

from qnu import grid, hamiltonians as HM, twirl as TW, twirl_opt as TO  # noqa: E402
from qnu import assembly as AY, evolution as EV, stateprep as SP, kinetic as KN  # noqa: E402
from qnu import countpair as CP, ftmbu as FM  # noqa: E402
from qnu.qutrit_sim import Circuit  # noqa: E402

P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
DT = 0.1
GRIDS = {"11": (3, True), "20": (4, True), "28": (3, False)}
M4 = [(1, -1), (1, 0), (1, 1), (2, 0)]
FTK = ("T", "zeta9", "single", "general", "nondiag")
KEYS = ("sum", "depth2", "T", "t_depth", "zeta9", "single", "general", "nondiag")

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def put(name, obj):
    os.makedirs(PARTS, exist_ok=True)
    with open(os.path.join(PARTS, name), "w") as f:
        json.dump(obj, f, indent=1, default=float)


def get(name):
    p = os.path.join(PARTS, name)
    return json.load(open(p)) if os.path.exists(p) else None


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(AN, rel))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod          # picklable by name in forked pool workers
    argv = sys.argv
    sys.argv = [argv[0]]
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv = argv
    return mod


def ccensus(C, mode):
    """Census of an executable circuit: FT on the executed MBU branch (m = 1, checked = m = 2)."""
    if mode == "ft" and FM.has_mbu(C):
        c1 = TW.census(TW.merge_1q(FM.realize(C, 1)))
        c2 = TW.census(TW.merge_1q(FM.realize(C, 2)))
        assert all(c1[q] == c2[q] for q in KEYS), (c1, c2)
        return c1
    return TW.census(TW.merge_1q(C))


def cz(c):
    return {q: int(c[q]) for q in KEYS}


def b0_twirl(g):
    """(B) at dE_tol = 0 twirl: the best of the seeds in parts/b0label.json (else seed 0)."""
    modes = grid.modes(*GRIDS[g]) if g != "4" else M4
    lab = get("b0label.json")
    if lab and g in lab:
        return TW.build_twirl(modes, 0.0, a=np.array(lab[g]["a"]), L=lab[g]["L"])
    return TW.build_twirl(modes, 0.0, tries=20000)


# ============================================================================ layer
def _flag_inputs(N, rng):
    if N <= 7:
        return np.array(list(itertools.product(range(3), repeat=N)), dtype=np.int8)
    X = rng.integers(0, 3, size=(3000, N)).astype(np.int8)
    ext = np.array([[1] * N, [2] * N, [0] * N, [1, 2] * (N // 2) + [1] * (N % 2)], dtype=np.int8)
    return np.concatenate([ext, X])


def layer_check(N, g, mode, ang, rng):
    cw = CP.count_wires(N, N)
    k = N + CP.n_count_wires(N)
    C = CP.count_layer(list(range(N)), g, ang, k, cw, mode)
    X = _flag_inputs(N, rng)
    rows0 = np.zeros((len(X), k), dtype=np.int8)
    rows0[:, :N] = X
    r, a, t = SP.sim_sparse(C, rows0, np.ones(len(X)), np.arange(len(X)))
    same = np.all(r == rows0[t], axis=1)
    leak = np.zeros(len(X))
    np.add.at(leak, t[~same], np.abs(a[~same]) ** 2)
    got = np.zeros(len(X), dtype=complex)
    np.add.at(got, t[same], a[same])
    ref = np.exp(1j * CP.layer_target_phase(X, g, ang))
    return dict(N=N, g=g, mode=mode, n_inputs=len(X), max_err=float(np.abs(got - ref).max()),
                max_leak=float(leak.max()), qutrits=k, count_wires=CP.n_count_wires(N))


def layer_census(N, g, mode, which):
    ang = 0.0537
    k = N + (CP.n_count_wires(N) if which == "count" else 0)
    fw = list(range(N))
    if which == "count":
        C = CP.count_layer(fw, g, ang, k, CP.count_wires(N, N), mode)
    else:
        C = TW._pair_layer(fw, g, ang, k)
    C = Circuit(k, [op for op in C.ops if op.label != "rot:onebody"])
    c = ccensus(C, mode)
    return cz(c)


def sec_layer():
    rng = np.random.default_rng(7)
    chk = []
    Ns = list(range(2, 9)) + [9, 13, 14, 27, 40, 41, 60]
    for mode in ("nt", "ft"):
        for N in Ns:
            if mode == "ft" and N > 41:
                continue
            for g in range(3):
                r = layer_check(N, g, mode, 0.3 + 0.1 * g, rng)
                chk.append(r)
            log("layer check", mode, N, max(x["max_err"] for x in chk[-3:]), max(x["max_leak"] for x in chk[-3:]))
            put("layer_check.json", chk)
    cen = []
    for N in [2, 3, 4, 5, 6, 8, 10, 12, 13, 14, 16, 20, 24, 27, 28, 32, 40, 41, 48, 64, 96, 121, 122, 128, 192, 256]:
        row = dict(N=N, w=CP.count_width(N))
        for mode in ("nt", "ft"):
            for g in (0, 1):
                row[f"count_{mode}_g{g}"] = layer_census(N, g, mode, "count")
                row[f"pair_{mode}_g{g}"] = layer_census(N, g, mode, "pair")
        cen.append(row)
        log("layer census", N, {q: row[q]["sum"] for q in row if isinstance(row[q], dict)})
        put("layer_census.json", cen)


# ============================================================================ point
def verify_cw(C, tw, L, inputs, target_fn, cwires, chunk=64):
    """qnu.twirl.verify_circuit with the count wires required clean as well."""
    inputs = np.asarray(inputs, dtype=np.int64).reshape(-1, L.N)
    n_sp = 3 * tw.M
    dim = n_sp ** L.N
    err = leak = 0.0
    for i0 in range(0, len(inputs), chunk):
        inp = inputs[i0:i0 + chunk]
        rows0 = TW.phys_rows_N(tw, L, inp)
        rows, amps, tags = SP.sim_sparse(C, rows0, np.ones(len(inp)), np.arange(len(inp)))
        idx = TW.decode_rows(tw, L, rows)
        idx = np.where(np.any(rows[:, cwires], axis=1), -1, idx)
        bad = idx < 0
        lk = np.zeros(len(inp))
        np.add.at(lk, tags[bad], np.abs(amps[bad]) ** 2)
        leak = max(leak, float(lk.max()))
        got = np.zeros((dim, len(inp)), dtype=complex)
        np.add.at(got, (idx[~bad], tags[~bad]), amps[~bad])
        e = np.zeros((dim, len(inp)), dtype=complex)
        flat = np.zeros(len(inp), dtype=np.int64)
        for r in range(L.N):
            flat = flat * n_sp + inp[:, r]
        e[flat, np.arange(len(inp))] = 1.0
        err = max(err, float(np.abs(got - target_fn(e)).max()))
    return dict(max_err=err, max_leak=leak, n_inputs=len(inputs))


def point_verify(tw, N, mode, pairs, dt, inputs, fuse):
    n = grid.n_trits_needed(tw.modes)
    Wd = TO.preset_W(tw, mode)
    L0 = TW.make_layout(N, n, max(Wd.n_anc, 2 * n - 1))
    L, cw = CP.count_layout(L0, N) if pairs == "count" else (L0, None)
    pieces, L, Wd = CP.point_pieces(tw, P, dt, N, mode, Wd=Wd, layout=L, cw=cw, pairs=pairs)
    C = AY._cat(pieces)
    if fuse:
        C = TO.fuse_sums(C)
    cwires = cw.all if cw is not None else []
    o = verify_cw(C, tw, L, inputs, lambda e: TW.point_target_apply(tw, P, dt, N, e), cwires)
    o.update(qutrits=L.k, fuse=fuse, pairs=pairs, mode=mode, N=N, dt=dt)
    return o


def _inputs(tw, N, rng, all_inputs):
    M = tw.M
    if all_inputs:
        return np.array(list(itertools.product(range(3 * M), repeat=N)))
    ms = np.array(list(itertools.product(range(M), repeat=N)))
    return rng.integers(0, 3, size=ms.shape) * M + ms


def sec_point(tw=None, tag="point", pairs_list=("count",)):
    tw = TW.build_twirl(grid.modes(*GRIDS["11"])) if tw is None else tw
    out = []
    for pairs in pairs_list:
        for N, all_in in ((2, True), (3, False)):
            for mode in ("nt", "ft"):
                rng = np.random.default_rng(1)
                t = time.time()
                o = point_verify(tw, N, mode, pairs, 0.9, _inputs(tw, N, rng, all_in),
                                 fuse=(mode == "nt"))
                o["seconds"] = round(time.time() - t, 1)
                out.append(o)
                log(tag, o)
                put(f"{tag}.json", out)


# ============================================================================ small
def _small(tw, order, mode, pairs, n_steps=3, dt=0.3, b0=False):
    asm = CP.build_assembly(M4, P, 3, dt, order=order, mode=mode, tw=tw, Wd=TO.preset_W(tw, mode),
                            pairs=pairs, fuse=(mode == "nt"))
    orbs = [(0, 1, 2), (0, 5, 10), (3, 4, 9)]
    out = CP.run_sparse(asm, n_steps, AY.sorted_rows(asm, orbs))
    psi0 = np.stack([AY.slater_state(o, 12) for o in orbs], 1)
    err = leak = asym = 0.0
    for j in range(1, n_steps + 1):
        ref = EV.trotter_evolve_collective(M4, P, 3, psi0, dt * j, j, order, twirl=tw,
                                           dE_tol=(0.0 if b0 else None))
        v = out["states"][j]
        err = max(err, float(np.abs(v - ref).max()))
        leak = max(leak, float(out["leak"][j].max()))
        asym = max(asym, float(np.abs(v - EV.apply_antisymmetrizer(v, 12, 3)).max()))
    return dict(max_err_vs_classical=err, leak=leak, antisym_dev=asym, qutrits=asm.k, L=tw.L)


def sec_small():
    r = {}
    twA = TW.build_twirl(M4)
    twB = b0_twirl("4")
    for name, tw, b0, pl in (("A", twA, False, ("count",)), ("B0", twB, True, ("pairwise", "count"))):
        for pairs in pl:
            for mode in ("nt", "ft"):
                for order in (1, 2):
                    t = time.time()
                    o = _small(tw, order, mode, pairs, b0=b0)
                    o["seconds"] = round(time.time() - t, 1)
                    r[f"{name} {pairs} {mode} order{order}"] = o
                    log("small", name, pairs, mode, order, o)
                    put("small.json", r)


# ============================================================================ census
def step_census(tw, N, mode, Wd, pairs, order=2):
    n = grid.n_trits_needed(tw.modes)
    L0 = TW.make_layout(N, n, max(Wd.n_anc, 2 * n - 1))
    L, cw = CP.count_layout(L0, N) if pairs == "count" else (L0, None)
    bodies = CP.point_bodies(tw, P, DT, N, mode, order, Wd, L, cw=cw, pairs=pairs)
    if mode == "ft":
        bodies = {q: FM.realize(B, 1) for q, B in bodies.items()}
    bodies = {q: TO.fuse_sums(B) for q, B in bodies.items()}
    C = AY._kin(tw, P, DT, L, "walk", KN.find_walk(tw.modes, n))
    if order == 1:
        for _ in range(tw.L):
            C.extend(bodies["point"])
    else:
        for _ in range(tw.L - 1):
            C.extend(bodies["fwd"])
        C.extend(bodies["mid"])
        for _ in range(tw.L - 1):
            C.extend(bodies["bwd"])
    return cz(TW.census(TW.merge_1q(C))), L.k


def sec_census():
    tw = TW.build_twirl(grid.modes(*GRIDS["11"]))
    out = get("census.json") or []
    for N in map(int, opts.get("N", "2,3,4").split(",")):
        for mode in ("nt", "ft"):
            Wd = TO.preset_W(tw, mode)
            r = dict(N=N, mode=mode, L=tw.L)
            for pairs in ("pairwise", "count"):
                t = time.time()
                r[pairs], r[f"k_{pairs}"] = step_census(tw, N, mode, Wd, pairs)
                r[f"s_{pairs}"] = round(time.time() - t, 1)
            out.append(r)
            log("census", N, mode, r)
            put("census.json", out)


# ============================================================================ (B) at dE_tol = 0
def sec_b0label():
    out = get("b0label.json") or {}
    for g in opts.get("grids", "4,11,20").split(","):
        modes = grid.modes(*GRIDS[g]) if g != "4" else M4
        feat, labs = TW.nonnull_labels(modes, 0.0)
        _, labsA = TW.nonnull_labels(modes, None)
        best = None
        t = time.time()
        for seed in range(int(opts.get("seeds", 6))):
            Lmax = best[1] - 1 if best else None
            try:
                a, L = TW.find_label(modes, 0.0, seed=seed, tries=int(opts.get("tries", 20000)), L_max=Lmax)
            except RuntimeError:
                continue
            if best is None or L < best[1]:
                best = (a, L, seed)
            log("b0label", g, "seed", seed, "L", L)
        a, L, seed = best
        tw = TW.build_twirl(modes, 0.0, a=a, L=L)
        rec = check = None
        try:
            check = TW.check_reconstruction(tw, P)
        except Exception as e:      # noqa: BLE001
            check = dict(error=str(e))
        twA = TW.build_twirl(modes)
        out[g] = dict(M=len(modes), n_classes=int(len(labs)), n_Z=int(len(labsA)), L=int(L), a=[int(x) for x in a],
                      seed=seed, L_A=int(twA.L), check=check, weight=tw.weight, weight_A=twA.weight,
                      s=round(time.time() - t, 1))
        log("b0label", g, out[g])
        put("b0label.json", out)


def sec_b0point():
    sec_point(b0_twirl("11"), "b0point", ("pairwise", "count"))


def sec_b0asm():
    tw = b0_twirl("11")
    m = tw.modes
    M = len(m)
    out = []
    for N in map(int, opts.get("N", "2,3").split(",")):
        dt, n_steps = 0.2, 2
        t = time.time()
        asm = CP.build_assembly(m, P, N, dt, order=2, mode="nt", tw=tw, Wd=TO.preset_W(tw, "nt"), fuse=True)
        orbs = [tuple(range(N)), tuple(sorted([0, M + 5] + list(range(1, N - 1)))),
                tuple(sorted([3, 2 * M + 7] + list(range(4, 4 + N - 2))))]
        res = AY.run_evolution(asm, n_steps, rows0=AY.sorted_rows(asm, orbs))
        psi0 = np.stack([AY.slater_state(o, 3 * M) for o in orbs], 1)
        errs, leaks, asym = {}, {}, {}
        for j in range(1, n_steps + 1):
            ref = EV.trotter_evolve_collective(m, P, N, psi0, dt * j, j, 2, twirl=tw, dE_tol=0.0)
            v = res["states"][j]
            errs[j] = float(np.abs(v - ref).max())
            leaks[j] = float(np.max(res["leak"][j]))
            asym[j] = float(np.abs(v - EV.apply_antisymmetrizer(v, 3 * M, N)).max())
        r = dict(N=N, dt=dt, max_err=errs, register_leak=leaks, antisym_dev=asym, qutrits=asm.k,
                 L=tw.L, s=round(time.time() - t, 1), rss_gb=round(rss_gb(), 2))
        out.append(r)
        log("b0asm", r)
        put("b0asm.json", out)


def _l3i2():
    return _load("l3i2_mod", "l3i/l3i2.py")


SW2_PAIR = {"11": 10, "20": 12}      # L3i2's special pairs (conf10 / conf12)


def sec_b0sweep():
    g = opts.get("grid", "11")
    M2 = _l3i2()
    L3 = M2.L3
    M2.opts.update({"beams": opts.get("beams", "4"), "width": opts.get("width", "128" if g == "11" else "64"),
                    "expand": opts.get("expand", "8")})
    tw = b0_twirl(g)
    n = grid.n_trits_needed(tw.modes)
    M2.CTX_set(tw=tw, n=n, s=None)
    pool = M2._Pool(int(opts.get("procs", 3)))
    S = M2.Search(tw, n, pool)
    a, b = L3.special_pairs(tw, n)[SW2_PAIR[g]]
    t0 = time.time()
    Wteq, Wd, Wplan = S.best_W(a, b, int(opts.get("wseeds", 16)))
    Phi = S.start(Wd)
    nj = int(opts["nj"]) if "nj" in opts else None
    Js, betas, sup, rows = S.sweep(Phi, int(opts.get("runs", 16)), 1, 0, n_junctions=nj)
    fc = L3.flag_ctrls_for(tw, Wd, n, sup)
    Wd.info["flag_ctrls"] = fc
    pool.close()
    out = dict(grid=g, pair=SW2_PAIR[g], L=tw.L, M=tw.M, n_junctions=len(Js), W_teq=Wteq, W_steps=len(Wd.steps),
               flag_ctrls=fc, mean_teq=float(np.mean([r["teq"] for r in rows])), rows=rows,
               s=round(time.time() - t0, 1), full=(nj is None or nj >= tw.L - 1))
    put(f"b0sweep_{g}.json", out)
    os.makedirs(SCR, exist_ok=True)
    with open(os.path.join(SCR, f"b0junctions_{g}.pkl"), "wb") as f:
        pickle.dump(dict(Js=Js, betas=betas, supports=sup, flag_ctrls=fc, Wd=Wd), f)
    log("b0sweep", g, {q: v for q, v in out.items() if q != "rows"})


def _b0_J(g):
    with open(os.path.join(SCR, f"b0junctions_{g}.pkl"), "rb") as f:
        J = pickle.load(f)
    return J, J["Wd"]


def sec_b0step():
    out = get("b0step.json") or []
    for g in opts.get("grids", "11").split(","):
        tw = b0_twirl(g)
        n = grid.n_trits_needed(tw.modes)
        Wnt = TO.preset_W(tw, "nt") if g == "11" else None
        Wft = TO.preset_W(tw, "ft") if g == "11" else None
        if g == "20":
            L3 = _l3i2().L3
            Wft = L3.W_for(tw, "20", "C6c")
            Wnt = TO.build_W_opt(tw, "nt")
        for N in map(int, opts.get("N", "2,3").split(",")):
            r = dict(grid=g, N=N, L=tw.L)
            t = time.time()
            r["nt"], _ = step_census(tw, N, "nt", Wnt, "pairwise")
            r["ft_C6cW"], _ = step_census(tw, N, "ft", Wft, "pairwise")
            if os.path.exists(os.path.join(SCR, f"b0junctions_{g}.pkl")):
                M2 = _l3i2()
                L3 = M2.L3
                J, Wd = _b0_J(g)
                if len(J["Js"]) == tw.L - 1:
                    L = L3.layout_for(N, n, Wd, J)
                    body = L3.shared_body(tw, P, DT, N, Wd, J, L)
                    C = AY._kin(tw, P, DT, L, "walk", KN.find_walk(tw.modes, n)).extend(body)
                    r["ft_shared"] = cz(TW.census(TW.merge_1q(C)))
            r["s"] = round(time.time() - t, 1)
            out.append(r)
            log("b0step", r)
            put("b0step.json", out)


def sec_b0verify():
    M2 = _l3i2()
    L3 = M2.L3
    g = "11"
    tw = b0_twirl(g)
    n = grid.n_trits_needed(tw.modes)
    J, Wd = _b0_J(g)
    m = tw.modes
    M = len(m)
    dt = 0.2
    out = []
    for N in map(int, opts.get("N", "2").split(",")):
        t0 = time.time()
        asm = CP.build_assembly(m, P, N, dt, order=2, mode="ft", tw=tw, Wd=Wd, fuse=True)
        L = L3.layout_for(N, n, Wd, J)
        if L.k != asm.k:
            raise RuntimeError("layout differs from the default assembly")
        asm.info["shared_body"] = L3.shared_body(tw, P, dt, N, Wd, J, asm.layout)
        asm.__class__ = L3._JAsm
        orbs = [tuple(range(N)), tuple(sorted([0, M + 5] + list(range(1, N - 1)))),
                tuple(sorted([3, 2 * M + 7] + list(range(4, 4 + N - 2))))]
        res = AY.run_evolution(asm, 2, rows0=AY.sorted_rows(asm, orbs))
        psi0 = np.stack([AY.slater_state(o, 3 * M) for o in orbs], 1)
        errs, leaks = {}, {}
        for j in (1, 2):
            ref = EV.trotter_evolve_collective(m, P, N, psi0, dt * j, j, 2, twirl=tw, dE_tol=0.0)
            errs[j] = float(np.abs(res["states"][j] - ref).max())
            leaks[j] = float(np.max(res["leak"][j]))
        r = dict(grid=g, N=N, dt=dt, max_err=errs, register_leak=leaks, qutrits=int(asm.k),
                 s=round(time.time() - t0, 1), rss_gb=round(rss_gb(), 2))
        out.append(r)
        log("b0verify", r)
        put("b0verify.json", out)


# ============================================================================ K at dE_tol = 0
def sec_kb0():
    """K = err(6)/dt^2 at dE_tol = 0 for every state of --states (l3e6 definitions and
    machinery): --tr=P pairwise Strang (layers-cyclic), --tr=C the collective (B0) step (kg)."""
    E6 = _load("l3e6_mod", "l3e6/l3e6.py")
    E6.PARTS = PARTS
    E6.DE = 0.0
    tr, g, N, dt = opts.get("tr", "P"), opts.get("grid", "11"), int(opts.get("N", 3)), float(opts.get("dt", 0.2))
    st = opts.get("states", "all")
    if st == "all":
        states = E6.all_states(g, N)
    elif st.startswith("file:"):
        states = [E6.parse(s.strip()) for s in open(st[5:]) if s.strip()]
    else:
        raise ValueError(st)
    part, parts = int(opts.get("part", 0)), int(opts.get("parts", 1))
    if tr == "P":
        fn = os.path.join(PARTS, f"surv_B_{g}_N{N}_dt{dt}.jsonl")
        tgt = os.path.join(PARTS, f"kb0_P_{g}_N{N}_dt{dt}.jsonl")
        if os.path.exists(tgt) and not os.path.exists(fn):
            os.rename(tgt, fn)
        E6.surv("B", g, N, dt, states, part, parts)
        os.rename(fn, tgt)
        return
    # collective (B0): l3e6's (A) branch with the B0 twirl and H_eff(dE_tol = 0)
    modes = E6.modes_of(g)
    tw = b0_twirl(g)
    Cc = EV._Collective(modes, P, 2, tw, dE_tol=0.0)
    F = E6.L3E.LeanFockCollective(Cc, E6.C6.group_order("kg", tw.L), N)
    zi = {z: i for i, z in enumerate(modes)}
    fn = os.path.join(PARTS, f"kb0_C_{g}_N{N}_dt{dt}.jsonl")
    done = set()
    if os.path.exists(fn):
        done = {json.loads(line)["state"] for line in open(fn)}
    todo = [zs for i, zs in enumerate(states) if i % parts == part and E6.fmt(sorted(zs)) not in done]
    todo.sort(key=lambda zs: (sum(z[0] for z in zs), sum(z[1] for z in zs)))
    log(f"kb0 C grid {g} N={N} dt={dt}: L {tw.L}, Fock dim {F.FS.dim}, {len(todo)} states")
    n = int(round(E6.T / dt))
    cur = None
    for zs in todo:
        zs = sorted(zs)
        Z = (sum(z[0] for z in zs), sum(z[1] for z in zs))
        t0 = time.time()
        if cur is None or cur[0] != Z:
            S = E6.NB.sector_basis(modes, N, Z)
            H, _ = E6.NB.sector_H(modes, P, N, Z, dE_tol=0.0, sector=S, max_bytes=2 ** 31)
            cur = (Z, S, H.tocsc(), F.FS.index_occ(S.occ))
        _, S, H, idx = cur
        v0 = S.basis_state(sorted(zi[z] for z in zs))
        vt = E6.spla.expm_multiply(-1j * E6.T * H, v0)
        x = np.zeros(F.FS.dim, complex)
        x[idx] = v0
        v = F.run(x, E6.T, n, 2)
        f = v[idx]
        outZ2 = max(0.0, np.linalg.norm(v) ** 2 - np.linalg.norm(f) ** 2)
        raw, pf, ph = E6.errs(f, vt, outZ2)
        rec = dict(state=E6.fmt(zs), Z=list(Z), K=raw / dt ** 2, K_phasefixed=pf / dt ** 2,
                   out_of_Z=math.sqrt(outZ2), seconds=time.time() - t0)
        with open(fn, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        log(f"C {g} N={N} {rec['state']}: K {rec['K']:.4f} pf {rec['K_phasefixed']:.4f} ({rec['seconds']:.0f} s)")


if __name__ == "__main__":
    for a in args:
        if a == "totals":
            _load("c6h_totals", "c6h/totals.py").main()
        else:
            globals()[f"sec_{a}"]()
