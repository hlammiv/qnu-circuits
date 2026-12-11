"""L1c: the assembled treatment-(B) Trotter circuit (qnu.assembly_b), verified
and costed.

  python3 analysis/l1c/l1c.py [verify] [runs] [n4run] [costs] [gk]

Run from the qnu-circuits root, one section at a time if memory is tight.

verify  N = 3 (11 modes; the three L1f states, Z = (4,0)) at dE_tol = 0, 0.3, 1,
        NT and FT circuits, cycle "layers-cyclic", dt = 0.1, order 2:
        the whole circuit (prep, frames, 3 steps) with the plain sparse
        simulator vs the compiled simulator vs PairwiseProduct.run;
        N = 4 (11 modes; e e e e on (1,-1),(1,0),(1,1),(3,0), Z = (6,0)):
        one step with the plain simulator (NT), 3 steps compiled vs classical.
runs    N = 3, t in [0, 6], dt = 0.2, 0.1, 0.05, cycles "layers-cyclic" and
        "alt" (= the L1f C3 twirl): circuit (compiled simulator) vs classical
        product at every step, max leak over the run, err_A and err at t = 6
        against the exact Fock-sector evolution.
n4run   N = 4, dE_tol = 0.3, layers-cyclic, dt = 0.2, 0.1 (L1h setup).
costs   census per Trotter step (average over one relabeling cycle) and
        offset, N = 3, 4, dE_tol = 0, 0.3, 1, NT and FT.
gk      (A) collective step (qnu.assembly, M1) per-step census for the
        orderings kg and gk, N = 3, orders 1 and 2, NT and FT.

Writes l1c.json; plot.py draws l1c.png/.pdf.
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, hamiltonians as HM, evolution as EV, nbody as NB, pairwise as PW  # noqa: E402
from qnu import assembly as AY, assembly_b as AB, twirl as TW  # noqa: E402

SECTIONS = sys.argv[1:] or ["verify", "runs", "n4run", "costs", "gk"]
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
T = 6.0
M11 = grid.modes(3, True)
M = len(M11)
ZI = {tuple(z): i for i, z in enumerate(M11)}
WINDOWS = [0.0, 0.3, 1.0]
OUT = os.path.join(HERE, "l1c.json")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
R2 = 1 / math.sqrt(2)
VG = np.array([[R2, -R2, 0], [R2, R2, 0], [0, 0, 1]], dtype=complex)
LO3 = sorted([ZI[(1, -1)], ZI[(1, 1)], ZI[(2, 0)]])
STATES3 = {"eee": (tuple(LO3), None), "eemu": ((LO3[0], LO3[1], M + LO3[2]), None),
           "coh": (tuple(LO3), VG)}
ORB4 = tuple(sorted(ZI[z] for z in [(1, -1), (1, 0), (1, 1), (3, 0)]))
W_CACHE = {}


def save():
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1, default=float)


def log(*a):
    print(*a, flush=True)


def build(N, dt, dE, mode="nt", cycle="layers-cyclic", gate=None):
    return AB.build_assembly_b(M11, P, N, dt, dE, order=2, mode=mode, cycle=cycle,
                               flavor_gate=gate, W_cache=W_CACHE)


def states3():
    """(rows per gate group, psi0 columns): eee/eemu without gate, coh with VG."""
    return np.stack([AY.slater_state(o, 3 * M, g, M) for o, g in STATES3.values()], axis=1)


def run3(dt, dE, mode, n_steps, cycle="layers-cyclic", direct=0, record=None):
    """Circuit outputs for the three L1f states (two builds: with and without
    the orbital flavor gate).  Returns (compiled {j: states}, direct states or
    None, prep error, prep leak)."""
    a0 = build(3, dt, dE, mode, cycle)
    a1 = build(3, dt, dE, mode, cycle, gate=VG)
    out_c, out_d, perr, pleak = {}, [], 0.0, 0.0
    psi0 = states3()
    cols = {"plain": [0, 1], "gate": [2]}
    for name, asm in (("plain", a0), ("gate", a1)):
        orbs = [list(STATES3)[i] for i in cols[name]]
        rows0 = AB.sorted_rows_b(asm, [STATES3[s][0] for s in orbs])
        r = AB.run_compiled(asm, n_steps, rows0=rows0, record=record)
        assert r["piece_leak"] < 1e-24, r["piece_leak"]
        perr = max(perr, float(np.abs(r["prep_state"] - psi0[:, cols[name]]).max()))
        pleak = max(pleak, float(r["prep_leak"].max()))
        for j, v in r["states"].items():
            out_c.setdefault(j, [None] * 3)
            for c, i in enumerate(cols[name]):
                out_c[j][i] = v[:, c]
        if direct:
            v, lk = AB.run_direct(asm, direct, rows0)
            out_d.append((cols[name], v, lk))
    states = {j: np.stack(v, axis=1) for j, v in out_c.items()}
    dstate = None
    if direct:
        dstate = np.zeros_like(psi0)
        dleak = np.zeros(3)
        for cl, v, lk in out_d:
            dstate[:, cl] = v
            dleak[cl] = lk
        dstate = (dstate, dleak)
    return states, dstate, perr, pleak, a0


def exact_fn(N, psi0, dE):
    n = 3 * M
    T0 = psi0[:, 0].reshape((n,) * N)
    occ = np.unravel_index(np.argmax(np.abs(T0)), T0.shape)
    Z = tuple(int(x) for x in np.sum([M11[o % M] for o in occ], axis=0))
    H_S, S = NB.sector_H(M11, P, N, Z, dE_tol=dE)
    Q = NB.first_quantized_isometry(S)
    v0 = Q.conj().T @ psi0
    assert np.allclose(np.linalg.norm(v0, axis=0), 1.0)
    BE = EV.BlockEvolver(H_S)
    return (lambda t: Q @ np.stack([BE.evolve(v0[:, i], t) for i in range(v0.shape[1])], axis=1)), Z, S.dim


# ----------------------------------------------------------------------------
if "verify" in SECTIONS:
    out = res.setdefault("verify", {})
    psi0 = states3()
    for dE in WINDOWS:
        for mode in ("nt", "ft"):
            t0 = time.time()
            ns = 3
            st, (dv, dl), perr, pleak, asm = run3(0.1, dE, mode, ns, direct=ns)
            cl = AB.classical_states(asm, psi0, ns)
            e_cl = max(float(np.abs(st[j] - cl[j]).max()) for j in range(ns + 1))
            e_dir = float(np.abs(dv - st[ns]).max())
            e_dir_cl = float(np.abs(dv - cl[ns]).max())
            key = f"N3/{dE}/{mode}"
            out[key] = dict(steps=ns, compiled_vs_classical=e_cl, direct_vs_compiled=e_dir,
                            direct_vs_classical=e_dir_cl, direct_leak=float(dl.max()),
                            prep_err=perr, prep_leak=pleak, k=asm.k)
            log(f"[verify {key}] {ns} steps: direct-classical {e_dir_cl:.1e}, direct-compiled "
                f"{e_dir:.1e}, compiled-classical (all j) {e_cl:.1e}, leak {dl.max():.1e}, "
                f"prep {perr:.1e}/{pleak:.1e}, k={asm.k}, {time.time() - t0:.0f} s")
            save()
    psi4 = AY.slater_state(ORB4, 3 * M)[:, None]
    for dE in WINDOWS:
        t0 = time.time()
        asm = build(4, 0.1, dE)
        rows0 = AB.sorted_rows_b(asm, [ORB4])
        r = AB.run_compiled(asm, 3, rows0=rows0)
        cl = AB.classical_states(asm, psi4, 3)
        e_cl = max(float(np.abs(r["states"][j] - cl[j]).max()) for j in range(4))
        d = {}
        if dE == 0.3:
            v, lk = AB.run_direct(asm, 1, rows0)
            d = dict(direct_vs_classical_1step=float(np.abs(v - cl[1]).max()),
                     direct_leak=float(lk.max()))
        key = f"N4/{dE}/nt"
        out[key] = dict(steps=3, compiled_vs_classical=e_cl, piece_leak=r["piece_leak"],
                        prep_err=float(np.abs(r["prep_state"] - psi4).max()),
                        prep_leak=float(r["prep_leak"].max()), k=asm.k, **d)
        log(f"[verify {key}] {out[key]}  {time.time() - t0:.0f} s")
        save()

if "runs" in SECTIONS:
    out = res.setdefault("runs", {})
    psi0 = states3()
    for dE in WINDOWS:
        ex_at, Z, dim = exact_fn(3, psi0, dE)
        ex = ex_at(T)
        pw = PW.PairwiseProduct(M11, P, 3, dE_tol=dE)
        for cycle in ("layers-cyclic", "alt"):
            for dt in (0.2, 0.1, 0.05):
                t0 = time.time()
                n = int(round(T / dt))
                st, _, _, _, asm = run3(dt, dE, "nt", n, cycle)
                cl = AB.classical_states(asm, psi0, n)
                diff = max(float(np.abs(st[j] - cl[j]).max()) for j in range(n + 1))
                leak = [float(pw.leak(pw.to_tensor(st[j])).max()) for j in range(1, n + 1)]
                A = pw.to_vector(pw.antisymmetrize(pw.to_tensor(st[n])))
                errA = float(np.linalg.norm(A - ex, axis=0).max())
                err = float(np.linalg.norm(st[n] - ex, axis=0).max())
                key = f"N3/{dE}/{cycle}/{dt}"
                out[key] = dict(n_steps=n, circuit_vs_classical=diff, leak_max=max(leak),
                                errA_T=errA, err_T=err, sector=Z, dim=dim,
                                leak_series=leak)
                log(f"[runs {key}] circ-classical {diff:.1e}  leak max {max(leak):.2e}  "
                    f"err_A(6) {errA:.2e}  err(6) {err:.2e}  {time.time() - t0:.0f} s")
                save()

if "n4run" in SECTIONS:
    out = res.setdefault("n4run", {})
    psi4 = AY.slater_state(ORB4, 3 * M)[:, None]
    dE = 0.3
    ex_at, Z, dim = exact_fn(4, psi4, dE)
    ex = ex_at(T)
    pw = PW.PairwiseProduct(M11, P, 4, dE_tol=dE)
    for dt in (0.2, 0.1):
        t0 = time.time()
        n = int(round(T / dt))
        asm = build(4, dt, dE)
        leak, diff = [], [0.0]
        cl = AB.classical_states(asm, psi4, n)

        def cb(j, v):
            leak.append(float(pw.leak(pw.to_tensor(v)).max()))
            diff[0] = max(diff[0], float(np.abs(v - cl[j]).max()))
        r = AB.run_compiled(asm, n, rows0=AB.sorted_rows_b(asm, [ORB4]), record=[n], callback=cb)
        v = r["states"][n]
        A = pw.to_vector(pw.antisymmetrize(pw.to_tensor(v)))
        key = f"N4/{dE}/layers-cyclic/{dt}"
        out[key] = dict(n_steps=n, circuit_vs_classical=diff[0], leak_max=max(leak),
                        errA_T=float(np.linalg.norm(A - ex)), err_T=float(np.linalg.norm(v - ex)),
                        sector=Z, dim=dim, leak_series=leak)
        log(f"[n4run {key}] circ-classical {diff[0]:.1e}  leak max {max(leak):.2e}  "
            f"err_A(6) {out[key]['errA_T']:.2e}  {time.time() - t0:.0f} s")
        save()

if "costs" in SECTIONS:
    out = res.setdefault("costs", {})
    for N in (3, 4):
        for dE in WINDOWS:
            for mode in ("nt", "ft"):
                key = f"N{N}/{dE}/{mode}"
                if key in out:
                    continue
                t0 = time.time()
                asm = build(N, 0.1, dE, mode)
                c = AB.census_per_step(asm)
                c["pairs_per_step"] = asm.info["pairs_per_step"]
                pt = {f: TW.census(TW.merge_1q(p.circuit)) for f, p in asm.pair_terms.items()}
                kin = TW.census(TW.merge_1q(asm.kin_circuit(1.0)))
                c["pair_term"] = {str(f): {kk: pt[f][kk] for kk in ("sum", "T", "rot", "fix",
                                                                    "units_ii", "depth2")}
                                  for f in pt}
                c["K"] = {kk: kin[kk] for kk in ("sum", "T", "rot", "fix", "units_ii")}
                out[key] = c
                ps = c["per_step"]
                log(f"[costs {key}] per step: SUM {ps['sum']:.0f} depth2 {ps['depth2']:.0f} "
                    f"T {ps['T']:.0f} T-depth {ps['t_depth']:.0f} rot {ps['rot']:.0f} fix {ps['fix']:.0f} "
                    f"units_ii {ps['units_ii']:.0f}; offset SUM {c['offset']['sum']:.0f} "
                    f"T {c['offset']['T']:.0f}; k = {c['qutrits']} (anc {c['ancillas']}, touched "
                    f"{c['qutrits_touched']})  {time.time() - t0:.0f} s")
                save()

if "gk" in SECTIONS:
    out = res.setdefault("gk", {})
    tw = TW.build_twirl(M11)
    Wd = {}
    for mode in ("nt", "ft"):
        Wd[mode] = TW.build_W(tw, mode)
        for order in (1, 2):
            for ordering in ("kg", "gk"):
                key = f"N3/o{order}/{mode}/{ordering}"
                if key in out:
                    continue
                t0 = time.time()
                asm = AY.build_assembly(M11, P, 3, 0.1, order=order, mode=mode, tw=tw, Wd=Wd[mode],
                                        ordering=ordering)
                from qnu.qutrit_sim import Circuit
                step = Circuit(asm.k).extend(asm.kin_full).extend(asm.body())
                c = TW.census(TW.merge_1q(step))
                out[key] = {kk: c[kk] for kk in ("sum", "depth2", "T", "t_depth", "rot", "fix",
                                                 "units_ii")}
                out[key]["points"] = asm.info["points_per_step"]
                log(f"[gk {key}] {out[key]}  {time.time() - t0:.0f} s")
                save()

log("done")
