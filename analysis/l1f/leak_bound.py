"""L1f: leak and accuracy of the pairwise product with Strang and the relabeling
twirl (option 3 of the (B) decision C6f).

  python3 analysis/l1f/leak_bound.py [n3] [n4]

n3: N = 3 on 11 modes, t in [0, 6], three Slater states on the modes
    (1,-1), (1,1), (2,0) (sector Z = (4,0), dim 243; the M1 sector Z = (3,0)
    does not distinguish the (B) windows), treatments (A) and (B) at
    dE_tol = 0, 0.3, 1.  Schemes: order 1, order 2, order 2 +
    twirl (and order 1 + twirl).  Per run: leak ||(1 - P_A) psi|| at every
    step (max over t and states), error in A and total error at t = 6 against
    the exact Fock-sector evolution.
n4: N = 4 on 11 modes (A_4 twirl, cycle 24), Slater e e e e on (1,-1), (1,0),
    (1,1), (3,0) (Z = (6,0), dim 1776), order 2 with and without twirl, (A) and
    (B) at dE_tol = 0.3.

Writes leak_bound.json; plot.py draws l1f_leak.png/.pdf.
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
from qnu import assembly as AY  # noqa: E402

SECTIONS = sys.argv[1:] or ["n3", "n4"]
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
T = 6.0
DTS = [0.4, 0.2, 0.1, 0.05]
SCHEMES = [(1, False), (1, True), (2, False), (2, True)]
CASES = {"A": None, "B0": 0.0, "B0.3": 0.3, "B1": 1.0}
OUT = os.path.join(HERE, "leak_bound.json")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}


def save():
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1, default=float)


def log(*a):
    print(*a, flush=True)


def scheme_name(order, twirl):
    return f"o{order}" + ("+twirl" if twirl else "")


def study(pw, psi0, exact_at, tag, n_cycle, schemes=SCHEMES, dts=DTS):
    """Run every scheme and dt; return {scheme: {dt: metrics}}."""
    out = {}
    ex = exact_at(T)
    for order, twirl in schemes:
        rows = {}
        for dt in dts:
            n = int(round(T / dt))
            series = []

            def cb(k, t, v):
                series.append((t, float(pw.leak(v).max())))
            t0 = time.time()
            v = pw.run(psi0, T, n, order=order, twirl=twirl, callback=cb)
            vt = pw.to_tensor(v)
            A = pw.to_vector(pw.antisymmetrize(vt))
            errA = np.linalg.norm(A - ex, axis=0)
            err = np.linalg.norm(v - ex, axis=0)
            lk = np.array([s[1] for s in series])
            # leak averaged over the last full relabeling cycle (twirl) / last step
            tail = lk[-n_cycle:] if twirl and n >= n_cycle else lk[-1:]
            rows[str(dt)] = dict(n_steps=n, leak_max=float(lk.max()), leak_T=float(lk[-1]),
                                 leak_tail_mean=float(tail.mean()),
                                 errA_T=float(errA.max()), err_T=float(err.max()),
                                 series_t=[s[0] for s in series], series_leak=lk.tolist())
            log(f"[{tag}] {scheme_name(order, twirl):9s} dt={dt:<5} n={n:4d}: leak max {lk.max():.2e}"
                f" (t=T {lk[-1]:.2e}), err_A(T) {errA.max():.2e}, err(T) {err.max():.2e}, {time.time()-t0:.0f} s")
        out[scheme_name(order, twirl)] = rows
        # slope of max leak vs dt
        d = np.array(dts)
        L = np.array([rows[str(x)]["leak_max"] for x in dts])
        if np.all(L > 1e-14):
            s = np.polyfit(np.log(d), np.log(L), 1)[0]
            log(f"[{tag}] {scheme_name(order, twirl)}: slope of max leak vs dt {s:.2f}")
            out[scheme_name(order, twirl) + ":slope"] = float(s)
    return out


if "n3" in SECTIONS:
    m = grid.modes(3, True)
    M, N = len(m), 3
    n_sp = 3 * M
    zi = {tuple(z): i for i, z in enumerate(m)}
    lo = [zi[(1, -1)], zi[(1, 1)], zi[(2, 0)]]
    R2 = 1 / math.sqrt(2)
    VG = np.array([[R2, -R2, 0], [R2, R2, 0], [0, 0, 1]], dtype=complex)
    STATES = {"eee": (tuple(lo), None), "eemu": ((lo[0], lo[1], M + lo[2]), None), "coh": (tuple(lo), VG)}
    psi0 = np.stack([AY.slater_state(o, n_sp, g, M) for o, g in STATES.values()], axis=1)
    Z = tuple(int(x) for x in np.sum([m[o % M] for o in lo], axis=0))
    res.setdefault("n3", {})["setup"] = dict(grid="11 modes", N=3, mu=P.mu, dm21=P.dm21, dm31=P.dm31,
                                             T=T, dts=DTS, states=list(STATES), sector=Z,
                                             cycle=PW.relabel_cycle(3))
    for case, dE in CASES.items():
        t0 = time.time()
        H_S, S = NB.sector_H(m, P, N, Z, dE_tol=dE)
        Q = NB.first_quantized_isometry(S)
        v0 = Q.conj().T @ psi0
        BE = EV.BlockEvolver(H_S)

        def exact_at(t, BE=BE, Q=Q, v0=v0):
            return Q @ np.stack([BE.evolve(v0[:, i], t) for i in range(v0.shape[1])], axis=1)
        pw = PW.PairwiseProduct(m, P, N, dE_tol=dE)
        # sanity: same Hamiltonian
        chk = np.linalg.norm(pw.to_vector(pw.apply_H(pw.to_tensor(psi0))) - Q @ (H_S @ v0))
        log(f"[n3 {case}] dE_tol={dE}: sector dim {S.dim}, |H_pw psi - H_sector psi| = {chk:.1e}, {time.time()-t0:.0f} s")
        res["n3"][case] = dict(dE_tol=dE, H_check=float(chk),
                               runs=study(pw, psi0, exact_at, f"n3 {case}", len(PW.relabel_cycle(3))))
        save()

if "n4" in SECTIONS:
    m = grid.modes(3, True)
    M, N = len(m), 4
    zi = {tuple(z): i for i, z in enumerate(m)}
    orb = tuple(sorted(zi[z] for z in [(1, -1), (1, 0), (1, 1), (3, 0)]))
    pw0 = PW.PairwiseProduct(m, P, N)
    v = np.zeros((pw0.n,) * N, complex)
    v[orb] = 1.0
    v = pw0.antisymmetrize(v)
    psi0 = pw0.to_vector(v / np.linalg.norm(v))[:, None]
    del pw0, v
    Z = tuple(int(x) for x in np.sum([m[o % M] for o in orb], axis=0))
    DT4 = [0.2, 0.1, 0.05]
    res.setdefault("n4", {})["setup"] = dict(grid="11 modes", N=4, T=T, dts=DT4, state="e e e e", sector=Z)
    for case, dE in (("A", None), ("B0.3", 0.3)):
        H_S, S = NB.sector_H(m, P, N, Z, dE_tol=dE)
        Q = NB.first_quantized_isometry(S)
        v0 = Q.conj().T @ psi0
        BE = EV.BlockEvolver(H_S)
        log(f"[n4 {case}] sector {Z} dim {S.dim}, |Q v0| = {np.linalg.norm(Q @ v0):.6f}")

        def exact_at(t, BE=BE, Q=Q, v0=v0):
            return Q @ BE.evolve(v0[:, 0], t)[:, None]
        pw = PW.PairwiseProduct(m, P, N, dE_tol=dE)
        res["n4"][case] = dict(dE_tol=dE, runs=study(pw, psi0, exact_at, f"n4 {case}",
                                                     len(PW.relabel_cycle(4)),
                                                     schemes=[(2, False), (2, True)], dts=DT4))
        save()
log("done")
