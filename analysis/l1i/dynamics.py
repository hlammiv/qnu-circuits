"""L1i: N = 5 dynamics of the pairwise Strang product with the zero-gate
schedules, against exact Fock-sector evolution (sector_pw.SectorPW).

  python3 analysis/l1i/dynamics.py g5|m11 [schedules] [dts] [cases]

g5:  5-mode grid (1,-1),(1,0),(1,1),(2,0),(2,1) (here (A) == (B)), sector
     Z = (7, 1) (all five modes filled), states e^5 and e^4 mu (mu on (2,1)).
m11: 11 modes (grid.modes(3, True)), sector Z = (6, 0) (Fock dim 2745; the
     smallest N = 5 sector in which (B) at dE_tol = 0, 0.3, 1 all differ), states
     e^5 and e^4 mu on (1,-2),(1,-1),(1,1),(1,2),(2,0) (mu on (2,0)); treatments
     (A) and (B) at dE_tol = 0.3.
Schedules: qnu.pairwise.pair_order_cycle names (none, layers-cyclic, a4,
a4-pal, alt = A_5 palindrome, 120 steps).
Metrics (as analysis/l1h): max over t in [0, 6] of the leak ||(1 - P_A) psi||
(every step, max over states), err_A = ||P_A psi(6) - psi_exact(6)||.
Writes dynamics_<section>.json.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, hamiltonians as HM, evolution as EV, nbody as NB, pairwise as PW  # noqa: E402
from sector_pw import SectorPW  # noqa: E402

SEC = sys.argv[1] if len(sys.argv) > 1 else "g5"
SCHED = sys.argv[2].split(",") if len(sys.argv) > 2 else ["none", "layers-cyclic", "a4", "a4-pal", "alt"]
DTS = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0.4, 0.2, 0.1, 0.05]
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
T = 6.0
N = 5
CASES = sys.argv[4].split(",") if len(sys.argv) > 4 else None
OUT = os.path.join(HERE, f"dynamics_{SEC}" + (f"_{'_'.join(CASES)}" if CASES else "") + ".json")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}


def log(*a):
    print(*a, flush=True)


def setup(m, Z, states, dE):
    M = len(m)
    zi = {tuple(z): i for i, z in enumerate(m)}
    sp_ = SectorPW(m, P, N, Z, dE_tol=dE)
    H_S, S = NB.sector_H(m, P, N, Z, dE_tol=dE)
    Q = sp_.set_isometry(S)
    v0 = np.zeros((S.dim, len(states)), complex)
    for k, (orb_modes, flav) in enumerate(states):
        orb = sorted(f * M + zi[z] for z, f in zip(orb_modes, flav))
        v0[S.index(orb), k] = 1.0
    psi0 = Q @ v0
    chk = float(np.linalg.norm(sp_.apply_H(psi0) - Q @ (H_S @ v0)))
    BE = EV.BlockEvolver(H_S)
    ex = Q @ np.stack([BE.evolve(v0[:, i], T) for i in range(v0.shape[1])], axis=1)
    return sp_, psi0, ex, dict(sector=list(Z), dim=S.dim, D=sp_.D, H_check=chk,
                               block_check=sp_.check_blocks(), norm0=float(np.linalg.norm(psi0[:, 0])))


def study(sp_, psi0, ex, tag, out):
    for name in SCHED:
        rows = out.setdefault(name, {})
        for dt in DTS:
            if str(dt) in rows:
                continue
            n = int(round(T / dt))
            series = []

            def cb(k, t, v):
                series.append(float(sp_.leak(v).max()))
            t0 = time.time()
            v = sp_.run(psi0, T, n, order=2, cycle=name, callback=cb)
            A = sp_.Q @ (sp_.QH @ v)
            errA = float(np.linalg.norm(A - ex, axis=0).max())
            err = float(np.linalg.norm(v - ex, axis=0).max())
            lk = np.array(series)
            rows[str(dt)] = dict(n_steps=n, cycle_len=len(PW.pair_order_cycle(N, name)), leak_max=float(lk.max()),
                                 leak_T=float(lk[-1]), errA_T=errA, err_T=err, series_leak=lk.tolist())
            log(f"[{tag}] {name:13s} dt={dt:<5} n={n:4d}: leak max {lk.max():.2e} (t=T {lk[-1]:.2e}),"
                f" err_A {errA:.2e}, err {err:.2e}, {time.time()-t0:.0f} s")
            with open(OUT, "w") as fh:
                json.dump(res, fh, indent=1)


if SEC == "g5":
    m = [(1, -1), (1, 0), (1, 1), (2, 0), (2, 1)]
    states = [(m, [0] * 5), (m, [0, 0, 0, 0, 1])]
    cases = [("A", None)]
    Z = (7, 1)
else:
    m = grid.modes(3, True)
    om = [(1, -2), (1, -1), (1, 1), (1, 2), (2, 0)]
    states = [(om, [0] * 5), (om, [0, 0, 0, 0, 1])]
    cases = [("A", None), ("B0.3", 0.3)]
    Z = (6, 0)
for case, dE in cases:
    if CASES and case not in CASES:
        continue
    sp_, psi0, ex, info = setup(m, Z, states, dE)
    log(f"[{SEC} {case}] {info}")
    res.setdefault(case, dict(dE_tol=dE, setup=info, runs={}))
    res[case]["setup"] = info
    study(sp_, psi0, ex, f"{SEC} {case}", res[case]["runs"])
log("done")
