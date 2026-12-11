"""L1h: shorter relabeling schedules for the pairwise Strang product, N >= 3.

  python3 analysis/l1h/schedules.py [screen] [n4] [n3]

screen: N = 4 on the 5-mode grid (1,-1),(1,0),(1,1),(2,0),(2,1), treatment (A)
        (on this grid (B) == (A)), Slater e e e e on (1,0),(2,1),(1,-1),(2,0);
        every schedule, dt = 0.4 .. 0.05.
n4:     N = 4 on 11 modes, Slater e e e e on (1,-1),(1,0),(1,1),(3,0)
        (Z = (6,0), dim 1776; the L1f setup), (A) and (B) at dE_tol = 0.3.
n3:     N = 3 on 11 modes, the three L1f Slater states (Z = (4,0), dim 243),
        (A) and (B) at dE_tol = 0.3: "layers" vs the C3 twirl ("alt").

Schedules (qnu.pairwise.pair_order_cycle unless noted):
  none           fixed lexicographic pair order (plain Strang)
  alt            A_N relabelings, palindromic (24 steps at N = 4; C3, 6 at N = 3)
  layers         1-factorization layers, layer order rotated, palindromic (6 steps)
  layers-cyclic  the 3 rotations without the palindrome
  layers-fixed   layered order, no rotation
  A4-V4          A_4 ordered by V_4 cosets, palindromic (24)
  D4             dihedral relabelings (incl. odd ones), palindromic (16)
  V4             Klein relabelings, palindromic (8)
  C4             4-cycle relabelings, palindromic (8)
  random-A4      an independent random A_4 relabeling every step (seed 0)
Metrics: max over t in [0, 6] of the leak ||(1 - P_A) psi||, error in A
||P_A psi(6) - psi_exact(6)|| and total error at t = 6 (exact: Fock sector).
Writes schedules.json; plot.py draws l1h_schedules.png/.pdf.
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

SECTIONS = sys.argv[1:] or ["screen", "n4", "n3"]
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
T = 6.0
OUT = os.path.join(HERE, "schedules.json")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}

V4 = [(0, 1, 2, 3), (1, 0, 3, 2), (2, 3, 0, 1), (3, 2, 1, 0)]
C3 = [(0, 1, 2, 3), (1, 2, 0, 3), (2, 0, 1, 3)]


def compose(a, b):                      # (a o b)(i) = a[b[i]]
    return tuple(a[i] for i in b)


A4V4 = [compose(v, c) for c in C3 for v in V4]
D4 = [(0, 1, 2, 3), (1, 2, 3, 0), (2, 3, 0, 1), (3, 0, 1, 2),
      (0, 3, 2, 1), (1, 0, 3, 2), (2, 1, 0, 3), (3, 2, 1, 0)]
C4 = D4[:4]


def cycle_of(name, N, n_steps):
    if name in ("none", "alt", "layers", "layers-cyclic", "layers-fixed"):
        return name
    pal = {"A4-V4": A4V4, "D4": D4, "V4": V4, "C4": C4}
    if name in pal:
        G = pal[name]
        return G + G[::-1]
    if name == "random-A4":
        G = PW.alternating_group(N)
        rng = np.random.default_rng(0)
        return [G[i] for i in rng.integers(len(G), size=n_steps)]
    raise ValueError(name)


def save():
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1, default=float)


def log(*a):
    print(*a, flush=True)


def study(pw, psi0, ex, tag, schedules, dts):
    out = {}
    for name in schedules:
        rows = {}
        for dt in dts:
            n = int(round(T / dt))
            cyc = cycle_of(name, pw.N, n)
            series = []

            def cb(k, t, v):
                series.append(float(pw.leak(v).max()))
            t0 = time.time()
            v = pw.run(psi0, T, n, order=2, cycle=cyc, callback=cb)
            A = pw.to_vector(pw.antisymmetrize(pw.to_tensor(v)))
            errA = float(np.linalg.norm(A - ex, axis=0).max())
            err = float(np.linalg.norm(v - ex, axis=0).max())
            lk = np.array(series)
            rows[str(dt)] = dict(n_steps=n, leak_max=float(lk.max()), leak_T=float(lk[-1]),
                                 errA_T=errA, err_T=err, series_leak=lk.tolist())
            log(f"[{tag}] {name:13s} dt={dt:<5} n={n:4d}: leak max {lk.max():.2e} (t=T {lk[-1]:.2e}),"
                f" err_A {errA:.2e}, err {err:.2e}, {time.time()-t0:.0f} s")
        out[name] = rows
    return out


def setup(m, N, orb_modes, dE):
    """Slater e...e on the given modes; exact evolution in its sector."""
    M = len(m)
    zi = {tuple(z): i for i, z in enumerate(m)}
    orb = tuple(sorted(zi[z] for z in orb_modes))
    pw = PW.PairwiseProduct(m, P, N, dE_tol=dE)
    v = np.zeros((pw.n,) * N, complex)
    v[orb] = 1.0
    v = pw.antisymmetrize(v)
    psi0 = pw.to_vector(v / np.linalg.norm(v))[:, None]
    del v
    Z = tuple(int(x) for x in np.sum([m[o % M] for o in orb], axis=0))
    H_S, S = NB.sector_H(m, P, N, Z, dE_tol=dE)
    Q = NB.first_quantized_isometry(S)
    v0 = Q.conj().T @ psi0
    chk = float(np.linalg.norm(pw.to_vector(pw.apply_H(pw.to_tensor(psi0))) - Q @ (H_S @ v0)))
    ex = Q @ EV.BlockEvolver(H_S).evolve(v0[:, 0], T)[:, None]
    return pw, psi0, ex, dict(sector=Z, dim=S.dim, H_check=chk, norm_Qv0=float(np.linalg.norm(Q @ v0)))


ALL = ["none", "alt", "layers", "layers-cyclic", "layers-fixed", "A4-V4", "D4", "V4", "C4", "random-A4"]

if "screen" in SECTIONS:
    m = [(1, -1), (1, 0), (1, 1), (2, 0), (2, 1)]
    pw, psi0, ex, info = setup(m, 4, [(1, 0), (2, 1), (1, -1), (2, 0)], None)
    log(f"[screen] 5 modes, N=4, (A): {info}")
    res["screen"] = dict(setup=dict(grid=m, N=4, case="A", **info),
                         runs=study(pw, psi0, ex, "screen", ALL, [0.4, 0.2, 0.1, 0.05]))
    save()

if "n4" in SECTIONS:
    m = grid.modes(3, True)
    res.setdefault("n4", {})
    for case, dE in (("A", None), ("B0.3", 0.3)):
        pw, psi0, ex, info = setup(m, 4, [(1, -1), (1, 0), (1, 1), (3, 0)], dE)
        log(f"[n4 {case}] 11 modes: {info}")
        res["n4"][case] = dict(dE_tol=dE, setup=info, runs=study(
            pw, psi0, ex, f"n4 {case}", ["none", "alt", "layers", "layers-cyclic", "D4"],
            [0.4, 0.2, 0.1, 0.05]))
        save()
        del pw, psi0, ex

if "n3" in SECTIONS:
    m = grid.modes(3, True)
    M, N = len(m), 3
    zi = {tuple(z): i for i, z in enumerate(m)}
    lo = [zi[(1, -1)], zi[(1, 1)], zi[(2, 0)]]
    R2 = 1 / math.sqrt(2)
    VG = np.array([[R2, -R2, 0], [R2, R2, 0], [0, 0, 1]], dtype=complex)
    STATES = {"eee": (tuple(lo), None), "eemu": ((lo[0], lo[1], M + lo[2]), None), "coh": (tuple(lo), VG)}
    psi0 = np.stack([AY.slater_state(o, 3 * M, g, M) for o, g in STATES.values()], axis=1)
    Z = tuple(int(x) for x in np.sum([m[o % M] for o in lo], axis=0))
    res.setdefault("n3", {})
    for case, dE in (("A", None), ("B0.3", 0.3)):
        H_S, S = NB.sector_H(m, P, N, Z, dE_tol=dE)
        Q = NB.first_quantized_isometry(S)
        v0 = Q.conj().T @ psi0
        BE = EV.BlockEvolver(H_S)
        ex = Q @ np.stack([BE.evolve(v0[:, i], T) for i in range(v0.shape[1])], axis=1)
        pw = PW.PairwiseProduct(m, P, N, dE_tol=dE)
        res["n3"][case] = dict(dE_tol=dE, sector=Z, dim=S.dim, runs=study(
            pw, psi0, ex, f"n3 {case}", ["none", "alt", "layers", "layers-cyclic"],
            [0.4, 0.2, 0.1, 0.05]))
        save()
log("done")
