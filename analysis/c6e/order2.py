"""C6e: second-order Trotter error of the leak-free collective step vs N, and
the effect of the order of the 3L groups inside a step.

  python3 analysis/c6e/order2.py [n2] [n3] [n4s] [n4]

Treatment (A), mu = 0.3, dm21 = 0.3, dm31 = 1.0, t = 6, order 2 (palindromic
Strang: kinetic half-steps outermost, then the groups).  Exact reference from
the Fock sector (nbody.sector_H + first_quantized_isometry).

  n2:  N = 2, 11 modes (L = 28, 84 groups); Slater e e and e mu on (1,-1), (1,1).
  n3:  N = 3, 11 modes; the three L1f states (Z = (4,0), dim 243).
  n4s: N = 4, 5-mode grid (1,-1),(1,0),(1,1),(2,0),(2,1) (cheap; all orderings).
  n4:  N = 4, 11 modes, e e e e on (1,-1),(1,0),(1,1),(3,0) (Z = (6,0), dim 1776);
       orderings kg and gk only (about 0.15 s per factor; 169 factors per step).

Products compared at equal dt:
  collective/<ord>: EV._Collective with the groups in order <ord>:
     kg     (k outer, g inner; the default of qnu.evolution),
     gk     (g outer, k inner),
     stride (k -> s k mod L, s coprime to L, g inner),
     random (a fixed random permutation of the 3L groups, seed 0);
  pairwise: qnu.pairwise.PairwiseProduct, order 2, lexicographic pair order
     (err_A = error of the antisymmetric projection; the leak is listed);
  pairwise/layers-fixed: the same with the layered (1-factorization) pair order
     of L1h (its err_A is within 1% of the rotated "layers" schedule, L1h screen).
Section "<sec>pw" (e.g. n3pw) adds only the pairwise/layers-fixed runs.
Writes order2.json; plot.py draws c6e_order2.png/.pdf.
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
from qnu import twirl as TW, assembly as AY  # noqa: E402

SECTIONS = sys.argv[1:] or ["n2", "n3", "n4s", "n4"]
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
T = 6.0
OUT = os.path.join(HERE, "order2.json")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
M11 = grid.modes(3, True)
M5 = [(1, -1), (1, 0), (1, 1), (2, 0), (2, 1)]


def save():
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1, default=float)


def log(*a):
    print(*a, flush=True)


def group_order(name, L):
    idx = [(k, g) for k in range(L) for g in range(TW.N_GROUPS)]       # default position = 3k + g
    if name == "kg":
        keys = idx
    elif name == "gk":
        keys = [(k, g) for g in range(TW.N_GROUPS) for k in range(L)]
    elif name == "stride":
        s = next(s for s in range(int(L ** 0.5) + 1, L) if math.gcd(s, L) == 1)
        keys = [((s * j) % L, g) for j in range(L) for g in range(TW.N_GROUPS)]
    elif name == "random":
        keys = [idx[i] for i in np.random.default_rng(0).permutation(len(idx))]
    else:
        raise ValueError(name)
    return [3 * k + g for k, g in keys]


def exact(m, N, psi0, dE=None):
    """Exact psi(T) via the Fock sector of the (common) sector of the columns of psi0."""
    M = len(m)
    n = 3 * M
    T0 = psi0[:, 0].reshape((n,) * N)
    occ = np.unravel_index(np.argmax(np.abs(T0)), T0.shape)
    Z = tuple(int(x) for x in np.sum([m[o % M] for o in occ], axis=0))
    H_S, S = NB.sector_H(m, P, N, Z, dE_tol=dE)
    Q = NB.first_quantized_isometry(S)
    v0 = Q.conj().T @ psi0
    assert np.allclose(np.linalg.norm(v0, axis=0), 1.0), "initial states not in one sector"
    BE = EV.BlockEvolver(H_S)
    return Q @ np.stack([BE.evolve(v0[:, i], T) for i in range(v0.shape[1])], axis=1), Z, S.dim


def slaters(m, N, specs):
    M = len(m)
    zi = {tuple(z): i for i, z in enumerate(m)}
    cols = []
    for zs, flav, gate in specs:
        orb = tuple(sorted(f * M + zi[z] for z, f in zip(zs, flav)))
        cols.append(AY.slater_state(orb, 3 * M, gate, M))
    return np.stack(cols, axis=1)


def study(tag, m, N, psi0, dts, orders, pairwise=True, pw_cycles=("none",)):
    t0 = time.time()
    ex, Z, dim = exact(m, N, psi0)
    tw = TW.build_twirl(m)
    out = res.get(tag) or dict(N=N, M=len(m), sector=Z, sector_dim=dim, L=tw.L, n_groups=tw.n_groups, runs={})
    log(f"[{tag}] N={N}, M={len(m)}, sector {Z} dim {dim}, L={tw.L}; exact {time.time()-t0:.0f} s")
    C = EV._Collective(m, P, N, tw)
    base = list(C.groups)
    for name in orders:
        C.groups = [base[i] for i in group_order(name, tw.L)]
        rows = {}
        for dt in dts:
            n = int(round(T / dt))
            t0 = time.time()
            v = C.run(psi0, T, n, 2)
            err = float(np.linalg.norm(v - ex, axis=0).max())
            lk = float(np.linalg.norm(v - EV.apply_antisymmetrizer(v, 3 * len(m), N), axis=0).max())
            rows[str(dt)] = dict(n_steps=n, err_T=err, leak_T=lk)
            log(f"[{tag}] collective/{name:6s} dt={dt:<5} err {err:.3e} leak {lk:.1e}  {time.time()-t0:.0f} s")
            out["runs"][f"collective/{name}"] = rows
            save_part(tag, out)
    pw = PW.PairwiseProduct(m, P, N) if pairwise else None
    for cyc in (pw_cycles if pairwise else ()):
        rows = {}
        for dt in dts:
            n = int(round(T / dt))
            t0 = time.time()
            v = pw.run(psi0, T, n, order=2, cycle=cyc)
            A = pw.to_vector(pw.antisymmetrize(pw.to_tensor(v)))
            rows[str(dt)] = dict(n_steps=n, errA_T=float(np.linalg.norm(A - ex, axis=0).max()),
                                 err_T=float(np.linalg.norm(v - ex, axis=0).max()),
                                 leak_T=float(np.linalg.norm(v - A, axis=0).max()))
            log(f"[{tag}] pairwise/{cyc:7s}  dt={dt:<5} err_A {rows[str(dt)]['errA_T']:.3e} "
                f"err {rows[str(dt)]['err_T']:.3e} leak {rows[str(dt)]['leak_T']:.1e}  {time.time()-t0:.0f} s")
        out["runs"]["pairwise" if cyc == "none" else f"pairwise/{cyc}"] = rows
        save_part(tag, out)
    return out


def save_part(tag, out):
    res[tag] = out
    save()


ORDERS = ["kg", "gk", "stride", "random"]
DTS = [0.4, 0.2, 0.1, 0.05]
R2 = 1 / math.sqrt(2)
VG = np.array([[R2, -R2, 0], [R2, R2, 0], [0, 0, 1]], dtype=complex)

PWONLY = {s[:-2] for s in SECTIONS if s.endswith("pw")}   # e.g. "n3pw": pairwise layered order only
SECTIONS = SECTIONS + sorted(PWONLY)


def kw(sec, default_orders):
    if sec in PWONLY:
        return dict(orders=[], pw_cycles=("layers-fixed",))
    return dict(orders=default_orders, pw_cycles=("none", "layers-fixed"))


if "n2" in SECTIONS:
    psi0 = slaters(M11, 2, [([(1, -1), (1, 1)], (0, 0), None), ([(1, -1), (1, 1)], (0, 1), None),
                            ([(1, -1), (1, 1)], (0, 0), VG)])
    study("n2", M11, 2, psi0, DTS, **kw("n2", ORDERS))

if "n3" in SECTIONS:
    lo = [(1, -1), (1, 1), (2, 0)]
    psi0 = slaters(M11, 3, [(lo, (0, 0, 0), None), (lo, (0, 0, 1), None), (lo, (0, 0, 0), VG)])
    study("n3", M11, 3, psi0, DTS, **kw("n3", ORDERS))

if "n4s" in SECTIONS:
    psi0 = slaters(M5, 4, [([(1, 0), (2, 1), (1, -1), (2, 0)], (0, 0, 0, 0), None)])
    study("n4s", M5, 4, psi0, DTS, **kw("n4s", ORDERS))

if "n4" in SECTIONS:
    psi0 = slaters(M11, 4, [([(1, -1), (1, 0), (1, 1), (3, 0)], (0, 0, 0, 0), None)])
    study("n4", M11, 4, psi0, [0.4, 0.2, 0.1], **kw("n4", ["kg", "gk"]))

log("done")
