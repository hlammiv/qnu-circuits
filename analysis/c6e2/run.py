"""C6e2: extension of C6e to smaller dt, more orderings, treatment (B) at
dE_tol = 0, and the first N = 5 numbers (11-mode grid).

  python3 analysis/c6e2/run.py <section> [product ...]

Sections (each writes results/<section>__<product>.json, one file per product,
so that independent products can run as separate processes):
  a4   N = 4, (A); e e e e on (1,-1),(1,0),(1,1),(3,0), Z = (6,0), dim 1776.
       products: coll-kg coll-gk coll-stride coll-random pw-none pw-layers-cyclic
       dt = 0.4, 0.2, 0.1, 0.05.
  b3   N = 3, (B) dE_tol = 0; the three L1f states, Z = (4,0), dim 243.
  b4   N = 4, (B) dE_tol = 0; the a4 state.
       products: coll-gk (twirl at dE_tol = 0) pw-none pw-layers-cyclic
       dt = 0.2, 0.1, 0.05.
  a5   N = 5, (A); e e e e e on (1,-1),(1,0),(1,1),(3,0),(2,0), Z = (8,0), dim 9120.
       dt = 0.4, 0.2, 0.1, 0.05 (b5, z5: 0.2, 0.1, 0.05).
  b5   N = 5, (B) dE_tol = 0.3, the a5 state; pairwise only (no twirl at dE_tol > 0).
  z5   N = 5, (B) dE_tol = 0, the a5 state; collective and pairwise.
  check  validates the fast products below against qnu (N = 3, a few steps).

mu = 0.3, dm21 = 0.3, dm31 = 1.0, t = 6, order 2 (palindromic Strang, kinetic
half-steps outermost).  Exact reference: Fock-sector evolution (nbody.sector_H;
BlockEvolver for N <= 4, expm_multiply for N = 5) mapped to the product space by
nbody.first_quantized_isometry.

Collective products: the factors of qnu.evolution._Collective (kinetic + 3L
groups); the group order is set HERE explicitly (kg / gk / stride / random as in
analysis/c6e/order2.py), independent of the library default.  They are applied
by FastCollective (same factors, same frame bookkeeping as _Collective.run, but
each one-body transform is N matrix products with an axis rotation, the group
basis changes use their 3 x (M x M) block structure, and the diagonal phases are
cached).  Pairwise: qnu.pairwise.PairwiseProduct schedules (cycle = "none",
"layers-cyclic", "alt"), applied with the exact block-sparse pair unitary.
Both are checked against the qnu implementations by the 'check' section.
"""
import json
import math
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from qnu import grid, hamiltonians as HM, evolution as EV, nbody as NB, pairwise as PW  # noqa: E402
from qnu import twirl as TW, assembly as AY  # noqa: E402
import fock as FK  # noqa: E402  (analysis/c6e2/fock.py)

P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
T = 6.0
M11 = grid.modes(3, True)
OUTDIR = os.path.join(HERE, "results")
R2 = 1 / math.sqrt(2)
VG = np.array([[R2, -R2, 0], [R2, R2, 0], [0, 0, 1]], dtype=complex)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- orderings
def group_order(name, L):
    idx = [(k, g) for k in range(L) for g in range(TW.N_GROUPS)]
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


# ---------------------------------------------------------------- fast kernels
def one_body(T_, U, N):
    """U applied to every axis of the (n,)*N tensor T_ (no batch axis).  Each
    product (rest, n) = X^T U^T also rotates the axes by one; N of them restore
    the order."""
    n = U.shape[0]
    X = T_.reshape(n, -1)
    UT = np.ascontiguousarray(U.T)
    for _ in range(N):
        X = (X.T @ UT).reshape(n, -1)
    return X.reshape(T_.shape)


def one_body_kron(T_, Q, N, nf=3):
    """Same for U = kron(1_nf, Q)."""
    M = Q.shape[0]
    n = nf * M
    QT = np.ascontiguousarray(Q.T)
    X = T_.reshape(nf, M, -1)
    for _ in range(N):
        Y = np.empty((X.shape[2], nf, M), dtype=complex)
        for f in range(nf):
            np.matmul(X[f].T, QT, out=Y[:, f, :])
        X = Y.reshape(nf, M, -1)
    return X.reshape(T_.shape)


class FastCollective:
    """The factors of an EV._Collective C, in the group order ``order``."""

    def __init__(self, C, order):
        self.C, self.N, self.n, self.M = C, C.N, C.n, C.M
        self.groups = [C.groups[i] for i in order]
        self.Q = []
        for g, R in self.groups:
            Q = R[:self.M, :self.M]
            assert np.allclose(R, np.kron(np.eye(3), Q))
            self.Q.append(Q)
        self._ph = {}

    def phase(self, g, tau):
        key = (g, round(tau, 15))
        if key not in self._ph:
            self._ph[key] = np.exp(-1j * tau * self.C.theta * self.C.E[g])
        return self._ph[key]

    def run1(self, psi, t, n_steps, order=2):
        """psi: one product-space vector."""
        C, N = self.C, self.N
        T_ = np.asarray(psi, dtype=complex).reshape((self.n,) * N)
        dt = t / n_steps
        seq = EV._step_sequence(len(self.groups) + 1, order)
        Fq = None                 # frame: None = identity, else index of group
        for _ in range(n_steps):
            for term, frac in seq:
                tau = frac * dt
                if term == 0:
                    K = C._kin(tau)
                    if Fq is not None:
                        K = K @ np.kron(np.eye(3), self.Q[Fq])
                    T_ = one_body(T_, K, N)
                    Fq = None
                    continue
                i = term - 1
                g = self.groups[i][0]
                A = self.Q[i].conj().T if Fq is None else self.Q[i].conj().T @ self.Q[Fq]
                T_ = one_body_kron(T_, A, N)
                Fq = i
                T_ *= self.phase(g, tau)
        if Fq is not None:
            T_ = one_body_kron(T_, self.Q[Fq], N)
        return T_.reshape(-1)

    def run(self, psi, t, n_steps, order=2):
        psi = np.asarray(psi)
        if psi.ndim == 1:
            return self.run1(psi, t, n_steps, order)
        return np.stack([self.run1(psi[:, i], t, n_steps, order) for i in range(psi.shape[1])], axis=1)


class FastPairwise(PW.PairwiseProduct):
    """PairwiseProduct with the exact block-sparse pair unitary and the
    rotation-trick one-body kinetic factor (single vectors, no batch)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._BE = EV.BlockEvolver(sp.csr_matrix(self.h2), herm_tol=None)
        self._spc = {}

    def _Usp(self, tau):
        key = round(tau, 14)
        if key not in self._spc:
            U = sp.csr_matrix(self._BE.U(tau))
            U.eliminate_zeros()
            self._spc[key] = U
        return self._spc[key]

    def apply_seq(self, seq, dt, v):
        n, N = self.n, self.N
        for it in seq:
            if it[0] == "K":
                v = one_body(v, self._U("K", it[1] * dt), N)
            else:
                (i, j), w = it[1], it[2]
                U = self._Usp(w * dt)
                x = np.moveaxis(v, (i, j), (0, 1))
                sh = x.shape
                y = (U @ np.ascontiguousarray(x).reshape(n * n, -1)).reshape(sh)
                v = np.ascontiguousarray(np.moveaxis(y, (0, 1), (i, j)))
        return v

    def run(self, psi, t, n_steps, order=2, cycle="none"):
        psi = np.asarray(psi, dtype=complex)
        if psi.ndim == 2:
            return np.stack([self.run(psi[:, i], t, n_steps, order, cycle)
                             for i in range(psi.shape[1])], axis=1)
        v = psi.reshape((self.n,) * self.N)
        dt = t / n_steps
        for seq in self.schedule(n_steps, order, False, cycle):
            v = self.apply_seq(seq, dt, v)
        return v.reshape(-1)


# ---------------------------------------------------------------- states, exact
def slaters(m, N, specs):
    M = len(m)
    zi = {tuple(z): i for i, z in enumerate(m)}
    cols = []
    for zs, flav, gate in specs:
        orb = tuple(sorted(f * M + zi[z] for z, f in zip(zs, flav)))
        cols.append(AY.slater_state(orb, 3 * M, gate, M))
    return np.stack(cols, axis=1)


def exact_sector(m, N, Z, dE=None, psi0=None, sector_orbs=None):
    """Sector data: (S, v0 (dim_S, k), vT (dim_S, k)).  Initial states either as
    product-space columns psi0 or one Slater determinant sector_orbs."""
    H_S, S = NB.sector_H(m, P, N, Z, dE_tol=dE)
    if psi0 is None:
        v0 = S.basis_state(sector_orbs)[:, None].astype(complex)
    else:
        v0 = NB.first_quantized_isometry(S).conj().T @ psi0
        assert np.allclose(np.linalg.norm(v0, axis=0), 1.0), "initial states not in one sector"
    if S.dim <= 3000:
        BE = EV.BlockEvolver(H_S)
        vt = np.stack([BE.evolve(v0[:, i], T) for i in range(v0.shape[1])], axis=1)
    else:
        A = -1j * H_S.tocsc()
        vt = spla.expm_multiply(T * A, v0)
        vh = spla.expm_multiply(0.37 * T * A, v0)
        vh = spla.expm_multiply(0.63 * T * A, vh)
        log(f"exact: expm_multiply, |U(6) - U(0.63*6)U(0.37*6)| on psi0 = {np.linalg.norm(vt - vh):.1e}")
    return S, v0, vt


def setup(sec):
    m = M11
    zi = {tuple(z): i for i, z in enumerate(m)}
    psi0, orbs = None, None
    if sec in ("a4", "b4"):
        N, Z = 4, (6, 0)
        psi0 = slaters(m, 4, [([(1, -1), (1, 0), (1, 1), (3, 0)], (0, 0, 0, 0), None)])
        dE = None if sec == "a4" else 0
        dts = [0.4, 0.2, 0.1, 0.05] if sec == "a4" else [0.2, 0.1, 0.05]
    elif sec == "b3":
        N, Z = 3, (4, 0)
        lo = [(1, -1), (1, 1), (2, 0)]
        psi0 = slaters(m, 3, [(lo, (0, 0, 0), None), (lo, (0, 0, 1), None), (lo, (0, 0, 0), VG)])
        dE = 0
        dts = [0.2, 0.1, 0.05]
    elif sec in ("a5", "b5", "z5"):
        N, Z = 5, (8, 0)
        orbs = sorted(zi[z] for z in [(1, -1), (1, 0), (1, 1), (3, 0), (2, 0)])   # flavor e
        dE = {"a5": None, "b5": 0.3, "z5": 0}[sec]
        dts = [0.4, 0.2, 0.1, 0.05] if sec == "a5" else [0.2, 0.1, 0.05]
    else:
        raise ValueError(sec)
    S, v0, vt = exact_sector(m, N, Z, dE, psi0=psi0, sector_orbs=orbs)
    return dict(m=m, N=N, Z=Z, dE=dE, S=S, v0=v0, vt=vt, dim=S.dim, dts=dts)


def run_product(sec, prod, dts_only=None):
    """prod: coll-<ord> (product space, FastCollective), fcoll-<ord> (Fock space,
    FockCollective), pw-<cycle> (product space, FastPairwise), spw-<cycle>
    (product-space momentum sector, SectorPairwise)."""
    t0 = time.time()
    s = setup(sec)
    m, N, dE, S, v0, vt = s["m"], s["N"], s["dE"], s["S"], s["v0"], s["vt"]
    n = 3 * len(m)
    dts = dts_only or s["dts"]
    kind, arg = prod.split("-", 1)
    log(f"[{sec}/{prod}] N={N} Z={s['Z']} dim={s['dim']} dE={dE}; setup {time.time()-t0:.0f} s")
    out = dict(section=sec, product=prod, N=N, M=len(m), sector=s["Z"], sector_dim=s["dim"],
               dE_tol=dE, t=T, n_states=int(v0.shape[1]), runs={})
    os.makedirs(OUTDIR, exist_ok=True)
    tag = "" if dts_only is None else "__dt" + "_".join(str(d) for d in dts_only)
    fn = os.path.join(OUTDIR, f"{sec}__{prod}{tag}.json")
    if kind in ("coll", "fcoll"):
        tw = TW.build_twirl(m, dE)
        C = EV._Collective(m, P, N, tw, dE_tol=dE)
        order = group_order(arg, tw.L)
        out.update(L=tw.L, n_groups=tw.n_groups)
        if kind == "coll":
            Qi = NB.first_quantized_isometry(S)
            x0, ex = np.asarray(Qi @ v0), np.asarray(Qi @ vt)
            F = FastCollective(C, order)
        else:
            F = FK.FockCollective(C, order)
            idx = F.FS.index_occ(S.occ)
            x0 = np.zeros((F.FS.dim, v0.shape[1]), complex)
            ex = np.zeros_like(x0)
            x0[idx], ex[idx] = v0, vt
        log(f"[{sec}/{prod}] L={tw.L}, {tw.n_groups} groups; state dim {x0.shape[0]}")
    elif kind == "pw":
        Qi = NB.first_quantized_isometry(S)
        x0, ex = np.asarray(Qi @ v0), np.asarray(Qi @ vt)
        F = FastPairwise(m, P, N, dE_tol=dE)
    elif kind == "spw":
        F = FK.SectorPairwise(m, P, N, s["Z"], dE_tol=dE)
        x0, ex = F.from_sector(S, v0), F.from_sector(S, vt)
        log(f"[{sec}/{prod}] product-space sector dim {F.dim}")
    else:
        raise ValueError(prod)
    for dt in dts:
        ns = int(round(T / dt))
        t1 = time.time()
        if kind in ("coll", "fcoll"):
            v = F.run(x0, T, ns, 2)
        else:
            v = F.run(x0, T, ns, 2, cycle=arg)
        if kind == "fcoll":
            A = v                                    # antisymmetric by construction
        elif kind == "spw":
            A = F.antisymmetrize(v)
        else:
            A = antisym(v, n, N)
        row = dict(n_steps=ns,
                   errA_T=float(np.linalg.norm(A - ex, axis=0).max()),
                   err_T=float(np.linalg.norm(v - ex, axis=0).max()),
                   leak_T=float(np.linalg.norm(v - A, axis=0).max()),
                   norm_dev=float(np.abs(np.linalg.norm(v, axis=0) - 1).max()),
                   seconds=time.time() - t1)
        out["runs"][str(dt)] = row
        log(f"[{sec}/{prod}] dt={dt:<5} err {row['err_T']:.3e} err_A {row['errA_T']:.3e} "
            f"leak {row['leak_T']:.1e}  {row['seconds']:.0f} s ({row['seconds']/ns:.2f} s/step)")
        with open(fn, "w") as fh:
            json.dump(out, fh, indent=1, default=float)
    log(f"[{sec}/{prod}] done")


def antisym(v, n, N):
    return EV.apply_antisymmetrizer(v, n, N)


def check():
    """Fast products vs the qnu implementations, N = 3, 11 modes, a few steps."""
    m = M11
    lo = [(1, -1), (1, 1), (2, 0)]
    psi0 = slaters(m, 3, [(lo, (0, 0, 1), None), (lo, (0, 0, 0), VG)])
    for dE in (None, 0):
        tw = TW.build_twirl(m, dE)
        C = EV._Collective(m, P, 3, tw, dE_tol=dE)
        for name in ("kg", "gk", "random"):
            order = group_order(name, tw.L)
            F = FastCollective(C, order)
            base = list(C.groups)
            C.groups = [base[i] for i in order]
            ref = C.run(psi0, 0.6, 3, 2)
            C.groups = base
            got = F.run(psi0, 0.6, 3, 2)
            log(f"check coll dE={dE} {name}: |fast - qnu| = {np.abs(got - ref).max():.1e}")
    for dE in (None, 0.3):
        pw = PW.PairwiseProduct(m, P, 3, dE_tol=dE)
        F = FastPairwise(m, P, 3, dE_tol=dE)
        for cyc in ("none", "layers-cyclic", "alt"):
            ref = pw.run(psi0, 0.6, 3, order=2, cycle=cyc)
            got = F.run(psi0, 0.6, 3, 2, cycle=cyc)
            log(f"check pw dE={dE} {cyc}: |fast - qnu| = {np.abs(got - ref).max():.1e}")
    # N = 4 pairwise layers-cyclic (needs a non-trivial layer order)
    pw = PW.PairwiseProduct(m, P, 4)
    F = FastPairwise(m, P, 4)
    psi4 = slaters(m, 4, [([(1, -1), (1, 0), (1, 1), (3, 0)], (0, 0, 0, 0), None)])
    ref = pw.run(psi4, 0.4, 2, order=2, cycle="layers-cyclic")
    got = F.run(psi4, 0.4, 2, 2, cycle="layers-cyclic")
    log(f"check pw N=4 layers-cyclic: |fast - qnu| = {np.abs(got - ref).max():.1e}")
    check_compact()


def check_compact():
    """FockCollective and SectorPairwise vs qnu (N = 3 and 4)."""
    m = M11
    lo = [(1, -1), (1, 1), (2, 0)]
    for N, specs, Z in ((3, [(lo, (0, 0, 1), None), (lo, (0, 0, 0), VG)], (4, 0)),
                        (4, [([(1, -1), (1, 0), (1, 1), (3, 0)], (0, 0, 0, 0), None)], (6, 0))):
        psi0 = slaters(m, N, specs)
        n = 3 * len(m)
        Qa = EV.antisym_isometry_N(n, N)
        for dE in (None, 0):
            tw = TW.build_twirl(m, dE)
            C = EV._Collective(m, P, N, tw, dE_tol=dE)
            for name in (("kg", "gk") if N == 3 else ("gk",)):
                order = group_order(name, tw.L)
                Fk = FK.FockCollective(C, order)
                base = list(C.groups)
                C.groups = [base[i] for i in order]
                ref = C.run(psi0, 0.6, 2, 2)
                C.groups = base
                got = Qa @ Fk.run(Qa.conj().T @ psi0, 0.6, 2, 2)
                log(f"check fock-coll N={N} dE={dE} {name}: |fock - qnu| = {np.abs(got - ref).max():.1e}")
        for dE in (None, 0.3):
            pw = PW.PairwiseProduct(m, P, N, dE_tol=dE)
            SPw = FK.SectorPairwise(m, P, N, Z, dE_tol=dE)
            H_S, S = NB.sector_H(m, P, N, Z, dE_tol=dE)
            Qi = NB.first_quantized_isometry(S)
            vS = Qi.conj().T @ psi0
            x0 = SPw.from_sector(S, vS)
            assert np.allclose(SPw.to_full(x0), psi0)
            for cyc in ("none", "layers-cyclic", "alt"):
                ref = pw.run(psi0, 0.6, 3, order=2, cycle=cyc)
                got = SPw.to_full(SPw.run(x0, 0.6, 3, 2, cycle=cyc))
                lk = np.abs(SPw.to_full(SPw.antisymmetrize(SPw.run(x0, 0.6, 3, 2, cycle=cyc)))
                            - antisym(ref, n, N)).max()
                log(f"check sector-pw N={N} dE={dE} {cyc}: |sector - qnu| = {np.abs(got - ref).max():.1e}, "
                    f"P_A diff {lk:.1e}")


if __name__ == "__main__":
    sec = sys.argv[1]
    if sec == "check":
        check()
    elif sec == "check_compact":
        check_compact()
    else:
        dts = None
        prods = []
        for a in sys.argv[2:]:
            if a.startswith("dt="):
                dts = [float(x) for x in a[3:].split(",")]
            else:
                prods.append(a)
        for prod in prods:
            run_product(sec, prod, dts)
