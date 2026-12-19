"""L3e3: b-body Fock kernels of the LO BCH error (b = min(N, 4)).

For each commutator class t = (a, b, c) of bch.py (elementary terms on registers 0..b-1),

    M_t = Q_b^dag [a, [b, c]] Q_b

on the b-particle antisymmetric space, one b-particle momentum block Z_b at a time.  Q_b maps
a b-particle Slater determinant (orbitals o_1 < ... < o_b, orbital = flavor * M + mode as in
qnu.nbody) to (1/sqrt b!) sum_pi sgn(pi) |o_pi(1) ... o_pi(b)>; the product-space operators
are -i h1 on one register (qnu.hamiltonians.h_kin_1) and -i h2 on two (H_nunu(dE_tol = 0.3)).
Rows and columns are the global colex ranks sum_t C(o_t, t+1) of the b-subsets, so the kernel
is one sparse C(n, b) x C(n, b) matrix (block diagonal in Z_b).

The step-k kernel at N particles is W_k = (1 / C(N, b)) sum_t coef_k(t) M_t; it acts on the
N-particle Fock space as a b-body operator (sq4.py).  The class kernels do not depend on N, so
they are built once per (grid, params) and cached in kernels/ (git-ignored).

Usage (from qnu-circuits):  python3 analysis/l3e3/kernel.py build <flav|mass> [b ...]
"""
from __future__ import annotations

import itertools
import math
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from qnu import grid as GR, nbody as NB, hamiltonians as HM, pairwise as PW  # noqa: E402
import bch  # noqa: E402

KDIR = os.path.join(HERE, "kernels")
DE = 0.3
MU, DM21, DM31 = 0.3, 0.3, 1.0          # as analysis/l3e (l3e6 P)
GRID = "11"


def params(tag="flav"):
    if tag == "flav":
        return HM.Params(mu=MU, dm21=DM21, dm31=DM31)
    if tag == "mass":                   # mass basis: U = 1 (the interaction is U(3) invariant)
        return HM.Params(mu=MU, dm21=DM21, dm31=DM31, angles=(0.0, 0.0, 0.0), deltaCP=0.0)
    raise ValueError(tag)


def modes_of(g=GRID):
    return [tuple(z) for z in GR.modes(*{"11": (3, True)}[g])]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Ctx:
    """Single-particle data for one (grid, params)."""

    def __init__(self, tag="flav", g=GRID):
        self.tag, self.g = tag, g
        self.modes = modes_of(g)
        self.P = params(tag)
        self.M = len(self.modes)
        self.n = n = 3 * self.M
        self.h1 = HM.h_kin_1(self.modes, self.P).tocsr()
        self.h2 = HM.H_nunu(self.modes, self.P, dE_tol=DE).tocsr()
        sw = np.arange(n * n).reshape(n, n).T.ravel()
        Sw = sp.csr_matrix((np.ones(n * n), (np.arange(n * n), sw)), shape=(n * n, n * n))
        asym = abs(Sw @ self.h2 @ Sw - self.h2).max()
        assert asym < 1e-13, f"h2 not exchange symmetric ({asym})"   # canonical() uses P_ij = P_ji
        self.orbZ = np.array([self.modes[o % self.M] for o in range(n)], dtype=np.int64)
        h2c = self.h2.tocsc()
        self.h2c = h2c                       # column c = a * n + b -> rows (out pairs)

    # ---------------------------------------------------------------- product sector
    def tuples(self, b, Z):
        """Ordered b-tuples of orbitals (repeats allowed) with total momentum Z, sorted by code."""
        zs = np.array(self.modes)
        zmin, zmax = zs.min(0), zs.max(0)
        tup = np.zeros((1, 0), np.int64)
        mom = np.zeros((1, 2), np.int64)
        n = self.n
        Z = np.asarray(Z, dtype=np.int64)
        for r in range(b):
            rem = b - r - 1
            t2 = np.repeat(tup, n, 0)
            o = np.tile(np.arange(n), len(tup))
            m2 = np.repeat(mom, n, 0) + self.orbZ[o]
            ok = np.all((Z - m2 >= rem * zmin) & (Z - m2 <= rem * zmax), axis=1)
            tup = np.concatenate([t2, o[:, None]], 1)[ok]
            mom = m2[ok]
        code = self.code(tup)
        o = np.argsort(code)
        return tup[o], code[o]

    def code(self, tup):
        c = np.zeros(len(tup), np.int64)
        for r in range(tup.shape[1]):
            c = c * self.n + tup[:, r]
        return c

    def ops(self, tup, code):
        """{('K', r): -i h1 on register r, ('P', i, j): -i h2 on (i, j)} on the sector (CSR)."""
        D, b = tup.shape
        n = self.n
        out = {}
        h1c = self.h1.tocsc()

        def apply(src, ntup, vals):
            c = self.code(ntup)
            dst = np.searchsorted(code, c)
            assert np.all(code[np.minimum(dst, D - 1)] == c), "left the momentum sector"
            return sp.csr_matrix((-1j * vals, (dst, src)), shape=(D, D))

        for r in range(b):
            col = tup[:, r]
            cnt = np.diff(h1c.indptr)[col]
            src = np.repeat(np.arange(D), cnt)
            idx = np.concatenate([np.arange(h1c.indptr[c], h1c.indptr[c + 1]) for c in col])
            nt = tup[src].copy()
            nt[:, r] = h1c.indices[idx]
            out[("K", r)] = apply(src, nt, h1c.data[idx])
        h2c = self.h2c
        for i, j in itertools.combinations(range(b), 2):
            col = tup[:, i] * n + tup[:, j]
            cnt = np.diff(h2c.indptr)[col]
            src = np.repeat(np.arange(D), cnt)
            idx = (np.concatenate([np.arange(h2c.indptr[c], h2c.indptr[c + 1]) for c in col])
                   if D else np.zeros(0, int))
            o = h2c.indices[idx]
            nt = tup[src].copy()
            nt[:, i], nt[:, j] = o // n, o % n
            out[("P", i, j)] = apply(src, nt, h2c.data[idx])
        return out

    def isometry(self, S, code):
        """Q: Fock block (S) -> product sector rows (code)."""
        b = S.N
        occ = S.occ.astype(np.int64)
        rows, cols, vals = [], [], []
        w = 1 / math.sqrt(math.factorial(b))
        for pm in itertools.permutations(range(b)):
            c = np.zeros(S.dim, np.int64)
            for t in pm:
                c = c * self.n + occ[:, t]
            r = np.searchsorted(code, c)
            assert np.all(code[r] == c)
            rows.append(r); cols.append(np.arange(S.dim)); vals.append(np.full(S.dim, PW.perm_sign(pm) * w))
        return sp.csr_matrix((np.concatenate(vals).astype(complex), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(len(code), S.dim))

    def block(self, b, Z):
        S = NB.sector_basis(self.modes, b, Z)
        tup, code = self.tuples(b, Z)
        return S, tup, code, self.ops(tup, code), self.isometry(S, code)


def nested(ops, t, Q):
    """[a, [b, c]] Q for the class t = (a, b, c) (sparse)."""
    a, b, c = (ops[x] for x in t)
    aQ, bQ, cQ = a @ Q, b @ Q, c @ Q
    innerQ = b @ cQ - c @ bQ
    inner_aQ = b @ (c @ aQ) - c @ (b @ aQ)
    return a @ innerQ - inner_aQ


def kernel_path(tag, b, g=GRID):
    return os.path.join(KDIR, f"M_{g}_{tag}_b{b}.npz")


def build_class_kernels(tag="flav", b=4, g=GRID, classes=None, tol=1e-14, verbose=True):
    """{class: CSR C(n,b) x C(n,b)}; cached in kernels/."""
    fn = kernel_path(tag, b, g)
    if classes is None:
        classes = bch.all_classes([N for N in range(2, 11) if bch.body(N) == b])
    if os.path.exists(fn):
        d = load_class_kernels(fn)
        if all(c in d for c in classes):
            return d
    cx = Ctx(tag, g)
    nsub = math.comb(cx.n, b)
    rows = {c: [] for c in classes}
    cols = {c: [] for c in classes}
    vals = {c: [] for c in classes}
    t0 = time.time()
    sizes = sorted(NB.sector_sizes(cx.modes, b).items(), key=lambda kv: -kv[1])
    for kz, (Z, dim) in enumerate(sizes):
        t1 = time.time()
        S, tup, code, ops, Q = cx.block(b, Z)
        QH = Q.conj().T.tocsr()
        rk = S.rank.astype(np.int64)
        for c in classes:
            Mb = (QH @ nested(ops, c, Q)).tocoo()
            keep = np.abs(Mb.data) > tol
            rows[c].append(rk[Mb.row[keep]]); cols[c].append(rk[Mb.col[keep]]); vals[c].append(Mb.data[keep])
        if verbose and (kz < 5 or kz % 20 == 0):
            log(f"  b={b} {tag} block {kz+1}/{len(sizes)} Z={Z} fock {dim} prod {len(code)} ({time.time()-t1:.1f} s)")
    out = {c: sp.csr_matrix((np.concatenate(vals[c]), (np.concatenate(rows[c]), np.concatenate(cols[c]))),
                            shape=(nsub, nsub)) for c in classes}
    os.makedirs(KDIR, exist_ok=True)
    save_class_kernels(fn, out)
    if verbose:
        log(f"built b={b} {tag}: {len(classes)} classes, nnz {[out[c].nnz for c in classes]} "
            f"({time.time()-t0:.0f} s) -> {os.path.relpath(fn, HERE)}")
    return out


def _ckey(c):
    return "|".join(",".join(str(x) for x in t) for t in c)


def _unkey(s):
    out = []
    for p in s.split("|"):
        f = p.split(",")
        out.append((f[0],) + tuple(int(x) for x in f[1:]))
    return tuple(out)


def save_class_kernels(fn, d):
    arrs = {}
    for k, (c, m) in enumerate(d.items()):
        m = m.tocsr()
        arrs[f"k{k}"] = np.array(_ckey(c))
        arrs[f"p{k}"], arrs[f"i{k}"], arrs[f"d{k}"] = m.indptr, m.indices, m.data
        arrs[f"s{k}"] = np.array(m.shape)
    np.savez(fn, n=len(d), **arrs)


def load_class_kernels(fn):
    z = np.load(fn)
    out = {}
    for k in range(int(z["n"])):
        out[_unkey(str(z[f"k{k}"]))] = sp.csr_matrix((z[f"d{k}"], z[f"i{k}"], z[f"p{k}"]), shape=tuple(z[f"s{k}"]))
    return out


_MEMO = {}


def step_kernels(N, tag="flav", g=GRID, cycle=bch.CYCLE):
    """[W_k] (CSR, global colex b-subsets) for every step of the cycle; equal steps share one object."""
    if (N, tag, g, str(cycle)) not in _MEMO:
        _MEMO[(N, tag, g, str(cycle))] = _step_kernels(N, tag, g, cycle)
    return _MEMO[(N, tag, g, str(cycle))]


def _step_kernels(N, tag, g, cycle):
    b = bch.body(N)
    sc = bch.step_classes(N, cycle)
    need = sorted(set().union(*sc))
    Mc = build_class_kernels(tag, b, g)
    missing = [c for c in need if c not in Mc]
    if missing:
        raise KeyError(f"class kernels missing {missing}; rebuild {kernel_path(tag, b, g)}")
    norm = 1.0 / math.comb(N, b)
    out, seen = [], {}
    for d in sc:
        key = tuple(sorted((c, round(v, 12)) for c, v in d.items()))
        if key not in seen:
            W = None
            for c, v in d.items():
                W = v * Mc[c] if W is None else W + v * Mc[c]
            W = (norm * W).tocsr()
            W.sum_duplicates()
            W.sort_indices()
            seen[key] = W
        out.append(seen[key])
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] != "build":
        raise SystemExit(__doc__)
    tag = a[1] if len(a) > 1 else "flav"
    for b in (map(int, a[2:]) if len(a) > 2 else (2, 3, 4)):
        build_class_kernels(tag, b)
