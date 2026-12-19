"""L3e3: apply a b-body Fock kernel W (CSR over global colex b-subsets, kernel.py) to vectors
on one N-particle momentum sector (qnu.nbody.Sector), numba-parallel over output determinants.

    (W x)[D'] = sum_{B subset D'} sum_A W[B, A] sgn(B, R) sgn(A, R) x[R + A],   R = D' \\ B,

with A disjoint from R; sgn(X, R) = (-1)^{#(x in X, r in R) with x > r} is the sign of moving
the ordered b-subset to the front of the ordered determinant (orbitals ascending, as
b+_{o_1} ... b+_{o_N}|0> in qnu.nbody).  Gather form, so no write races.
"""
from __future__ import annotations

import itertools
import math

import numba as nb
import numpy as np


_SUB = {}


def _subsets(n, b):
    """Orbitals (ascending) and bit masks of every b-subset, indexed by colex rank."""
    if (n, b) not in _SUB:
        sub = np.array(list(itertools.combinations(range(n), b)), dtype=np.int64)
        rk = sum(np.array([math.comb(int(o), t + 1) for o in sub[:, t]]) for t in range(b))
        orbs = np.zeros((len(sub), b), dtype=np.int8)
        orbs[rk] = sub
        mask = np.zeros(len(sub), dtype=np.int64)
        for t in range(b):
            mask |= np.left_shift(np.int64(1), orbs[:, t].astype(np.int64))
        _SUB[(n, b)] = (orbs, mask)
    return _SUB[(n, b)]


class Applier:
    def __init__(self, S, W, b):
        self.N, self.b = N, b = S.N, b
        n = S.n_orb
        assert n <= 63
        self.dim = S.dim
        self.occ = np.ascontiguousarray(S.occ.astype(np.int8))
        CN = np.array([[math.comb(o, k) for k in range(N + 1)] for o in range(n + 1)], dtype=np.int64)
        self.CN = CN
        nrank = math.comb(n, N)
        self.lut = np.full(nrank, -1, dtype=np.int32)
        self.lut[S.rank.astype(np.int64)] = np.arange(S.dim, dtype=np.int32)
        self.Cb = np.ascontiguousarray(CN[:, :b + 1])
        combs = list(itertools.combinations(range(N), b))
        self.cpos = np.array(combs, dtype=np.int8).reshape(len(combs), b)
        self.rpos = np.array([[p for p in range(N) if p not in c] for c in combs], dtype=np.int8).reshape(len(combs), N - b)
        # sgn(B, R) for B at positions c of D': #(b_t > r) = sum_t (c_t - t)
        self.csgn = np.array([sum(c[t] - t for t in range(b)) % 2 for c in combs], dtype=np.int8)
        nsub = math.comb(n, b)
        self.sorbs, self.smask = _subsets(n, b)
        W = W.tocsr()
        assert W.shape == (nsub, nsub)
        self.indptr = W.indptr.astype(np.int64)
        self.indices = W.indices.astype(np.int32)
        self.data = W.data.astype(np.complex128)

    def __call__(self, x):
        x = np.ascontiguousarray(x, dtype=np.complex128)
        one = x.ndim == 1
        X = x.reshape(self.dim, -1)
        out = np.zeros_like(X)
        _apply(self.occ, X, out, self.indptr, self.indices, self.data, self.sorbs, self.smask,
               self.Cb, self.CN, self.lut, self.cpos, self.rpos, self.csgn)
        return out.reshape(x.shape) if one else out


@nb.njit(parallel=True, cache=True, fastmath=False)
def _apply(occ, X, out, indptr, indices, data, sorbs, smask, Cb, CN, lut, cpos, rpos, csgn):
    dim, N = occ.shape
    b = cpos.shape[1]
    nr = N - b
    nv = X.shape[1]
    ncomb = cpos.shape[0]
    for d in nb.prange(dim):
        acc = np.zeros(nv, dtype=np.complex128)
        Rorb = np.empty(max(nr, 1), dtype=np.int64)
        for c in range(ncomb):
            rB = 0
            for t in range(b):
                rB += Cb[occ[d, cpos[c, t]], t + 1]
            Rm = np.int64(0)
            for t in range(nr):
                o = np.int64(occ[d, rpos[c, t]])
                Rorb[t] = o
                Rm |= np.int64(1) << o
            sB = csgn[c]
            for p in range(indptr[rB], indptr[rB + 1]):
                A = indices[p]
                if smask[A] & Rm:
                    continue
                # merge R (ascending) and A (ascending): colex rank of R + A and #(a > r) parity
                i = 0
                j = 0
                k = 0
                r = 0
                par = 0
                while k < N:
                    if j >= b or (i < nr and Rorb[i] < sorbs[A, j]):
                        r += CN[Rorb[i], k + 1]
                        par += b - j          # A elements still to come are > this r
                        i += 1
                    else:
                        r += CN[sorbs[A, j], k + 1]
                        j += 1
                    k += 1
                src = lut[r]
                v = data[p]
                if (par + sB) & 1:
                    v = -v
                for q in range(nv):
                    acc[q] += v * X[src, q]
        for q in range(nv):
            out[d, q] = acc[q]


@nb.njit(parallel=True, cache=True)
def _csr_mm(indptr, indices, data, X, out):
    dim = indptr.size - 1
    nv = X.shape[1]
    for i in nb.prange(dim):
        for q in range(nv):
            out[i, q] = 0
        for p in range(indptr[i], indptr[i + 1]):
            j = indices[p]
            v = data[p]
            for q in range(nv):
                out[i, q] += v * X[j, q]


class CSRPar:
    """Numba-parallel CSR (complex) times dense block, with the .dot / .shape scipy's
    expm_multiply core uses."""

    def __init__(self, A):
        A = A.tocsr()
        self.shape = A.shape
        self.indptr = A.indptr.astype(np.int64)
        self.indices = A.indices.astype(np.int32)
        self.data = A.data.astype(np.complex128)

    def dot(self, X):
        X = np.ascontiguousarray(X, dtype=np.complex128)
        one = X.ndim == 1
        X2 = X.reshape(X.shape[0], -1)
        out = np.empty((self.shape[0], X2.shape[1]), dtype=np.complex128)
        _csr_mm(self.indptr, self.indices, self.data, X2, out)
        return out.reshape(-1) if one else out
