"""L3e3 checks (pytest, or run as a script from qnu-circuits):

* the Strang BCH dt^3 formula of bch.py against logm of a random Strang product;
* the Fock kernel W_k (class kernels / C(N, b), sq4 applier) against Q^dag E_k Q computed
  directly on the N-register product momentum sector, every step, N = 2..5;
* i W_k is Hermitian.
"""
import math
import os
import sys

import numpy as np
import scipy.linalg as sl
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))
import bch  # noqa: E402
import kernel as KR  # noqa: E402
import sq4  # noqa: E402
from qnu import nbody as NB, pairwise as PW  # noqa: E402


def test_bch_formula():
    rng = np.random.default_rng(0)
    d, L = 6, 4

    def rh():
        a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        return (a + a.conj().T) / 2
    X = [-1j * rh() for _ in range(L)]

    def S(dt):
        U = np.eye(d)
        seq = [(x, 0.5) for x in X[:-1]] + [(X[-1], 1.0)] + [(x, 0.5) for x in X[:-1][::-1]]
        for x, f in seq:
            U = sl.expm(f * dt * x) @ U
        return U
    c = lambda a, b: a @ b - b @ a  # noqa: E731
    E = np.zeros((d, d), complex)
    for k in range(L):
        B = sum(X[k + 1:], np.zeros((d, d)))
        E += c(B, c(B, X[k])) / 12 - c(X[k], c(X[k], B)) / 24
    errs = []
    for dt in (0.1, 0.05):
        r = (sl.logm(S(dt)) - dt * sum(X)) / dt ** 3
        errs.append(np.linalg.norm(r - E) / np.linalg.norm(E))
    assert errs[1] < 0.3 * errs[0] and errs[1] < 1e-2, errs     # O(dt^2) relative


def _E3_product(ops, order, v):
    """E applied to v on the N-register product sector, straight from the BCH formula."""
    N = 1 + max(max(p) for p in order)
    K = sum(ops[("K", r)] for r in range(N))
    terms = [K] + [ops[("P", min(p), max(p))] for p in order]
    out = np.zeros_like(v)
    for k in range(len(terms) - 1):
        Bm = sum(terms[k + 1:])
        X = terms[k]
        Xv, Bv = X @ v, Bm @ v
        out += (Bm @ (Bm @ Xv) - 2 * Bm @ (X @ Bv) + X @ (Bm @ Bv)) / 12 \
            - (X @ (X @ Bv) - 2 * X @ (Bm @ Xv) + Bm @ (X @ Xv)) / 24
    return out


_CX = {}


def _cx(tag="flav"):
    if tag not in _CX:
        _CX[tag] = KR.Ctx(tag)
    return _CX[tag]


def _small_sector(cx, N, cap):
    """A momentum sector with product dimension <= cap and the largest Fock dimension."""
    from collections import Counter
    dp = Counter({(0, 0): 1})
    for _ in range(N):
        nd = Counter()
        for (a, b), v in dp.items():
            for z in cx.modes:
                nd[(a + z[0], b + z[1])] += 3 * v
        dp = nd
    for Z, dim in sorted(NB.sector_sizes(cx.modes, N).items(), key=lambda kv: -kv[1]):
        if dp[tuple(Z)] <= cap:
            return Z
    raise ValueError("no sector under cap")


def kernel_vs_product(N, tag="flav", cap=150_000, seed=1):
    cx = _cx(tag)
    Z = _small_sector(cx, N, cap)
    S, tup, code, ops, Q = cx.block(N, Z)
    Ws = KR.step_kernels(N, tag)
    rng = np.random.default_rng(seed)
    x = rng.normal(size=S.dim) + 1j * rng.normal(size=S.dim)
    x /= np.linalg.norm(x)
    worst, herm = 0.0, 0.0
    for k, order in enumerate(PW.pair_order_cycle(N, bch.CYCLE)):
        ref = Q.conj().T @ _E3_product(ops, order, Q @ x)
        A = sq4.Applier(S, Ws[k], bch.body(N))
        got = A(x)
        worst = max(worst, float(np.abs(got - ref).max() / max(1e-300, np.abs(ref).max())))
        y = rng.normal(size=S.dim) + 1j * rng.normal(size=S.dim)
        herm = max(herm, abs(np.vdot(y, A(x)) + np.conj(np.vdot(x, A(y)))))   # W anti-Hermitian
    return dict(N=N, Z=Z, fock=S.dim, prod=len(code), rel_err=worst, antiherm=herm,
                ref_norm=float(np.linalg.norm(ref)))


def test_kernel_N2():
    r = kernel_vs_product(2)
    assert r["rel_err"] < 1e-12 and r["antiherm"] < 1e-12, r


def test_kernel_N3():
    r = kernel_vs_product(3)
    assert r["rel_err"] < 1e-12 and r["antiherm"] < 1e-12, r


def test_kernel_N4():
    r = kernel_vs_product(4)
    assert r["rel_err"] < 1e-12 and r["antiherm"] < 1e-12, r


def test_kernel_N5():
    r = kernel_vs_product(5, cap=400_000)
    assert r["rel_err"] < 1e-12 and r["antiherm"] < 1e-12, r


if __name__ == "__main__":
    test_bch_formula()
    print("bch formula ok")
    for N in (2, 3, 4, 5, 6):
        print(kernel_vs_product(N, cap=150_000 if N < 5 else 400_000), flush=True)
