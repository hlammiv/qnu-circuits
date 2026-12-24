"""Cheapest qutrit Clifford+C'(X) form of balanced-ternary carry functions.

Cost model (``qnu.ftmbu`` conventions, exact, MBU):
  t += f(x) for f = Q(w_1..w_p, x_1..x_k), w_i = u_i(x)^2 (u_i linear forms),
  Q a quadratic polynomial over F_3:
    - each w_i into a clean ancilla: one C'(X), 3 T;
    - t += Q: diagonalize the quadratic part, one C'(X)^{+-1} (3 T) per square
      (rank of the symmetric form over F_3); linear and constant terms by SUM / X;
  the carry t is later cleared by Fourier measurement with correction w^{-m f};
  if the w_i are kept alive until then, that correction is a Clifford phase
  (quadratic in (w, x)), and the w_i are cleared by MBU at 0 T (w = u^2 is quadratic).
  So one cell costs 3 (p + rank) T.  The current two-half-carry 3:2 cell
  (batch._comp3 / _uncomp3, w recomputed for the phase) costs 2 (9 + 3) = 24 T.

For each carry function and each p, every choice of the u_i (up to sign) is tried,
f = Q(w, x) is solved over F_3 and the rank of the quadratic part is minimized over
the affine solution space (exhaustive if the kernel has dimension <= KMAX, else
random search).
Run: python3 analysis/q2c/counter_search.py [--c4]   (seconds / about 2 min)
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np

BAL = np.array([0, 1, -1])
KMAX = 10


def points(k):
    return np.array(list(itertools.product(range(3), repeat=k)), dtype=int)


def rref3(A):
    A = A.copy() % 3
    m, n = A.shape
    piv, r = [], 0
    for c in range(n):
        if r == m:
            break
        nz = np.nonzero(A[r:, c])[0]
        if not len(nz):
            continue
        i = r + nz[0]
        A[[r, i]] = A[[i, r]]
        A[r] = (A[r] * (1 if A[r, c] == 1 else 2)) % 3
        for i in range(m):
            if i != r and A[i, c]:
                A[i] = (A[i] - A[i, c] * A[r]) % 3
        piv.append(c)
        r += 1
    return A, piv


def solve3(A, b):
    """Particular solution and kernel basis of A c = b over F_3 (None if inconsistent)."""
    m, n = A.shape
    R, piv = rref3(np.hstack([A, b[:, None]]))
    if n in piv:
        return None, None
    x0 = np.zeros(n, int)
    for i, c in enumerate(piv):
        x0[c] = R[i, n]
    free = [c for c in range(n) if c not in piv]
    ker = []
    for f in free:
        v = np.zeros(n, int)
        v[f] = 1
        for i, c in enumerate(piv):
            v[c] = (-R[i, f]) % 3
        ker.append(v)
    return x0, np.array(ker, int).reshape(len(ker), n)


def rank3(M):
    return len(rref3(M)[1])


def lin_forms(k):
    out = []
    for v in itertools.product(range(3), repeat=k):
        v = np.array(v)
        nz = np.nonzero(v)[0]
        if len(nz) and v[nz[0]] == 1:
            out.append(v)
    return out


def monomials(n):
    return [()] + [(i,) for i in range(n)] + [(i, j) for i in range(n) for j in range(i, n)]


def quad_rank(c, mons, n):
    M = np.zeros((n, n), int)
    for cf, mo in zip(c, mons):
        if len(mo) == 2 and cf % 3:
            i, j = mo
            if i == j:
                M[i, i] = (M[i, i] + cf) % 3
            else:
                M[i, j] = (M[i, j] + 2 * cf) % 3
                M[j, i] = (M[j, i] + 2 * cf) % 3
    return rank3(M)


def best_rank(x0, ker, mons, n, rng, samples=20000):
    best, bc = quad_rank(x0, mons, n), x0
    d = len(ker)
    if d == 0:
        return best, bc
    if d <= KMAX:
        it = itertools.product(range(3), repeat=d)
    else:
        it = (rng.integers(0, 3, d) for _ in range(samples))
    for co in it:
        c = (x0 + np.array(co) @ ker) % 3
        r = quad_rank(c, mons, n)
        if r < best:
            best, bc = r, c
            if best == 0:
                break
    return best, bc


def search(f, P, pmax, rng, mask=None, pmin=0):
    """f: values (F_3) on the points P (rows); mask: rows that matter."""
    k = P.shape[1]
    if mask is None:
        mask = np.ones(len(P), bool)
    Pm, fm = P[mask], f[mask] % 3
    forms = lin_forms(k)
    res = []
    for p in range(pmin, pmax + 1):
        best = None
        for us in itertools.combinations(range(len(forms)), p):
            W = [((Pm @ forms[u]) % 3) ** 2 % 3 for u in us]
            V = [Pm[:, j] for j in range(k)] + W
            n = len(V)
            mons = monomials(n)
            A = np.array([np.prod([V[i] for i in mo], axis=0) if mo else np.ones(len(Pm), int)
                          for mo in mons]).T % 3
            x0, ker = solve3(A, fm)
            if x0 is None:
                continue
            r, c = best_rank(x0, ker, mons, n, rng)
            if best is None or r < best[0]:
                best = (r, [forms[u].tolist() for u in us], c.tolist())
        if best is not None:
            res.append(dict(p=p, rank=best[0], T=3 * (p + best[0]), u=best[1], c=best[2]))
    return res


def main():
    """k = 2, 3 with p <= 3 and k = 4 with p <= 2 (parts/counter_search.json); with
    --c4, k = 4 with p = 3 (kernels above dimension 7 sampled; parts/carry4_p3.json)."""
    rng = np.random.default_rng(0)
    here = os.path.dirname(os.path.abspath(__file__))
    if "--c4" in sys.argv:
        global KMAX
        KMAX = 7
        P = points(4)
        c = np.round(BAL[P].sum(1) / 3).astype(int) % 3
        r = search(c, P, 3, rng, pmin=3)
        print("carry4 p=3", [{k: v for k, v in x.items() if k != "c"} for x in r], flush=True)
        json.dump(r, open(os.path.join(here, "parts", "carry4_p3.json"), "w"))
        return
    out = {}
    for k in (2, 3, 4):
        P = points(k)
        c = np.round(BAL[P].sum(1) / 3).astype(int) % 3
        out[f"carry{k}"] = search(c, P, 3 if k < 4 else 2, rng)
        print(k, [{kk: v for kk, v in x.items() if kk != "c"} for x in out[f"carry{k}"]], flush=True)
    json.dump(out, open(os.path.join(here, "parts", "counter_search.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
