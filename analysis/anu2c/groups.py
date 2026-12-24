"""ANU2c: fewer than 12 product-diagonal groups for the nu-nubar pair operator.

The pair operator at one twirl point, on (V x flavor) (x) (V x flavor) (6 x 6),
is O = (|s><s|)^{T_2} (x) F_nunubar (analysis/anu2/anu2.py, part ``alg``).  ANU2
writes it as 12 groups: qubit basis m of V (3) times qutrit MUB n of flavor (4),
each group diagonal in the product basis {u_a (x) conj(u_b)} of its local basis
U_g = R_m (x) B_n on one register and conj(U_g) on the other.  The operator
Schmidt rank of the traceless part of O is 35 and one group spans at most 5
traceless local directions, so G >= 7.

Here U_g is any unitary on the 6-dim V x flavor space (entangled bases allowed;
the nubar side uses conj(U_g), as in ANU2).  For fixed {U_g} the best diagonal
coefficients come from linear least squares, so the search minimizes the
residual r({U_g}) = min_c || O - sum_{g,a,b} c_{gab} P_{g,a} (x) conj(P_{g,b}) ||_F
over the unitaries only (variable projection; analytic Riemannian gradient by the
envelope theorem, descent with Armijo backtracking on U(6)^G, random restarts).

Parts (run from the qnu-circuits root):
  python3 analysis/anu2c/groups.py known
      residual of the ANU2 product groups (12) and of product subsets (sanity)
  python3 analysis/anu2c/groups.py gradcheck
      analytic gradient against central differences
  python3 analysis/anu2c/groups.py search G NSTART MAXITER SEED
      search with G groups; writes parts/search_G<G>_s<SEED>.json (best residual and
      the unitaries).  One core, a few MB.
"""
import itertools
import json
import os
import sys
import time

import numpy as np
import scipy.linalg as sla

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

from qnu import antinu as AN  # noqa: E402

T0 = time.time()
os.makedirs(os.path.join(HERE, "parts"), exist_ok=True)
D = 6


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def target() -> np.ndarray:
    """O on (V x fl) (x) (V x fl), local index = 3 v + flavor, as in anu2.py."""
    e = np.eye(2)
    s = (np.kron(e[0], e[1]) - np.kron(e[1], e[0])) / np.sqrt(2)
    ss = np.outer(s, s).reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
    F = AN.flavor_F(3)
    op = np.einsum("abcd,efgh->aebfcgdh", ss.reshape(2, 2, 2, 2), F.reshape(3, 3, 3, 3))
    return op.reshape(36, 36)


O = target()


def projectors(Us) -> np.ndarray:
    """(G*36, 36*36) rows: vec of |u_a conj(u_b)><u_a conj(u_b)| for every group."""
    rows = []
    for U in Us:
        V = np.einsum("ia,jb->ijab", U, U.conj()).reshape(36, 36)   # columns u_a (x) conj u_b
        rows.append(np.einsum("ia,ja->aij", V, V.conj()).reshape(36, 1296))
    return np.concatenate(rows, axis=0)


def residual(Us, return_c: bool = False):
    A = projectors(Us)                                   # (n, 1296) complex
    Ar = np.concatenate([A.real, A.imag], axis=1).T      # real system
    b = np.concatenate([O.real.reshape(-1), O.imag.reshape(-1)])
    c, *_ = np.linalg.lstsq(Ar, b, rcond=None)
    r = np.linalg.norm(Ar @ c - b)
    return (r, c) if return_c else r


def product_groups():
    r = 1 / np.sqrt(2)
    qb = [np.eye(2, dtype=complex), r * np.array([[1, 1], [1, -1]], dtype=complex),
          r * np.array([[1, 1], [1j, -1j]], dtype=complex)]
    mubs = AN.flavor_mubs()
    return {(m, n): np.kron(qb[m], mubs[n]) for m in range(3) for n in range(4)}


part = sys.argv[1] if len(sys.argv) > 1 else "known"

if part == "known":
    pg = product_groups()
    out = {"norm_O": float(np.linalg.norm(O)), "all12": float(residual(list(pg.values())))}
    for drop_n in range(4):
        out[f"drop_mub{drop_n}"] = float(residual([U for (m, n), U in pg.items() if n != drop_n]))
    for drop_m in range(3):
        out[f"drop_qb{drop_m}"] = float(residual([U for (m, n), U in pg.items() if m != drop_m]))
    log("known", out)
    with open(os.path.join(HERE, "parts", "known.json"), "w") as fh:
        json.dump(out, fh, indent=1)

def fgrad(Us):
    """f = ||O - sum c W||_F^2 at the least-squares c, and the Riemannian gradients
    (anti-Hermitian A_g with df = Re tr(A_g^dag dK_g) for U_g -> U_g expm(dK_g)).
    Envelope theorem: c is optimal, so only the explicit U dependence counts."""
    G = len(Us)
    r, c = residual(Us, return_c=True)
    c = c.reshape(G, D, D)
    S = np.zeros((36, 36), complex)
    for g, U in enumerate(Us):
        V = np.einsum("ia,jb->ijab", U, U.conj()).reshape(36, 36)
        S += (V * c[g].reshape(-1)) @ V.conj().T
    R = (O - S).reshape(D, D, D, D)
    grads = []
    for g, U in enumerate(Us):
        Uc = U.conj()
        X = np.einsum("ia,jb,ijkl,lb->abk", Uc, U, R, Uc)
        Y = np.einsum("ia,jb,ijkl,ka->abl", Uc, U, R, U)
        Gam = np.zeros((D, D), complex)
        Gam += np.einsum("ab,abk->ka", -4 * c[g], X).conj()
        Gam += np.einsum("ab,abl->lb", -4 * c[g], Y)
        M = U.conj().T @ Gam
        grads.append(0.5 * (M - M.conj().T))
    return r ** 2, grads


def random_unitary(rng):
    Z = rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D))
    Q, Rr = np.linalg.qr(Z)
    return Q * (np.diag(Rr) / np.abs(np.diag(Rr)))


def descend(Us, maxiter, tol=1e-13):
    """Riemannian gradient descent with Armijo backtracking and a growing step."""
    f, g = fgrad(Us)
    t = 0.1
    for it in range(maxiter):
        gn = sum(np.linalg.norm(x) ** 2 for x in g)
        if f < tol or gn < 1e-24:
            break
        while True:
            Un = [U @ sla.expm(-t * A) for U, A in zip(Us, g)]
            fn, gnew = fgrad(Un)
            if fn <= f - 1e-4 * t * gn or t < 1e-12:
                break
            t *= 0.5
        Us, f, g = Un, fn, gnew
        t *= 1.5
    return Us, f, it


if part == "gradcheck":
    rng = np.random.default_rng(1)
    Us = [random_unitary(rng) for _ in range(3)]
    f0, g = fgrad(Us)
    errs = []
    for gi in range(3):
        K = rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D))
        K = 0.5 * (K - K.conj().T)
        e = 1e-6
        fp, _ = fgrad([U @ sla.expm(e * K) if j == gi else U for j, U in enumerate(Us)])
        fm, _ = fgrad([U @ sla.expm(-e * K) if j == gi else U for j, U in enumerate(Us)])
        fd = (fp - fm) / (2 * e)
        an = float(np.real(np.trace(g[gi].conj().T @ K)))
        errs.append((fd, an))
    log("gradcheck", errs)

elif part == "search":
    G, nstart, maxiter, seed = (int(v) for v in sys.argv[2:6])
    rng = np.random.default_rng(seed)
    best = None
    for s in range(nstart):
        Us = [random_unitary(rng) for _ in range(G)]
        Us, f, it = descend(Us, maxiter)
        r = float(np.sqrt(f))
        log("start", s, "residual", r, "iters", it)
        if best is None or r < best[0]:
            best = (r, Us)
    r, c = residual(best[1], return_c=True)
    out = {"G": G, "seed": seed, "nstart": nstart, "maxiter": maxiter, "norm_O": float(np.linalg.norm(O)),
           "best_residual": float(r),
           "U_re": [U.real.tolist() for U in best[1]], "U_im": [U.imag.tolist() for U in best[1]],
           "coeffs": c.tolist()}
    with open(os.path.join(HERE, "parts", f"search_G{G}_s{seed}.json"), "w") as fh:
        json.dump(out, fh)
    log("best", G, r)
