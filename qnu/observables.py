"""One-body observables of N-neutrino states: the one-body reduced density
matrix and the CSY one-body entanglement entropies (arXiv:2404.16690, Sec. 4).

Single-particle index s = alpha*M + m (flavor outer, mode inner), n_sp = 3M,
as in :mod:`qnu.hamiltonians` and :mod:`qnu.nbody`.

Definitions
-----------
gamma_{ij} = <Psi| b+_j b_i |Psi>           (one-body density matrix, trace N)
rho1       = gamma / N                       (CSY rho^(1), trace 1)
N_m^+      = sum_alpha gamma_{(alpha,m),(alpha,m)}     (occupation of mode m)
S          = S(rho1)                         (CSY eq:ee1)
S_K        = -sum_m (N_m^+/N) log(N_m^+/N)   (CSY eq:ek1, flavor traced out)
S_AF       = S - S_K                         (CSY's flavor component S^(1),AF)
S_F        = S(sum_m rho1(m))                (CSY rho^(1),F, momentum traced out)
Sbar_m     = S(rho1(m) N / N_m^+)            (CSY per-mode flavor entropy)
Natural logarithms.  A Slater determinant has gamma = projector of rank N,
so S = log N (not zero) and, for definite-flavor orbitals, S_AF = 0.

For a first-quantized vector psi on (n_sp)^N, gamma = sum_k Tr_{not k}
|psi><psi| (= N Tr_{2..N} |psi><psi| when psi is antisymmetric); for a
Fock-sector vector, :func:`one_body_rdm_fock` builds gamma directly from the
occupations with fermionic signs (an independent route, used as a check).
"""
from __future__ import annotations

import numpy as np

from .nbody import NF, Sector


def one_body_rdm(psi: np.ndarray, n_sp: int, N: int) -> np.ndarray:
    """gamma_{ij} = sum_k (Tr_{not k} |psi><psi|)_{ij} for a first-quantized
    vector (n_sp**N,) or batch (n_sp**N, B).  Returns (n_sp, n_sp) or
    (B, n_sp, n_sp).  For antisymmetric psi this is <b+_j b_i>."""
    psi = np.asarray(psi)
    vec = psi.ndim == 1
    P = psi.reshape((n_sp,) * N + (-1,))
    B = P.shape[-1]
    out = np.zeros((B, n_sp, n_sp), dtype=complex)
    for k in range(N):
        X = np.moveaxis(P, k, 0).reshape(n_sp, -1, B)          # (i, rest, b)
        X = np.moveaxis(X, 2, 0)                               # (b, i, rest)
        out += X @ np.conj(np.swapaxes(X, 1, 2))
    return out[0] if vec else out


def one_body_rdm_fock(c: np.ndarray, S: Sector) -> np.ndarray:
    """gamma for a sector vector c (dim,) of :func:`qnu.nbody.sector_basis`.
    Only momentum-diagonal elements can be nonzero (b+_j b_i with z(i) != z(j)
    leaves the sector); they are computed from the occupations:
    b+_j b_i |occ> = (-1)^k |occ - i + j>, k = occupied orbitals strictly
    between i and j."""
    c = np.asarray(c, dtype=complex)
    M = len(S.modes)
    n = S.n_orb
    occ = S.occ.astype(np.int64)
    g = np.zeros((n, n), dtype=complex)
    w = np.abs(c) ** 2
    for t in range(S.N):
        i = occ[:, t]
        np.add.at(g, (i, i), w)
        for a in range(NF):
            j = a * M + i % M
            ok = (j != i) & ~np.any(occ == j[:, None], axis=1)
            if not ok.any():
                continue
            o, ii, jj = occ[ok], i[ok], j[ok]
            lo, hi = np.minimum(ii, jj), np.maximum(ii, jj)
            k = np.sum((o > lo[:, None]) & (o < hi[:, None]), axis=1)
            o2 = o.copy()
            o2[:, t] = jj
            r = S.ranks_of(o2)
            idx = np.searchsorted(S.rank, r)
            assert np.all(S.rank[idx] == r)
            val = np.conj(c[idx]) * c[ok] * np.where(k % 2, -1.0, 1.0)
            np.add.at(g, (ii, jj), val)          # <b+_j b_i>: gamma[i, j]
    return g


def _vn(evals: np.ndarray) -> float:
    p = evals[evals > 1e-15]
    return float(-np.sum(p * np.log(p)))


def entropies(gamma: np.ndarray, M: int) -> dict:
    """CSY one-body entropies from gamma (n_sp x n_sp, n_sp = 3M).  rho1 =
    gamma / Tr gamma (= gamma / N for a normalised state)."""
    gamma = np.asarray(gamma)
    tr = float(np.real(np.trace(gamma)))
    rho = 0.5 * (gamma + gamma.conj().T) / tr
    G = rho.reshape(NF, M, NF, M)
    blocks = np.stack([G[:, m, :, m] for m in range(M)])          # (M, 3, 3)
    mask = np.zeros((NF, M, NF, M), dtype=bool)
    for m in range(M):
        mask[:, m, :, m] = True
    off = float(np.linalg.norm(G[~mask]))
    Np = np.real(np.einsum("maa->m", blocks))                       # N_m^+ / N
    S = _vn(np.linalg.eigvalsh(rho))
    SK = _vn(np.clip(Np, 0, None))
    SF = _vn(np.linalg.eigvalsh(blocks.sum(axis=0)))
    Sbar = [(_vn(np.linalg.eigvalsh(blocks[m] / Np[m])) if Np[m] > 1e-12 else float("nan"))
            for m in range(M)]
    return dict(S=S, S_K=SK, S_AF=S - SK, S_F=SF, Sbar=Sbar, N_plus_over_N=Np.tolist(),
                trace=tr, offblock=off, eig_max=float(np.linalg.eigvalsh(gamma).max()),
                eig_min=float(np.linalg.eigvalsh(gamma).min()))
