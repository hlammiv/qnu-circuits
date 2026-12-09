"""Time evolution: exact (guarded dense / sparse), per-term targets, Trotter.

Conventions: U(t) = exp(-i H t), times in units of L/(2pi) (see
:mod:`qnu.hamiltonians`; CSY time tbar maps to t = Tbar*tbar).

Memory policy: dense matrices only through :func:`qnu._guard.check_dense`
(dimension <= MAX_DENSE_DIM unless allow_large=True).  For large spaces use
:func:`evolve` (expm_multiply on a state vector), :func:`blockwise_expm`
(sparse exact exponential of a block-diagonal H), or :func:`trotter_evolve`.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components

from ._guard import check_dense
from . import hamiltonians as HM
from . import weights as W

NF = HM.NF


# ----------------------------------------------------------------------------
# exact evolution
# ----------------------------------------------------------------------------
def _dense(H, allow_large=False, what="matrix") -> np.ndarray:
    check_dense(H.shape[0], allow_large=allow_large, what=what)
    return H.toarray() if sp.issparse(H) else np.asarray(H)


def exact_U(H, t: float, *, allow_large: bool = False, herm_tol: float = 1e-10) -> np.ndarray:
    """Dense exp(-i H t) via eigh (H Hermitian; guarded)."""
    Hd = _dense(H, allow_large, "Hamiltonian for exact_U")
    if Hd.size and np.abs(Hd - Hd.conj().T).max() > herm_tol:
        raise ValueError("H is not Hermitian")
    w, V = np.linalg.eigh(Hd)
    return (V * np.exp(-1j * w * t)) @ V.conj().T


def evolve(H, psi: np.ndarray, t: float) -> np.ndarray:
    """exp(-i H t) psi via scipy.sparse.linalg.expm_multiply (never dense)."""
    Hs = H if sp.issparse(H) else sp.csr_matrix(H)
    return spla.expm_multiply((-1j * t) * Hs.tocsr(), np.asarray(psi, dtype=complex))


def evolve_times(H, psi: np.ndarray, times: Sequence[float]) -> np.ndarray:
    """States at each of ``times`` (ascending, may start at 0), stepping with
    expm_multiply.  Returns array (len(times), dim)."""
    Hs = (H if sp.issparse(H) else sp.csr_matrix(H)).tocsr()
    out = np.empty((len(times), len(psi)), dtype=complex)
    cur = np.asarray(psi, dtype=complex)
    tprev = 0.0
    for k, t in enumerate(times):
        if t < tprev:
            raise ValueError("times must be ascending and >= 0")
        if t > tprev:
            cur = spla.expm_multiply((-1j * (t - tprev)) * Hs, cur)
        out[k] = cur
        tprev = t
    return out


def blockwise_expm(H, t: float, *, allow_large: bool = False) -> sp.csr_matrix:
    """Exact exp(-i H t) as a SPARSE matrix, using the connected components of
    H's sparsity graph (each component exponentiated densely via eigh; each is
    guarded separately).  Exact for any Hermitian H; efficient when H is
    block-diagonal (H_kin: per mode; H_nunu: per (Z, flavor-swap orbit))."""
    Hs = (H if sp.issparse(H) else sp.csr_matrix(H)).tocsr()
    n = Hs.shape[0]
    ncomp, lab = connected_components(abs(Hs) + abs(Hs).T, directed=False)
    order = np.argsort(lab, kind="stable")
    bounds = np.searchsorted(lab[order], np.arange(ncomp + 1))
    rows, cols, vals = [], [], []
    for c in range(ncomp):
        idx = order[bounds[c]:bounds[c + 1]]
        if len(idx) == 1:
            i = idx[0]
            rows.append([i]); cols.append([i]); vals.append([np.exp(-1j * Hs[i, i] * t)])
            continue
        check_dense(len(idx), allow_large=allow_large, what="H component in blockwise_expm")
        sub = Hs[idx][:, idx].toarray()
        w, V = np.linalg.eigh(sub)
        Ub = (V * np.exp(-1j * w * t)) @ V.conj().T
        rows.append(np.repeat(idx, len(idx))); cols.append(np.tile(idx, len(idx)))
        vals.append(Ub.ravel())
    U = sp.csr_matrix((np.concatenate(vals).astype(complex),
                       (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    return U


# ----------------------------------------------------------------------------
# per-term targets
# ----------------------------------------------------------------------------
def U_kin_1(modes: Sequence, params: HM.Params, t: float) -> np.ndarray:
    """One-neutrino exp(-i h_kin_1 t), dense 3M x 3M (block diagonal in mode)."""
    U = blockwise_expm(HM.h_kin_1(modes, params), t)
    check_dense(U.shape[0], what="U_kin_1")
    return U.toarray()


def U_kin(modes: Sequence, params: HM.Params, t: float) -> sp.csr_matrix:
    """Two-neutrino exp(-i H_kin t) = U1 (x) U1 (sparse)."""
    U1 = sp.csr_matrix(U_kin_1(modes, params, t))
    return sp.kron(U1, U1, format="csr")


def U_pair(modes: Sequence, params: HM.Params, t: float, *, dE_tol=None,
           blocks=None) -> sp.csr_matrix:
    """exp(-i H_nunu t) for one pair (normal-ordered interaction; dE_tol -> the
    per-(Z,class) H_eff1 interaction), computed by generic block-wise
    exponentiation of the sparse H_nunu (no rank-one structure used).
    ``blocks`` restricts to selected Z / (Z, class_idx) terms (identity on the
    rest), see :func:`qnu.hamiltonians.selected_classes`."""
    return blockwise_expm(HM.H_nunu(modes, params, dE_tol=dE_tol, blocks=blocks), t)


def _householder_to(fhat: np.ndarray) -> np.ndarray:
    """Unitary Wb with Wb e_0 = fhat exactly (|fhat| = 1): Householder reflection
    taking e_0 to e^{-i theta} fhat, theta = arg fhat[0], then a phase on e_0."""
    k = len(fhat)
    th = np.angle(fhat[0]) if abs(fhat[0]) > 0 else 0.0
    y = fhat * np.exp(-1j * th)           # <e0|y> real >= 0
    v = -y.copy(); v[0] += 1.0             # v = e0 - y
    nv = np.vdot(v, v).real
    Hh = np.eye(k, dtype=complex)
    if nv > 1e-30:
        Hh -= 2.0 * np.outer(v, v.conj()) / nv
    D = np.ones(k, dtype=complex); D[0] = np.exp(1j * th)
    return Hh * D[None, :]


def U_pair_rank1(modes: Sequence, params: HM.Params, t: float, *, dE_tol=None,
                 eq_tol: float = W.EQ_TOL, return_parts: bool = False, blocks=None):
    """exp(-i H_nunu t) built from notes eq:pair-evolution (with CSY prefactor):

        W [ 1 + sum_B |B,0><B,0| (x) (exp(-i 2 mu lambda_B t Pi_sym) - 1) ] W^dag,
        W |B,0> = |B, fhat_B>,

    B runs over non-null Z blocks (dE_tol=None) or non-null (Z, energy class)
    sub-blocks (dE_tol given; lambda_B, fhat_B from
    :func:`qnu.weights.class_vectors`).  |B,0> is the first pair of B in grid
    order; W acts as the identity on flavor.
    exp(-i phi Pi_sym) = 1 + (e^{-i phi} - 1) Pi_sym.
    ``blocks`` restricts B to selected Z / (Z, class_idx) keys
    (:func:`qnu.hamiltonians.selected_classes`); W and D are then the identity
    outside the selected sub-blocks.
    Returns sparse U (and (W, D) if return_parts)."""
    M = len(modes)
    n = NF * M
    dim = n * n
    midx = {tuple(z): i for i, z in enumerate(modes)}
    wr, wc, wv = [], [], []          # W (momentum blocks (x) flavor identity)
    dr, dc, dv = [], [], []          # D - 1
    covered = np.zeros(dim, dtype=bool)
    flav = [(a1, a2) for a1 in range(NF) for a2 in range(NF)]
    for b, _, c in HM.selected_classes(modes, dE_tol, eq_tol, blocks):
        if dE_tol is None:
            lam, fhat = b.lam, b.fhat
        else:
            lam, fhat = W.class_vectors(b, c)
        if lam <= 0.0:
            continue
        m1 = np.array([midx[b.pairs[i][0]] for i in c])
        m2 = np.array([midx[b.pairs[i][1]] for i in c])
        Wb = _householder_to(fhat)
        k = len(c)
        ph = np.exp(-1j * 2.0 * params.mu * lam * t) - 1.0
        for a1, a2 in flav:
            idx = (a1 * M + m1) * n + (a2 * M + m2)
            covered[idx] = True
            wr.append(np.repeat(idx, k)); wc.append(np.tile(idx, k)); wv.append(Wb.ravel())
        # (e^{-i phi}-1) Pi_sym on the flavor space of the reference pair |B,0>
        for a1p, a2p, a1, a2, Fv in HM._FLAVOR_TERMS:
            dr.append([(a1p * M + m1[0]) * n + (a2p * M + m2[0])])
            dc.append([(a1 * M + m1[0]) * n + (a2 * M + m2[0])])
            dv.append([ph * Fv])
    rest = np.flatnonzero(~covered)
    wr.append(rest); wc.append(rest); wv.append(np.ones(len(rest), dtype=complex))
    Wm = sp.csr_matrix((np.concatenate(wv), (np.concatenate(wr), np.concatenate(wc))),
                       shape=(dim, dim))
    I = sp.identity(dim, dtype=complex, format="csr")
    if dr:
        Dm = I + sp.csr_matrix((np.concatenate(dv).astype(complex),
                                (np.concatenate(dr), np.concatenate(dc))), shape=(dim, dim))
    else:
        Dm = I
    U = (Wm @ Dm @ Wm.conj().T).tocsr()
    return (U, Wm, Dm) if return_parts else U


def pair_term_target(modes: Sequence, params: HM.Params, t: float, Z, cls: int | None = None,
                     *, dE_tol=None, eq_tol: float = W.EQ_TOL):
    """Physical-space target for ONE pair-interaction term (a circuit chunk):

        U_B = exp(-i 2 mu lambda_B t |fhat_B><fhat_B| (x) Pi_sym)
            = 1 + (e^{-i 2 mu lambda_B t} - 1) |fhat_B><fhat_B| (x) Pi_sym,

    identity outside block B.  B = the whole Z block (``cls=None``) or the
    energy class ``cls`` of Z at tolerance ``dE_tol`` (index into
    :func:`qnu.weights.energy_classes` order; requires dE_tol).

    Returns ``(U, info)``: U is sparse on the (3M)^2 ordered product basis
    (index (a1*M + m1)*3M + (a2*M + m2), see :mod:`qnu.hamiltonians`), and
    ``info`` holds Z, cls, lam (lambda_B, 0 for null), fhat (over ``pairs``),
    pairs [(z1, z2), ...], m1/m2 (mode indices of the pairs) and phi = 2 mu lambda_B t.
    """
    Z = tuple(int(c) for c in Z)
    if cls is not None and dE_tol is None:
        raise ValueError("cls selects an energy class; pass dE_tol as well")
    key = Z if cls is None else (Z, int(cls))
    blk = {b.Z: b for b in W.z_blocks(modes)}
    if Z not in blk:
        raise ValueError(f"Z={Z} is not a total momentum of this grid")
    b = blk[Z]
    if cls is None:
        c = list(range(b.size))
        lam, fhat = b.lam, b.fhat
    else:
        classes = W.energy_classes(b.energies, dE_tol, eq_tol)
        if not 0 <= int(cls) < len(classes):
            raise ValueError(f"class index {cls} out of range for Z={Z} ({len(classes)} classes)")
        c = classes[int(cls)]
        lam, fhat = W.class_vectors(b, c)
    U = U_pair_rank1(modes, params, t, dE_tol=dE_tol, eq_tol=eq_tol, blocks=[key])
    midx = {tuple(z): i for i, z in enumerate(modes)}
    pairs = [b.pairs[i] for i in c]
    info = dict(Z=Z, cls=cls, lam=float(lam), fhat=np.asarray(fhat), pairs=pairs,
                m1=np.array([midx[p] for p, _ in pairs]), m2=np.array([midx[q] for _, q in pairs]),
                phi=2.0 * params.mu * float(lam) * t)
    return U, info


# ----------------------------------------------------------------------------
# Trotter
# ----------------------------------------------------------------------------
def _step_sequence(n_terms: int, order: int):
    """[(term index, fraction of dt)] for one Trotter step."""
    if order == 1:
        return [(k, 1.0) for k in range(n_terms)]
    if order == 2:
        if n_terms == 1:
            return [(0, 1.0)]
        seq = [(k, 0.5) for k in range(n_terms - 1)]
        seq.append((n_terms - 1, 1.0))
        seq += [(k, 0.5) for k in reversed(range(n_terms - 1))]
        return seq
    raise ValueError("order must be 1 or 2")


def trotter_U(H_terms: Sequence, t: float, n_steps: int, order: int = 1, *,
              allow_large: bool = False) -> np.ndarray:
    """Dense product formula.  Order 1: (e^{-iH_K dt} ... e^{-iH_1 dt})^n, so
    H_terms[0] acts first.  Order 2 (Strang):
    (e^{-iH_1 dt/2} ... e^{-iH_{K-1} dt/2} e^{-iH_K dt} e^{-iH_{K-1} dt/2} ... e^{-iH_1 dt/2})^n.
    Each factor is an exact term exponential.  Guarded."""
    dt = t / n_steps
    cache = {}
    step = None
    for k, frac in _step_sequence(len(H_terms), order):
        key = (k, frac)
        if key not in cache:
            cache[key] = exact_U(H_terms[k], frac * dt, allow_large=allow_large)
        step = cache[key] if step is None else cache[key] @ step
    return np.linalg.matrix_power(step, n_steps)


def trotter_evolve(H_terms: Sequence, psi: np.ndarray, t: float, n_steps: int,
                   order: int = 1) -> np.ndarray:
    """Statevector Trotter evolution with sparse exact term exponentials
    (:func:`blockwise_expm`); for spaces too large for :func:`trotter_U`."""
    dt = t / n_steps
    seq = _step_sequence(len(H_terms), order)
    ops = {key: blockwise_expm(H_terms[key[0]], key[1] * dt) for key in set(seq)}
    cur = np.asarray(psi, dtype=complex)
    for _ in range(n_steps):
        for key in seq:
            cur = ops[key] @ cur
    return cur


def trotter_error(H_terms: Sequence, t: float, n_steps: int, order: int = 1, *,
                  psi: np.ndarray | None = None, allow_large: bool = False) -> float:
    """Error of the product formula vs exact exp(-i sum_k H_k t).
    psi None: spectral norm ||U_trot - U_exact||_2 (dense, guarded);
    else: ||U_trot psi - U_exact psi|| (sparse, any size)."""
    Hsum = H_terms[0]
    for Hk in H_terms[1:]:
        Hsum = Hsum + Hk
    if psi is None:
        Ut = trotter_U(H_terms, t, n_steps, order, allow_large=allow_large)
        Ue = exact_U(Hsum, t, allow_large=allow_large)
        return float(np.linalg.norm(Ut - Ue, 2))
    a = trotter_evolve(H_terms, psi, t, n_steps, order)
    b = evolve(Hsum, psi, t)
    return float(np.linalg.norm(a - b))
