"""Time evolution: exact (guarded dense / sparse), per-term targets, Trotter.

Conventions: U(t) = exp(-i H t), times in units of L/(2pi) (see
:mod:`qnu.hamiltonians`; CSY time tbar maps to t = Tbar*tbar).

Memory policy: dense matrices only through :func:`qnu._guard.check_dense`
(dimension <= MAX_DENSE_DIM unless allow_large=True).  For large spaces use
:func:`evolve` (expm_multiply on a state vector), :func:`blockwise_expm`
(sparse exact exponential of a block-diagonal H), or :func:`trotter_evolve`.

Block structure: every Hamiltonian of :mod:`qnu.hamiltonians` conserves the total
momentum Z = z1 + z2, so it is block diagonal (the connected components of its
sparsity graph are the Z blocks or finer, at most 9 * 32 = 288 states on the
35-mode grid).  :class:`BlockEvolver` diagonalises each block ONCE and then
evolves to any number of times for the cost of small dense mat-vecs;
:func:`exact_U`, :func:`blockwise_expm`, :func:`trotter_U` and
:func:`trotter_error` (operator norm) work block by block internally.  Only the
per-block dense matrices are guarded by MAX_DENSE_DIM there; functions that
RETURN a dense full-space matrix still guard the full dimension.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components

from ._guard import DenseTooLargeError, check_dense
from . import hamiltonians as HM
from . import weights as W

NF = HM.NF


# ----------------------------------------------------------------------------
# block structure
# ----------------------------------------------------------------------------
def _csr(H) -> sp.csr_matrix:
    return (H if sp.issparse(H) else sp.csr_matrix(np.asarray(H))).tocsr()


def block_structure(*Hs) -> list[np.ndarray]:
    """Connected components of the union sparsity graph of ``Hs`` (all of the
    same dimension), as a list of ascending index arrays.  Every H in ``Hs`` is
    block diagonal on these components.  For the qnu Hamiltonians they are the
    total-momentum blocks (or finer)."""
    A = None
    for H in Hs:
        B = abs(_csr(H))
        A = B if A is None else A + B
    ncomp, lab = connected_components(A + A.T, directed=False)
    order = np.argsort(lab, kind="stable")
    bounds = np.searchsorted(lab[order], np.arange(ncomp + 1))
    return [order[bounds[c]:bounds[c + 1]] for c in range(ncomp)]


class _BlockLayout:
    """Components grouped by size, for batched (stacked) dense linear algebra.

    ``groups`` is a list of index arrays of shape (n_blocks, k), one per distinct
    block size k; row b is the (ascending) index set of one block."""

    def __init__(self, n: int, comps: Sequence[np.ndarray]):
        self.n = int(n)
        by_size: dict = {}
        for c in comps:
            by_size.setdefault(len(c), []).append(np.asarray(c, dtype=np.int64))
        self.groups = [np.array(by_size[k]) for k in sorted(by_size)]
        # where every basis index lives: group, block-in-group, position-in-block
        self.gid = np.full(self.n, -1, dtype=np.int64)
        self.bid = np.empty(self.n, dtype=np.int64)
        self.pos = np.empty(self.n, dtype=np.int64)
        for g, idx in enumerate(self.groups):
            nb, k = idx.shape
            self.gid[idx] = g
            self.bid[idx] = np.arange(nb)[:, None]
            self.pos[idx] = np.arange(k)[None, :]
        if (self.gid < 0).any():
            raise ValueError("components do not cover every basis index")

    @classmethod
    def of(cls, *Hs) -> "_BlockLayout":
        return cls(_csr(Hs[0]).shape[0], block_structure(*Hs))

    def stack(self, H) -> list[np.ndarray]:
        """Dense diagonal blocks of H as stacks [(n_blocks, k, k) per group].
        Raises ValueError if H has an entry between different blocks."""
        C = _csr(H).copy()
        C.sum_duplicates()
        C = C.tocoo()
        r, c, v = C.row, C.col, C.data
        g = self.gid[r]
        if np.any(g != self.gid[c]) or np.any(self.bid[r] != self.bid[c]):
            raise ValueError("H is not block diagonal in this block layout")
        out = []
        for gi, idx in enumerate(self.groups):
            nb, k = idx.shape
            B = np.zeros((nb, k, k), dtype=complex)
            m = g == gi
            B[self.bid[r[m]], self.pos[r[m]], self.pos[c[m]]] = v[m]   # no duplicates
            out.append(B)
        return out

    def to_sparse(self, blocks: Sequence[np.ndarray]) -> sp.csr_matrix:
        """Assemble block stacks into a canonical CSR matrix directly (rows of a
        block hold exactly that block's ascending columns; no COO round trip)."""
        n = self.n
        rowlen = np.empty(n, dtype=np.int64)
        for idx in self.groups:
            rowlen[idx] = idx.shape[1]
        indptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(rowlen, out=indptr[1:])
        nnz = int(indptr[-1])
        itype = np.int32 if max(n, nnz) < 2**31 - 1 else np.int64
        data = np.empty(nnz, dtype=complex)
        indices = np.empty(nnz, dtype=itype)
        for idx, B in zip(self.groups, blocks):
            nb, k = idx.shape
            pos = indptr[idx.reshape(-1)][:, None] + np.arange(k)[None, :]   # (nb*k, k)
            data[pos] = B.reshape(nb * k, k)
            indices[pos] = np.repeat(idx, k, axis=0)
        return sp.csr_matrix((data, indices, indptr.astype(itype)), shape=(n, n))

    def to_dense(self, blocks: Sequence[np.ndarray], *, allow_large: bool = False,
                 what: str = "matrix") -> np.ndarray:
        check_dense(self.n, allow_large=allow_large, what=what)
        U = np.zeros((self.n, self.n), dtype=complex)
        for idx, B in zip(self.groups, blocks):
            U[idx[:, :, None], idx[:, None, :]] = B
        return U

    def check_blocks(self, allow_large: bool, what: str) -> None:
        for idx in self.groups:
            if idx.shape[1] > 1:
                check_dense(idx.shape[1], allow_large=allow_large, what=what)


def _check_hermitian(H, herm_tol: float) -> None:
    Hs = _csr(H)
    D = (Hs - Hs.conj().T).tocoo()
    if D.nnz and np.abs(D.data).max() > herm_tol:
        raise ValueError("H is not Hermitian")


def _expm_stack(B: np.ndarray, t: float) -> np.ndarray:
    """exp(-i B t) for a stack of Hermitian blocks (n_blocks, k, k) via eigh."""
    w, V = np.linalg.eigh(B)
    return (V * np.exp(-1j * w * t)[:, None, :]) @ V.conj().transpose(0, 2, 1)


class BlockEvolver:
    """Exact exp(-i H t) for a block-diagonal Hermitian H, from ONE
    eigendecomposition per block (connected component of H's sparsity graph;
    for the qnu Hamiltonians these are the total-momentum Z blocks or finer).

    Construction costs one batched ``eigh`` per distinct block size; afterwards
    :meth:`evolve_times` costs O(sum_b k_b^2) per time point, independent of
    ||H|| t (expm_multiply's cost grows linearly with ||H|| t).  Results agree
    with :func:`exact_U` / :func:`evolve` to rounding (~1e-13).

    Memory guard: each block must pass :func:`qnu._guard.check_dense`
    (dimension <= MAX_DENSE_DIM unless ``allow_large``); the full space is
    never dense except in :meth:`dense_U`, which guards the full dimension.

    H        : sparse or dense Hermitian matrix.
    blocks   : optional list of index arrays (a partition of range(dim) on which
               H is block diagonal, e.g. from :func:`block_structure`).
    herm_tol : Hermiticity tolerance (None skips the check).
    """

    def __init__(self, H, *, blocks=None, allow_large: bool = False,
                 herm_tol: float | None = 1e-10):
        Hs = _csr(H)
        if herm_tol is not None:
            _check_hermitian(Hs, herm_tol)
        self.dim = Hs.shape[0]
        comps = block_structure(Hs) if blocks is None else blocks
        self.layout = _BlockLayout(self.dim, comps)
        self.layout.check_blocks(allow_large, "H block in BlockEvolver")
        self.eig = []
        for B in self.layout.stack(Hs):
            w, V = np.linalg.eigh(B)
            self.eig.append((w, V))

    @property
    def block_sizes(self) -> list[int]:
        return [int(k) for idx in self.layout.groups for k in [idx.shape[1]] * idx.shape[0]]

    def evolve_times(self, psi: np.ndarray, times: Sequence[float]) -> np.ndarray:
        """States exp(-i H t) psi for every t in ``times`` (any real values, any
        order); array (len(times), dim).  Rows with t == 0 are psi exactly."""
        times = np.asarray(times, dtype=float).reshape(-1)
        psi = np.asarray(psi, dtype=complex).reshape(-1)
        if psi.size != self.dim:
            raise ValueError(f"state has length {psi.size}, H has dimension {self.dim}")
        out = np.empty((times.size, self.dim), dtype=complex)
        for idx, (w, V) in zip(self.layout.groups, self.eig):
            c = (V.conj().transpose(0, 2, 1) @ psi[idx][:, :, None])[:, :, 0]  # (nb, k)
            ph = np.exp(-1j * w[:, :, None] * times[None, None, :]) * c[:, :, None]
            out[:, idx] = (V @ ph).transpose(2, 0, 1)                         # (nt, nb, k)
        out[times == 0.0] = psi
        return out

    def evolve(self, psi: np.ndarray, t: float) -> np.ndarray:
        """exp(-i H t) psi."""
        return self.evolve_times(psi, [t])[0]

    def blocks_U(self, t: float) -> list[np.ndarray]:
        """exp(-i H t) on every block, as stacks [(n_blocks, k, k) per size]."""
        return [(V * np.exp(-1j * w * t)[:, None, :]) @ V.conj().transpose(0, 2, 1)
                for w, V in self.eig]

    def U(self, t: float) -> sp.csr_matrix:
        """exp(-i H t) as a sparse matrix (block diagonal)."""
        return self.layout.to_sparse(self.blocks_U(t))

    def dense_U(self, t: float, *, allow_large: bool = False) -> np.ndarray:
        """exp(-i H t) as a dense array (guards the FULL dimension)."""
        return self.layout.to_dense(self.blocks_U(t), allow_large=allow_large,
                                    what="unitary in BlockEvolver.dense_U")


# ----------------------------------------------------------------------------
# exact evolution
# ----------------------------------------------------------------------------
def _dense(H, allow_large=False, what="matrix") -> np.ndarray:
    check_dense(H.shape[0], allow_large=allow_large, what=what)
    return H.toarray() if sp.issparse(H) else np.asarray(H)


def exact_U(H, t: float, *, allow_large: bool = False, herm_tol: float = 1e-10,
            method: str = "auto") -> np.ndarray:
    """Dense exp(-i H t) via eigh (H Hermitian; guarded on the full dimension).

    method : 'eigh'   one dense eigh of the full matrix (the reference path);
             'blocks' eigh per connected component (:class:`BlockEvolver`);
             'auto'   (default) 'blocks' if H has more than one component,
                      else 'eigh'.  Both agree to rounding (~1e-13)."""
    if method not in ("auto", "eigh", "blocks"):
        raise ValueError("method must be 'auto', 'eigh' or 'blocks'")
    check_dense(H.shape[0], allow_large=allow_large, what="Hamiltonian for exact_U")
    if method != "eigh":
        comps = block_structure(H)
        if method == "blocks" or len(comps) > 1:
            return BlockEvolver(H, blocks=comps, allow_large=allow_large,
                                herm_tol=herm_tol).dense_U(t, allow_large=allow_large)
    Hd = _dense(H, allow_large, "Hamiltonian for exact_U")
    if Hd.size and np.abs(Hd - Hd.conj().T).max() > herm_tol:
        raise ValueError("H is not Hermitian")
    w, V = np.linalg.eigh(Hd)
    return (V * np.exp(-1j * w * t)) @ V.conj().T


def evolve(H, psi: np.ndarray, t: float, *, method: str = "expm") -> np.ndarray:
    """exp(-i H t) psi.

    method : 'expm'   (default) scipy.sparse.linalg.expm_multiply (never dense);
             'blocks' :class:`BlockEvolver` (dense eigh per block; each block
                      guarded).  Faster when ||H|| t is large; for many times
                      reuse one BlockEvolver or use :func:`evolve_times`."""
    if method == "blocks":
        return BlockEvolver(H).evolve(psi, t)
    if method != "expm":
        raise ValueError("method must be 'expm' or 'blocks'")
    Hs = H if sp.issparse(H) else sp.csr_matrix(H)
    return spla.expm_multiply((-1j * t) * Hs.tocsr(), np.asarray(psi, dtype=complex))


def evolve_times(H, psi: np.ndarray, times: Sequence[float], *,
                 method: str = "expm") -> np.ndarray:
    """States at each of ``times`` (ascending, may start at 0).  Returns array
    (len(times), dim).

    method : 'expm'   (default) step from time to time with expm_multiply;
             'blocks' one :class:`BlockEvolver` (eigh per block of H, reused
                      for every time point; no stepping error accumulation).
                      Much faster for many points or long times on the qnu
                      Hamiltonians (block diagonal in total momentum).
    The ascending/non-negative requirement is enforced for both methods."""
    if method not in ("expm", "blocks"):
        raise ValueError("method must be 'expm' or 'blocks'")
    tt = np.asarray(times, dtype=float).reshape(-1)
    if tt.size and (tt[0] < 0 or np.any(np.diff(tt) < 0)):
        raise ValueError("times must be ascending and >= 0")
    if method == "blocks":
        return BlockEvolver(H).evolve_times(psi, tt)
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
    block-diagonal (H_kin: per mode; H_nunu: per (Z, flavor-swap orbit)).
    Implemented with :class:`BlockEvolver` (equal-size blocks are diagonalised
    in one batched eigh); to evaluate many times, build the BlockEvolver once."""
    return BlockEvolver(H, allow_large=allow_large, herm_tol=None).U(t)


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


def _trotter_blocks(H_terms: Sequence, t: float, n_steps: int, order: int,
                    allow_large: bool, herm_tol: float = 1e-10):
    """Product-formula unitary block by block on the common block structure of
    all terms: returns (layout, [stack per size group]).  Mathematically
    identical to the dense product (all factors are block diagonal there)."""
    seq = _step_sequence(len(H_terms), order)
    for Hk in H_terms:
        _check_hermitian(Hk, herm_tol)
    layout = _BlockLayout.of(*H_terms)
    layout.check_blocks(allow_large, "block of the Trotter product")
    stacks = [layout.stack(Hk) for Hk in H_terms]
    dt = t / n_steps
    out = []
    for g in range(len(layout.groups)):
        cache = {}
        step = None
        for k, frac in seq:
            key = (k, frac)
            if key not in cache:
                cache[key] = _expm_stack(stacks[k][g], frac * dt)
            step = cache[key] if step is None else cache[key] @ step
        out.append(np.linalg.matrix_power(step, n_steps))
    return layout, out


def trotter_U(H_terms: Sequence, t: float, n_steps: int, order: int = 1, *,
              allow_large: bool = False) -> np.ndarray:
    """Dense product formula.  Order 1: (e^{-iH_K dt} ... e^{-iH_1 dt})^n, so
    H_terms[0] acts first.  Order 2 (Strang):
    (e^{-iH_1 dt/2} ... e^{-iH_{K-1} dt/2} e^{-iH_K dt} e^{-iH_{K-1} dt/2} ... e^{-iH_1 dt/2})^n.
    Each factor is an exact term exponential.  Guarded (full dimension).
    Computed block by block on the common block structure of the terms
    (:func:`block_structure`) and assembled densely at the end."""
    _step_sequence(len(H_terms), order)              # validates order
    check_dense(H_terms[0].shape[0], allow_large=allow_large, what="Trotter unitary")
    layout, blocks = _trotter_blocks(H_terms, t, n_steps, order, allow_large)
    return layout.to_dense(blocks, allow_large=allow_large, what="Trotter unitary")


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
    psi None: spectral norm ||U_trot - U_exact||_2 (guarded on the full
              dimension; computed as the max over the common blocks);
    else: ||U_trot psi - U_exact psi|| (statevector, any size; the exact state
          comes from :class:`BlockEvolver` when every block of sum_k H_k passes
          the guard, otherwise from expm_multiply)."""
    Hsum = H_terms[0]
    for Hk in H_terms[1:]:
        Hsum = Hsum + Hk
    if psi is None:
        # ||U_trot - U_exact||_2 = max over the common blocks (both block diagonal);
        # the full-dimension guard is kept for backward compatibility, but only
        # the blocks are ever dense.
        _step_sequence(len(H_terms), order)
        check_dense(Hsum.shape[0], allow_large=allow_large, what="Trotter error operator")
        _check_hermitian(Hsum, 1e-10)
        layout, Ut = _trotter_blocks(H_terms, t, n_steps, order, allow_large)
        err = 0.0
        for Utb, Hb in zip(Ut, layout.stack(Hsum)):
            D = Utb - _expm_stack(Hb, t)
            err = max(err, float(np.linalg.norm(D, 2, axis=(1, 2)).max()))
        return err
    a = trotter_evolve(H_terms, psi, t, n_steps, order)
    try:            # exact reference: one eigh per block if every block is small ...
        b = BlockEvolver(Hsum).evolve(psi, t)
    except DenseTooLargeError:      # ... else expm_multiply (any size)
        b = evolve(Hsum, psi, t)
    return float(np.linalg.norm(a - b))


# ----------------------------------------------------------------------------
# C6: collective-twirl Trotter step (exactly leak-free; see qnu.twirl)
# ----------------------------------------------------------------------------
def antisym_isometry_N(n_sp: int, N: int) -> sp.csr_matrix:
    """Isometry (n_sp^N x C(n_sp, N)) onto the antisymmetric subspace of N
    particles: column for o_1 < ... < o_N (itertools.combinations order) is
    (1/sqrt N!) sum_pi sgn(pi) |o_pi(1) ... o_pi(N)>.  N = 2 equals
    :func:`qnu.hamiltonians.antisym_isometry` (default order)."""
    import itertools
    comb = np.array(list(itertools.combinations(range(n_sp), N)), dtype=np.int64)
    ncol = len(comb)
    rows, cols, vals = [], [], []
    w = 1.0 / math.sqrt(math.factorial(N))
    for pm in itertools.permutations(range(N)):
        inv = sum(1 for a in range(N) for b in range(a + 1, N) if pm[a] > pm[b])
        idx = np.zeros(ncol, dtype=np.int64)
        for t in pm:
            idx = idx * n_sp + comb[:, t]
        rows.append(idx)
        cols.append(np.arange(ncol))
        vals.append(np.full(ncol, -w if inv % 2 else w))
    return sp.csr_matrix((np.concatenate(vals).astype(complex),
                          (np.concatenate(rows), np.concatenate(cols))), shape=(n_sp ** N, ncol))


def apply_antisymmetrizer(psi: np.ndarray, n_sp: int, N: int) -> np.ndarray:
    """P_A psi = (1/N!) sum_pi sgn(pi) pi psi on the product space (vector or
    (dim, batch) array; no matrix is formed)."""
    import itertools
    psi = np.asarray(psi, dtype=complex)
    batch = psi.shape[1:]
    T = psi.reshape((n_sp,) * N + batch)
    out = np.zeros_like(T)
    nb = len(batch)
    for pm in itertools.permutations(range(N)):
        inv = sum(1 for a in range(N) for b in range(a + 1, N) if pm[a] > pm[b])
        out += (-1.0 if inv % 2 else 1.0) * np.transpose(T, list(pm) + list(range(N, N + nb)))
    return (out / math.factorial(N)).reshape(psi.shape)


def _one_body(T: np.ndarray, U1: np.ndarray, N: int) -> np.ndarray:
    """Apply the single-particle matrix U1 to each of the first N axes of T."""
    for ax in range(N):
        X = np.moveaxis(T, ax, 0)
        sh = X.shape
        X = (U1 @ X.reshape(sh[0], -1)).reshape(sh)
        T = np.moveaxis(X, 0, ax)
    return T


COLLECTIVE_ORDERINGS = ("gk", "kg")


def collective_group_order(L: int, ordering="kg", n_groups: int = 3) -> list:
    """Positions (into the (k, g) list of :meth:`qnu.twirl.Twirl.groups`,
    position = n_groups k + g) of the 3L collective groups in step order.

    ordering:
      "kg"  (default) twirl point outer, type inner (the order of analysis/c6,
            m1; the cheapest circuit, one W / flag layer per point);
      "gk"  group type outer, twirl point inner: all L points of
            type 0, then of type 1, then of type 2 (analysis/c6e: never worse
            than 1.09x the best ordering tested, 1.2-4x better than kg at
            N = 3, 4; its circuit costs about 2.9x kg per step, analysis/l1c);
      a sequence of positions: used as given (must be a permutation)."""
    if isinstance(ordering, str):
        if ordering == "kg":
            return list(range(n_groups * L))
        if ordering == "gk":
            return [n_groups * k + g for g in range(n_groups) for k in range(L)]
        raise ValueError(f"unknown ordering {ordering!r}; use one of {COLLECTIVE_ORDERINGS}")
    pos = [int(i) for i in ordering]
    if sorted(pos) != list(range(n_groups * L)):
        raise ValueError("ordering must be a permutation of range(3L)")
    return pos


class _Collective:
    """Factor list of the collective step on the (3M)^N product space:
    factor 0 = kinetic (if included), then the 3L groups in the order
    ``ordering`` (:func:`collective_group_order`; default "kg")."""

    def __init__(self, modes, params, N, twirl=None, dE_tol=None, kinetic=True, ordering="kg"):
        from . import twirl as TW
        self.tw = TW.build_twirl(modes, dE_tol) if twirl is None else twirl
        if dE_tol is not None and twirl is not None and twirl.dE_tol != dE_tol:
            raise ValueError("twirl was built for a different dE_tol")
        self.N, self.M = N, len(modes)
        self.n = NF * self.M
        self.theta = 2.0 * params.mu * self.tw.weight
        self.h1 = HM.h_kin_1(modes, params).toarray() if kinetic else None
        self.groups = []
        for k, g, B, _ in self.tw.groups():
            Q, _r = np.linalg.qr(np.concatenate([B, np.eye(self.M)], axis=1))
            Q[:, :2] = B                              # exact first two columns
            Q, _r = np.linalg.qr(Q)
            Q = Q * (np.diag(_r) / np.abs(np.diag(_r)))   # undo QR sign flips
            Q[:, :2] = B
            self.groups.append((g, np.kron(np.eye(NF), Q)))
        self.ordering = ordering
        self.groups = [self.groups[i] for i in collective_group_order(self.tw.L, ordering,
                                                                      TW.N_GROUPS)]
        lab = np.full(self.n, 2)
        m = np.arange(self.n) % self.M
        lab[m < 2] = m[m < 2]
        self.E = []
        for g in range(TW.N_GROUPS):
            ph = np.zeros((3, 3))
            ph[:2, :2] = TW.PHI[g]
            Phi = ph[lab][:, lab]
            E = np.zeros((self.n,) * N)
            for i in range(N):
                for j in range(i + 1, N):
                    shp = [1] * N
                    shp[i], shp[j] = self.n, self.n
                    E = E + (Phi if i < j else Phi.T).reshape(shp)
            self.E.append(E)
        self.n_terms = len(self.groups) + (1 if kinetic else 0)
        self._kcache = {}

    def _kin(self, tau: float) -> np.ndarray:
        key = round(tau, 15)
        if key not in self._kcache:
            w, V = np.linalg.eigh(self.h1)
            self._kcache[key] = (V * np.exp(-1j * w * tau)) @ V.conj().T
        return self._kcache[key]

    def run(self, psi: np.ndarray, t: float, n_steps: int, order: int) -> np.ndarray:
        """The state is stored in a frame F (true state = F^{(x)N} stored), so each
        factor costs ONE one-body transformation: a group with basis R maps
        stored -> (R^dag F) stored and then multiplies its diagonal phase."""
        psi = np.asarray(psi, dtype=complex)
        batch = psi.shape[1:]
        N = self.N
        T = psi.reshape((self.n,) * N + batch)
        dt = t / n_steps
        seq = _step_sequence(self.n_terms, order)
        F = None                                   # None = identity frame
        off = 1 if self.h1 is not None else 0
        for _ in range(n_steps):
            for term, frac in seq:
                tau = frac * dt
                if off and term == 0:
                    K = self._kin(tau)
                    T = _one_body(T, K if F is None else K @ F, N)
                    F = None
                    continue
                g, R = self.groups[term - off]
                T = _one_body(T, R.conj().T if F is None else R.conj().T @ F, N)
                F = R
                ph = np.exp(-1j * tau * self.theta * self.E[g])
                T = T * ph.reshape(ph.shape + (1,) * (T.ndim - N))
        if F is not None:
            T = _one_body(T, F, N)
        return T.reshape(psi.shape)


def trotter_evolve_collective(modes: Sequence, params: HM.Params, N: int, psi: np.ndarray,
                              t: float, n_steps: int, order: int = 1, *, twirl=None,
                              dE_tol=None, kinetic: bool = True, ordering="kg") -> np.ndarray:
    """Collective-twirl product formula on a product-space state (or a
    (dim, batch) array) of N neutrinos, dim = (3M)^N.  Factors: the kinetic
    one-body term (first, if ``kinetic``), then the 3L collective groups of
    :mod:`qnu.twirl` in the order ``ordering`` ("kg", the default: point outer, type inner;
    "gk": all points of group type 0, then 1, then 2, more accurate per step
    (analysis/c6e) but a costlier circuit; see :func:`collective_group_order`); order 1, or
    2 (palindromic Strang,
    :func:`_step_sequence`).  Every factor is S_N invariant, so the
    antisymmetric space is preserved exactly.  The generator is
    H' = H_kin + sum_{i<j} 2 mu G_ij (x) 1_flavor, which equals H only ON the
    antisymmetric space: compare there (:func:`collective_leak_error`)."""
    C = _Collective(modes, params, N, twirl, dE_tol, kinetic, ordering)
    return C.run(psi, t, n_steps, order)


def trotter_U_collective(modes: Sequence, params: HM.Params, N: int, t: float, n_steps: int,
                         order: int = 1, *, twirl=None, dE_tol=None, kinetic: bool = True,
                         allow_large: bool = False, ordering="kg") -> np.ndarray:
    """Dense collective-twirl product formula on the (3M)^N product space
    (guarded: (3M)^N <= MAX_DENSE_DIM unless allow_large); ``ordering`` as in
    :func:`trotter_evolve_collective`."""
    dim = (NF * len(modes)) ** N
    check_dense(dim, allow_large=allow_large, what="collective Trotter unitary")
    C = _Collective(modes, params, N, twirl, dE_tol, kinetic, ordering)
    return C.run(np.eye(dim, dtype=complex), t, n_steps, order)


def collective_leak_error(modes: Sequence, params: HM.Params, N: int, t: float, n_steps: int,
                          order: int = 1, *, psi: np.ndarray | None = None, twirl=None,
                          dE_tol=None, kinetic: bool = True, allow_large: bool = False,
                          ordering="kg") -> dict:
    """Leak and error of the collective step, restricted to the antisymmetric
    space A (the collective generator differs from H off A); ``ordering`` as
    in :func:`trotter_evolve_collective`.

    psi None: operator norms with Q the isometry onto A (dense; guarded on
              (3M)^N): leak = ||(1 - QQ^dag) U Q||_2,
              err = ||Q^dag (U - U_exact) Q||_2 (in-space error),
              err_full = ||(U - U_exact) Q||_2.
    psi given (antisymmetric product-space vectors, (dim,) or (dim, batch)):
              per state ||(1 - P_A) U psi|| and ||U psi - U_exact psi||
              (maxima returned); any size.
    U_exact = exp(-i H t) with H = :func:`qnu.nbody.first_quantized_H`."""
    from . import nbody as NB
    n = NF * len(modes)
    H = NB.first_quantized_H(modes, params, N, include_kin=kinetic, dE_tol=dE_tol)
    C = _Collective(modes, params, N, twirl, dE_tol, kinetic, ordering)
    if psi is None:
        dim = n ** N
        check_dense(dim, allow_large=allow_large, what="collective leak/error operator")
        Q = antisym_isometry_N(n, N).toarray()
        UQ = C.run(Q, t, n_steps, order)
        Uex = exact_U(H, t, allow_large=allow_large) @ Q
        leak = np.linalg.norm(UQ - Q @ (Q.conj().T @ UQ), 2)
        err = np.linalg.norm(Q.conj().T @ (UQ - Uex), 2)
        return {"leak": float(leak), "err": float(err),
                "err_full": float(np.linalg.norm(UQ - Uex, 2))}
    P = np.asarray(psi, dtype=complex)
    vec = P.ndim == 1
    P2 = P[:, None] if vec else P
    a = C.run(P2, t, n_steps, order)
    b = np.stack([evolve(H, P2[:, i], t) for i in range(P2.shape[1])], axis=1)
    lk = np.linalg.norm(a - apply_antisymmetrizer(a, n, N), axis=0)
    er = np.linalg.norm(a - b, axis=0)
    return {"leak": float(lk.max()), "err": float(er.max()), "leak_all": lk, "err_all": er}


def pairwise_terms_N(modes: Sequence, params: HM.Params, N: int, *, dE_tol=None,
                     kinetic: bool = True) -> list:
    """Sparse terms of the PAIRWISE first-quantized product on (3M)^N:
    [H_kin (sum over particles), h_01, h_02, ..., h_{N-2,N-1}] with
    h_ij = :func:`qnu.hamiltonians.H_nunu` on particles (i, j).  Use with
    :func:`trotter_evolve`; this product leaks out of the antisymmetric space
    for N >= 3 (each factor commutes only with its own transposition)."""
    n = NF * len(modes)
    dim = n ** N
    terms = []
    if kinetic:
        h1 = HM.h_kin_1(modes, params)
        Hk = sp.csr_matrix((dim, dim), dtype=complex)
        for a in range(N):
            Hk = Hk + sp.kron(sp.kron(sp.identity(n ** a), h1), sp.identity(n ** (N - a - 1)))
        terms.append(Hk.tocsr())
    h2 = HM.H_nunu(modes, params, dE_tol=dE_tol)
    base = sp.kron(h2, sp.identity(n ** (N - 2)), format="csr")
    idx = np.arange(dim).reshape((n,) * N)
    for a in range(N):
        for b in range(a + 1, N):
            perm = [a, b] + [c for c in range(N) if c not in (a, b)]
            P = idx.transpose(perm).ravel()
            Pm = sp.csr_matrix((np.ones(dim), (np.arange(dim), P)), shape=(dim, dim))
            terms.append((Pm.T @ base @ Pm).tocsr())
    return terms
