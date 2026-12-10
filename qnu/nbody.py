"""N-neutrino sparse Hamiltonians, one total-momentum sector at a time (Fock basis).

Classical reference for N >= 3.  The N=2 code in :mod:`qnu.hamiltonians` is
first quantized on the full product space (3M)^N; that is hopeless beyond N~3.
Here we work directly in the antisymmetric (fermionic) space and only ever
build one total-momentum sector, which the Hamiltonian never leaves.

Basis
-----
* Orbitals s = alpha*M + m (the single-particle index of :mod:`qnu.hamiltonians`),
  n_orb = 3M.
* A sector basis state is a sorted tuple o_1 < ... < o_N of occupied orbitals with
  sum_t z(o_t) = Z, identified with b+_{o_1} b+_{o_2} ... b+_{o_N} |0>.  Its
  first-quantized image is (1/sqrt N!) sum_pi sgn(pi) |o_pi(1) ... o_pi(N)>
  (the N=2 case is :func:`qnu.hamiltonians.antisym_isometry`).
* States are labelled by their colex rank  sum_t C(o_t, t+1)  and stored sorted
  by rank, so look-ups are a searchsorted.

Hamiltonian
-----------
From the first-quantized one-body h1 (3M x 3M) and pair operator h2
((3M)^2 x (3M)^2, i.e. :func:`qnu.hamiltonians.H_nunu` for two neutrinos),
H = sum_{particles} h1 + sum_{pairs} h2 becomes, in second quantization,

    H = sum_{ik} h1[i,k] b+_i b_k + sum_{i<j, k<l} A_{ij,kl} b+_i b+_j b_l b_k,
    A_{ij,kl} = h2[(i,j),(k,l)] - h2[(i,j),(l,k)].

The one-body piece dropped by normal ordering (``normal_ordered=False``) is a
ONE-body operator and is added once per particle, not once per pair.

Sizes and memory
----------------
:func:`sector_sizes` counts every sector exactly without enumerating states.
:func:`estimate_sector_bytes` gives a CSR-size estimate (not a bound: measured
nnz/row is 0.6-1.15x the estimate on the 11/28/35-mode grids); the guard in
:func:`sector_H` multiplies it by ``GUARD_SAFETY`` and refuses to build above
``max_bytes`` (default 768 MiB, so that the ~4x peak of the chunked build stays
near 3 GiB) unless raised explicitly.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import scipy.sparse as sp

from . import hamiltonians as HM
from .grid import check_modes

NF = HM.NF
DEFAULT_MAX_BYTES = 768 * 2**20
GUARD_SAFETY = 1.3              # estimate undershoots by up to ~15% (28/35 modes)
_CSR_BYTES_PER_NNZ = 16 + 4   # complex128 value + int32 column index


# ----------------------------------------------------------------------------
# counting and enumeration
# ----------------------------------------------------------------------------
def _key(Z) -> tuple:
    return tuple(int(c) for c in Z)


def sector_sizes(modes: Sequence, N: int) -> dict:
    """{Z: dimension} for every total-momentum sector with N neutrinos (3 flavors).

    Exact count by dynamic programming over modes (each mode holds 0..3 neutrinos,
    C(3,k) flavor choices); no states are enumerated.  sum = C(3M, N)."""
    check_modes(modes)
    d = len(modes[0])
    dp = {(0,) + (0,) * d: 1}
    for z in modes:
        nd = defaultdict(int)
        for key, v in dp.items():
            n = key[0]
            for k in range(NF + 1):
                if n + k <= N:
                    nk = (n + k,) + tuple(key[1 + c] + k * z[c] for c in range(d))
                    nd[nk] += v * math.comb(NF, k)
        dp = nd
    return {key[1:]: v for key, v in dp.items() if key[0] == N}


def largest_sector(modes: Sequence, N: int) -> tuple:
    """(Z, dimension) of the largest sector."""
    s = sector_sizes(modes, N)
    Z = max(s, key=s.get)
    return Z, s[Z]


def _comb_table(n_orb: int, N: int) -> np.ndarray:
    T = np.zeros((n_orb + 1, N + 2), dtype=np.int64)
    for x in range(n_orb + 1):
        for k in range(N + 2):
            T[x, k] = math.comb(x, k)
    if T.max() >= 2**62:
        raise OverflowError("colex rank does not fit in int64")
    return T


@dataclass
class Sector:
    """One total-momentum sector: ``occ[r]`` = sorted occupied orbitals of state r,
    ``rank[r]`` its colex rank (ascending)."""
    modes: list
    N: int
    Z: tuple
    occ: np.ndarray
    rank: np.ndarray
    comb: np.ndarray

    @property
    def dim(self) -> int:
        return len(self.rank)

    @property
    def n_orb(self) -> int:
        return NF * len(self.modes)

    def ranks_of(self, occ: np.ndarray) -> np.ndarray:
        occ = np.sort(np.atleast_2d(np.asarray(occ, dtype=np.int64)), axis=1)
        return self.comb[occ, np.arange(1, occ.shape[1] + 1)].sum(axis=1)

    def index(self, orbitals) -> int:
        """Basis index of the state with these occupied orbitals (any order;
        the sign of reordering is NOT applied)."""
        r = self.ranks_of(orbitals)[0]
        i = int(np.searchsorted(self.rank, r))
        if i >= self.dim or self.rank[i] != r:
            raise KeyError(f"orbitals {orbitals} not in sector Z={self.Z}")
        return i

    def basis_state(self, orbitals) -> np.ndarray:
        """|b+_{o_1}...b+_{o_N}|0> for o sorted ascending, as a sector vector."""
        psi = np.zeros(self.dim, dtype=complex)
        psi[self.index(orbitals)] = 1.0
        return psi


def sector_basis(modes: Sequence, N: int, Z) -> Sector:
    """Enumerate the sector (N neutrinos, total momentum Z), pruning partial
    fillings that cannot reach (N, Z) with the remaining modes."""
    check_modes(modes)
    modes = [tuple(int(c) for c in z) for z in modes]
    M, d = len(modes), len(modes[0])
    Z = _key(Z)
    if len(Z) != d:
        raise ValueError(f"Z={Z} has wrong dimension (d={d})")
    n_orb = NF * M
    # reachable (k, dz) from modes m..M-1
    reach = [set() for _ in range(M + 1)]
    reach[M] = {(0,) + (0,) * d}
    for m in range(M - 1, -1, -1):
        z = modes[m]
        reach[m] = {(k + j,) + tuple(key[1 + c] + j * z[c] for c in range(d))
                    for key in reach[m + 1] for j in range(NF + 1)
                    for k in [key[0]] if k + j <= N}
    flav_subsets = [tuple(a for a in range(NF) if (mask >> a) & 1) for mask in range(1 << NF)]
    n = np.zeros(1, dtype=np.int64)
    X = np.zeros((1, d), dtype=np.int64)
    occ = np.full((1, N), -1, dtype=np.int64)
    if (N,) + Z not in reach[0]:
        raise ValueError(f"empty sector N={N}, Z={Z}")
    for m, z in enumerate(modes):
        zv = np.array(z, dtype=np.int64)
        nxt_reach = reach[m + 1]
        parts_n, parts_X, parts_occ = [], [], []
        for S in flav_subsets:
            j = len(S)
            nn = n + j
            XX = X + j * zv
            ok = nn <= N
            if not ok.any():
                continue
            need = [(N - a,) + tuple(Z[c] - b[c] for c in range(d))
                    for a, b in zip(nn[ok].tolist(), XX[ok].tolist())]
            okr = np.array([t in nxt_reach for t in need], dtype=bool)
            sel = np.flatnonzero(ok)[okr]
            if sel.size == 0:
                continue
            o = occ[sel].copy()
            rows = np.arange(sel.size)
            for t, a in enumerate(S):
                o[rows, n[sel] + t] = a * M + m
            parts_n.append(nn[sel]); parts_X.append(XX[sel]); parts_occ.append(o)
        n = np.concatenate(parts_n); X = np.concatenate(parts_X); occ = np.concatenate(parts_occ)
    assert (n == N).all() and (X == np.array(Z)).all()
    occ = np.sort(occ, axis=1)
    comb = _comb_table(n_orb, N)
    rank = comb[occ, np.arange(1, N + 1)].sum(axis=1)
    order = np.argsort(rank, kind="stable")
    occ, rank = occ[order], rank[order]
    if np.any(np.diff(rank) == 0):
        raise AssertionError("duplicate states in sector enumeration")
    return Sector(modes, N, Z, occ.astype(np.int16 if n_orb < 2**15 else np.int32), rank, comb)


# ----------------------------------------------------------------------------
# operator terms
# ----------------------------------------------------------------------------
def one_body_terms(modes: Sequence, params: HM.Params, *, include_kin: bool = True,
                   normal_ordered: bool = True, include_nunu: bool = True):
    """(i, k, value) arrays of sum h1[i,k] b+_i b_k."""
    n = NF * len(modes)
    h1 = sp.csr_matrix((n, n), dtype=complex)
    if include_kin:
        h1 = h1 + HM.h_kin_1(modes, params)
    if include_nunu and not normal_ordered:
        h1 = h1 + HM.h_one_body_no(modes, params)
    h1 = sp.coo_matrix(h1)
    h1.sum_duplicates()
    keep = h1.data != 0
    return h1.row[keep].astype(np.int64), h1.col[keep].astype(np.int64), h1.data[keep]


def pair_terms(modes: Sequence, params: HM.Params, *, dE_tol=None, blocks=None,
               tol: float = 1e-14):
    """(i, j, k, l, A) with i<j, k<l of sum A_{ij,kl} b+_i b+_j b_l b_k, built from the
    first-quantized two-neutrino pair operator H_nunu (normal ordered)."""
    n = NF * len(modes)
    h2 = sp.coo_matrix(HM.H_nunu(modes, params, dE_tol=dE_tol, blocks=blocks))
    i, j = np.divmod(h2.row.astype(np.int64), n)
    k, l = np.divmod(h2.col.astype(np.int64), n)
    v = h2.data
    m1 = (i < j) & (k < l)          # + h2[(ij),(kl)]
    m2 = (i < j) & (k > l)          # - h2[(ij),(lk)]  -> relabel to (i,j,l,k)
    I = np.concatenate([i[m1], i[m2]]); J = np.concatenate([j[m1], j[m2]])
    K = np.concatenate([k[m1], l[m2]]); L = np.concatenate([l[m1], k[m2]])
    V = np.concatenate([v[m1], -v[m2]])
    key = ((I * n + J) * n + K) * n + L
    uk, inv = np.unique(key, return_inverse=True)
    A = np.zeros(len(uk), dtype=complex)
    np.add.at(A, inv, V)
    keep = np.abs(A) > tol
    uk, A = uk[keep], A[keep]
    IJ, KL = np.divmod(uk, n * n)
    I, J = np.divmod(IJ, n)
    K, L = np.divmod(KL, n)
    return I, J, K, L, A


def _group(src_key: np.ndarray, n_keys: int):
    """Sort terms by source key; return (order, ptr) so terms of key q are
    order[ptr[q]:ptr[q+1]]."""
    order = np.argsort(src_key, kind="stable")
    counts = np.bincount(src_key, minlength=n_keys)
    ptr = np.concatenate([[0], np.cumsum(counts)])
    return order, ptr, counts


# ----------------------------------------------------------------------------
# sector Hamiltonian
# ----------------------------------------------------------------------------
def estimate_sector_bytes(modes: Sequence, params: HM.Params, N: int, Z=None, *,
                          dE_tol=None) -> dict:
    """Rough CSR memory estimate for a sector (mean-field count of pair terms; NOT
    an upper bound: it undershoots by up to ~15% on the 28/35-mode grids and
    overshoots on the 11-mode flux grid).
    Z=None -> the largest sector."""
    sizes = sector_sizes(modes, N)
    if Z is None:
        Z = max(sizes, key=sizes.get)
    dim = sizes[_key(Z)]
    I, J, K, L, A = pair_terms(modes, params, dE_tol=dE_tol)
    n = NF * len(modes)
    per_pair = len(A) / (n * (n - 1) / 2)          # mean terms per annihilated pair
    pairs_per_state = N * (N - 1) / 2
    # occupied pair (k,l) sampled from the state, roughly uniform:
    nnz_row = 1 + pairs_per_state * per_pair + N * NF
    nnz = dim * nnz_row
    return dict(Z=_key(Z), dim=dim, nnz_per_row=nnz_row, nnz=nnz,
                bytes=nnz * _CSR_BYTES_PER_NNZ + dim * 8)


def _count_below(occ: np.ndarray, x: np.ndarray) -> np.ndarray:
    return (occ < x[:, None]).sum(axis=1)


def _member(occ: np.ndarray, x: np.ndarray) -> np.ndarray:
    return (occ == x[:, None]).any(axis=1)


def sector_H(modes: Sequence, params: HM.Params, N: int, Z, *, include_kin: bool = True,
             include_nunu: bool = True, dE_tol=None, blocks=None,
             normal_ordered: bool = True, max_bytes: int = DEFAULT_MAX_BYTES,
             chunk_events: int = 4_000_000, sector: Sector | None = None):
    """Sparse Hermitian H on one sector.  Returns (H csr, Sector).

    include_kin / include_nunu / dE_tol / blocks / normal_ordered as in
    :func:`qnu.hamiltonians.H_full`, :func:`H_nunu`, :func:`H_eff1`.
    ``dE_tol`` restricts the PAIR operator to pair-energy classes exactly as for
    N=2 (first order of eq:Heff applied pairwise)."""
    check_modes(modes)
    if N < 1:
        raise ValueError("N must be >= 1")
    est = estimate_sector_bytes(modes, params, N, Z, dE_tol=dE_tol) if include_nunu else None
    if est is not None and GUARD_SAFETY * est["bytes"] > max_bytes:
        raise MemoryError(f"sector N={N} Z={tuple(Z)}: estimated CSR {est['bytes']/2**30:.2f} GiB "
                          f"(x{GUARD_SAFETY} safety) "
                          f"> max_bytes={max_bytes/2**30:.2f} GiB (dim {est['dim']:,}); "
                          f"raise max_bytes explicitly if the machine has the memory")
    S = sector if sector is not None else sector_basis(modes, N, Z)
    n = S.n_orb
    occ_all = S.occ.astype(np.int64)
    dim = S.dim
    idx_t = np.int32 if dim < 2**31 else np.int64

    i1, k1, v1 = one_body_terms(modes, params, include_kin=include_kin,
                                normal_ordered=normal_ordered, include_nunu=include_nunu)
    one = _group(k1, n) if len(v1) else None
    two = None
    if include_nunu and N >= 2:
        I, J, K, L, A = pair_terms(modes, params, dE_tol=dE_tol, blocks=blocks)
        if len(A):
            two = (I, J, A) + _group(K * n + L, n * n)
    P2, Q2 = np.triu_indices(N, 1)
    per_state = N * 3 + (len(P2) * (len(two[2]) / max(1, n * (n - 1) / 2)) if two else 0)
    step = max(1, int(chunk_events / max(1.0, per_state)))

    def expand(keys, ptr, cnt, order):
        c = cnt[keys]
        tot = int(c.sum())
        src = np.repeat(np.arange(len(keys)), c)
        offs = np.arange(tot) - np.repeat(np.cumsum(c) - c, c)
        return src, order[np.repeat(ptr[keys], c) + offs]

    chunks = []
    for s0 in range(0, dim, step):
        ob = occ_all[s0:s0 + step]
        nb = len(ob)
        r_l, t_l, v_l = [], [], []

        def emit(src, tgt_occ, amp):
            if src.size == 0:
                return
            r = S.ranks_of(tgt_occ)
            t = np.minimum(np.searchsorted(S.rank, r), dim - 1)
            if not np.all(S.rank[t] == r):
                raise AssertionError("operator left the sector (momentum not conserved?)")
            # amp = <tgt|H|src>; H Hermitian => row src holds H[src,tgt] = conj(amp)
            r_l.append(src.astype(idx_t)); t_l.append(t.astype(idx_t)); v_l.append(np.conj(amp))

        if one is not None:                     # ---- one-body  b+_i b_k
            order1, ptr1, cnt1 = one
            for p in range(N):
                src, tidx = expand(ob[:, p], ptr1, cnt1, order1)
                ii, amp = i1[tidx], v1[tidx]
                R = np.delete(ob[src], p, axis=1)
                if N > 1:
                    ok = ~_member(R, ii)
                    src, ii, amp, R = src[ok], ii[ok], amp[ok], R[ok]
                    sgn = p + _count_below(R, ii)
                else:
                    sgn = np.full(src.size, p)
                emit(src, np.concatenate([R, ii[:, None]], axis=1),
                     amp * np.where(sgn % 2, -1.0, 1.0))

        if two is not None:                     # ---- two-body  b+_i b+_j b_l b_k
            I, J, A, order2, ptr2, cnt2 = two
            for p, q in zip(P2, Q2):
                src, tidx = expand(ob[:, p] * n + ob[:, q], ptr2, cnt2, order2)
                ii, jj, amp = I[tidx], J[tidx], A[tidx]
                R = np.delete(ob[src], [p, q], axis=1)
                if R.shape[1]:
                    ok = ~(_member(R, ii) | _member(R, jj))
                    src, ii, jj, amp, R = src[ok], ii[ok], jj[ok], amp[ok], R[ok]
                    sgn = p + q - 1 + _count_below(R, ii) + _count_below(R, jj)
                else:
                    sgn = np.full(src.size, p + q - 1)
                emit(src, np.concatenate([R, ii[:, None], jj[:, None]], axis=1),
                     amp * np.where(sgn % 2, -1.0, 1.0))

        if r_l:
            C = sp.csr_matrix((np.concatenate(v_l), (np.concatenate(r_l), np.concatenate(t_l))),
                              shape=(nb, dim))
            del r_l, t_l, v_l
            C.sum_duplicates()
            C.eliminate_zeros()
        else:
            C = sp.csr_matrix((nb, dim), dtype=complex)
        chunks.append(C)

    H = sp.vstack(chunks, format="csr") if chunks else sp.csr_matrix((dim, dim), dtype=complex)
    return H, S


# ----------------------------------------------------------------------------
# helpers for checks
# ----------------------------------------------------------------------------
def first_quantized_isometry(S: Sector) -> sp.csr_matrix:
    """(3M)^N x dim isometry mapping each sector state to its antisymmetrised
    first-quantized image (1/sqrt N!) sum_pi sgn(pi) |o_pi(1)...o_pi(N)>.
    Only for small N (product dimension (3M)^N)."""
    import itertools
    n, N = S.n_orb, S.N
    perms = list(itertools.permutations(range(N)))
    sgns = []
    for pm in perms:
        inv = sum(1 for a in range(N) for b in range(a + 1, N) if pm[a] > pm[b])
        sgns.append(-1.0 if inv % 2 else 1.0)
    occ = S.occ.astype(np.int64)
    rows, cols, vals = [], [], []
    w = 1 / math.sqrt(math.factorial(N))
    for pm, sg in zip(perms, sgns):
        idx = np.zeros(S.dim, dtype=np.int64)
        for t in pm:
            idx = idx * n + occ[:, t]
        rows.append(idx); cols.append(np.arange(S.dim)); vals.append(np.full(S.dim, sg * w))
    return sp.csr_matrix((np.concatenate(vals).astype(complex),
                          (np.concatenate(rows), np.concatenate(cols))), shape=(n ** N, S.dim))


def first_quantized_H(modes: Sequence, params: HM.Params, N: int, *, include_kin=True,
                      include_nunu=True, dE_tol=None, normal_ordered=True) -> sp.csr_matrix:
    """Independent reference: sum_a h1_a + sum_{a<b} h2_{ab} on the (3M)^N product
    space (sparse).  Small N only."""
    n = NF * len(modes)
    eye = sp.identity(n, dtype=complex, format="csr")
    h1 = sp.csr_matrix((n, n), dtype=complex)
    if include_kin:
        h1 = h1 + HM.h_kin_1(modes, params)
    if include_nunu and not normal_ordered:
        h1 = h1 + HM.h_one_body_no(modes, params)
    dim = n ** N
    H = sp.csr_matrix((dim, dim), dtype=complex)
    for a in range(N):
        H = H + sp.kron(sp.kron(sp.identity(n ** a), h1), sp.identity(n ** (N - a - 1)))
    if include_nunu and N >= 2:
        h2 = HM.H_nunu(modes, params, dE_tol=dE_tol)
        base = sp.kron(h2, sp.identity(n ** (N - 2)), format="csr")   # acts on particles (0,1)
        idx = np.arange(dim).reshape((n,) * N)
        for a in range(N):
            for b in range(a + 1, N):
                # permutation bringing particles (a,b) to slots (0,1)
                perm = [a, b] + [c for c in range(N) if c not in (a, b)]
                P = idx.transpose(perm).ravel()          # new position -> old index
                Pm = sp.csr_matrix((np.ones(dim), (np.arange(dim), P)), shape=(dim, dim))
                H = H + Pm.T @ base @ Pm
    return H.tocsr()
