"""Second-order effective Hamiltonian of notes eq:Heff (task C7c).

Splitting
---------
H = H_0 + V with H_0 = sum_i |z_i| (free, flavor blind) and V = H_mass + H_nunu,
H_mass = sum_i U Mt2 U^dag/(2|z_i|) (the vacuum-mixing part of H_kin).  A model
space fixes which matrix elements of V are "in" (V_1, kept at first order) and
which are "out" (V_2, integrated out).  Schrieffer-Wolff with the generator

    S[a, C] = V_2[a, C] / (E_a - E_C)       (anti-Hermitian, [S, H_0] = -V_2)

gives e^S H e^-S = H_0 + V_1 + (1/2)[S, V_2] + [S, V_1] + O(V^3).  The matrix
elements of (1/2)[S, V_2] are exactly the second-order term of notes eq:Heff,

    (1/2) sum_C (1/(E_a - E_C) + 1/(E_b - E_C)) V_aC V_Cb .

[S, V_1] and the non-secular part of (1/2)[S, V_2] couple states whose free
energies differ by >~ dE_tol; they affect the dynamics only at O(V^3), so H_eff
keeps (1/2)[S, V_2] only between states in the same TOTAL-energy class
(``secular='total'``; ``'none'`` keeps everything).

H_mass commutes with H_0 and with every projector built from momenta, so it is
always in V_1: vacuum-mixing x interaction cross terms vanish at second order
(C7c.2).  ``denominators='dressed'`` puts H_mass into H_0 instead (denominators
from the eigenvalues of the full H_kin), which resums those cross terms.

Model spaces (C7c.3)
--------------------
'pair'  : a hop of the pair (i, j) is in iff |z_i|+|z_j| before and after lie in
          the same gap class of the pair block Z_ij (:func:`qnu.weights.energy_classes`);
          V_1 = ``nbody.sector_H(..., dE_tol=...)`` = the (B) of the notes.  Pair
          local, so S = sum_pairs s_ij and the second-order term has only
          same-pair (two-body) and shared-neutrino (three-body) pieces
          (:func:`connected_parts`).
'total' : V_1 = sum_c P_c V P_c with P_c the gap classes of the N-body free
          energy sum_i |z_i| in the sector.  Not pair local.
At N = 2 the two coincide.  Pair-kept hops are a subset of total-kept hops, and
at dE_tol = 0 the two are identical.

Everything here is dense on ONE Fock sector (:mod:`qnu.nbody`), guarded by
:func:`qnu._guard.check_dense`.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import scipy.sparse as sp

from ._guard import check_dense
from .grid import kinetic_energy
from . import hamiltonians as HM
from . import nbody as NB
from . import weights as W
from . import qutrit_sim as qs

NF = HM.NF
_ZERO = 1e-14


# ----------------------------------------------------------------------------
# free energies and classes
# ----------------------------------------------------------------------------
def orbital_energies(modes: Sequence) -> np.ndarray:
    """|z| of every orbital s = alpha*M + m."""
    return np.tile(np.array([kinetic_energy(z) for z in modes]), NF)


def free_energies(S: NB.Sector) -> np.ndarray:
    """sum_i |z_i| for every state of the sector."""
    return orbital_energies(S.modes)[S.occ.astype(np.int64)].sum(axis=1)


def gap_labels(E, dE_tol: float, eq_tol: float = W.EQ_TOL) -> np.ndarray:
    """Gap-class label of every entry of E (classes as in
    :func:`qnu.weights.energy_classes`, numbered by ascending energy)."""
    E = np.asarray(E, dtype=float)
    lab = np.empty(E.size, dtype=np.int64)
    for c, idx in enumerate(W.energy_classes(E, dE_tol, eq_tol)):
        lab[idx] = c
    return lab


def momentum_config(S: NB.Sector) -> np.ndarray:
    """Label of the momentum configuration (multiset of occupied modes) of each
    state; H_kin is block diagonal in it."""
    M = len(S.modes)
    cfg = np.sort(S.occ.astype(np.int64) % M, axis=1)
    _, lab = np.unique(cfg, axis=0, return_inverse=True)
    return lab.reshape(-1)


# ----------------------------------------------------------------------------
# sector operators
# ----------------------------------------------------------------------------
@dataclass
class SectorParts:
    S: NB.Sector
    E: np.ndarray          # free energies sum |z_i|
    Hkin: np.ndarray       # H_0 + H_mass (dense)
    V: np.ndarray          # bare pair interaction
    Vin: np.ndarray        # pair-class restricted interaction (first-order (B))
    dE_tol: float

    @property
    def H(self) -> np.ndarray:
        """Exact (A) Hamiltonian H_kin + H_nunu."""
        return self.Hkin + self.V


def sector_parts(modes: Sequence, params: HM.Params, N: int, Z, dE_tol: float, *,
                 sector: NB.Sector | None = None, allow_large: bool = False) -> SectorParts:
    """Dense H_kin, bare H_nunu and pair-class H_nunu(dE_tol) on one Fock sector."""
    S = sector if sector is not None else NB.sector_basis(modes, N, Z)
    check_dense(S.dim, allow_large=allow_large, what="H_eff sector")
    kw = dict(sector=S)
    Hkin = NB.sector_H(modes, params, N, Z, include_nunu=False, **kw)[0].toarray()
    V = NB.sector_H(modes, params, N, Z, include_kin=False, **kw)[0].toarray()
    Vin = NB.sector_H(modes, params, N, Z, include_kin=False, dE_tol=dE_tol, **kw)[0].toarray()
    return SectorParts(S=S, E=free_energies(S), Hkin=Hkin, V=V, Vin=Vin, dE_tol=dE_tol)


def split(parts: SectorParts, scheme: str = "pair", eq_tol: float = W.EQ_TOL):
    """(V_1, V_2) for the model space ``scheme`` in {'pair', 'total'}."""
    if scheme == "pair":
        V1 = parts.Vin
    elif scheme == "total":
        lab = gap_labels(parts.E, parts.dE_tol, eq_tol)
        V1 = np.where(lab[:, None] == lab[None, :], parts.V, 0.0)
    else:
        raise ValueError("scheme must be 'pair' or 'total'")
    return V1, parts.V - V1


def generator(V2: np.ndarray, E: np.ndarray, *, tol: float = 1e-9) -> np.ndarray:
    """S[a, C] = V2[a, C]/(E_a - E_C); raises if V2 connects (near) degenerate states."""
    dE = E[:, None] - E[None, :]
    nz = np.abs(V2) > _ZERO
    if np.any(nz & (np.abs(dE) < tol)):
        raise ValueError("V_2 connects degenerate states: not a valid out-of-model-space term")
    S = np.zeros_like(V2, dtype=complex)
    S[nz] = V2[nz] / dE[nz]
    return S


def kin_eigenbasis(parts: SectorParts):
    """(U, Ed): H_kin = U diag(Ed) U^dag, U block diagonal in the momentum
    configuration (never mixes different momenta, even if degenerate)."""
    lab = momentum_config(parts.S)
    U = np.zeros_like(parts.Hkin)
    Ed = np.zeros(parts.S.dim)
    for c in np.unique(lab):
        idx = np.flatnonzero(lab == c)
        w, v = np.linalg.eigh(parts.Hkin[np.ix_(idx, idx)])
        Ed[idx] = w
        U[np.ix_(idx, idx)] = v
    return U, Ed


def generator_dressed(V2: np.ndarray, parts: SectorParts, *, tol: float = 1e-9):
    """Generator with H_0 -> H_kin (mass term included in the denominators).
    Returns (S, min |E_a - E_C| over coupled pairs)."""
    U, Ed = kin_eigenbasis(parts)
    V2m = U.conj().T @ V2 @ U
    dE = Ed[:, None] - Ed[None, :]
    nz = np.abs(V2m) > 1e-12
    dmin = float(np.min(np.abs(dE[nz]))) if nz.any() else math.inf
    if dmin < tol:
        raise ValueError("dressed denominators vanish")
    Sm = np.zeros_like(V2m)
    Sm[nz] = V2m[nz] / dE[nz]
    return U @ Sm @ U.conj().T, dmin


def second_order(S: np.ndarray, V2: np.ndarray) -> np.ndarray:
    """(1/2)[S, V2] = matrix elements of the second-order term of notes eq:Heff."""
    H2 = 0.5 * (S @ V2 - V2 @ S)
    return 0.5 * (H2 + H2.conj().T)


@dataclass
class Heff:
    parts: SectorParts
    scheme: str
    denominators: str
    H1: np.ndarray                 # H_kin + V_1
    H2: np.ndarray                 # secular second-order term
    S: np.ndarray                  # SW generator (e^S H e^-S ~ H_eff)
    labels: np.ndarray             # total-energy classes (the secular projection)
    info: dict = field(default_factory=dict)

    @property
    def H(self) -> np.ndarray:
        return self.H1 + self.H2

    @property
    def H_exact(self) -> np.ndarray:
        return self.parts.H


def heff_sector(modes: Sequence, params: HM.Params, N: int, Z, dE_tol: float, *,
                scheme: str = "pair", denominators: str = "free", secular: str = "total",
                parts: SectorParts | None = None, eq_tol: float = W.EQ_TOL) -> Heff:
    """First- and second-order H_eff on one sector.

    scheme       : 'pair' (the notes' (B): pair-energy classes) or 'total'.
    denominators : 'free' (E = sum |z|, notes eq:Heff literally) or 'dressed'.
    secular      : 'total' keeps (1/2)[S, V_2] inside total-energy classes;
                   'none' keeps all of it."""
    if parts is None:
        parts = sector_parts(modes, params, N, Z, dE_tol)
    V1, V2 = split(parts, scheme, eq_tol)
    info = {}
    nz = np.abs(V2) > _ZERO
    dE = np.abs(parts.E[:, None] - parts.E[None, :])
    info["min_denominator_free"] = float(dE[nz].min()) if nz.any() else math.inf
    if denominators == "free":
        S = generator(V2, parts.E)
    elif denominators == "dressed":
        S, info["min_denominator_dressed"] = generator_dressed(V2, parts)
    else:
        raise ValueError("denominators must be 'free' or 'dressed'")
    H2 = second_order(S, V2)
    lab = gap_labels(parts.E, dE_tol, eq_tol)
    if secular == "total":
        H2 = np.where(lab[:, None] == lab[None, :], H2, 0.0)
    elif secular != "none":
        raise ValueError("secular must be 'total' or 'none'")
    info["norm_V2"] = float(np.linalg.norm(V2, 2))
    info["norm_S"] = float(np.linalg.norm(S, 2))
    return Heff(parts=parts, scheme=scheme, denominators=denominators, H1=parts.Hkin + V1,
                H2=H2, S=S, labels=lab, info=info)


# ----------------------------------------------------------------------------
# first-quantized pair operators (N = 2 product space)
# ----------------------------------------------------------------------------
def pair_energies_fq(modes: Sequence) -> np.ndarray:
    return HM.total_kinetic_op(modes).diagonal().real


def pair_out_fq(modes: Sequence, params: HM.Params, dE_tol: float):
    """(s, v_out) on the two-particle product space (sparse): v_out = bare minus
    pair-class H_nunu, s = v_out/(E_a - E_C) (free pair energies)."""
    v = (HM.H_nunu(modes, params) - HM.H_nunu(modes, params, dE_tol=dE_tol)).tocoo()
    keep = np.abs(v.data) > _ZERO
    r, c, d = v.row[keep], v.col[keep], v.data[keep]
    E = pair_energies_fq(modes)
    dE = E[r] - E[c]
    if np.any(np.abs(dE) < 1e-9):
        raise AssertionError("out-of-class hop between degenerate pair states")
    n2 = v.shape[0]
    vout = sp.csr_matrix((d, (r, c)), shape=(n2, n2))
    s = sp.csr_matrix((d / dE, (r, c)), shape=(n2, n2))
    return s, vout


def two_body_fq(modes: Sequence, params: HM.Params, dE_tol: float) -> sp.csr_matrix:
    """(1/2)[s, v_out] on the product space: the same-pair second-order term
    (no secular projection)."""
    s, v = pair_out_fq(modes, params, dE_tol)
    return (0.5 * (s @ v - v @ s)).tocsr()


def pair_class_labels_fq(modes: Sequence, dE_tol: float) -> np.ndarray:
    """(block, class) label of every product-space pair state (index (a1*M+m1)*n +
    (a2*M+m2)), as one integer; flavor ignored."""
    M = len(modes)
    n = NF * M
    midx = {tuple(z): i for i, z in enumerate(modes)}
    lab_m = np.full((M, M), -1, dtype=np.int64)
    k = 0
    for b in W.z_blocks(modes):
        for c in W.energy_classes(b.energies, dE_tol):
            for i in c:
                z1, z2 = b.pairs[i]
                lab_m[midx[z1], midx[z2]] = k
            k += 1
    m = np.arange(n) % M
    return lab_m[m[:, None], m[None, :]].reshape(-1)


def two_body_closed_form(modes: Sequence, params: HM.Params, dE_tol: float) -> sp.csr_matrix:
    """Closed form of the secular same-pair term (C7c.1): per (Z, class c),

        (2 mu)^2/2 (D_c u_c u_c^dag + u_c u_c^dag D_c) (x) Pi_sym,
        u = conj f,  D_c = diag kappa_c(E_a),  kappa_c(E) = sum_{C in Z, C not in c} |f_C|^2/(E - E_C).

    Rank <= 2 per class; for a degenerate class (width 0) it is
    (2 mu)^2 kappa_c lambda_c |fhat_c><fhat_c| (x) Pi_sym, a shift of the
    first-order coupling 2 mu lambda_c -> 2 mu lambda_c (1 + 2 mu kappa_c)."""
    M = len(modes)
    midx = {tuple(z): i for i, z in enumerate(modes)}
    Mom = np.zeros((M * M, M * M), dtype=complex)
    for b in W.z_blocks(modes):
        if b.null:
            continue
        E = b.energies
        u = b.fvals.conj()
        w = np.abs(b.fvals) ** 2
        pidx = np.array([midx[p] * M + midx[q] for p, q in b.pairs])
        for c in W.energy_classes(E, dE_tol):
            c = np.array(c)
            out = np.setdiff1d(np.arange(b.size), c)
            if out.size == 0:
                continue
            kap = np.array([np.sum(w[out] / (E[a] - E[out])) for a in c])
            uc = u[c]
            blk = 0.5 * (kap[:, None] + kap[None, :]) * np.outer(uc, uc.conj())
            Mom[np.ix_(pidx[c], pidx[c])] += (2 * params.mu) ** 2 * blk
    Pi = qs.PI_SYM.reshape(3, 3, 3, 3)            # [a1', a2', a1, a2]
    T = np.einsum("ABab,MNmn->AMBNamb n".replace(" ", ""), Pi, Mom.reshape(M, M, M, M))
    n = NF * M
    return sp.csr_matrix(T.reshape(n * n, n * n))


# ----------------------------------------------------------------------------
# product-space sector (first quantization restricted to total momentum Z)
# ----------------------------------------------------------------------------
@dataclass
class ProductSector:
    """All ordered N-tuples of orbitals with sum z = Z (repeats allowed)."""
    modes: list
    N: int
    Z: tuple
    tuples: np.ndarray      # (K, N)
    keys: np.ndarray        # base-n code, ascending

    @property
    def n(self) -> int:
        return NF * len(self.modes)

    @property
    def dim(self) -> int:
        return len(self.keys)

    def code(self, t: np.ndarray) -> np.ndarray:
        k = np.zeros(t.shape[0], dtype=np.int64)
        for j in range(self.N):
            k = k * self.n + t[:, j]
        return k

    def index(self, t: np.ndarray) -> np.ndarray:
        k = self.code(t)
        i = np.minimum(np.searchsorted(self.keys, k), self.dim - 1)
        if not np.all(self.keys[i] == k):
            raise AssertionError("tuple outside the product sector")
        return i


def product_sector(modes: Sequence, N: int, Z, max_tuples: int = 3 * 10**7) -> ProductSector:
    modes = [tuple(int(c) for c in z) for z in modes]
    n = NF * len(modes)
    if n ** N > max_tuples:
        raise MemoryError("product space too large")
    zs = np.array([modes[s % len(modes)] for s in range(n)], dtype=np.int64)
    t = np.arange(n, dtype=np.int64)[:, None]
    for _ in range(N - 1):
        t = np.concatenate([np.repeat(t, n, axis=0),
                            np.tile(np.arange(n, dtype=np.int64), len(t))[:, None]], axis=1)
        # prune nothing (exact sum check at the end); sizes are small for N <= 4
    tot = zs[t].sum(axis=1)
    t = t[np.all(tot == np.array(Z), axis=1)]
    PS = ProductSector(modes=modes, N=N, Z=tuple(int(c) for c in Z), tuples=t,
                       keys=np.zeros(0, dtype=np.int64))
    keys = PS.code(t)
    order = np.argsort(keys)
    PS.tuples, PS.keys = t[order], keys[order]
    return PS


def lift_pair(h: sp.spmatrix, PS: ProductSector, i: int, j: int) -> sp.csr_matrix:
    """Two-particle operator h (n^2 x n^2, index s1*n + s2) acting on particles
    (i, j) of the product sector."""
    n = PS.n
    h = sp.csc_matrix(h)
    col = PS.tuples[:, i] * n + PS.tuples[:, j]
    cnt = np.diff(h.indptr)[col]
    src = np.repeat(np.arange(PS.dim), cnt)
    offs = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    ptr = np.repeat(h.indptr[col], cnt) + offs
    rows, vals = h.indices[ptr], h.data[ptr]
    t = PS.tuples[src].copy()
    t[:, i], t[:, j] = np.divmod(rows, n)
    return sp.csr_matrix((vals, (PS.index(t), src)), shape=(PS.dim, PS.dim))


def fock_to_product(PS: ProductSector, S: NB.Sector) -> sp.csr_matrix:
    """Isometry (K x dim): Fock state -> (1/sqrt N!) sum_pi sgn(pi) |o_pi>."""
    N = S.N
    occ = S.occ.astype(np.int64)
    rows, cols, vals = [], [], []
    w = 1 / math.sqrt(math.factorial(N))
    for pm in itertools.permutations(range(N)):
        inv = sum(1 for a in range(N) for b in range(a + 1, N) if pm[a] > pm[b])
        rows.append(PS.index(occ[:, list(pm)]))
        cols.append(np.arange(S.dim))
        vals.append(np.full(S.dim, (-1.0) ** inv * w))
    return sp.csr_matrix((np.concatenate(vals).astype(complex),
                          (np.concatenate(rows), np.concatenate(cols))), shape=(PS.dim, S.dim))


def connected_parts(modes: Sequence, params: HM.Params, N: int, Z, dE_tol: float) -> dict:
    """Linked-cluster decomposition of the pair-scheme second-order term
    (free denominators, no secular projection) on one Fock sector.

    Returns dense dim x dim arrays:
      H2           : (1/2)[S, V_2] from the Fock-sector matrices (notes eq:Heff);
      two          : sum over pairs p of (1/2)[s_p, v_p]          (same pair);
      three        : sum over p != q sharing one neutrino of (1/2)[s_p, v_q];
      disc         : sum over disjoint p, q of (1/2)[s_p, v_q]    (= 0);
      disc_one_sided: sum over disjoint p, q of (1/2) s_p v_q    (the disconnected
                     paths V_aC V_Cb/(E_a - E_C) of eq:Heff, nonzero; they cancel
                     against the (1/2)(-v_q s_p) ones)."""
    parts = sector_parts(modes, params, N, Z, dE_tol)
    _, V2 = split(parts, "pair")
    H2 = second_order(generator(V2, parts.E), V2)
    s2, v2 = pair_out_fq(modes, params, dE_tol)
    PS = product_sector(modes, N, Z)
    Q = fock_to_product(PS, parts.S)
    pairs = list(itertools.combinations(range(N), 2))
    sQ = {p: (lift_pair(s2, PS, *p).conj().T @ Q).tocsc() for p in pairs}   # s_p^dag Q
    vQ = {p: (lift_pair(v2, PS, *p) @ Q).tocsc() for p in pairs}
    vdQ = {p: (lift_pair(v2, PS, *p).conj().T @ Q).tocsc() for p in pairs}
    sQf = {p: (lift_pair(s2, PS, *p) @ Q).tocsc() for p in pairs}
    dim = parts.S.dim
    out = {k: np.zeros((dim, dim), dtype=complex) for k in ("two", "three", "disc", "disc_one_sided")}
    for p in pairs:
        for q in pairs:
            sv = (sQ[p].conj().T @ vQ[q]).toarray()          # Q^dag s_p v_q Q
            vs = (vdQ[q].conj().T @ sQf[p]).toarray()        # Q^dag v_q s_p Q
            shared = len(set(p) & set(q))
            key = {2: "two", 1: "three", 0: "disc"}[shared]
            out[key] += 0.5 * (sv - vs)
            if shared == 0:
                out["disc_one_sided"] += 0.5 * sv
    out["H2"] = H2
    out["parts"] = parts
    return out


# ----------------------------------------------------------------------------
# three-body flavor operator (C7c.5)
# ----------------------------------------------------------------------------
def flavor_permutation(perm: Sequence[int]) -> np.ndarray:
    """27 x 27 operator moving the flavor of qutrit j to qutrit perm[j]:
    |x_0 x_1 x_2> -> |y> with y[perm[j]] = x[j]."""
    P = np.zeros((27, 27), dtype=complex)
    for x in itertools.product(range(3), repeat=3):
        y = [0, 0, 0]
        for j in range(3):
            y[perm[j]] = x[j]
        P[(y[0] * 3 + y[1]) * 3 + y[2], (x[0] * 3 + x[1]) * 3 + x[2]] = 1.0
    return P


#: cyclic shift C|x0 x1 x2> = |x2 x0 x1> (= P_01 P_12 with P_ij the flavor SWAP)
CYCLE = flavor_permutation((1, 2, 0))


def s3_basis() -> dict:
    """The six flavor permutations on three qutrits: '1', 'P01', 'P02', 'P12', 'C', 'C2'."""
    return {"1": np.eye(27, dtype=complex), "P01": flavor_permutation((1, 0, 2)),
            "P02": flavor_permutation((2, 1, 0)), "P12": flavor_permutation((0, 2, 1)),
            "C": CYCLE, "C2": CYCLE @ CYCLE}


def cyclic_phases(a: float, b: float) -> np.ndarray:
    """phi_k (k = 0, 1, 2) with exp(-i (a (C + C^dag) + b i (C - C^dag))) =
    sum_k e^{-i phi_k} Pi_k, Pi_k the projector on C = omega^k."""
    k = np.arange(3)
    return 2 * a * np.cos(2 * np.pi * k / 3) - 2 * b * np.sin(2 * np.pi * k / 3)


def three_body_flavor_target(phis: Sequence[float]) -> np.ndarray:
    """sum_k e^{-i phi_k} Pi_k, Pi_k = (1/3) sum_m omega^{-k m} C^m (27 x 27)."""
    w = np.exp(2j * np.pi / 3)
    Cm = [np.eye(27, dtype=complex), CYCLE, CYCLE @ CYCLE]
    U = np.zeros((27, 27), dtype=complex)
    for k in range(3):
        Pk = sum(w ** (-k * m) * Cm[m] for m in range(3)) / 3
        U += np.exp(-1j * phis[k]) * Pk
    return U


def cswap_native(c: int, v: int, a: int, b: int, k: int | None = None) -> qs.Circuit:
    """SWAP(a, b) controlled on wire c having value v, SUM + single-qutrit gates:
    SWAP = SUM^dag(a->b) . B . SUM(a->b) with B|a,b> = |b - a, b>, and
    C_v(B) = C_v(X12 on a) then the multiplexed shift a += b [c == v]."""
    from . import arith as ar
    from . import arith_bcrs as bc
    C = qs.Circuit(k)
    C.gate(qs.SUM, [a, b], label="SUM")
    C.extend(bc.controlled_u_native(qs.X12, c, v, a, k))
    C.extend(ar.multiplexed_shift(lambda cc, bb: bb * (cc == v), [c, b], a, k, label="CvSUM"))
    C.gate(qs.SUM_DAG, [a, b], label="SUM^dag")
    return C


def controlled_cycle_power(anc: int, wires: Sequence[int], k: int | None = None) -> qs.Circuit:
    """|m>_anc |x> -> |m>_anc C^m |x>  (C on the three ``wires``):
    C^m = C_{m=1}(P_01) C_{m!=0}(P_12) C_{m=2}(P_01), applied right to left."""
    w0, w1, w2 = wires
    C = qs.Circuit(k)
    C.extend(cswap_native(anc, 2, w0, w1, k))          # m = 2: P_01 first
    C.extend(cswap_native(anc, 1, w1, w2, k))          # m != 0: P_12
    C.extend(cswap_native(anc, 2, w1, w2, k))
    C.extend(cswap_native(anc, 1, w0, w1, k))          # m = 1: P_01 last
    return C


def three_body_flavor_circuit(phis: Sequence[float], wires: Sequence[int] = (0, 1, 2),
                              anc: int = 3, k: int | None = 4) -> qs.Circuit:
    """sum_k e^{-i phi_k} Pi_k on three flavor qutrits with one ancilla in |0>
    (exact phase estimation of C, C^3 = 1):  F_anc, C^m controlled on the
    ancilla, F^dag_anc (ancilla now holds k), phase e^{-i phi_k} on the ancilla,
    then the inverse of the first three steps (ancilla returns to |0>)."""
    pre = qs.Circuit(k)
    pre.gate(qs.HADAMARD, [anc], label="F")
    pre.extend(controlled_cycle_power(anc, wires, k))
    pre.gate(qs.HADAMARD.conj().T, [anc], label="F^dag")
    C = qs.Circuit(k)
    C.extend(pre)
    C.gate(qs.phase(-np.asarray(phis, dtype=float)), [anc], label="phi_k")
    C.extend(pre.inverse())
    return C
