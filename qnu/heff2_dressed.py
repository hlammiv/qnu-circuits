"""Second-order H_eff with mass-dressed energy classes (task C7c.6-8).

Mass basis
----------
The one-body H_kin is diagonal in momentum and, per momentum, equal to
|z| + U Mt2 U^dag/(2|z|).  Its eigenvectors are the PMNS columns U[:, i] for
EVERY z, so H_kin is diagonal in the product basis |i, z> (mass i, momentum z)
with eigenvalue  e(i, z) = |z| + (m_i^2 - m2_shift)/(2|z|)  (``Params.m2_shift``).
The pair interaction 2 mu G (x) Pi_sym is unchanged by U (x) U (Pi_sym is U(3)
invariant), so in the mass-orbital Fock basis the sector matrix of H_nunu is
IDENTICAL to the flavor-basis one and H_kin is diagonal.  :func:`mass_transform`
gives the Fock-sector unitary T (flavor basis <- mass basis).

Dressed pair classes
--------------------
Pi_sym conserves the unordered mass content {i, j} of a pair (it only symmetrises
the order), so H_nunu is block diagonal in (Z, {i, j}).  A dressed class is a
gap class (:func:`qnu.weights.energy_classes`, gap >= dE_tol) of the dressed pair
energies  e(i, z1) + e(j, z2)  over the ordered pair states (z1 i, z2 j) of one
(Z, {i, j}) block.  Then, per (Z, {i, j}, class c),

    P_c H_nunu P_c = 2 mu lambda |w_c><w_c|,
    w_c(z1 a, z2 b) ~ conj f(z1, z2) [ (a, b) in {(i, j), (j, i)} ] 1_c(z1 a, z2 b),

RANK ONE (:func:`dressed_class_terms`).  For i != j the class can contain
(z1 i, z2 j) without (z1 j, z2 i) (they differ by (m_i^2 - m_j^2)(1/2|z1| - 1/2|z2|)),
and then w_c is entangled between momentum and mass order (Schmidt rank 2).
In particular the forward flavor-exchange hop (z1 i, z2 j) -> (z1 j, z2 i) is
OUT of the model space unless |z1| = |z2| or dE_tol exceeds that difference.

Everything is dense on ONE Fock sector, guarded by :func:`qnu._guard.check_dense`.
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
from . import heff2 as HE
from . import qutrit_sim as qs

NF = HM.NF
_ZERO = 1e-13


# ----------------------------------------------------------------------------
# mass basis
# ----------------------------------------------------------------------------
def mass_eigensystem(params: HM.Params):
    """(m2, U): m2[i] = m_i^2 - m2_shift and the PMNS matrix (columns = mass states
    in the flavor basis), so that ``params.mass_matrix() = U diag(m2) U^dag``."""
    m2 = np.array([0.0, params.dm21, params.dm31]) - params.m2_shift
    return m2, params.U


def mass_orbital_energies(modes: Sequence, params: HM.Params) -> np.ndarray:
    """e[s] = |z_m| + m2[i]/(2|z_m|) for the mass orbital s = i*M + m."""
    m2, _ = mass_eigensystem(params)
    k = np.array([kinetic_energy(z) for z in modes])
    return (k[None, :] + m2[:, None] / (2 * k[None, :])).ravel()


def free_orbital_energies(modes: Sequence) -> np.ndarray:
    return HE.orbital_energies(modes)


def mass_transform(S: NB.Sector, params: HM.Params) -> np.ndarray:
    """Unitary T (dim x dim): column r = the mass-orbital Slater determinant with
    the occupied orbitals S.occ[r] read as (mass i, mode m), expanded in the
    flavor Fock basis of the same sector.  T^dag H_kin T is diagonal."""
    check_dense(S.dim, what="mass transform")
    _, U = mass_eigensystem(params)
    M = len(S.modes)
    occ = S.occ.astype(np.int64)
    I, Mo = np.divmod(occ, M)                  # mass labels, modes
    N = S.N
    T = np.zeros((S.dim, S.dim), dtype=complex)
    cols = np.arange(S.dim)
    for alpha in itertools.product(range(NF), repeat=N):
        a = np.array(alpha)
        s = a[None, :] * M + Mo                 # flavor orbitals (same order)
        amp = np.prod(U[a[None, :], I], axis=1)
        ok = np.all(np.diff(np.sort(s, axis=1), axis=1) != 0, axis=1) if N > 1 else np.ones(S.dim, bool)
        if not ok.any():
            continue
        s, amp, c = s[ok], amp[ok], cols[ok]
        order = np.argsort(s, axis=1, kind="stable")
        # parity of the sorting permutation
        par = np.zeros(len(s), dtype=np.int64)
        for x in range(N):
            for y in range(x + 1, N):
                par += order[:, x] > order[:, y]
        rows = np.searchsorted(S.rank, S.ranks_of(np.sort(s, axis=1)))
        np.add.at(T, (rows, c), amp * np.where(par % 2, -1.0, 1.0))
    return T


# ----------------------------------------------------------------------------
# pair classes (on ordered orbital pairs)
# ----------------------------------------------------------------------------
def pair_class_table(modes: Sequence, params: HM.Params | None, dE_tol: float, *,
                     classes: str = "dressed", eq_tol: float = W.EQ_TOL) -> np.ndarray:
    """Integer label lab[o1, o2] of every ordered orbital pair (o = i*M + m).

    classes='dressed': gap classes of e(o1) + e(o2) inside each (Z, {i, j}) group
                       (mass orbitals, needs params);
    classes='free'   : gap classes of |z1| + |z2| inside each Z (flavor blind);
                       identical to the classes of ``nbody.sector_H(dE_tol=...)``.
    Labels are symmetric, lab[o1, o2] = lab[o2, o1]."""
    M = len(modes)
    n = NF * M
    zs = np.array([modes[s % M] for s in range(n)], dtype=np.int64)
    mass = np.arange(n) // M
    if classes == "dressed":
        e = mass_orbital_energies(modes, params)
    elif classes == "free":
        e = free_orbital_energies(modes)
    else:
        raise ValueError("classes must be 'dressed' or 'free'")
    o1, o2 = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    o1, o2 = o1.ravel(), o2.ravel()
    Z = zs[o1] + zs[o2]
    if classes == "dressed":
        key = np.stack([Z[:, 0], Z[:, 1], np.minimum(mass[o1], mass[o2]),
                        np.maximum(mass[o1], mass[o2])], axis=1)
    else:
        key = Z
    _, grp = np.unique(key, axis=0, return_inverse=True)
    grp = grp.reshape(-1)
    E = e[o1] + e[o2]
    lab = np.empty(n * n, dtype=np.int64)
    nxt = 0
    for g in range(grp.max() + 1):
        idx = np.flatnonzero(grp == g)
        for c in W.energy_classes(E[idx], dE_tol, eq_tol):
            lab[idx[c]] = nxt
            nxt += 1
    return lab.reshape(n, n)


def _occ_masks(S: NB.Sector) -> np.ndarray:
    occ = S.occ.astype(np.int64)
    return np.bitwise_or.reduce(np.left_shift(np.int64(1), occ), axis=1)


def _bits(x: np.ndarray, n: int) -> np.ndarray:
    """(len, 2) positions of the two set bits of each entry of x."""
    out = np.full((len(x), 2), -1, dtype=np.int64)
    cnt = np.zeros(len(x), dtype=np.int64)
    for b in range(n):
        on = (x >> b) & 1 == 1
        out[on, cnt[on]] = b
        cnt[on] += 1
    return out


def classed_interaction(V: np.ndarray, S: NB.Sector, lab: np.ndarray, *,
                        tol: float = 1e-14) -> np.ndarray:
    """P-restricted interaction: keep a matrix element of the (pair) interaction V
    iff it is diagonal or its pair hop (o1 o2) -> (o3 o4) stays inside one class
    of ``lab``.  Valid in any orbital basis in which ``lab`` is defined."""
    mask = _occ_masks(S)
    r, c = np.nonzero(np.abs(V) > tol)
    off = r != c
    r, c = r[off], c[off]
    x = mask[r] ^ mask[c]
    add, rem = x & mask[r], x & mask[c]
    nb = np.array([bin(int(v)).count("1") for v in add])
    if np.any(nb != 2):
        raise AssertionError("interaction element that is not a single pair hop")
    a = _bits(add, S.n_orb)
    b = _bits(rem, S.n_orb)
    keep = lab[a[:, 0], a[:, 1]] == lab[b[:, 0], b[:, 1]]
    out = np.diag(np.diag(V)).astype(complex)
    out[r[keep], c[keep]] = V[r[keep], c[keep]]
    return out


def pair_hop_denominators(V2: np.ndarray, S: NB.Sector, e: np.ndarray, *,
                          tol: float = 1e-14) -> np.ndarray:
    """Pair-energy difference e(o3)+e(o4) - e(o1)-e(o2) of each nonzero element of
    V2 (= the total-energy difference, spectators cancel)."""
    E = e[S.occ.astype(np.int64)].sum(axis=1)
    r, c = np.nonzero(np.abs(V2) > tol)
    return np.abs(E[r] - E[c])


# ----------------------------------------------------------------------------
# dressed H_eff on a sector (mass basis)
# ----------------------------------------------------------------------------
@dataclass
class DressedHeff:
    S: NB.Sector
    T: np.ndarray            # flavor Fock basis <- mass Fock basis
    Ed: np.ndarray           # dressed total energies (H_kin diagonal, mass basis)
    V: np.ndarray            # bare interaction (mass basis = flavor basis matrix)
    V1: np.ndarray
    V2: np.ndarray
    Sgen: np.ndarray         # SW generator
    H2: np.ndarray           # (secular) second-order term
    dE_tol: float
    classes: str
    info: dict = field(default_factory=dict)

    @property
    def H_exact(self) -> np.ndarray:
        return np.diag(self.Ed).astype(complex) + self.V

    @property
    def H1(self) -> np.ndarray:
        return np.diag(self.Ed).astype(complex) + self.V1

    @property
    def H(self) -> np.ndarray:
        return self.H1 + self.H2


@dataclass
class MassSector:
    """Sector data reused across mu: T, dressed energies, interaction at mu = 1."""
    S: NB.Sector
    T: np.ndarray
    e: np.ndarray            # mass-orbital energies
    Ed: np.ndarray
    V: np.ndarray            # at mu = 1, mass basis


def mass_sector(modes: Sequence, params: HM.Params, N: int, Z, *,
                allow_large: bool = False) -> MassSector:
    """Mass-basis sector; V is built at mu = 1 (scale it by mu)."""
    S = NB.sector_basis(modes, N, Z)
    check_dense(S.dim, allow_large=allow_large, what="dressed H_eff sector")
    p1 = HM.Params(**{**params.__dict__, "mu": 1.0})
    V = NB.sector_H(modes, p1, N, Z, include_kin=False, sector=S)[0].toarray()
    T = mass_transform(S, params)
    e = mass_orbital_energies(modes, params)
    Ed = e[S.occ.astype(np.int64)].sum(axis=1)
    return MassSector(S=S, T=T, e=e, Ed=Ed, V=V)


def heff_dressed(ms: MassSector, mu: float, dE_tol: float, *, classes: str = "dressed",
                 secular: str = "total", params: HM.Params | None = None,
                 modes: Sequence | None = None, lab: np.ndarray | None = None,
                 eq_tol: float = W.EQ_TOL) -> DressedHeff:
    """First- and second-order H_eff with dressed denominators, in the mass basis.

    classes : 'dressed' (pair classes of H_kin eigenvalues per (Z, {i, j})) or
              'free' (classes of |z1|+|z2|, as in qnu.heff2; then this equals
              ``heff2.heff_sector(denominators='dressed')`` up to the basis change
              and the secular projection).
    secular : 'total' keeps (1/2)[S, V2] inside gap classes of the total DRESSED
              energy (classes='dressed') / total free energy (classes='free');
              'none' keeps everything."""
    S = ms.S
    if lab is None:
        lab = pair_class_table(modes if modes is not None else S.modes, params, dE_tol,
                               classes=classes, eq_tol=eq_tol)
    V = mu * ms.V
    V1 = classed_interaction(V, S, lab)
    V2 = V - V1
    dE = ms.Ed[:, None] - ms.Ed[None, :]
    nz = np.abs(V2) > _ZERO * max(mu, 1e-300)
    info = {}
    info["min_denominator"] = float(np.abs(dE[nz]).min()) if nz.any() else math.inf
    if info["min_denominator"] < 1e-9:
        raise ValueError("dressed denominators vanish")
    G = np.zeros_like(V2)
    G[nz] = V2[nz] / dE[nz]
    H2 = HE.second_order(G, V2)
    if secular == "total":
        Etot = ms.Ed if classes == "dressed" else HE.free_energies(S)
        tl = HE.gap_labels(Etot, dE_tol, eq_tol)
        H2 = np.where(tl[:, None] == tl[None, :], H2, 0.0)
        info["n_total_classes"] = int(tl.max() + 1)
    elif secular != "none":
        raise ValueError("secular must be 'total' or 'none'")
    info["norm_V2"] = float(np.linalg.norm(V2, 2))
    info["norm_S"] = float(np.linalg.norm(G, 2))
    info["kept_offdiag"] = int(np.count_nonzero(np.abs(V1 - np.diag(np.diag(V1))) > 0))
    info["bare_offdiag"] = int(np.count_nonzero(np.abs(V - np.diag(np.diag(V))) > _ZERO * mu))
    return DressedHeff(S=S, T=ms.T, Ed=ms.Ed, V=V, V1=V1, V2=V2, Sgen=G, H2=H2,
                       dE_tol=dE_tol, classes=classes, info=info)


# ----------------------------------------------------------------------------
# pair-level (first-quantized) dressed classes: rank-one census
# ----------------------------------------------------------------------------
def classed_pair_op(modes: Sequence, params: HM.Params, dE_tol: float, *,
                    classes: str = "dressed") -> sp.csr_matrix:
    """First-quantized pair interaction restricted to pair classes, in the
    MASS-orbital product basis (the bare matrix is basis independent)."""
    h = HM.H_nunu(modes, params).tocoo()
    lab = pair_class_table(modes, params, dE_tol, classes=classes).ravel()
    keep = lab[h.row] == lab[h.col]
    return sp.csr_matrix((h.data[keep], (h.row[keep], h.col[keep])), shape=h.shape)


def dressed_class_terms(modes: Sequence, params: HM.Params, dE_tol: float, *,
                        tol: float = 1e-10) -> list:
    """One record per (Z, {i, j}, dressed class) with a nonzero term:

    rank     : numerical rank of P_c H_nunu P_c (on the product space, all states);
    rank_phys: rank on the antisymmetric (physical) subspace;
    schmidt  : Schmidt rank of the physical vector w_c between the momentum pair
               (z1, z2) and the ordered mass pair (a, b);
    n_pairs  : ordered momentum pairs in the class; width : dressed energy width;
    split    : True if some D has (D, i, j) and (D, j, i) in different classes;
    lam      : the eigenvalue / (2 mu)."""
    M = len(modes)
    n = NF * M
    e = mass_orbital_energies(modes, params)
    lab = pair_class_table(modes, params, dE_tol, classes="dressed")
    h = (HM.H_nunu(modes, params) / (2 * params.mu)).tocsr()
    swap = HM.swap_operator(n)
    PA = (sp.identity(n * n) - swap) * 0.5
    out = []
    zs = np.array([modes[s % M] for s in range(n)])
    for c in np.unique(lab):
        o1, o2 = np.nonzero(lab == c)
        idx = o1 * n + o2
        blk = h[idx][:, idx].toarray()
        if np.abs(blk).max() < tol:
            continue
        sv = np.linalg.svd(blk, compute_uv=False)
        P = PA[idx][:, idx].toarray()
        bp = P @ blk @ P
        svp, vecs = np.linalg.eigh(0.5 * (bp + bp.conj().T))
        rank_phys = int(np.sum(np.abs(svp) > tol * max(1, np.abs(svp).max())))
        w = vecs[:, np.argmax(np.abs(svp))]
        # Schmidt rank momentum (m1, m2) x mass order (a, b)
        mom = (o1 % M) * M + (o2 % M)
        ms_ = (o1 // M) * NF + (o2 // M)
        um, mi = np.unique(mom, return_inverse=True)
        ua, ai = np.unique(ms_, return_inverse=True)
        Wm = np.zeros((len(um), len(ua)), dtype=complex)
        Wm[mi, ai] = w
        sch = int(np.sum(np.linalg.svd(Wm, compute_uv=False) > 1e-8))
        i, j = sorted((int(o1[0] // M), int(o2[0] // M)))
        Z = tuple(int(v) for v in zs[o1[0]] + zs[o2[0]])
        # split: some momentum pair with only one of the two mass orders
        split = False
        if i != j:
            pres = {(a % M, b % M, a // M) for a, b in zip(o1, o2)}
            split = any((m1, m2, j if a == i else i) not in pres for m1, m2, a in pres)
        E = e[o1] + e[o2]
        out.append(dict(Z=Z, ij=(int(i), int(j)), rank=int(np.sum(sv > tol * sv[0])),
                        rank_phys=rank_phys, schmidt=sch, n_pairs=int(len(np.unique(mom))),
                        size=int(len(idx)), width=float(E.max() - E.min()), split=bool(split),
                        lam=float(np.abs(svp).max())))
    return out


def min_out_denominator(modes: Sequence, params: HM.Params, dE_tol: float, *,
                        classes: str = "dressed", energies: str = "dressed") -> float:
    """Smallest |pair energy change| over the OUT hops (nonzero bare matrix
    elements between different classes) of the pair interaction; 'energies'
    selects which energies form the denominator."""
    h = HM.H_nunu(modes, params).tocoo()
    lab = pair_class_table(modes, params, dE_tol, classes=classes).ravel()
    n = int(math.isqrt(h.shape[0]))
    e = mass_orbital_energies(modes, params) if energies == "dressed" else free_orbital_energies(modes)
    E = (e[:, None] + e[None, :]).ravel()
    sel = (lab[h.row] != lab[h.col]) & (np.abs(h.data) > 1e-14)
    if not sel.any():
        return math.inf
    return float(np.abs(E[h.row[sel]] - E[h.col[sel]]).min())


# ----------------------------------------------------------------------------
# C7c.7: three-body term
# ----------------------------------------------------------------------------
def pair_out_ops(modes: Sequence, params: HM.Params, dE_tol: float, *,
                 classes: str = "dressed"):
    """(s, v_out, v_in) first-quantized on the pair product space in the
    mass-orbital basis, dressed denominators (classes='free': free classes,
    still dressed denominators)."""
    h = HM.H_nunu(modes, params).tocoo()
    lab = pair_class_table(modes, params, dE_tol, classes=classes).ravel()
    e = mass_orbital_energies(modes, params)
    E = (e[:, None] + e[None, :]).ravel()
    sh = h.shape
    inn = lab[h.row] == lab[h.col]
    out = ~inn & (np.abs(h.data) > 1e-15)
    dE = E[h.row[out]] - E[h.col[out]]
    if np.any(np.abs(dE) < 1e-9):
        raise ValueError("out hop between degenerate pair states")
    vin = sp.csr_matrix((h.data[inn], (h.row[inn], h.col[inn])), shape=sh)
    vout = sp.csr_matrix((h.data[out], (h.row[out], h.col[out])), shape=sh)
    s = sp.csr_matrix((h.data[out] / dE, (h.row[out], h.col[out])), shape=sh)
    return s, vout, vin


def shell_structure(modes: Sequence, params: HM.Params, dE_tol: float, *,
                    classes: str = "dressed", tol: float = 1e-10) -> list:
    """Per pair block (Z, {i, j}) (dressed) or Z (free): the generator s and v_out
    live in the span of the SHELL vectors (exact-degeneracy classes, dE_tol = 0)
    of the block.  Returns per block: size, n_shells (nonzero), rank of s, rank
    of v_out, and the residual of projecting s on the shell span."""
    M = len(modes)
    n = NF * M
    s, vout, _ = pair_out_ops(modes, params, dE_tol, classes=classes)
    shell = pair_class_table(modes, params, 0.0, classes=classes)
    zs = np.array([modes[o % M] for o in range(n)])
    mass = np.arange(n) // M
    o1, o2 = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    o1, o2 = o1.ravel(), o2.ravel()
    if classes == "dressed":
        key = np.stack([(zs[o1] + zs[o2])[:, 0], (zs[o1] + zs[o2])[:, 1],
                        np.minimum(mass[o1], mass[o2]), np.maximum(mass[o1], mass[o2])], axis=1)
    else:
        key = np.stack([(zs[o1] + zs[o2])[:, 0], (zs[o1] + zs[o2])[:, 1]], axis=1)
    uk, grp = np.unique(key, axis=0, return_inverse=True)
    grp = grp.reshape(-1)
    h = HM.H_nunu(modes, params).tocsr()
    sw = HM.swap_operator(n)
    PA = (sp.identity(n * n) - sw) * 0.5
    out = []
    for g in range(len(uk)):
        idx = np.flatnonzero(grp == g)
        sb = s[idx][:, idx].toarray()
        if np.abs(sb).max() < tol:
            continue
        P = PA[idx][:, idx].toarray()
        hb = P @ h[idx][:, idx].toarray() @ P
        vb = P @ vout[idx][:, idx].toarray() @ P
        sb = P @ sb @ P
        # shell projector: per shell, the rank-one physical vector of h
        sl = shell.ravel()[idx]
        Q = np.zeros((len(idx), len(idx)), dtype=complex)
        nsh = 0
        for c in np.unique(sl):
            m = sl == c
            hc = np.where(m[:, None] & m[None, :], hb, 0)
            w, v = np.linalg.eigh(0.5 * (hc + hc.conj().T))
            for k in np.flatnonzero(np.abs(w) > tol):
                Q += np.outer(v[:, k], v[:, k].conj())
                nsh += 1
        rk = lambda A: int(np.sum(np.linalg.svd(A, compute_uv=False) > tol))  # noqa: E731
        out.append(dict(key=tuple(int(x) for x in uk[g]), size=len(idx), n_shells=nsh,
                        rank_s=rk(sb), rank_vout=rk(vb),
                        resid=float(max(np.abs(Q @ sb @ Q - sb).max(), np.abs(Q @ vb @ Q - vb).max()))))
    return out


def three_body_momentum(modes: Sequence, dE_tol: float, *, tol: float = 1e-10) -> dict:
    """Momentum structure of the shared-neutrino term with p = (01), q = (12)
    (free classes and denominators, flavor part Pi_01 Pi_12 factored out, C7c.1):
    X = Gt_01 Gout_12 on the 3-particle momentum space, Gt = Gout/(E' - E).
    One term per (Z_a of pair 01, Z_b of pair 12) with X != 0.  Returns the
    number of terms, their ranks and supports, and per-block ranks of Gt/Gout."""
    M = len(modes)
    midx = {tuple(z): i for i, z in enumerate(modes)}
    blocks = []
    for b in W.z_blocks(modes):
        if b.null:
            continue
        cl = W.energy_classes(b.energies, dE_tol)
        if len(cl) < 2:
            continue
        lab = np.empty(b.size, dtype=int)
        for k, c in enumerate(cl):
            lab[c] = k
        G = np.outer(b.fvals.conj(), b.fvals)
        out = lab[:, None] != lab[None, :]
        dE = b.energies[:, None] - b.energies[None, :]
        Gout = np.where(out, G, 0)
        Gt = np.zeros_like(G)
        Gt[out] = G[out] / dE[out]
        if np.abs(Gout).max() < tol:
            continue
        pidx = np.array([midx[p] * M + midx[q] for p, q in b.pairs])
        blocks.append(dict(Z=b.Z, pidx=pidx, Gout=Gout, Gt=Gt, n_classes=len(cl),
                           rank_Gt=int(np.linalg.matrix_rank(Gt, tol)),
                           rank_Gout=int(np.linalg.matrix_rank(Gout, tol)),
                           n_shells=len(set(np.round(b.energies, 9)))))
    I = sp.identity(M, format="csr")
    terms = []
    for A in blocks:
        GA = sp.csr_matrix((M * M, M * M), dtype=complex)
        GA = GA.tolil()
        GA[np.ix_(A["pidx"], A["pidx"])] = A["Gt"]
        GA = sp.kron(GA.tocsr(), I, format="csr")                      # particles (0, 1)
        for B in blocks:
            GB = sp.lil_matrix((M * M, M * M), dtype=complex)
            GB[np.ix_(B["pidx"], B["pidx"])] = B["Gout"]
            GB = sp.kron(I, GB.tocsr(), format="csr")                  # particles (1, 2)
            X = (GA @ GB).tocsr()
            X.eliminate_zeros()
            if X.nnz == 0 or abs(X).max() < tol:
                continue
            r = np.unique(X.nonzero()[0]); c = np.unique(X.nonzero()[1])
            Xd = X[r][:, c].toarray()
            terms.append(dict(Za=A["Z"], Zb=B["Z"], rank=int(np.linalg.matrix_rank(Xd, tol)),
                              rows=len(r), cols=len(c)))
    return dict(blocks=[{k: v for k, v in b.items() if k in ("Z", "n_classes", "rank_Gt",
                                                              "rank_Gout", "n_shells")}
                        for b in blocks], terms=terms)


def group_commutator(Sg: np.ndarray, V2: np.ndarray, delta: float, *,
                     factors_S=None, factors_V=None) -> np.ndarray:
    """e^{delta S} e^{-i delta V2} e^{-delta S} e^{i delta V2} = exp(-i 2 delta^2 H2
    + O(delta^3)), H2 = (1/2)[S, V2].  With ``factors_S`` / ``factors_V`` (lists of
    pair operators s_p, v_q summing to S, V2) the exponentials are replaced by
    ordered products over pairs, as a circuit would do."""
    from scipy.linalg import expm

    def prod(fs, a):
        U = np.eye(Sg.shape[0], dtype=complex)
        for f in fs:
            U = U @ expm(a * f)
        return U

    if factors_S is None:
        A = expm(delta * Sg); Ai = expm(-delta * Sg)
    else:
        A = prod(factors_S, delta); Ai = prod(factors_S[::-1], -delta)
    if factors_V is None:
        B = expm(-1j * delta * V2); Bi = expm(1j * delta * V2)
    else:
        B = prod(factors_V, -1j * delta); Bi = prod(factors_V[::-1], 1j * delta)
    return A @ B @ Ai @ Bi


# ----------------------------------------------------------------------------
# C7c.7: cheaper controlled SWAP and the 3-cycle circuit
# ----------------------------------------------------------------------------
def lin_frame(a: int, b: int, k: int | None = None) -> qs.Circuit:
    """L: |x, y> -> |y - x, x + y>  (a holds x, b holds y), 2 SUM:
    SUM(a->b) gives (x, x + y), SUM(b->a) gives (2x + y, x + y) = (y - x, x + y).
    In this frame SWAP = X12 on wire a:  SWAP = L^dag (X12 (x) 1) L."""
    C = qs.Circuit(k)
    C.gate(qs.SUM, [a, b], label="SUM").gate(qs.SUM, [b, a], label="SUM")
    return C


def cswap_lin(c: int, values, a: int, b: int, k: int | None = None, *,
              ft: bool = False) -> qs.Circuit:
    """SWAP(a, b) controlled on wire c being in ``values`` (an int or a set):
    L^dag C_values(X12 on a) L.  Near term: 2 + 3 + 2 = 7 SUM (any value set).
    ft=True: C_v(X12) from the exact Clifford+P9 C_0(S_01) of BCRS (15 T), with
    values = {v} or {v, w} (two values: X12 . C_u(X12), u the third value)."""
    from . import arith_bcrs as bc
    vals = {int(values)} if np.isscalar(values) else {int(v) for v in values}
    C = qs.Circuit(k)
    C.extend(lin_frame(a, b, k))
    if not ft:
        phi = np.zeros((3, 3))
        U = qs.X12
        from scipy.linalg import schur
        Tm, V = schur(U, output="complex")
        lam = np.angle(np.diag(Tm))
        for v in vals:
            phi[v] = lam
        C.gate(V.conj().T, [a], label="V^dag")
        C.extend(bc.diagonal_2q(phi, c, a, k))
        C.gate(V, [a], label="V")
    else:
        if len(vals) == 2:
            u = ({0, 1, 2} - vals).pop()
            C.gate(qs.X12, [a], label="X12")
            vals = {u}
        if len(vals) != 1:
            raise ValueError("ft=True needs one or two control values")
        v = vals.pop()
        # C_v(X12) = X_c^{v} X_a C_0(S01) X_a^-1 X_c^{-v}  (X S01 X^-1 = S12 = X12)
        sh = (-v) % 3
        if sh:
            C.gate(np.linalg.matrix_power(qs.X_PLUS, sh), [c], label="X")
        C.gate(qs.X_MINUS, [a], label="X^-1")
        C.extend(bc.cs01_p9(c, a, k))
        C.gate(qs.X_PLUS, [a], label="X")
        if sh:
            C.gate(np.linalg.matrix_power(qs.X_PLUS, -sh), [c], label="X^-1")
    C.extend(lin_frame(a, b, k).inverse())
    return C


def controlled_cycle_power_lin(anc: int, wires: Sequence[int], k: int | None = None, *,
                               ft: bool = False) -> qs.Circuit:
    """|m>|x> -> |m> C^m |x> with three L-frame controlled SWAPs:
    C_{m=2}(P_01), C_{m!=0}(P_12), C_{m=1}(P_01) (right to left).  21 SUM (NT)."""
    w0, w1, w2 = wires
    C = qs.Circuit(k)
    C.extend(cswap_lin(anc, 2, w0, w1, k, ft=ft))
    C.extend(cswap_lin(anc, {1, 2}, w1, w2, k, ft=ft))
    C.extend(cswap_lin(anc, 1, w0, w1, k, ft=ft))
    return C


def three_body_flavor_circuit_lin(phis: Sequence[float], wires: Sequence[int] = (0, 1, 2),
                                  anc: int = 3, k: int | None = 4, *, ft: bool = False) -> qs.Circuit:
    """As :func:`qnu.heff2.three_body_flavor_circuit` with the L-frame controlled
    SWAPs: 42 SUM near term; ft=True is exact Clifford+P9 apart from the one
    angle-dependent ancilla diagonal."""
    pre = qs.Circuit(k)
    pre.gate(qs.HADAMARD, [anc], label="F")
    pre.extend(controlled_cycle_power_lin(anc, wires, k, ft=ft))
    pre.gate(qs.HADAMARD.conj().T, [anc], label="F^dag")
    C = qs.Circuit(k)
    C.extend(pre)
    C.gate(qs.phase(-np.asarray(phis, dtype=float)), [anc], label="phi_k")
    C.extend(pre.inverse())
    return C
