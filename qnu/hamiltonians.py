"""Two-neutrino (N=2) Hamiltonians, first quantized, plus a Fock-space cross-check.

Basis and indexing
------------------
* Grid ``modes`` (list of integer 2-vectors, see :mod:`qnu.grid`), M = len(modes).
* Single-particle index ``s = alpha*M + m`` (flavor outer, mode inner; the order
  of :func:`qnu.grid.physical_indices`), n_sp = 3M.
* Two-particle product basis ``|alpha1 z1; alpha2 z2> = |s1> (x) |s2>`` with index
  ``s1*n_sp + s2`` (particle 1 most significant), dimension (3M)^2.
  The physical (fermionic) states form the antisymmetric subspace, see
  :func:`antisym_projector` / :func:`antisym_isometry`.

Units and the CSY mapping (CSY = Cirigliano, Sen, Yamauchi, arXiv:2404.16690)
----------------------------------------------------------------------------
Energies and momenta are in units of 2*pi/L, times in units of L/(2*pi).
``mu = G_F/(sqrt2 V)`` (in units of 2*pi/L) is exactly CSY's energy unit
``E`` ("calligraphic E", Sec. setup); omega_nunu = sqrt2 G_F N/V = 2 N mu.
CSY's grid sections use p~ = (2 pi/(L T)) z with 2 pi/(L T) = 1, i.e.
T = 2 pi/L.  Then

    mu      = 1/Tbar,     dm21 = 4 omegabar/Tbar,     t (ours) = Tbar * tbar,
    H(ours) = Hbar/Tbar,  omega~_nunu = 2N/Tbar,

with sin2theta = 0.8, cos2theta = +0.6, theta13 = theta23 = 0 (tau decouples),
and CSY's dropped flavor-trace mass term reproduced by ``m2_shift = dm21/2``.
:meth:`Params.csy` builds exactly this.  (Checked numerically against CSY
Fig. Kec_Nn2_s20 |c20|^2 and Kec_tbar_KL values in tests/test_csy_regression.py;
the Fock-space cross-checks are in tests/test_hamiltonians.py.)

Interaction normalisation (derived from CSY eq:H2 and eq:Hfull1 / eq:Htoy)
--------------------------------------------------------------------------
With b = a/sqrt(V), the finite-volume eq:H2 is
    H_nunu = mu * sum F(a',a,b',b) g(p',p,q',q) b+_{a'}(p') b_a(p) b+_{b'}(q') b_b(q),
F = (d_{a'a} d_{b'b} + d_{a'b} d_{b'a})/2, all momenta summed independently with
p+q = p'+q'.  Anticommuting b_a(p) past b+_{b'}(q') splits it into
  (i)  a two-body piece = CSY's normal-ordered eq:Hfull1 = mu * eq:Htoy
       = -mu sum g(i,k,j,l) b+_ia b+_jb b_ka b_lb, and
  (ii) a one-body piece  -mu (1+n_f)/2 sum_q [sum_p (1 - phat.qhat)] n_q
       (n_f = 3), from g(q,p,p,q) = -(1 - phat.qhat).
In first quantization (i) is

    H_nunu = 2 mu * G (x) Pi_sym,
    G = sum_{ordered (z1,z2),(z3,z4); z1+z2=z3+z4} conj f(z3,z4) f(z1,z2) |z3 z4><z1 z2|,
    Pi_sym = (1 + SWAP_flavor)/2,

i.e. 2 mu times notes eq:Hnunu-cart-bare (the notes omit the prefactor).  Per Z
block this is 2 mu lambda_Z |fhat_Z><fhat_Z| (x) Pi_sym, lambda_Z summed over
ORDERED pairs.  Because f(q,p) = -f(p,q), G SWAP_mom = -G, hence
G (x) Pi_sym = (G (x) 1) P_A: it vanishes on the symmetric subspace and equals
2 mu G (x) 1 on the physical antisymmetric one.

Default: ``normal_ordered=True``.  The one-body piece (ii) is ABSENT, as in CSY:
they define the model with the normal-ordered interaction (CSY line "The matrix
elements of the normal-ordered interaction Hamiltonian", eq:Hfull1, eq:Htoy).
It is flavor universal and momentum diagonal.  On a grid symmetric under z -> -z
it is a constant times N.  On the flux grid it depends on the direction of q.
``normal_ordered=False`` adds it, so H equals eq:H2 literally.  Both forms are
cross-checked against an explicit Fock-space construction (:func:`fock_H`, forms
'Hfull1' and 'H2').

Kinetic term (notes eq:Hkin): h1 = |z| 1 + U Mt2 U^dag/(2|z|) with
Mt2 = diag(0, dm21, dm31) - m2_shift.  CSY drop the flavor-trace part of the mass term.
``m2_shift = dm21/2`` reproduces this on the e-mu sector when theta13 = theta23 = 0.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import scipy.sparse as sp

from .grid import N_FLAVORS, check_modes, kinetic_energy
from . import weights as W

NF = N_FLAVORS
_DEG = math.pi / 180.0


# ----------------------------------------------------------------------------
# PMNS and parameters
# ----------------------------------------------------------------------------
def pmns(theta12: float, theta13: float, theta23: float, deltaCP: float) -> np.ndarray:
    """Standard-parametrisation PMNS matrix (notes eq:PMNS), angles in RADIANS.
    nu_alpha = sum_i U[alpha, i] nu_i, alpha in (e, mu, tau)."""
    c12, s12 = math.cos(theta12), math.sin(theta12)
    c13, s13 = math.cos(theta13), math.sin(theta13)
    c23, s23 = math.cos(theta23), math.sin(theta23)
    ed = np.exp(-1j * deltaCP)
    R23 = np.array([[1, 0, 0], [0, c23, s23], [0, -s23, c23]], dtype=complex)
    R13 = np.array([[c13, 0, s13 * ed], [0, 1, 0], [-s13 * np.conj(ed), 0, c13]], dtype=complex)
    R12 = np.array([[c12, s12, 0], [-s12, c12, 0], [0, 0, 1]], dtype=complex)
    return R23 @ R13 @ R12


@dataclass
class Params:
    """Dimensionless model parameters (units of 2*pi/L).

    mu       : pair coupling G_F/(sqrt2 V) (= CSY's energy unit E in units of 2pi/L)
    dm21     : dm~^2_21 = dm^2_21/(2pi/L)^2
    dm31     : dm~^2_31
    angles   : (theta12, theta13, theta23) in RADIANS; default PDG-like
               (33.4 deg, 8.6 deg, 49 deg)
    deltaCP  : radians; default 195 deg
    m2_shift : constant subtracted from diag(0, dm21, dm31).  Use 0 (default) for
               the notes' eq:Hkin, or dm21/2 for CSY's traceless e-mu mass term.

    The defaults for mu, dm21 and dm31 are arbitrary toy values; set them per study.
    CSY mapping (T = 2pi/L): mu = 1/Tbar, dm21 = 4 omegabar/Tbar, t = Tbar*tbar,
    H = Hbar/Tbar, omega~_nunu = 2N mu; see :meth:`csy`.
    """
    mu: float = 0.05
    dm21: float = 0.02
    dm31: float = 0.6
    angles: tuple = (33.4 * _DEG, 8.6 * _DEG, 49.0 * _DEG)
    deltaCP: float = 195.0 * _DEG
    m2_shift: float = 0.0

    @property
    def U(self) -> np.ndarray:
        return pmns(*self.angles, self.deltaCP)

    def mass_matrix(self) -> np.ndarray:
        """U diag(0, dm21, dm31) U^dag - m2_shift*1 (flavor basis, 3x3 Hermitian)."""
        U = self.U
        M2 = np.diag([0.0, self.dm21, self.dm31]) - self.m2_shift * np.eye(3)
        return U @ M2 @ U.conj().T

    @classmethod
    def csy(cls, Tbar: float, omegabar: float = 1.0, cos2theta: float = 0.6,
            dm31: float = 0.0) -> "Params":
        """CSY two-flavor setup embedded in qutrits: sin2theta = sqrt(1-cos2theta^2)
        (0.8 by default), theta13 = theta23 = 0 so tau decouples, and a traceless
        e-mu mass term.  Our time t = Tbar * tbar, where tbar is CSY's time in
        units of 1/E."""
        dm21 = 4.0 * omegabar / Tbar
        return cls(mu=1.0 / Tbar, dm21=dm21, dm31=dm31,
                   angles=(0.5 * math.acos(cos2theta), 0.0, 0.0), deltaCP=0.0,
                   m2_shift=dm21 / 2.0)


# ----------------------------------------------------------------------------
# indexing helpers
# ----------------------------------------------------------------------------
def n_single(modes: Sequence) -> int:
    return NF * len(modes)


def sp_index(alpha: int, m: int, M: int) -> int:
    """Single-particle index s = alpha*M + m."""
    return alpha * M + m


def sp_decode(s: int, M: int) -> tuple[int, int]:
    return divmod(s, M)


def pair_index(s1: int, s2: int, n_sp: int) -> int:
    return s1 * n_sp + s2


# ----------------------------------------------------------------------------
# kinetic term
# ----------------------------------------------------------------------------
def h_kin_1(modes: Sequence, params: Params) -> sp.csr_matrix:
    """One-neutrino 3M x 3M kinetic Hamiltonian |z| 1 + U Mt2 U^dag / (2|z|).
    Raises ValueError for z=0 or duplicate modes (:func:`qnu.grid.check_modes`)."""
    check_modes(modes)
    M = len(modes)
    Mm = params.mass_matrix()
    rows, cols, vals = [], [], []
    for m, z in enumerate(modes):
        e = kinetic_energy(z)
        blk = Mm / (2.0 * e) + e * np.eye(NF)
        for a in range(NF):
            for b in range(NF):
                if blk[a, b] != 0:
                    rows.append(a * M + m); cols.append(b * M + m); vals.append(blk[a, b])
    n = NF * M
    return sp.csr_matrix((np.array(vals, dtype=complex), (rows, cols)), shape=(n, n))


def h_one_body_no(modes: Sequence, params: Params) -> sp.csr_matrix:
    """One-body piece dropped by normal ordering eq:H2 (diagonal, flavor universal):
    -mu (1+n_f)/2 * sum_{p in grid} (1 - phat.qhat)  on |alpha, q>."""
    check_modes(modes)
    M = len(modes)
    d = np.empty(M)
    for qi, q in enumerate(modes):
        d[qi] = sum(1.0 - W.cos_angle(p, q) for p in modes)
    d *= -params.mu * (1 + NF) / 2.0
    return sp.diags(np.tile(d, NF).astype(complex), format="csr")


def two_body_from_one(h1: sp.spmatrix) -> sp.csr_matrix:
    """h1 (x) 1 + 1 (x) h1."""
    n = h1.shape[0]
    I = sp.identity(n, dtype=complex, format="csr")
    return (sp.kron(h1, I, format="csr") + sp.kron(I, h1, format="csr")).tocsr()


def H_kin(modes: Sequence, params: Params) -> sp.csr_matrix:
    """Two-particle kinetic Hamiltonian h1 (x) 1 + 1 (x) h1."""
    return two_body_from_one(h_kin_1(modes, params))


# ----------------------------------------------------------------------------
# interaction
# ----------------------------------------------------------------------------
def _flavor_terms():
    """Nonzero entries of Pi_sym = F(a1',a2';a1,a2) = (d d + d_swap d_swap)/2:
    list of (a1', a2', a1, a2, value)."""
    out = []
    for a1 in range(NF):
        for a2 in range(NF):
            if a1 == a2:
                out.append((a1, a2, a1, a2, 1.0))
            else:
                out.append((a1, a2, a1, a2, 0.5))
                out.append((a2, a1, a1, a2, 0.5))
    return out


_FLAVOR_TERMS = _flavor_terms()


def _parse_block_keys(blocks):
    """Normalise a block selector.  ``blocks`` is None (everything) or an
    iterable of keys, each either a total momentum Z (integer tuple: all
    classes of that block) or a pair (Z, class_idx) (one energy class, index
    into :func:`qnu.weights.energy_classes` order; with dE_tol=None the only
    class is 0 = the whole block).  Returns None or (set of Z, set of (Z, ci))."""
    if blocks is None:
        return None
    whole, single = set(), set()
    for k in blocks:
        k = tuple(k)
        if len(k) == 2 and isinstance(k[0], (tuple, list, np.ndarray)):
            single.add((tuple(int(c) for c in k[0]), int(k[1])))
        else:
            whole.add(tuple(int(c) for c in k))
    return whole, single


def selected_classes(modes: Sequence, dE_tol=None, eq_tol: float = W.EQ_TOL,
                     blocks=None):
    """Yield (block, class_idx, cls) for the (Z, energy class) sub-blocks of the
    pair interaction, restricted by ``blocks`` (see :func:`_parse_block_keys`).

    dE_tol=None -> one class per Z block (cls = all pairs, class_idx = 0).
    Null blocks are skipped silently even if selected (their term is zero).
    A selected Z that is not a block of the grid, or a class index out of
    range, raises ValueError (catches typos in circuit-chunk tests)."""
    sel = _parse_block_keys(blocks)
    bl = W.z_blocks(modes)
    if sel is not None:
        whole, single = sel
        known = {b.Z for b in bl}
        missing = (whole | {Z for Z, _ in single}) - known
        if missing:
            raise ValueError(f"blocks {sorted(missing)} are not total momenta of this grid")
    for b in bl:
        classes = [list(range(b.size))] if dE_tol is None else \
            W.energy_classes(b.energies, dE_tol, eq_tol)
        if sel is not None:
            for Z, ci in single:
                if Z == b.Z and not 0 <= ci < len(classes):
                    raise ValueError(f"class index {ci} out of range for Z={Z} "
                                     f"({len(classes)} classes at dE_tol={dE_tol})")
        if b.null:
            continue
        for ci, c in enumerate(classes):
            if sel is not None and b.Z not in sel[0] and (b.Z, ci) not in sel[1]:
                continue
            yield b, ci, c


def _block_sets(modes: Sequence, dE_tol, eq_tol: float, blocks=None):
    """Yield (pairs_idx_list (m1,m2), u = conj f restricted) for each non-null
    (Z) block, or each non-null (Z, energy-class) if dE_tol is not None,
    restricted to ``blocks`` (see :func:`selected_classes`)."""
    midx = {tuple(z): i for i, z in enumerate(modes)}
    for b, _, c in selected_classes(modes, dE_tol, eq_tol, blocks):
        fv = b.fvals[c]
        if float(np.sum(np.abs(fv) ** 2)) <= 1e-12:
            continue
        m1 = np.array([midx[b.pairs[i][0]] for i in c])
        m2 = np.array([midx[b.pairs[i][1]] for i in c])
        yield m1, m2, fv.conj()


def H_nunu(modes: Sequence, params: Params, *, dE_tol=None, normal_ordered: bool = True,
           eq_tol: float = W.EQ_TOL, blocks=None) -> sp.csr_matrix:
    """First-quantized pair interaction 2 mu G (x) Pi_sym (see module docstring).

    dE_tol=None  : bare (full) interaction, all momentum-conserving hops.
    dE_tol>=0    : keep G only inside (Z, energy class) sub-blocks (gap-based
                   classes, :func:`qnu.weights.energy_classes`), i.e. the
                   interaction part of the first-order notes eq:Heff.
    blocks       : None (all) or an iterable of Z / (Z, class_idx) keys; only
                   those terms 2 mu lambda_B |fhat_B><fhat_B| (x) Pi_sym are kept
                   (see :func:`selected_classes`).  Sum over all keys = full H.
    normal_ordered=False adds the one-body piece of eq:H2 (:func:`h_one_body_no`);
    not allowed together with ``blocks`` (that piece belongs to no block).
    """
    if blocks is not None and not normal_ordered:
        raise ValueError("blocks selects pair terms; the one-body piece "
                         "(normal_ordered=False) is not part of any block")
    check_modes(modes)
    M = len(modes)
    n = NF * M
    rows, cols, vals = [], [], []
    pref = 2.0 * params.mu
    for m1, m2, u in _block_sets(modes, dE_tol, eq_tol, blocks):
        G = np.outer(u, u.conj())        # G[D', D] = conj f(D') f(D)
        for a1p, a2p, a1, a2, Fv in _FLAVOR_TERMS:
            r = (a1p * M + m1) * n + (a2p * M + m2)          # D' rows
            c = (a1 * M + m1) * n + (a2 * M + m2)            # D  cols
            rows.append(np.repeat(r, len(c)))
            cols.append(np.tile(c, len(r)))
            vals.append((pref * Fv) * G.ravel())
    dim = n * n
    if rows:
        H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(dim, dim))
    else:
        H = sp.csr_matrix((dim, dim), dtype=complex)
    H.eliminate_zeros()
    if not normal_ordered:
        H = (H + two_body_from_one(h_one_body_no(modes, params))).tocsr()
    return H


def H_full(modes: Sequence, params: Params, *, normal_ordered: bool = True) -> sp.csr_matrix:
    """H_kin + H_nunu (bare)."""
    return (H_kin(modes, params) + H_nunu(modes, params, normal_ordered=normal_ordered)).tocsr()


def H_eff1(modes: Sequence, params: Params, dE_tol: float, *, normal_ordered: bool = True,
           eq_tol: float = W.EQ_TOL) -> sp.csr_matrix:
    """First-order effective Hamiltonian (notes eq:Heff): H_kin (momentum diagonal,
    kept in full) + H_nunu with momentum-changing matrix elements kept only
    between pair states in the same (Z, energy class).  dE_tol=0 gives exact
    kinetic-energy conservation = CSY's H^(K).  For the class diagnostics
    (max class width etc.) use :func:`qnu.weights.class_census`."""
    return (H_kin(modes, params) + H_nunu(modes, params, dE_tol=dE_tol,
                                          normal_ordered=normal_ordered, eq_tol=eq_tol)).tocsr()


# ----------------------------------------------------------------------------
# symmetry operators, antisymmetrizer
# ----------------------------------------------------------------------------
def swap_operator(n_sp: int) -> sp.csr_matrix:
    """Particle exchange |s1 s2> -> |s2 s1> (sparse permutation)."""
    s1, s2 = np.divmod(np.arange(n_sp * n_sp), n_sp)
    return sp.csr_matrix((np.ones(n_sp * n_sp), (s2 * n_sp + s1, s1 * n_sp + s2)),
                         shape=(n_sp * n_sp,) * 2)


def antisym_projector(n_sp: int) -> sp.csr_matrix:
    """P_A = (1 - SWAP)/2 on the two-particle product space."""
    return ((sp.identity(n_sp * n_sp, format="csr") - swap_operator(n_sp)) * 0.5).tocsr()


def total_momentum_ops(modes: Sequence) -> tuple:
    """Diagonal sparse operators (Z_x, Z_y[, Z_z]) = z1 + z2 on the product
    space (one per momentum component: 2 for 2D modes, 3 for 3D modes)."""
    M = len(modes)
    n = NF * M
    zs = np.array([modes[s % M] for s in range(n)], dtype=float)  # s = a*M + m
    return tuple(sp.diags((zs[:, c][:, None] + zs[:, c][None, :]).ravel(), format="csr")
                 for c in range(zs.shape[1]))


def total_kinetic_op(modes: Sequence) -> sp.csr_matrix:
    """Diagonal |z1| + |z2| on the product space."""
    M = len(modes)
    e = np.array([kinetic_energy(modes[s % M]) for s in range(NF * M)])
    return sp.diags((e[:, None] + e[None, :]).ravel(), format="csr")


def csy_orbital_order(modes: Sequence) -> list[int]:
    """Single-particle indices s in CSY's ordering: modes sorted by (z_y, z_x)
    (CSY eq:initp labels), flavor e < mu < tau within a mode."""
    M = len(modes)
    morder = sorted(range(M), key=lambda m: (modes[m][1], modes[m][0]))
    return [a * M + m for m in morder for a in range(NF)]


def antisym_isometry(n_sp: int, order: Sequence[int] | None = None) -> sp.csr_matrix:
    """Isometry Q (n_sp^2 x C(n_sp,2)) onto the antisymmetric subspace.

    ``order`` lists the single-particle indices in Jordan-Wigner / Fock order
    (default: s ascending).  Column k is the k-th element of
    itertools.combinations(range(n_sp), 2) over ORDER POSITIONS (a < b) and
    equals (|o_a o_b> - |o_b o_a>)/sqrt2 with o = order, i.e. the first-quantized
    image of b+_{o_a} b+_{o_b} |0>.  Q^dag Q = 1 and Q Q^dag = P_A."""
    o = np.arange(n_sp) if order is None else np.asarray(order)
    if sorted(o.tolist()) != list(range(n_sp)):
        raise ValueError("order must be a permutation of range(n_sp)")
    comb = np.array(list(itertools.combinations(range(n_sp), 2)), dtype=np.int64)
    ncol = len(comb)
    sa, sb = o[comb[:, 0]], o[comb[:, 1]]
    r = np.concatenate([sa * n_sp + sb, sb * n_sp + sa])
    c = np.concatenate([np.arange(ncol), np.arange(ncol)])
    v = np.concatenate([np.full(ncol, 1 / math.sqrt(2)), np.full(ncol, -1 / math.sqrt(2))])
    return sp.csr_matrix((v.astype(complex), (r, c)), shape=(n_sp * n_sp, ncol))


def restrict(op, Q: sp.spmatrix):
    """Q^dag op Q (sparse in, sparse out; dense in, dense out)."""
    if sp.issparse(op):
        return (Q.conj().T @ op @ Q).tocsr()
    return Q.conj().T @ (op @ Q)


def restrict_antisym(op, order: Sequence[int] | None = None):
    """(Q^dag op Q, Q) with Q = antisym_isometry(n_sp, order)."""
    n_sp = int(round(math.sqrt(op.shape[0])))
    Q = antisym_isometry(n_sp, order)
    return restrict(op, Q), Q


# ----------------------------------------------------------------------------
# independent Fock-space construction (cross-check only)
# ----------------------------------------------------------------------------
def fock_sector_basis(n_orb: int, N: int) -> list[tuple]:
    """Occupied ORDER POSITIONS (ascending) for each N-particle basis state."""
    return list(itertools.combinations(range(n_orb), N))


def fock_annihilators(n_orb: int, N: int) -> list[sp.csr_matrix]:
    """Jordan-Wigner annihilators a_x : sector N -> sector N-1 (x = order position),
    a_x |occ> = (-1)^{#occupied positions < x} |occ minus x>   (CSY eq:ann1 with
    b = a/sqrt V)."""
    src = fock_sector_basis(n_orb, N)
    dst = {occ: i for i, occ in enumerate(fock_sector_basis(n_orb, N - 1))}
    rows = [[] for _ in range(n_orb)]
    cols = [[] for _ in range(n_orb)]
    vals = [[] for _ in range(n_orb)]
    for j, occ in enumerate(src):
        for k, x in enumerate(occ):
            rest = occ[:k] + occ[k + 1:]
            rows[x].append(dst[rest]); cols[x].append(j); vals[x].append((-1.0) ** k)
    return [sp.csr_matrix((np.array(vals[x], dtype=complex), (rows[x], cols[x])),
                          shape=(len(dst), len(src))) for x in range(n_orb)]


def fock_H(modes: Sequence, params: Params, *, order: Sequence[int] | None = None,
           form: str = "Hfull1", kec: bool = False, include_kin: bool = True,
           include_nunu: bool = True) -> sp.csr_matrix:
    """CSY's second-quantized H_kin + H_nunu in the N=2 sector, built from explicit
    Jordan-Wigner fermion operators (CROSS-CHECK ONLY; dimension C(3M,2)).

    order : Fock orbital order (list of s); default s ascending.  Use
            :func:`csy_orbital_order` for CSY's basis.  Basis states are
            ``fock_sector_basis(3M, 2)`` over order positions.
    form  : 'Hfull1' -> CSY eq:Hfull1 literally (normal ordered, direct + exchange
                        flavor terms, prefactor -mu/2, alpha,beta over 3 flavors);
            'H2'     -> CSY eq:H2 literally, b+ b b+ b with flavor factor F and
                        prefactor mu (contains the one-body piece).
    kec   : keep only quadruples with |z_i|+|z_j| = |z_k|+|z_l| (CSY H^(K)).
    The kinetic part is sum_q sum_ab h1[(a,q),(b,q)] b+_qa b_qb (CSY eq:quad_me).
    """
    check_modes(modes)
    M = len(modes)
    n = NF * M
    o = list(range(n)) if order is None else list(order)
    pos = {s: k for k, s in enumerate(o)}
    a2 = fock_annihilators(n, 2)
    a1 = fock_annihilators(n, 1)
    dim = a2[0].shape[1]
    H = sp.csr_matrix((dim, dim), dtype=complex)
    mu = params.mu
    Mm = params.mass_matrix()
    if include_kin:
        for m, z in enumerate(modes):
            e = math.hypot(*z)
            for a in range(NF):
                for b in range(NF):
                    c = Mm[a, b] / (2 * e) + (e if a == b else 0.0)
                    if c != 0:
                        H = H + c * (a2[pos[a * M + m]].conj().T @ a2[pos[b * M + m]])
    if not include_nunu:
        return H.tocsr()
    zarr = [tuple(z) for z in modes]
    midx = {z: i for i, z in enumerate(zarr)}
    E = [math.hypot(*z) for z in zarr]
    quads = []   # (i, j, k, l): z_i + z_j = z_k + z_l  (i,j outgoing; k,l incoming)
    for i in range(M):
        for j in range(M):
            for k in range(M):
                zl = tuple(a + b - c for a, b, c in zip(zarr[i], zarr[j], zarr[k]))
                l = midx.get(zl)
                if l is None:
                    continue
                if kec and abs(E[i] + E[j] - E[k] - E[l]) > 1e-9:
                    continue
                quads.append((i, j, k, l))
    if form == "Hfull1":
        # pair creators b+_x b+_y |0> (columns) and pair annihilators <0| b_x b_y (rows)
        cre = {}
        ann = {}

        def creator(x, y):
            key = (x, y)
            if key not in cre:
                cre[key] = (a2[pos[x]].conj().T @ a1[pos[y]].conj().T).tocsc()
            return cre[key]

        def annihil(x, y):
            key = (x, y)
            if key not in ann:
                ann[key] = (a1[pos[x]] @ a2[pos[y]]).tocsr()
            return ann[key]

        rows, cols, vals = [], [], []
        for (i, j, k, l) in quads:
            gval = W.g(zarr[i], zarr[k], zarr[j], zarr[l])
            if abs(gval) < 1e-15:
                continue
            for al in range(NF):
                for be in range(NF):
                    C = creator(al * M + i, be * M + j)
                    if C.nnz == 0:
                        continue
                    for (x, y) in ((al * M + k, be * M + l), (be * M + k, al * M + l)):
                        A = annihil(x, y)
                        if A.nnz == 0:
                            continue
                        T = (C @ A).tocoo()
                        rows.append(T.row); cols.append(T.col)
                        vals.append(T.data * (-0.5 * mu * gval))
        if rows:
            H = H + sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows),
                                                          np.concatenate(cols))), shape=(dim, dim))
    elif form == "H2":
        onebody = {}

        def Eop(x, y):     # b+_x b_y on sector 2
            key = (x, y)
            if key not in onebody:
                onebody[key] = (a2[pos[x]].conj().T @ a2[pos[y]]).tocsr()
            return onebody[key]

        rows, cols, vals = [], [], []
        # eq:H2: p' = z_i, p = z_k, q' = z_j, q = z_l  (p + q = p' + q')
        for (i, j, k, l) in quads:
            gval = W.g(zarr[i], zarr[k], zarr[j], zarr[l])     # g(p', p, q', q)
            if abs(gval) < 1e-15:
                continue
            for ap, a, bp, b, Fv in _FLAVOR_TERMS_H2:
                T = (Eop(ap * M + i, a * M + k) @ Eop(bp * M + j, b * M + l)).tocoo()
                if T.nnz:
                    rows.append(T.row); cols.append(T.col)
                    vals.append(T.data * (mu * gval * Fv))
        if rows:
            H = H + sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows),
                                                          np.concatenate(cols))), shape=(dim, dim))
    else:
        raise ValueError(f"unknown form {form!r}")
    H = H.tocsr()
    H.eliminate_zeros()
    return H


def _flavor_terms_H2():
    """Nonzero F(a',a,b',b) = (d_{a'a} d_{b'b} + d_{a'b} d_{b'a})/2 of eq:H2."""
    out = []
    for ap, a, bp, b in itertools.product(range(NF), repeat=4):
        Fv = 0.5 * ((ap == a) * (bp == b) + (ap == b) * (bp == a))
        if Fv:
            out.append((ap, a, bp, b, Fv))
    return out


_FLAVOR_TERMS_H2 = _flavor_terms_H2()
