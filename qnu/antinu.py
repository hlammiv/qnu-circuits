"""Antineutrino sector (opt-in): nu-nubar and nubar-nubar terms, first quantized.

Source: CSY (arXiv:2404.16690) App. ``sect:app_nubar``, eq:H2primev2; notes
App. ``app:helicity``.  Derivation and checks: ``analysis/anu/RESULTS.md``.
Nothing in the rest of ``qnu`` imports this module.

Conventions (additive; the nu conventions of CONVENTIONS.md are unchanged)
--------------------------------------------------------------------------
* Only the active helicities are kept (left-handed nu, right-handed nubar),
  as in CSY.  ``b_alpha(p)`` annihilates a nubar of flavor alpha, with
  ``b_alpha = sum_i U*_{alpha i} b_i`` (notes eq:flavor-ops).  A nubar
  register stores (alpha, z) exactly like a nu register: flavor qutrit plus
  momentum trits; the species is fixed by WHICH register it is.
* nubar kinetic term (notes eq:Hkin-Dirac, UR limit):
  ``hbar1 = |z| 1 + U* Mt2 U^T/(2|z|) = conj(h1)`` (delta_CP -> -delta_CP).
* Two-body product basis for one nu and one nubar: ``|s_nu> (x) |s_nubar>``,
  ``s = alpha*M + m`` for both, index ``s_nu*3M + s_nubar`` (nu most
  significant).  nu and nubar are distinguishable: no symmetrisation between
  them.
* nu-nubar interaction (normal-ordered two-body part of eq:H2primev2):

      H_nunubar = -4 mu  K (x) F,
      <z3 w3|K|z1 w1> = g(z3, z1, w1, w3) delta_{z1+w1, z3+w3}
                      = conj f(z3, w1) f(z1, w3),
      F = (1 + sum_{a,c in active} |c c><a a|)/2 = (1 + n_f P_Phi)/2,

  (z: nu momenta, w: nubar momenta, 1 = in, 3 = out; P_Phi the projector on
  the flavor singlet sum_a |a a>/sqrt(n_f) of 3 (x) 3bar).  ``nf_active``
  restricts the exchange (annihilation) sum: 3 (default, the physical
  three-flavor model) or 2 (CSY's literal two-flavor App. B: only e, mu
  annihilate, so tau decouples when theta13 = theta23 = 0).
* nubar-nubar interaction: ``H_nubarnubar = 2 mu conj(G) (x) Pi_sym``, i.e.
  ``conj(H_nunu)`` (= the y-mirror image of H_nunu).
* Blocks: K is block diagonal in Z = z1 + w1 (ordered pairs (z, w) of grid
  modes, the same pair lists as :func:`qnu.weights.blocks_by_Z`).  Each block
  has rank <= 4 (it is a Lorentz contraction of two s-channel pair currents),
  with inertia at most (3 positive, 1 negative); see :func:`nubar_blocks`.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import scipy.sparse as sp

from ._guard import check_dense
from .grid import N_FLAVORS, check_modes, kinetic_energy
from . import weights as W
from . import hamiltonians as HM
from . import twirl as TW
from . import qutrit_sim as qs
from .qutrit_sim import Circuit

NF = N_FLAVORS
RANK_TOL = 1e-10


# ----------------------------------------------------------------------------
# one-body
# ----------------------------------------------------------------------------
def hbar_kin_1(modes: Sequence, params: HM.Params) -> sp.csr_matrix:
    """One-antineutrino kinetic term |z| + U* Mt2 U^T/(2|z|) = conj(h_kin_1)."""
    return HM.h_kin_1(modes, params).conj().tocsr()


# ----------------------------------------------------------------------------
# flavor factor
# ----------------------------------------------------------------------------
def flavor_F(nf_active: int = NF) -> np.ndarray:
    """9x9 flavor factor on (nu flavor, nubar flavor), rows = out, cols = in:
    F = (1 + sum_{a,c < nf_active} |c c><a a|)/2  (CSY eq:H2primev2, the
    delta_{a'a} delta_{b'b} + delta_{a'b} delta_{b'a} factor)."""
    if nf_active not in (1, 2, 3):
        raise ValueError("nf_active must be 1, 2 or 3")
    F = 0.5 * np.eye(NF * NF)
    for a in range(nf_active):
        for c in range(nf_active):
            F[c * NF + c, a * NF + a] += 0.5
    return F


def singlet(nf_active: int = NF) -> np.ndarray:
    """|Phi> = sum_{a < nf_active} |a a>/sqrt(nf_active) on (nu, nubar) flavor."""
    v = np.zeros(NF * NF)
    for a in range(nf_active):
        v[a * NF + a] = 1.0
    return v / math.sqrt(nf_active)


# ----------------------------------------------------------------------------
# blocks of the nu-nubar momentum kernel
# ----------------------------------------------------------------------------
@dataclass
class NubarBlock:
    Z: tuple
    pairs: list                  # ordered (z_nu, w_nubar), z + w = Z
    K: np.ndarray                # K[i, j] = conj f(z_i, w_j) f(z_j, w_i)
    evals: np.ndarray            # nonzero eigenvalues of K (|.| > tol * scale)
    evecs: np.ndarray            # matching orthonormal eigenvectors (columns)
    energies: np.ndarray = field(default=None)

    @property
    def size(self) -> int:
        return len(self.pairs)

    @property
    def rank(self) -> int:
        return len(self.evals)

    @property
    def inertia(self) -> tuple:
        return int(np.sum(self.evals > 0)), int(np.sum(self.evals < 0))


def kernel_matrix(pairs: Sequence) -> np.ndarray:
    """K[i, j] = <z_i w_i|K|z_j w_j> = conj f(z_i, w_j) f(z_j, w_i)."""
    n = check_dense(len(pairs), what="nu-nubar block kernel")
    fz = np.empty((n, n), dtype=complex)        # fz[i, j] = f(z_i, w_j)
    for i, (z, _) in enumerate(pairs):
        for j, (_, w) in enumerate(pairs):
            fz[i, j] = W.f(z, w)
    return fz.conj() * fz.T


def _spectral(K: np.ndarray, tol: float):
    ev, U = np.linalg.eigh(K)
    scale = max(1.0, float(np.abs(ev).max()) if ev.size else 1.0)
    keep = np.abs(ev) > tol * scale
    return ev[keep], U[:, keep]


def nubar_blocks(modes: Sequence, *, dE_tol=None, eq_tol: float = W.EQ_TOL,
                 tol: float = RANK_TOL) -> list:
    """Blocks of K by Z (dE_tol=None) or by (Z, energy class of |z|+|w|)
    (dE_tol >= 0: the kernel restricted to the class, i.e. Q_c K Q_c, the
    nu-nubar analogue of notes eq:Heff at first order).  Blocks whose kernel
    vanishes are returned too (rank 0)."""
    check_modes(modes)
    out = []
    for Z, prs in W.blocks_by_Z(modes).items():
        E = np.array([kinetic_energy(z) + kinetic_energy(w) for z, w in prs])
        classes = [list(range(len(prs)))] if dE_tol is None else \
            W.energy_classes(E, dE_tol, eq_tol)
        for c in classes:
            sub = [prs[i] for i in c]
            K = kernel_matrix(sub)
            ev, U = _spectral(K, tol)
            out.append(NubarBlock(Z=tuple(Z), pairs=sub, K=K, evals=ev, evecs=U,
                                  energies=E[c]))
    return out


# ----------------------------------------------------------------------------
# two-body Hamiltonians (product basis, see module docstring)
# ----------------------------------------------------------------------------
def H_nunubar(modes: Sequence, params: HM.Params, *, nf_active: int = NF,
              dE_tol=None, eq_tol: float = W.EQ_TOL) -> sp.csr_matrix:
    """-4 mu K (x) F on |nu> (x) |nubar> (dimension (3M)^2)."""
    check_modes(modes)
    M = len(modes)
    n = NF * M
    midx = {tuple(z): i for i, z in enumerate(modes)}
    F = flavor_F(nf_active)
    fl = [(ap, bp, a, b, F[ap * NF + bp, a * NF + b])
          for ap, bp, a, b in itertools.product(range(NF), repeat=4)
          if F[ap * NF + bp, a * NF + b] != 0]
    rows, cols, vals = [], [], []
    pref = -4.0 * params.mu
    for blk in nubar_blocks(modes, dE_tol=dE_tol, eq_tol=eq_tol):
        if blk.rank == 0:
            continue
        mz = np.array([midx[z] for z, _ in blk.pairs])
        mw = np.array([midx[w] for _, w in blk.pairs])
        for ap, bp, a, b, Fv in fl:
            r = (ap * M + mz) * n + (bp * M + mw)
            c = (a * M + mz) * n + (b * M + mw)
            rows.append(np.repeat(r, len(c)))
            cols.append(np.tile(c, len(r)))
            vals.append((pref * Fv) * blk.K.ravel())
    dim = n * n
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(dim, dim)) if rows else sp.csr_matrix((dim, dim), dtype=complex)
    H.eliminate_zeros()
    return H


def H_nubarnubar(modes: Sequence, params: HM.Params, **kw) -> sp.csr_matrix:
    """2 mu conj(G) (x) Pi_sym on two nubar registers = conj(H_nunu)."""
    return HM.H_nunu(modes, params, **kw).conj().tocsr()


def H_one_one(modes: Sequence, params: HM.Params, *, nf_active: int = NF,
              include_kin: bool = True, dE_tol=None) -> sp.csr_matrix:
    """h1 (x) 1 + 1 (x) hbar1 + H_nunubar for one nu and one nubar."""
    H = H_nunubar(modes, params, nf_active=nf_active, dE_tol=dE_tol)
    if include_kin:
        h, hb = HM.h_kin_1(modes, params), hbar_kin_1(modes, params)
        I = sp.identity(h.shape[0], dtype=complex, format="csr")
        H = H + sp.kron(h, I, format="csr") + sp.kron(I, hb, format="csr")
    return H.tocsr()


def H_two(modes: Sequence, params: HM.Params, sector: tuple, **kw) -> sp.csr_matrix:
    """Full first-quantized H in the (N_nu, N_nubar) sector with N_nu + N_nubar = 2:
    (2,0) H_kin + H_nunu, (0,2) conj of that, (1,1) :func:`H_one_one`."""
    if sector == (2, 0):
        return HM.H_full(modes, params)
    if sector == (0, 2):
        return HM.H_full(modes, params).conj().tocsr()
    if sector == (1, 1):
        return H_one_one(modes, params, **kw)
    raise ValueError("sector must be (2,0), (1,1) or (0,2)")


def U_nunubar_spectral(modes: Sequence, params: HM.Params, t: float, *,
                       nf_active: int = NF, dE_tol=None) -> sp.csr_matrix:
    """exp(-i H_nunubar t) from the block spectral form (the circuit target):

        1 + sum_B sum_k |B, v_k><B, v_k| (x) (exp(-i theta_k F) - 1),
        theta_k = -4 mu lambda_k t,
        exp(-i theta F) = e^{-i theta/2} [1 + (e^{-i theta n_f/2} - 1) P_Phi].

    One term per eigenvector: a rank-r W maps r references to the v_k."""
    M = len(modes)
    n = NF * M
    midx = {tuple(z): i for i, z in enumerate(modes)}
    phi = singlet(nf_active)
    Pphi = np.outer(phi, phi)
    I9 = np.eye(NF * NF)
    rows, cols, vals = [], [], []
    for blk in nubar_blocks(modes, dE_tol=dE_tol):
        if blk.rank == 0:
            continue
        mz = np.array([midx[z] for z, _ in blk.pairs])
        mw = np.array([midx[w] for _, w in blk.pairs])
        D = np.zeros((blk.size * 9, blk.size * 9), dtype=complex)
        for lam, v in zip(blk.evals, blk.evecs.T):
            th = -4.0 * params.mu * lam * t
            UF = np.exp(-0.5j * th) * (I9 + (np.exp(-0.5j * th * nf_active) - 1.0) * Pphi)
            D += np.kron(np.outer(v, v.conj()), UF - I9)
        # D is indexed (pair, flavor9); map to the product basis
        for i in range(blk.size):
            for j in range(blk.size):
                sub = D[i * 9:(i + 1) * 9, j * 9:(j + 1) * 9]
                for fo in range(9):
                    ao, bo = divmod(fo, NF)
                    for fi in range(9):
                        x = sub[fo, fi]
                        if x == 0:
                            continue
                        ai, bi = divmod(fi, NF)
                        rows.append((ao * M + mz[i]) * n + bo * M + mw[i])
                        cols.append((ai * M + mz[j]) * n + bi * M + mw[j])
                        vals.append(x)
    dim = n * n
    U = sp.identity(dim, dtype=complex, format="csr")
    if rows:
        U = U + sp.csr_matrix((vals, (rows, cols)), shape=(dim, dim))
    return U.tocsr()


# ----------------------------------------------------------------------------
# second-quantized cross-checks (normal-ordered two-body parts as dicts)
# ----------------------------------------------------------------------------
# An operator is a dict {canonical monomial: coefficient}.  A monomial is a
# tuple of ops (dag, species, flavor, mode) with species 0 = nu (a), 1 = nubar
# (b).  Canonical order: creators ascending by (species, flavor, mode), then
# annihilators descending; so a nu-nubar term reads a+_x b+_y b_y' a_x'.
# The normal-ordered n-body part of a 2n-operator product is the reordered
# monomial times the permutation sign (contractions only give fewer operators).

def canon(ops: Sequence[tuple]):
    """(sign, canonical monomial) or None if the monomial vanishes (a repeated
    creator or annihilator)."""
    cre = sorted([o for o in ops if o[0]], key=lambda o: o[1:])
    ann = sorted([o for o in ops if not o[0]], key=lambda o: o[1:], reverse=True)
    for lst in (cre, ann):
        for x, y in zip(lst, lst[1:]):
            if x == y:
                return None
    target = cre + ann
    pos = {}
    for k, o in enumerate(target):
        pos.setdefault(o, k)
    perm = [pos[o] for o in ops]
    inv = sum(1 for i in range(len(perm)) for j in range(i + 1, len(perm)) if perm[i] > perm[j])
    return (-1) ** inv, tuple(target)


def _add(d: dict, ops, c) -> None:
    if c == 0:
        return
    r = canon(ops)
    if r is None:
        return
    s, key = r
    d[key] = d.get(key, 0.0) + s * c


def diff_terms(d1: dict, d2: dict) -> float:
    keys = set(d1) | set(d2)
    return max((abs(d1.get(k, 0.0) - d2.get(k, 0.0)) for k in keys), default=0.0)


def _quads(modes, kinds):
    """Momentum-conserving index quadruples for a product of two bilinears.
    kinds: for each of the 4 operators, +1 if it annihilates (momentum in),
    -1 if it creates (momentum out)."""
    zs = [tuple(z) for z in modes]
    midx = {z: i for i, z in enumerate(zs)}
    M = len(zs)
    d = len(zs[0])
    sgn = kinds
    for i, j, k in itertools.product(range(M), repeat=3):
        tot = [sgn[0] * zs[i][c] + sgn[1] * zs[j][c] + sgn[2] * zs[k][c] for c in range(d)]
        # need sgn[3] * z_l = -tot
        zl = tuple(-t * sgn[3] for t in tot)
        l = midx.get(zl)
        if l is not None:
            yield i, j, k, l


def csy_appB_terms(modes: Sequence, mu: float, nf: int = NF, *, sectors=("nn", "nb", "bb")) -> dict:
    """Normal-ordered two-body part of CSY eq:H2primev2 (finite volume, prefactor
    mu), flavors 0..nf-1.  Lines: a+a a+a (x1), a+a b b+ (x2), b b+ a+a (x2),
    b b+ b b+ (x1), each with F(a',a,b',b) g(p',p,q',q)."""
    out: dict = {}
    zs = [tuple(z) for z in modes]
    Fl = [(ap, a, bp, b, 0.5 * ((ap == a) * (bp == b) + (ap == b) * (bp == a)))
          for ap, a, bp, b in itertools.product(range(nf), repeat=4)]
    Fl = [x for x in Fl if x[4]]
    # operator order in each line: (op p', op p, op q', op q)
    lines = []
    if "nn" in sectors:
        lines.append(((1, 0, 1, 0), (0, 0, 0, 0), 1.0))
    if "nb" in sectors:
        lines.append(((1, 0, 0, 1), (0, 0, 1, 1), 2.0))
        lines.append(((0, 1, 1, 0), (1, 1, 0, 0), 2.0))
    if "bb" in sectors:
        lines.append(((0, 1, 0, 1), (1, 1, 1, 1), 1.0))
    for dags, spc, w in lines:
        kinds = tuple(-1 if dg else 1 for dg in dags)     # creators carry momentum out
        for i, k, j, l in _quads(modes, kinds):      # (p', p, q', q) = (z_i, z_k, z_j, z_l)
            gv = W.g(zs[i], zs[k], zs[j], zs[l])
            if abs(gv) < 1e-15:
                continue
            for ap, a, bp, b, Fv in Fl:
                ops = [(dags[0], spc[0], ap, i), (dags[1], spc[1], a, k),
                       (dags[2], spc[2], bp, j), (dags[3], spc[3], b, l)]
                _add(out, ops, mu * w * Fv * gv)
    return out


# --- explicit Dirac spinors (chiral basis, CSY App. sect:appendix, m -> 0) ---
_S = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]),
      np.array([[1, 0], [0, -1]])]
_Z2 = np.zeros((2, 2))
GAMMA = [np.block([[_Z2, _S[0]], [_S[0], _Z2]])] + \
        [np.block([[_Z2, _S[i]], [-_S[i], _Z2]]) for i in (1, 2, 3)]
GAMMA5 = np.block([[-np.eye(2), _Z2], [_Z2, np.eye(2)]])
P_L = 0.5 * (np.eye(4) - GAMMA5)
ETA = np.diag([1.0, -1.0, -1.0, -1.0])


def xi_minus(z: Sequence[int]) -> np.ndarray:
    """CSY xi_-(phat) = (-e^{-i phi} sin(theta/2), cos(theta/2)); a 2-vector
    lies in the x-y plane (theta = pi/2)."""
    chi = W.spinor(z)           # (e^{-i phi} s, c)
    return np.array([-chi[0], chi[1]])


def dirac_u_minus(z, m: float = 0.0) -> np.ndarray:
    """u(p, -) of CSY (helicity -, chiral basis); m in units of 2pi/L."""
    p = kinetic_energy(z)
    E = math.hypot(p, m)
    r = m / (E + p)
    N = math.sqrt((E + p) / (2 * E))
    x = xi_minus(z)
    return N * np.concatenate([x, r * x])


def dirac_v_plus(z, m: float = 0.0) -> np.ndarray:
    """v(p, +) of CSY (antineutrino, helicity +)."""
    p = kinetic_energy(z)
    E = math.hypot(p, m)
    r = m / (E + p)
    N = math.sqrt((E + p) / (2 * E))
    x = xi_minus(z)
    return N * np.concatenate([x, -r * x])


def current(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """J^mu = abar gamma^mu P_L b (upper Lorentz index)."""
    ab = a.conj() @ GAMMA[0]
    return np.array([ab @ GAMMA[mu] @ P_L @ b for mu in range(4)])


def contract(J1: np.ndarray, J2: np.ndarray) -> complex:
    return complex(J1 @ ETA @ J2)


def field_level_terms(modes: Sequence, mu: float, *, number_conserving: bool = True,
                      m: float = 0.0) -> dict:
    """Normal-ordered two-body part of mu * sum_{a,b} [nubar_a g^mu P_L nu_a]
    [nubar_b g_mu P_L nu_b] built from the mode expansion
    nu = sum u(p,-) a(p) e^{ipx} + v(p,+) b+(p) e^{-ipx} with explicit spinors
    (DIRECT flavor currents only, no Fierz).  number_conserving=False returns
    the terms that change N_nu + N_nubar instead (dict, same format)."""
    zs = [tuple(z) for z in modes]
    u = [dirac_u_minus(z, m) for z in zs]
    v = [dirac_v_plus(z, m) for z in zs]
    # bilinear types: (dag0, sp0, dag1, sp1, spinor0 list, spinor1 list)
    # nubar-side op first (barred spinor), nu-side op second
    types = {"aa": (1, 0, 0, 0, u, u), "ab": (1, 0, 1, 1, u, v),
             "ba": (0, 1, 0, 0, v, u), "bb": (0, 1, 1, 1, v, v)}
    Jcache = {}

    def J(t, i, k):
        key = (t, i, k)
        if key not in Jcache:
            T = types[t]
            Jcache[key] = current(T[4][i], T[5][k])
        return Jcache[key]

    out: dict = {}
    for t1, t2 in itertools.product(types, repeat=2):
        T1, T2 = types[t1], types[t2]
        ops_meta = [(T1[0], T1[1]), (T1[2], T1[3]), (T2[0], T2[1]), (T2[2], T2[3])]
        dn = sum((1 if dg else -1) * (1 if s == 0 else 0) for dg, s in ops_meta)
        dnb = sum((1 if dg else -1) * (1 if s == 1 else 0) for dg, s in ops_meta)
        conserving = dn == 0 and dnb == 0
        if conserving != number_conserving:
            continue
        kinds = tuple(-1 if dg else 1 for dg, _ in ops_meta)
        for i, k, j, l in _quads(modes, kinds):
            c = contract(J(t1, i, k), J(t2, j, l))
            if abs(c) < 1e-15:
                continue
            for a, b in itertools.product(range(NF), repeat=2):
                ops = [(ops_meta[0][0], ops_meta[0][1], a, i), (ops_meta[1][0], ops_meta[1][1], a, k),
                       (ops_meta[2][0], ops_meta[2][1], b, j), (ops_meta[3][0], ops_meta[3][1], b, l)]
                _add(out, ops, mu * c)
    return {k: x for k, x in out.items() if abs(x) > 1e-14}


def firstq_terms(modes: Sequence, params: HM.Params, *, nf_active: int = NF) -> dict:
    """Second-quantized dict of the first-quantized operators of this module:
    1/2 sum V_nunu a+a+aa + sum V_nunubar a+b+ba + 1/2 sum V_bb b+b+bb."""
    M = len(modes)
    n = NF * M
    out: dict = {}

    def sq(s):
        return divmod(s, M)            # (flavor, mode)

    for H, spc, half in ((HM.H_nunu(modes, params), (0, 0), 0.5),
                         (H_nunubar(modes, params, nf_active=nf_active), (0, 1), 1.0),
                         (H_nubarnubar(modes, params), (1, 1), 0.5)):
        C = H.tocoo()
        for r, c, x in zip(C.row, C.col, C.data):
            s3, s4 = divmod(int(r), n)
            s1, s2 = divmod(int(c), n)
            (f3, m3), (f4, m4), (f1, m1), (f2, m2) = sq(s3), sq(s4), sq(s1), sq(s2)
            ops = [(1, spc[0], f3, m3), (1, spc[1], f4, m4), (0, spc[1], f2, m2), (0, spc[0], f1, m1)]
            _add(out, ops, half * x)
    return {k: x for k, x in out.items() if abs(x) > 1e-14}


def onshell_report(terms: dict, modes: Sequence) -> dict:
    """For a dict of (number-changing) terms: the smallest energy mismatch
    |sum_out |z| - sum_in |z|| over nonzero terms, and the largest |coef| of
    terms whose mismatch is below 1e-9 (on-shell)."""
    zs = [tuple(z) for z in modes]
    mis, onshell = math.inf, 0.0
    for key, c in terms.items():
        e = sum((1 if dg else -1) * kinetic_energy(zs[mm]) for dg, _, _, mm in key)
        if abs(e) < 1e-9:
            onshell = max(onshell, abs(c))
        else:
            mis = min(mis, abs(e))
    return {"min_mismatch": mis, "max_onshell_coef": onshell, "n_terms": len(terms)}


# ----------------------------------------------------------------------------
# cost census
# ----------------------------------------------------------------------------
def isometry_rotations(d: int, r: int) -> int:
    """Two-level (Givens) rotations to map r fixed references onto r generic
    orthonormal vectors in a d-dimensional block: sum_{k<r} (d - 1 - k)."""
    return sum(max(d - 1 - k, 0) for k in range(r))


def cost_census(modes: Sequence, *, dE_tol=None) -> dict:
    """Per-grid census comparing the nu-nu pair term (rank one per block) with
    nu-nubar (rank r per block).  W 'angles' = data-dependent two-level
    rotations (nu-nu: u - 1 per block over unordered pairs, the notes'
    tab:c4 'W angles (antisym.)'; nu-nubar: isometry_rotations over the pairs
    with nonzero weight).  'middle' = multiplexed reference-controlled
    flavor phases (nu-nu: 1 per block; nu-nubar: 2 per eigenvector)."""
    nn_blocks, nn_angles = 0, 0
    if dE_tol is None:
        for b in W.z_blocks(modes):
            if b.null:
                continue
            u = sum(1 for (p, q), a in zip(b.pairs, b.fhat)
                    if abs(a) > 1e-12 and tuple(p) < tuple(q))
            nn_blocks += 1
            nn_angles += u - 1
    else:
        for b, _, c in HM.selected_classes(modes, dE_tol):
            lam, fh = W.class_vectors(b, c)
            if lam <= 0:
                continue
            u = sum(1 for i, a in zip(c, fh) if abs(a) > 1e-12 and tuple(b.pairs[i][0]) < tuple(b.pairs[i][1]))
            nn_blocks += 1
            nn_angles += u - 1
    nb = [blk for blk in nubar_blocks(modes, dE_tol=dE_tol) if blk.rank > 0]
    ranks = [blk.rank for blk in nb]
    ang = 0
    for blk in nb:
        support = int(np.sum(np.abs(blk.evecs).max(axis=1) > 1e-12))
        ang += isometry_rotations(support, blk.rank)
    inert = [blk.inertia for blk in nb]
    return {"nn_blocks": nn_blocks, "nn_W_angles": nn_angles, "nn_middle": nn_blocks,
            "nb_blocks": len(nb), "nb_terms": int(sum(ranks)),
            "nb_rank_hist": {r: ranks.count(r) for r in sorted(set(ranks))},
            "nb_max_rank": max(ranks) if ranks else 0,
            "nb_max_pos": max((p for p, _ in inert), default=0),
            "nb_max_neg": max((q for _, q in inert), default=0),
            "nb_W_angles": ang, "nb_middle": 2 * int(sum(ranks)),
            "nb_max_block": max((blk.size for blk in nb), default=0)}


# ----------------------------------------------------------------------------
# ANU2: collective (twirl) form of the nu-nubar term
# ----------------------------------------------------------------------------
# Derivation: analysis/anu2/RESULTS.md.  In short:
# * Crossing.  K[(z3 w3), (z1 w1)] = a(z3, w1) conj a(z1, w3) with
#   a(z, w) = conj f(z, w) = (u_z - u_w)/sqrt2: K is the nubar partial transpose
#   of C = sum_D Pi_D |a><a| Pi_D, where D = z - w is the crossed momentum
#   (z1 + w1 = z3 + w3  <=>  z3 - w1 = z1 - w3).
# * Twirl.  On the physical registers the twirl is T_k (x) T_k (T_k (x) T_k^*
#   in the crossed frame), and it reproduces K exactly iff the label is
#   injective mod L on the NON-NULL CROSSED momenta D (not on the Z of nu-nu):
#       K = (detGram / L) sum_k (T_k (x) T_k) (|s0><s0|)^{T_2} (T_k (x) T_k)^dag,
#   |s0> the singlet of span(1, u) (x) span(1, u), detGram as in nu-nu.
# * Momentum groups.  In the bases e_i (nu) and conj e_i (nubar) of
#   V (x) Vbar, (|s><s|)^{T_2} = QQ - (1/2) sum_m E_m with
#   E_m = sum_x |x_m><x_m| (x) |conj x_m><conj x_m| over the 3 qubit MUBs
#   (z, x, y = the nu-nu groups g = 0, 1, 2); inertia (3, 1).
# * Flavor groups.  The 4 qutrit MUBs are a 2-design, sum_{n,x} P (x) P =
#   1 + SWAP; the partial transpose gives sum_n E'_n = 1 + 3 P_Phi, so
#   F = (1/2) sum_n E'_n, E'_n = sum_x |x_n><x_n| (x) |conj x_n><conj x_n|.
# * So H_nunubar = -4 mu (detGram / L) sum_{k, m, n} sum_{i in nu, j in nubar}
#   h^{kmn}_{ij}, each h^{kmn} diagonal in the product basis
#   (R_km (x) B_n) (x) (conj R_{-k,m} (x) conj B_n): 12 groups per twirl point,
#   every one an S_Nnu x S_Nnubar invariant diagonal phase after one
#   per-register basis change.  The nubar register uses the SAME W, flags and
#   T_1 as a nu register (real frame D_h^* instead of D_h).

#: per-group share gamma_m of QQ (sum 1).  Default (1/2, 1/4, 1/4): the x and y groups
#: are then (QQ - 2 E_m)/4, whose pair phase has only 2 momentum Fourier lines, so
#: 6 (not 11) rotation lines per pair diagonal (analysis/anu2: 92 vs 132 per pair and point)
NB_GAMMA = (0.5, 0.25, 0.25)
NB_N_GROUPS = 12


def crossed_labels(modes: Sequence) -> np.ndarray:
    """Distinct crossed momenta D = z - w over ordered (nu z, nubar w) pairs
    with f(z, w) != 0 (the non-null blocks of the crossed kernel C)."""
    zs = [tuple(int(c) for c in z) for z in modes]
    s = set()
    for z in zs:
        for w in zs:
            if abs(W.f(z, w)) > 1e-12:
                s.add(tuple(a - b for a, b in zip(z, w)))
    return np.array(sorted(s), dtype=np.int64)


def _nb_label_sets(modes, joint: bool) -> list:
    sets = [crossed_labels(modes)]
    if joint:                          # also the nu-nu / nubar-nubar Z labels
        sets.append(TW.nonnull_labels(modes)[1])
    return sets


def nb_label_ok(modes, a, L: int, joint: bool = True) -> bool:
    """True if l = a . z mod L is injective on the non-null crossed momenta
    (and, if ``joint``, on the non-null Z of nu-nu)."""
    a = np.asarray(a, dtype=np.int64)
    for labs in _nb_label_sets(modes, joint):
        v = (labs @ a) % int(L)
        if len(set(v.tolist())) != len(v):
            return False
    return True


def min_lattice_index_nb(modes, joint: bool = True, max_index: int | None = None) -> tuple:
    """Smallest index of a sublattice of Z^2 avoiding every difference of two
    non-null crossed momenta (and of two non-null Z if ``joint``); exhaustive
    over Hermite normal forms as :func:`qnu.twirl.min_lattice_index`.  Any
    additive twirl that is exact for H_nunubar has at least this many points."""
    sets = _nb_label_sets(modes, joint)
    if sets[0].shape[1] != 2:
        raise NotImplementedError("2D grids only")
    D = np.array(sorted({tuple(x - y) for labs in sets for x in labs for y in labs
                         if tuple(x - y) != (0, 0)}))
    n = max(len(s) for s in sets)
    top = max_index or 8 * n
    for idx in range(n, top + 1):
        res = []
        for a in range(1, idx + 1):
            if idx % a:
                continue
            d = idx // a
            m0 = D[:, 0] % a == 0
            q = D[:, 0] // a
            for b in range(d):
                if not np.any(m0 & ((D[:, 1] - b * q) % d == 0)):
                    res.append((a, b, d))
        if res:
            return idx, res
    raise RuntimeError("no lattice up to max_index")


def find_label_nb(modes, joint: bool = True, *, L: int | None = None,
                  L_min: int | None = None, L_max: int | None = None) -> tuple:
    """Cyclic label (a, L) for the nu-nubar twirl: exhaustive over a in Z_L^2
    for L = n, n + 1, ... (or the given L); deterministic.  ``joint``: the same
    label also serves nu-nu and nubar-nubar, so all three terms share one
    sequence of twirl points (one W per register and point)."""
    sets = _nb_label_sets(modes, joint)
    if sets[0].shape[1] != 2:
        raise NotImplementedError("2D grids only")
    n = max(len(s) for s in sets)
    lo = max(n, L_min or 0)
    cand = [int(L)] if L is not None else range(lo, (L_max or 40 * n) + 1)
    for LL in cand:
        ax, ay = np.meshgrid(np.arange(LL), np.arange(LL), indexing="ij")
        A = np.stack([ax.ravel(), ay.ravel()], axis=1)
        for i0 in range(0, len(A), 20000):
            blk = A[i0:i0 + 20000]
            ok = np.ones(len(blk), dtype=bool)
            for labs in sets:
                V = (blk @ labs.T) % LL
                V.sort(axis=1)
                ok &= np.all(np.diff(V, axis=1) > 0, axis=1)
            if ok.any():
                return blk[int(np.argmax(ok))].astype(np.int64), LL
    raise RuntimeError("no label found in the searched range")


def build_twirl_nb(modes, joint: bool = True, *, a=None, L=None, **kw) -> "TW.Twirl":
    """A :class:`qnu.twirl.Twirl` whose label is exact for H_nunubar (and for
    H_nunu too if ``joint``).  Treatment (A), 2D, cyclic."""
    if a is None:
        if L is None and "L_min" not in kw:
            kw["L_min"] = min_lattice_index_nb(modes, joint)[0]   # a lower bound on L
        a, L = find_label_nb(modes, joint, L=L, **kw)
    a = np.asarray(a, dtype=np.int64)
    if not nb_label_ok(modes, a, L, joint):
        raise ValueError("label not injective on the crossed momenta")
    if joint:
        return TW.build_twirl(modes, a=a, L=L)
    import dataclasses
    tw0 = TW.build_twirl(modes)
    feat = np.array([[int(c) for c in z] for z in modes], dtype=np.int64)
    return dataclasses.replace(tw0, a=a, L=int(L), ell=feat @ a)


def flavor_mubs() -> list:
    """The 4 mutually unbiased bases of a qutrit (columns): computational and
    omega^{a j^2 + x j}/sqrt3, a = 0, 1, 2.  All are Clifford gates."""
    w = np.exp(2j * np.pi / 3)
    out = [np.eye(3, dtype=complex)]
    for a in range(3):
        out.append(np.array([[w ** ((a * j * j + x * j) % 3) for x in range(3)]
                             for j in range(3)]) / math.sqrt(3))
    return out


def nb_group_phase(m: int, gamma=NB_GAMMA) -> np.ndarray:
    """Pair coefficient h[b, x, b', x'] of group (m, any n) in its own product
    basis: b = 0, 1 the two group columns of V (2 = outside V), x the flavor
    in MUB n:  h = (gamma_m - delta_{b b'}/2) * delta_{x x'} / 2 on V."""
    h = np.zeros((3, 3, 3, 3))
    for b in range(2):
        for bp in range(2):
            c = gamma[m] - 0.5 * (b == bp)
            for x in range(3):
                h[b, x, bp, x] = 0.5 * c
    return h


def nb_group_bases(tw: "TW.Twirl", k: int, m: int, n: int, frame: str = "phys") -> tuple:
    """(A_nu, A_nubar): (3M, 3M) local basis changes of group (k, m, n), index
    s = flavor * M + column; the first two momentum columns span V_k (nu:
    T_k span(1, u); nubar: T_k span(1, conj u)).  nubar = conj of nu at -k."""
    if tw.a_out is not None:
        raise NotImplementedError("cyclic twirls only")
    B = flavor_mubs()[n]
    Rn = tw.columns(k, m, frame)
    Rb = tw.columns((-k) % tw.L, m, frame).conj()
    return np.kron(B, TW._complete(Rn)), np.kron(B.conj(), TW._complete(Rb))


def _nb_table(M: int, h: np.ndarray) -> np.ndarray:
    """(3M, 3M) table h[b(s), x(s), b(s'), x(s')] on local indices."""
    s = np.arange(3 * M)
    x, c = s // M, s % M
    b = np.where(c < 2, c, 2)
    return h[b[:, None], x[:, None], b[None, :], x[None, :]]


def reconstruct_H_nunubar(tw: "TW.Twirl", params: HM.Params, gamma=NB_GAMMA) -> np.ndarray:
    """-4 mu weight sum_{k, m, n} (A_nu (x) A_nubar) diag(h_m) (...)^dag, dense
    (3M)^2 x (3M)^2 (guarded); equals :func:`H_nunubar` (nf_active = 3) if the
    label separates the crossed momenta."""
    M = tw.M
    n = 3 * M
    check_dense(n * n, what="reconstructed H_nunubar")
    H = np.zeros((n * n, n * n), dtype=complex)
    for m in range(3):
        d = _nb_table(M, nb_group_phase(m, gamma)).ravel()
        nz = np.nonzero(np.abs(d) > 0)[0]
        ii, jj = np.divmod(nz, n)
        for k in range(tw.L):
            for f in range(4):
                An, Ab = nb_group_bases(tw, k, m, f)
                Vc = (An[:, ii][:, None, :] * Ab[:, jj][None, :, :]).reshape(n * n, len(nz))
                H += (Vc * d[nz]) @ Vc.conj().T
    return -4.0 * params.mu * tw.weight * H


def _apply_axes(T, U, axes):
    for ax in axes:
        X = np.moveaxis(T, ax, 0)
        sh = X.shape
        T = np.moveaxis((U @ X.reshape(sh[0], -1)).reshape(sh), 0, ax)
    return T


def nb_point_apply(tw: "TW.Twirl", params: HM.Params, dt: float, n_nu: int, n_nb: int,
                   psi: np.ndarray, *, k: int = 0, frame: str = "phys", with_T: bool = False,
                   reverse: bool = False, gamma=NB_GAMMA) -> np.ndarray:
    """The 12 exact collective factors exp(-i dt (-4 mu weight) sum_{i, j}
    h^{kmn}_{ij}) of twirl point k (m outer, n inner; ``reverse`` the
    opposite order) on product states ((3M)^(n_nu + n_nb), batch); registers
    0..n_nu-1 are nu, the rest nubar.  ``with_T``: then T_1^dag on every
    register (frame 'real', as the circuit point)."""
    M = tw.M
    n_sp = 3 * M
    N = n_nu + n_nb
    psi = np.asarray(psi, dtype=complex)
    batch = psi.shape[1:]
    T = psi.reshape((n_sp,) * N + batch)
    ang = dt * (-4.0) * params.mu * tw.weight
    nus, nbs = list(range(n_nu)), list(range(n_nu, N))
    seq = [(m, f) for m in range(3) for f in range(4)]
    if reverse:
        seq = seq[::-1]
    for m, f in seq:
        An, Ab = nb_group_bases(tw, k, m, f, frame)
        Phi = _nb_table(M, nb_group_phase(m, gamma))
        E = np.zeros((n_sp,) * N)
        for i in nus:
            for j in nbs:
                shp = [1] * N
                shp[i], shp[j] = n_sp, n_sp
                E = E + Phi.reshape(shp)
        T = _apply_axes(T, An.conj().T, nus)
        T = _apply_axes(T, Ab.conj().T, nbs)
        T = T * np.exp(-1j * ang * E).reshape(E.shape + (1,) * len(batch))
        T = _apply_axes(T, An, nus)
        T = _apply_axes(T, Ab, nbs)
    if with_T:
        d = np.tile(np.exp(-2j * np.pi * tw.ell / tw.L), 3)
        T = _apply_axes(T, np.diag(d), range(N))
    return T.reshape(psi.shape)


def nb_step_apply(tw: "TW.Twirl", params: HM.Params, dt: float, n_nu: int, n_nb: int,
                  psi: np.ndarray, *, order: int = 2, gamma=NB_GAMMA) -> np.ndarray:
    """One collective Trotter step of H_nunubar alone (physical frame): order 1
    = points 0..L-1 at dt; order 2 = forward sweep at dt/2, then the reversed
    sweep (points and groups) at dt/2 (symmetric, so second order)."""
    if order == 1:
        for k in range(tw.L):
            psi = nb_point_apply(tw, params, dt, n_nu, n_nb, psi, k=k, gamma=gamma)
        return psi
    if order != 2:
        raise ValueError("order must be 1 or 2")
    for k in range(tw.L):
        psi = nb_point_apply(tw, params, dt / 2, n_nu, n_nb, psi, k=k, gamma=gamma)
    for k in reversed(range(tw.L)):
        psi = nb_point_apply(tw, params, dt / 2, n_nu, n_nb, psi, k=k, reverse=True,
                             gamma=gamma)
    return psi


# --- circuits (cost model and gate-level check of one point) ---------------
def pair_diag_4q(phi4: np.ndarray, wires: Sequence[int], k: int, *,
                 label: str = "rot:pair") -> tuple:
    """exp(i phi4[b, x, b', x']) on wires (b, x, b', x') = (flag_i, flavor_i,
    flag_j, flavor_j) from its Fourier lines over Z_3^4: two-body lines with
    an x' term are walked on target x' (controls b, x, b'), the others on b'
    (controls b, x) with :func:`qnu.muxw.line_walk`.  The one-body parts are
    returned as (3, 3) tables on (flag, flavor) of each register, to be merged
    over pairs.  Returns (Circuit, one_i, one_j)."""
    from . import muxw as MX
    phi4 = np.asarray(phi4, dtype=float).reshape(3, 3, 3, 3)
    c = np.fft.fftn(phi4) / 81.0               # phi = sum_chi c(chi) w^{chi . y}
    w = np.exp(2j * np.pi / 3)
    y = np.arange(3)
    one_i = np.zeros((3, 3), dtype=complex)
    one_j = np.zeros((3, 3), dtype=complex)
    lx: dict = {}
    lb: dict = {}
    for chi in itertools.product(range(3), repeat=4):
        cc = c[chi]
        if abs(cc) < 1e-15:
            continue
        pb, px, pbp, pxp = chi
        if pbp == 0 and pxp == 0:
            one_i += cc * w ** ((pb * y[:, None] + px * y[None, :]) % 3)
        elif pb == 0 and px == 0:
            one_j += cc * w ** ((pbp * y[:, None] + pxp * y[None, :]) % 3)
        elif pxp:
            a = pxp
            q = ((a * pb) % 3, (a * px) % 3, (a * pbp) % 3)
            lx[q] = lx.get(q, 0) + cc * w ** ((a * y) % 3)
        else:
            a = pbp
            q = ((a * pb) % 3, (a * px) % 3)
            lb[q] = lb.get(q, 0) + cc * w ** ((a * y) % 3)
    tol = 1e-12
    for dct in (lx, lb):
        for q in list(dct):
            v = dct[q]
            if np.abs(v.imag).max() > 1e-10:
                raise RuntimeError("line phases not real")
            v = v.real
            if np.abs(v - v[0]).max() < tol:      # constant line: global phase
                dct.pop(q)
                one_i += v[0]
                continue
            dct[q] = v
    bi, xi, bj, xj = (int(t) for t in wires)
    C = Circuit(k)
    if lx:
        C.extend(MX.line_walk(lx, [bi, xi, bj], xj, k, label=label))
    if lb:
        C.extend(MX.line_walk(lb, [bi, xi], bj, k, label=label))
    for o in (one_i, one_j):
        if np.abs(o.imag).max() > 1e-10:
            raise RuntimeError("one-body phases not real")
    return C, one_i.real, one_j.real


def _onebody_2q(tab: np.ndarray, fw: int, xw: int, k: int) -> Circuit:
    from . import arith_bcrs as bc
    C = bc.diagonal_2q(tab, fw, xw, k)
    for op in C.ops:
        if len(op.targets) == 1:
            op.label = "rot:onebody"
    return C


#: circuit flag level -> matrix label (flag 1 = group column 0, 2 = column 1, 0 = outside V)
_FLAG_TO_LAB = np.array([2, 0, 1])


def nb_point_pieces(tw: "TW.Twirl", params: HM.Params, dt: float, n_nu: int, n_nb: int,
                    mode: str = "nt", *, Wd=None, gamma=NB_GAMMA) -> tuple:
    """One nu-nubar twirl point on n_nu + n_nb registers (real frame):
    W^dag, flags (as :func:`qnu.twirl.point_pieces`, identical on nubar
    registers), then for m = 0..2: flag rotation U_m^dag (nubar: its
    conjugate-frame version), for n = 0..3: flavor MUB B_n^dag (nubar:
    conj B_n^dag), the n_nu n_nb pair diagonals (:func:`pair_diag_4q`) and the
    merged one-body flag phases, B_n; U_m; then flags^dag, W, T_1^dag.
    Returns (list of (name, Circuit), layout, WData)."""
    N = n_nu + n_nb
    base, L, Wd = TW.point_pieces(tw, params, dt, N, mode, Wd=Wd)
    named = dict(base)
    k = L.k
    fw = [L.flag_wires(r)[1] for r in range(N)]
    xw = [L.regs[r][0] for r in range(N)]
    ang = dt * (-4.0) * params.mu * tw.weight
    mubs = flavor_mubs()
    pieces = [("W^dag", named["W^dag"]), ("flags", named["flags"])]
    for m in range(3):
        Un = TW._ug(Wd.alpha, m)
        Ub = TW._ug(tuple(-a for a in Wd.alpha), m).conj()
        C = Circuit(k)
        for r in range(N):
            C.gate((Un if r < n_nu else Ub).conj().T, [fw[r]], label="fix:U")
        pieces.append((f"U{m}^dag", C))
        h = nb_group_phase(m, gamma)
        hc = -ang * h[_FLAG_TO_LAB[:, None, None, None], np.arange(3)[None, :, None, None],
                      _FLAG_TO_LAB[None, None, :, None], np.arange(3)[None, None, None, :]]
        for f in range(4):
            B = mubs[f]
            C = Circuit(k)
            for r in range(N):
                C.gate((B if r < n_nu else B.conj()).conj().T, [xw[r]], label="clif:B")
            pieces.append((f"B{f}^dag", C))
            C = Circuit(k)
            one = [np.zeros((3, 3)) for _ in range(N)]
            for i in range(n_nu):
                for j in range(n_nu, N):
                    P, oi, oj = pair_diag_4q(hc, [fw[i], xw[i], fw[j], xw[j]], k)
                    C.extend(P)
                    one[i] += oi
                    one[j] += oj
            for r in range(N):
                C.extend(_onebody_2q(one[r], fw[r], xw[r], k))
            pieces.append((f"D{m}{f}", C))
            C = Circuit(k)
            for r in range(N):
                C.gate(B if r < n_nu else B.conj(), [xw[r]], label="clif:B")
            pieces.append((f"B{f}", C))
        C = Circuit(k)
        for r in range(N):
            C.gate(Un if r < n_nu else Ub, [fw[r]], label="fix:U")
        pieces.append((f"U{m}", C))
    pieces += [("flags^dag", named["flags^dag"]), ("W", named["W"]), ("T^dag", named["T^dag"])]
    return pieces, L, Wd


def nb_point_circuit(tw, params, dt, n_nu, n_nb, mode: str = "nt", **kw) -> tuple:
    pieces, L, Wd = nb_point_pieces(tw, params, dt, n_nu, n_nb, mode, **kw)
    C = Circuit(L.k)
    for _, P in pieces:
        C.extend(P)
    return C, L, Wd
