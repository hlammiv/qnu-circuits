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
