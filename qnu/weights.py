"""Pair weights f, g, total-momentum blocks, rank-one structure, energy classes.

Conventions (agreed; do not change)
-----------------------------------
* 2D phase convention (``t6_dictionary``): momenta lie in the x-y plane,
  theta = pi/2, phi = atan2(z_y, z_x), and (notes eq:f at theta=pi/2)
      f(p, q) = (exp(-i phi_p) - exp(-i phi_q)) / sqrt(2),
      g(p', p, q', q) = conj(f(p', q')) * f(p, q)          (notes eq:g).
  |f(p,q)|^2 = 1 - phat.qhat is convention independent.
* 3+1d (task C10d, additive): for 3-vectors, f is notes eq:f with the polar
  axis along z,
      f(p, q) = sqrt(2) (chi_0(p) chi_1(q) - chi_1(p) chi_0(q)),
      chi(z) = (exp(-i phi) sin(theta/2), cos(theta/2))       (:func:`spinor`),
  phi = atan2(z_y, z_x) (phi = 0 on the z axis).  When both momenta have
  z_z = 0 the 2D formula above is used verbatim, so a 3D grid restricted to
  z_z = 0 reproduces the 2D f, g, blocks and Hamiltonians bit for bit.
* Blocks: ordered pairs (z1, z2) of grid modes grouped by Z = z1 + z2.  Block
  keys are sorted lexicographically; pairs within a block appear in the order
  (z1 outer, z2 inner) over the grid's mode ordering (deterministic).
* Rank one (notes eq:rank-one): within a block, the matrix
  G[D', D] = g(z1', z1, z2', z2) = conj(f(D')) f(D) equals
  lambda_Z |fhat_Z><fhat_Z| with lambda_Z = sum_D |f(D)|^2 and
  fhat_Z[D] = conj(f(D)) / sqrt(lambda_Z).  Blocks with lambda_Z == 0 (every
  pair parallel, e.g. Z = 2z with only (z,z), or collinear same-direction pairs)
  are "null": G == 0, fhat_Z is the zero vector and ``null`` is True.
* Energy classes (for notes eq:Heff): GAP-BASED clustering of pair kinetic
  energies E = |z1| + |z2| inside each Z block.  Sort the distinct energies
  (equal within ``EQ_TOL`` = 1e-9) and start a new class wherever the gap to the
  next distinct energy is >= dE_tol.  dE_tol = 0 reproduces exact degeneracy
  shells; a huge dE_tol gives one class per block.
"""
from __future__ import annotations

import cmath
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ._guard import check_dense
from .grid import kinetic_energy

EQ_TOL = 1e-9  # absolute tolerance for "same energy"
SQRT2 = math.sqrt(2.0)


# ----------------------------------------------------------------------------
# f and g
# ----------------------------------------------------------------------------
def azimuth(z: Sequence[int]) -> float:
    """phi = atan2(z_y, z_x).  For d = 3 a vector on the z axis gets phi = 0."""
    if len(z) not in (2, 3):
        raise NotImplementedError("only d=2 and d=3 implemented")
    if all(c == 0 for c in z):
        raise ValueError("azimuth undefined for z=0")
    if len(z) == 3 and z[0] == 0 and z[1] == 0:
        return 0.0
    return math.atan2(z[1], z[0])


def spinor(z: Sequence[int]) -> np.ndarray:
    """chi(z) = (exp(-i phi) sin(theta/2), cos(theta/2)) of notes eq:f (polar
    axis z; a 2-vector is taken in the x-y plane, theta = pi/2).  Half angles
    from cos(theta) = z_z/|z| (no atan round trip)."""
    if len(z) not in (2, 3):
        raise NotImplementedError("only d=2 and d=3 implemented")
    r = kinetic_energy(z)
    if r == 0:
        raise ValueError("spinor undefined for z=0")
    zz = float(z[2]) if len(z) == 3 else 0.0
    c = math.sqrt(max(0.0, (r + zz) / (2.0 * r)))
    s = math.sqrt(max(0.0, (r - zz) / (2.0 * r)))
    return np.array([cmath.exp(-1j * azimuth(z)) * s, c], dtype=complex)


def f(p: Sequence[int], q: Sequence[int]) -> complex:
    """CSY f(p,q) (notes eq:f).  2-vectors: the 2D (theta=pi/2) convention.
    3-vectors: the spinor singlet sqrt2 eps_ab chi_a(p) chi_b(q); identical to
    the 2D formula when both z_z vanish."""
    if len(p) != len(q):
        raise ValueError("f: p and q have different dimension")
    if len(p) == 3:
        if p[2] == 0 and q[2] == 0:
            return f(tuple(p[:2]), tuple(q[:2]))
        a, b = spinor(p), spinor(q)
        return complex(SQRT2 * (a[0] * b[1] - a[1] * b[0]))
    return (cmath.exp(-1j * azimuth(p)) - cmath.exp(-1j * azimuth(q))) / SQRT2


def g(pp: Sequence[int], p: Sequence[int], qp: Sequence[int], q: Sequence[int]) -> complex:
    """g(p', p, q', q) = conj(f(p', q')) f(p, q)  (argument order as in eq:g)."""
    return f(pp, qp).conjugate() * f(p, q)


def cos_angle(p: Sequence[int], q: Sequence[int]) -> float:
    return (sum(a * b for a, b in zip(p, q))) / (kinetic_energy(p) * kinetic_energy(q))


# ----------------------------------------------------------------------------
# blocks
# ----------------------------------------------------------------------------
def blocks_by_Z(mode_list: Sequence) -> dict:
    """{Z: [(z1, z2), ...]} over ordered pairs; keys sorted, pairs in
    (z1 outer, z2 inner) grid order."""
    tmp: dict = {}
    for p in mode_list:
        for q in mode_list:
            Z = tuple(a + b for a, b in zip(p, q))
            tmp.setdefault(Z, []).append((tuple(p), tuple(q)))
    return {Z: tmp[Z] for Z in sorted(tmp)}


@dataclass
class ZBlock:
    Z: tuple
    pairs: list                 # [(z1, z2), ...]
    energies: np.ndarray        # E = |z1| + |z2|
    fvals: np.ndarray           # f(z1, z2)
    lam: float                  # lambda_Z = sum |f|^2
    fhat: np.ndarray            # conj(f)/sqrt(lam), zeros if null
    null: bool = field(default=False)

    @property
    def size(self) -> int:
        return len(self.pairs)


def make_block(Z, pairs) -> ZBlock:
    fv = np.array([f(p, q) for (p, q) in pairs], dtype=complex)
    E = np.array([kinetic_energy(p) + kinetic_energy(q) for (p, q) in pairs], dtype=float)
    lam = float(np.sum(np.abs(fv) ** 2))
    null = lam <= 1e-12
    fhat = np.zeros_like(fv) if null else fv.conj() / math.sqrt(lam)
    return ZBlock(Z=tuple(Z), pairs=list(pairs), energies=E, fvals=fv,
                  lam=0.0 if null else lam, fhat=fhat, null=null)


_Z_BLOCK_CACHE: dict = {}
_Z_BLOCK_CACHE_MAX = 8


def _copy_block(b: ZBlock) -> ZBlock:
    return ZBlock(Z=b.Z, pairs=list(b.pairs), energies=b.energies.copy(),
                  fvals=b.fvals.copy(), lam=b.lam, fhat=b.fhat.copy(), null=b.null)


def z_blocks(mode_list: Sequence) -> list[ZBlock]:
    """All Z blocks of the grid as :class:`ZBlock` objects (sorted by Z).

    The blocks of the last few grids are cached (keyed by the mode tuple);
    every call returns fresh copies, so callers may modify the result."""
    key = tuple(tuple(int(c) for c in z) for z in mode_list)
    cached = _Z_BLOCK_CACHE.get(key)
    if cached is None:
        cached = [make_block(Z, prs) for Z, prs in blocks_by_Z(mode_list).items()]
        if len(_Z_BLOCK_CACHE) >= _Z_BLOCK_CACHE_MAX:
            _Z_BLOCK_CACHE.pop(next(iter(_Z_BLOCK_CACHE)))
        _Z_BLOCK_CACHE[key] = cached
    return [_copy_block(b) for b in cached]


def block_g_matrix(block: ZBlock, *, allow_large: bool = False) -> np.ndarray:
    """Dense G[D', D] = g(z1', z1, z2', z2) on one block (guarded)."""
    n = check_dense(block.size, allow_large=allow_large, what="Z-block g matrix")
    G = np.empty((n, n), dtype=complex)
    for a, (pp, qp) in enumerate(block.pairs):
        for b, (p, q) in enumerate(block.pairs):
            G[a, b] = g(pp, p, qp, q)
    return G


# ----------------------------------------------------------------------------
# energy classes
# ----------------------------------------------------------------------------
def energy_classes(energies, dE_tol: float, eq_tol: float = EQ_TOL) -> list[list[int]]:
    """Gap-based clustering of ``energies`` (a ZBlock or array-like).

    Returns a list of classes (ascending energy); each class is a list of
    indices into the block's pair list, sorted by (energy, index)."""
    if isinstance(energies, ZBlock):
        energies = energies.energies
    E = np.asarray(energies, dtype=float)
    if dE_tol < 0:
        raise ValueError("dE_tol must be >= 0")
    if E.size == 0:
        return []
    order = sorted(range(E.size), key=lambda i: (E[i], i))
    classes = [[order[0]]]
    rep = E[order[0]]           # last distinct energy value seen
    for i in order[1:]:
        gap = E[i] - rep
        if gap <= eq_tol:       # same distinct energy
            classes[-1].append(i)
            continue
        if gap >= dE_tol:       # gap to next distinct energy
            classes.append([i])
        else:
            classes[-1].append(i)
        rep = E[i]
    return classes


def class_width(energies, cls: Sequence[int]) -> float:
    if isinstance(energies, ZBlock):
        energies = energies.energies
    e = np.asarray(energies)[list(cls)]
    return float(e.max() - e.min())


def class_vectors(block: ZBlock, cls: Sequence[int]):
    """Rank-one data of the block projected onto one energy class:
    (lambda_c, fhat_c) with lambda_c = sum_{D in c} |f(D)|^2 and fhat_c the
    normalised conj(f) restricted to the class (zeros if lambda_c == 0)."""
    fv = block.fvals[list(cls)]
    lam = float(np.sum(np.abs(fv) ** 2))
    if lam <= 1e-12:
        return 0.0, np.zeros_like(fv)
    return lam, fv.conj() / math.sqrt(lam)


def class_census(mode_list: Sequence, dE_tol: float, eq_tol: float = EQ_TOL) -> dict:
    """Census of energy classes over all Z blocks of a grid.

    Keys: n_blocks, n_null_blocks, n_classes, n_pairs, size_hist (Counter
    class size -> count), max_size, max_width, n_classes_per_block_max."""
    blocks = z_blocks(mode_list)
    sizes = []
    widths = []
    per_block = []
    for b in blocks:
        cl = energy_classes(b.energies, dE_tol, eq_tol)
        per_block.append(len(cl))
        for c in cl:
            sizes.append(len(c))
            widths.append(class_width(b.energies, c))
    return dict(dE_tol=dE_tol,
                n_blocks=len(blocks),
                n_null_blocks=sum(b.null for b in blocks),
                n_classes=len(sizes),
                n_pairs=sum(sizes),
                size_hist=Counter(sizes),
                max_size=max(sizes),
                max_width=max(widths),
                n_classes_per_block_max=max(per_block))


# ----------------------------------------------------------------------------
# port of t6_dictionary.partner_stats (faithfulness check)
# ----------------------------------------------------------------------------
def _nontrivial(s, sp) -> bool:
    (p, q), (pp, qq) = s, sp
    return {pp, qq} != {p, q}


def partner_stats(mode_list: Sequence, treatment: str = "bare", dE: float = 0.0) -> dict:
    """Momentum-changing partners per ordered pair state, as in
    ``t6_dictionary.partner_stats``.  treatment in {'bare','window','shell'}."""
    degs = []
    for Z, states in blocks_by_Z(mode_list).items():
        for s in states:
            E = kinetic_energy(s[0]) + kinetic_energy(s[1])
            d = 0
            for sp in states:
                if not _nontrivial(s, sp):
                    continue
                Ep = kinetic_energy(sp[0]) + kinetic_energy(sp[1])
                if treatment == "bare":
                    ok = True
                elif treatment == "window":
                    ok = abs(Ep - E) <= dE + 1e-9
                elif treatment == "shell":
                    ok = abs(Ep - E) < 1e-6
                else:
                    raise ValueError(treatment)
                d += ok
            degs.append(d)
    return dict(avg=sum(degs) / len(degs), mx=max(degs), hops=sum(degs),
                nstates=len(degs), frac_active=sum(1 for d in degs if d > 0) / len(degs))
