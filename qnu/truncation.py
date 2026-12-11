"""C10: truncation, resolution and register sizing (2D and 3+1d).

Additive helpers; nothing else in ``qnu`` depends on this module.

Register sizes (C10a)
---------------------
A momentum component register of n qutrits holds a value mod 3^n.  Two
readings are used:

* balanced, no wrap: the stored value is the integer itself, |z_a| <=
  (3^n - 1)/2 (:func:`qnu.grid.n_trits_needed`; the current convention);
* label: the stored value is z_a mod 3^n.  Every circuit piece that only
  *looks up* z (kinetic diagonal, W, flavor lambda, comparator) works on any
  injective label, and the mod-3^n adder still gives Z = z1 + z2 mod 3^n.  The
  requirement is that z -> (z_a mod 3^{n_a})_a is injective on the grid and
  on the non-null Z (:func:`joint_label_trits`); the Z register then has the
  same n_a (padding would break Z = z1 + z2 mod 3^{n_Z}).

For the pair term the adder writes Z = z1 + z2 (mod 3^{n_Z,a}) into the z2
register padded to n_Z,a >= n_a trits.  The map (z1, z2) -> (z1, Z) is a
bijection for any n_Z,a, so nothing is lost; what must not happen is that two
non-null blocks Z != Z' share a label (Z = Z' mod 3^{n_Z} componentwise): the
lookups keyed on the label would then merge two rank-one terms into one label
(an umklapp alias).  :func:`aliased_blocks` lists such collisions;
:func:`register_plan` returns the smallest sizes without them.

Cutoff and momentum conservation (C10b)
---------------------------------------
:func:`cutoff_census` counts, for every ordered pair (z1, z2) and every z3 on
the grid, whether the partner z4 = z1 + z2 - z3 is on the grid (kept), off the
grid (dropped: the hop is absent from H), or off the grid but equal to a grid
mode mod 3^n (a hop a periodic/wrapped implementation would create).
:func:`check_momentum_conservation` verifies on the sparse H_nunu that every
nonzero element connects two pair states with the same integer Z, all four
momenta on the grid.

Symmetries (C10c, C10d)
-----------------------
:func:`grid_symmetries` returns the signed permutation matrices (the
hyperoctahedral group B_d: 8 in 2D, 48 in 3D) that map the mode set to itself.
"""
from __future__ import annotations

import itertools
import math
from collections import Counter
from typing import Sequence

import numpy as np

from . import grid
from . import weights as Wt

LAM_TOL = 1e-9


# ----------------------------------------------------------------------------
# register sizing (C10a)
# ----------------------------------------------------------------------------
def balanced_trits(maxabs: int) -> int:
    """Minimal n >= 1 with (3^n - 1)/2 >= maxabs."""
    n = 1
    while grid.bt_range(n) < maxabs:
        n += 1
    return n


def _injective(vectors, ns) -> bool:
    mods = [3 ** n for n in ns]
    seen = set()
    for v in vectors:
        key = tuple(int(c) % m for c, m in zip(v, mods))
        if key in seen:
            return False
        seen.add(key)
    return True


def joint_label_trits(vectors: Sequence, lower=None, also=()) -> tuple:
    """Per-component trit counts (n_a) of minimal total such that
    v -> (v_a mod 3^{n_a})_a is injective on ``vectors`` and on every set in
    ``also`` (ties broken lexicographically).  ``lower`` gives per-component
    minima."""
    sets = [[tuple(int(c) for c in v) for v in vs] for vs in (vectors, *also)]
    d = len(sets[0][0])
    lower = (1,) * d if lower is None else tuple(max(1, int(x)) for x in lower)
    upper = tuple(max(lo, max(balanced_trits(max(abs(v[a]) for v in vs)) for vs in sets))
                  for a, lo in zip(range(d), lower))
    cands = sorted(itertools.product(*[range(lo, hi + 1) for lo, hi in zip(lower, upper)]),
                   key=lambda ns: (sum(ns), ns))
    for ns in cands:
        if all(_injective(vs, ns) for vs in sets):
            return tuple(ns)
    raise AssertionError("balanced sizes are always injective")


def nonnull_Z(mode_list: Sequence) -> list:
    return [b.Z for b in Wt.z_blocks(mode_list) if not b.null]


def aliased_blocks(mode_list: Sequence, nZ) -> list:
    """Pairs (Z, Z') of distinct NON-NULL blocks whose labels coincide mod 3^{nZ_a}."""
    nZ = (nZ,) * len(mode_list[0]) if isinstance(nZ, int) else tuple(nZ)
    mods = [3 ** n for n in nZ]
    by_lab: dict = {}
    for Z in nonnull_Z(mode_list):
        by_lab.setdefault(tuple(c % m for c, m in zip(Z, mods)), []).append(Z)
    return [tuple(v) for v in by_lab.values() if len(v) > 1]


def adder_cost(nZ: int, n_a: int) -> dict:
    """SUM count and ancillas of :func:`qnu.arith.ripple_adder` (nZ-trit target,
    n_a-trit addend), built and counted."""
    from . import arith
    A = arith.ripple_adder(nZ, n_a)
    return {"sum": arith.gate_counts(A.circuit)["n2"], "ancillas": len(A.anc)}


def register_plan(mode_list: Sequence) -> dict:
    """Register sizes for one grid, both readings (see module docstring).

    Returns a dict with, for ``enc`` in ("balanced", "balanced_wrapZ", "label"):
      n[enc]       per-component trits of one momentum register,
      q_nu[enc]    qutrits per neutrino (1 + sum n),
      nZ[enc]      per-component trits of the Z register (>= n, no alias of
                   non-null blocks; "balanced": no wrap on any block;
                   "balanced_wrapZ": wrap allowed; "label": nZ = n),
      pad[enc]     extra trits per pair term (sum nZ - n),
      adder[enc]   (SUM, ancillas) summed over components (ancillas: max, since
                   the components run one after the other and share them),
    plus ranges of z and Z."""
    ml = [tuple(int(c) for c in z) for z in mode_list]
    d = len(ml[0])
    zr = [(min(z[a] for z in ml), max(z[a] for z in ml)) for a in range(d)]
    Zs = nonnull_Z(ml)
    Zall = [b.Z for b in Wt.z_blocks(ml)]
    Zr = [(min(Z[a] for Z in Zs), max(Z[a] for Z in Zs)) for a in range(d)]
    nb = grid.n_trits_needed(ml)
    out = dict(d=d, M=len(ml), z_range=zr, Z_range_nonnull=Zr,
               n_blocks=len(Zall), n_nonnull=len(Zs), n={}, q_nu={}, nZ={}, pad={}, adder={})
    # balanced: one n for every component (as in grid); Z never wraps (all blocks)
    n_bal = (nb,) * d
    nZ_bal = tuple(max(nb, balanced_trits(max(abs(Z[a]) for Z in Zall))) for a in range(d))
    # balanced z, smallest alias-free Z (Z wraps mod 3^nZ, labels of non-null
    # blocks distinct)
    nZ_alias = joint_label_trits(Zs, lower=n_bal)
    # label: z stored mod 3^n; the adder must then also work mod 3^n (no
    # padding: a padded sum of two wrapped labels is not Z mod 3^nZ), so one n
    # per component injective on the modes AND on the non-null Z
    n_lab = joint_label_trits(ml, also=(Zs,))
    nZ_lab = n_lab
    for enc, n, nZ in (("balanced", n_bal, nZ_bal), ("balanced_wrapZ", n_bal, nZ_alias),
                       ("label", n_lab, nZ_lab)):
        out["n"][enc] = n
        out["q_nu"][enc] = 1 + sum(n)
        out["nZ"][enc] = nZ
        out["pad"][enc] = sum(nZ) - sum(n)
        costs = [adder_cost(a, b) for a, b in zip(nZ, n)]
        out["adder"][enc] = (sum(c["sum"] for c in costs), max(c["ancillas"] for c in costs))
        assert not aliased_blocks(ml, nZ)
    return out


# ----------------------------------------------------------------------------
# cutoff and momentum conservation (C10b)
# ----------------------------------------------------------------------------
def cutoff_census(mode_list: Sequence, n=None) -> dict:
    """Hops (z1, z2) -> (z3, z4) with z1, z2, z3 on the grid and z4 = Z - z3:
    kept (z4 on grid), dropped (z4 off grid).  ``wrap_alias`` counts dropped
    hops whose z4 equals a grid mode mod 3^n (n per component, default the
    balanced size): a hop a wrapped (periodic) partner would wrongly create."""
    ml = [tuple(int(c) for c in z) for z in mode_list]
    d = len(ml[0])
    S = set(ml)
    n = (grid.n_trits_needed(ml),) * d if n is None else ((n,) * d if isinstance(n, int) else n)
    mods = [3 ** k for k in n]
    wrapped = {tuple(c % m for c, m in zip(z, mods)) for z in ml}
    kept = dropped = alias = 0
    for z1 in ml:
        for z2 in ml:
            Z = tuple(a + b for a, b in zip(z1, z2))
            for z3 in ml:
                z4 = tuple(a - b for a, b in zip(Z, z3))
                if z4 in S:
                    kept += 1
                else:
                    dropped += 1
                    if tuple(c % m for c, m in zip(z4, mods)) in wrapped and any(z4):
                        alias += 1
    tot = kept + dropped
    return dict(kept=kept, dropped=dropped, wrap_alias=alias, frac_kept=kept / tot)


def check_momentum_conservation(mode_list: Sequence, H) -> dict:
    """Every nonzero <a3 z3, a4 z4|H|a1 z1, a2 z2> of a two-neutrino operator on
    the (3M)^2 product space has z1 + z2 == z3 + z4 as integer vectors (and all
    four on the grid by construction of the basis).  Returns counts."""
    ml = [tuple(int(c) for c in z) for z in mode_list]
    M = len(ml)
    n = 3 * M
    Z = np.array(ml, dtype=np.int64)
    C = H.tocoo()
    keep = np.abs(C.data) > 1e-14
    r, c = C.row[keep], C.col[keep]
    s3, s4 = np.divmod(r, n)
    s1, s2 = np.divmod(c, n)
    Zin = Z[s1 % M] + Z[s2 % M]
    Zout = Z[s3 % M] + Z[s4 % M]
    bad = int(np.any(Zin != Zout, axis=1).sum())
    return dict(nnz=int(keep.sum()), violations=bad)


# ----------------------------------------------------------------------------
# symmetries and block census (C10c, C10d)
# ----------------------------------------------------------------------------
def signed_permutations(d: int) -> list:
    out = []
    for perm in itertools.permutations(range(d)):
        for signs in itertools.product((1, -1), repeat=d):
            R = np.zeros((d, d), dtype=np.int64)
            for i, (p, s) in enumerate(zip(perm, signs)):
                R[i, p] = s
            out.append(R)
    return out


def grid_symmetries(mode_list: Sequence) -> list:
    """Signed permutation matrices R with R(grid) = grid."""
    ml = [tuple(int(c) for c in z) for z in mode_list]
    S = set(ml)
    d = len(ml[0])
    return [R for R in signed_permutations(d)
            if all(tuple(int(x) for x in R @ np.array(z)) in S for z in ml)]


def block_census(mode_list: Sequence, dE_tol=None) -> dict:
    """Counts used by the W / flavor stages: blocks (or (Z, class) terms),
    sizes, supports, lambda spread."""
    blocks = Wt.z_blocks(mode_list)
    sizes, supports, lams = [], [], []
    n_terms = 0
    for b in blocks:
        classes = [list(range(b.size))] if dE_tol is None else Wt.energy_classes(b.energies, dE_tol)
        for c in classes:
            lam, fh = (b.lam, b.fhat) if dE_tol is None else Wt.class_vectors(b, c)
            if lam <= 1e-12:
                continue
            n_terms += 1
            sizes.append(len(c))
            supports.append(int(np.sum(np.abs(fh) > 1e-12)))
            lams.append(lam)
    lams = np.array(lams)
    distinct = len({round(x / LAM_TOL) for x in lams})
    return dict(M=len(mode_list), n_blocks=len(blocks),
                n_null=sum(b.null for b in blocks), n_terms=n_terms,
                max_size=max(sizes), mean_size=float(np.mean(sizes)),
                sum_support=int(sum(supports)), max_support=max(supports),
                lam_min=float(lams.min()), lam_max=float(lams.max()),
                n_distinct_lam=distinct, size_hist=Counter(sizes))


# ----------------------------------------------------------------------------
# W cost proxy (C5 / C5w) for any d
# ----------------------------------------------------------------------------
def prep_terms_d(mode_list: Sequence, n=None, nZ=None, dE_tol=None) -> list:
    """:class:`qnu.stateprep.PrepTerm` list for treatment (A) (dE_tol=None) or one
    term per non-null (Z, class), with d-component codes (z1: d*n trits, Z:
    d*nZ trits, balanced encoding, LSB first per component).  References are
    all-zero (the mux tree convention).  Only ``codes``/``amps``/``zcode`` are
    meaningful for :func:`qnu.stateprep.tree_points`."""
    from . import stateprep as SP
    ml = [tuple(int(c) for c in z) for z in mode_list]
    n = grid.n_trits_needed(ml) if n is None else n
    if nZ is None:
        nZ = balanced_trits(max(abs(c) for Z in nonnull_Z(ml) for c in Z))

    def code(v, k):
        return tuple(l for c in v for l in grid.encode_levels(int(c), k))
    out = []
    for b in Wt.z_blocks(ml):
        if b.null:
            continue
        classes = [list(range(b.size))] if dE_tol is None else Wt.energy_classes(b.energies, dE_tol)
        for ci, c in enumerate(classes):
            lam, fh = (b.lam, b.fhat) if dE_tol is None else Wt.class_vectors(b, c)
            if lam <= 0:
                continue
            keep = [i for i, a in zip(c, fh) if abs(a) > 1e-12]
            amp = dict(zip(c, fh))
            out.append(SP.PrepTerm(Z=b.Z, key=b.Z if dE_tol is None else (b.Z, ci),
                                   ref=(0,) * (len(b.Z) * n),
                                   codes=[code(b.pairs[i][0], n) for i in keep],
                                   amps=np.array([amp[i] for i in keep]), partner=[],
                                   lam=float(lam), zcode=code(b.Z, nZ)))
    return out


def tree_point_count(mode_list: Sequence, order="default", dE_tol=None) -> int:
    """Specified (Z, prefix) points of the C5 mux tree (plus phase points), the
    proxy of :mod:`qnu.stateprep` (346 SUM for 437 points on 11 modes, (A)).
    ``order``: "default" (identity: z_x trits, z_y, ...), "best" (exhaustive,
    only for <= 6 z1 trits) or an explicit permutation."""
    from . import stateprep as SP
    terms = prep_terms_d(mode_list, dE_tol=dE_tol)
    nz1 = len(terms[0].codes[0])
    if order == "default":
        order = list(range(nz1))
    elif order == "best":
        if nz1 > 6:
            raise ValueError("exhaustive order search only for <= 6 z1 trits")
        order = SP.best_tree_order(terms, nz1)
    return SP.tree_points(terms, nz1, list(order))
