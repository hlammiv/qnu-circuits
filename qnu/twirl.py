"""C6: the exactly leak-free "collective twirl" Trotter step (route R1).

Why a new step
--------------
The pairwise Trotter product prod_{i<j} exp(-i dt h_ij) leaks out of the
antisymmetric (fermionic) space for N >= 3: each factor commutes only with
its own transposition P_ij.  Here every factor is invariant under all of S_N,
so it commutes with P_A and the step is leak-free at any dt.

Construction (treatment A; B with dE_tol = 0 below)
---------------------------------------------------
* On the antisymmetric space h = 2 mu G (x) Pi_sym equals h' = 2 mu G (x) 1_flavor
  (G SWAP_mom = -G, CONVENTIONS.md sec. 5).  So the flavor factor is dropped;
  the interaction never touches the flavor qutrits.
* G = sum_Z Pi_Z |F><F| Pi_Z, F = conj f = (u (x) 1 - 1 (x) u)/sqrt2 with
  u_p = e^{i phi_p} (a wedge), Pi_Z the total-momentum projector.
* Additive label l(p) = a . p, injective mod L on the non-null Z:
  T_k = diag(e^{2 pi i k l(p)/L}) gives sum_Z Pi_Z X Pi_Z = (1/L) sum_k
  (T_k (x) T_k) X (T_k (x) T_k)^dag on that support, and
  (T_k (x) T_k)|F> = sqrt(detGram) |s_k>, |s_k> the singlet of
  V_k = T_k span(1, u), detGram = M^2 - |sum_p u_p|^2.  Hence

      G = (detGram / L) sum_k |s_k><s_k|,
      |s_k><s_k| = (Q Q - sz sz - sx sx - sy sy)/4  on V_k (x) V_k,

  three groups per k, each diagonal in a product basis R (x) R (R: two
  orthonormal columns spanning V_k).  sum_{i<j} of a group is a sum of
  commuting diagonal pair terms in the basis R^{(x)N}, so its exponential is
  exact and S_N invariant: 3L "collective" factors per step.
* Half-angle frame: span(1, u) = D_h span(c, s), D_h = diag(e^{i phi/2}),
  c = cos(phi/2), s = sin(phi/2) (real).  D_h commutes with T_k and with the
  kinetic term (all momentum diagonal), so a circuit works in the real frame
  and applies D_h^{(x)N} once at the start and D_h^dag once at the end of the
  whole evolution.
* Telescoping: T_k = T_1^k and T_1^L = 1, so the interaction part of one
  first-order step is (T_1^dag W X W^dag)^L with W the fixed basis change
  (code c1 -> c_hat, c2 -> s_hat) and X the same three-group layer for every
  k.  Only X carries dt.

L is the smallest index of a sublattice of Z^2 that avoids every difference
of non-null Z (:func:`min_lattice_index`, exhaustive over Hermite normal
forms): 28 / 105 / 125 on the 11 / 28 / 35-mode grids, 27 / 93 / 113 non-null
Z.  All three optimal lattices are cyclic, so :func:`find_label` (exhaustive
over a in Z_L^2) finds them.  No additive twirl of fewer points exists; any
twirl needs at least (number of non-null Z) terms (rank bound).

Product twirls (C6d, opt-in, ``build_twirl(product=(L1, L2))``): the twirl group
Z_L1 x Z_L2 with labels (a1 . p mod L1, a2 . p mod L2).  Point k is the character
(k mod L1, k // L1); consecutive points differ by the inner generator T_1, and the
outer one (:func:`T_layer_outer`) follows every L1-th point.  Z_9 x Z_9 (81 points
on 11 modes) makes every T phase Clifford or a single T gate; on the larger grids
no exponent-9 lattice avoids the Z differences (analysis/c6d).

Treatment (B), dE_tol = 0: the classes are the level sets of
(Z, c(p) + c(q)) with |p| = sum_s c_s(p) sqrt(s) (squarefree s; the sqrt(s)
are linearly independent over Q), so l(p) = a . (p, c(p)) is additive and the
same construction applies (random search: L = 80, 90, 81 for seeds 0-2 with 20000 tries
on 11 modes, 48 non-null classes; not shown optimal).  T_1 then
also carries the energy part e^{2 pi i b . c(p)/L}, a diagonal on the
momentum register that is NOT a product of single-trit phases (one fixed
diagonal per particle per point, e.g. the 13-SUM kinetic walk on 11 modes);
the circuits below implement (A) only.  Gap-clustered classes (dE_tol > 0)
are not level sets of any additive label: :func:`find_label` raises.

Circuits for one twirl point (section "circuits")
-------------------------------------------------
Per particle: the momentum register [zx trits, zy trits] (n = 2 on 11 modes).
* W (fixed): c1 -> c_hat, c2 -> s_hat on the momentum register.  On grids
  symmetric under zy -> -zy, c_hat is even and s_hat odd, so W = Y P with Y the
  fixed reflection split |zx, +m> -> (|+m> + |-m>)/sqrt2, |zx, -m> ->
  (|+m> - |-m>)/sqrt2 (two controlled B12) and P a two-column isometry onto
  the half vectors (7 + 4 codes on 11 modes), synthesised by Givens
  elimination (:func:`synth_isometry`): ladder, pruned controls, one
  controlled single-level phase per step.  All W angles are fixed.
* Special codes: c1 = (zx, zy) = (1, 1), c2 = (1, -1); they differ only in
  the zy LSB trit t (levels 1, 2).  Flag: y = zero test of the other trits
  (square-sum tree, exact), then the "move" f += [y = 0] t, t -= f: special
  states become (t = 0, f in {1, 2}), all others have f = 0.
* Groups: g1 diagonal in (|1>, |2>) of f; g2, g3 rotate f by fixed
  single-qutrit gates (B12-type) before the same kind of diagonal.  The
  diagonal is sum_{i<j} phi(f_i, f_j): one two-qutrit diagonal per pair
  (<= 3 SUM) plus one merged one-body phase per particle (``pairs='pairwise'``).
* T_1^dag: single-trit phases (fixed angles 2 pi a_c 3^j / L).

Verification: :func:`verify_point` runs physical product basis states through
the circuit (sparse simulator) and compares with the exact group exponentials
(:func:`point_target`), ancillas clean, no leakage.  Costs:
``analysis/c6/RESULTS.md``.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from . import grid
from . import weights as Wt
from . import hamiltonians as HM
from . import qutrit_sim as qs
from . import arith as ar
from . import arith_bcrs as bc
from . import flavor as fl
from . import stateprep as SP
from ._guard import check_dense
from .qutrit_sim import Circuit, SUM, SUM_DAG

__all__ = [
    "nonnull_labels", "sqfree_coords", "min_lattice_index", "find_label", "Twirl",
    "build_twirl", "mom_G", "reconstruct_G", "check_reconstruction", "PHI", "N_GROUPS",
    "synth_isometry", "WData", "build_W", "W_circuit", "RegLayout", "make_layout",
    "point_pieces", "point_circuit", "point_target_apply", "phys_rows_N", "decode_rows",
    "verify_circuit", "verify_point", "simulate_states", "Dh_layer", "collective_step_circuit",
    "merge_1q", "census", "count_point", "sink_diagonals", "find_label_product",
    "T_layer_outer", "outer_after",
]

#: pair coefficients of the three groups in their own product basis:
#: g1 = (QQ - sz sz)/4, g2 = -sx sx/4, g3 = -sy sy/4 (on V (x) V)
PHI = (np.array([[0.0, 0.5], [0.5, 0.0]]),
       np.array([[-0.25, 0.25], [0.25, -0.25]]),
       np.array([[-0.25, 0.25], [0.25, -0.25]]))
N_GROUPS = 3


# ----------------------------------------------------------------------------
# labels and the twirl length L
# ----------------------------------------------------------------------------
def _sqfree(n2: int) -> tuple:
    """n2 = a^2 s with s squarefree -> (a, s)."""
    a, s, p, m = 1, 1, 2, n2
    while p * p <= m:
        e = 0
        while m % p == 0:
            m //= p
            e += 1
        a *= p ** (e // 2)
        s *= p ** (e % 2)
        p += 1
    s *= m
    return a, s


def sqfree_coords(modes) -> np.ndarray:
    """(M, S) integer matrix c with |z_m| = sum_s c[m, s] sqrt(s_s) (squarefree
    s, sorted); these coordinates are additive and unique over Q."""
    out = [_sqfree(int(z[0]) ** 2 + int(z[1]) ** 2) for z in modes]
    S = sorted({s for _, s in out})
    C = np.zeros((len(modes), len(S)), dtype=np.int64)
    for i, (a, s) in enumerate(out):
        C[i, S.index(s)] = a
    return C


def _mode_features(modes, dE_tol) -> np.ndarray:
    """Per-mode integer features whose pair sums label the classes."""
    Zf = np.array([[int(c) for c in z] for z in modes], dtype=np.int64)   # d = 2 or 3 (C10i)
    if dE_tol is None:
        return Zf
    if dE_tol != 0:
        raise ValueError("gap-clustered classes (dE_tol > 0) are not level sets of an "
                         "additive single-particle label: no diagonal twirl exists "
                         "(lattice obstruction; use generic Schmidt groups instead)")
    return np.concatenate([Zf, sqfree_coords(modes)], axis=1)


def nonnull_labels(modes, dE_tol=None) -> tuple:
    """(features (M, d), labels (n, d)): the distinct pair-feature sums of the
    non-null (Z) or (Z, class) blocks.  Checks that the features are constant
    on every class and distinct between classes."""
    feat = _mode_features(modes, dE_tol)
    midx = grid.mode_index(modes)
    labs = []
    for b, _, c in HM.selected_classes(modes, dE_tol):
        fv = b.fvals[c]
        if float(np.sum(np.abs(fv) ** 2)) <= 1e-12:
            continue
        s = {tuple(feat[midx[tuple(b.pairs[i][0])]] + feat[midx[tuple(b.pairs[i][1])]])
             for i in c if abs(b.fvals[i]) > 1e-12}
        if len(s) != 1:
            raise ValueError("class is not a level set of the additive label")
        labs.append(next(iter(s)))
    if len(set(labs)) != len(labs):
        raise ValueError("two classes share an additive label")
    return feat, np.array(labs, dtype=np.int64)


def min_lattice_index(modes, dE_tol=None, max_index: int | None = None) -> tuple:
    """Smallest index of a sublattice K of Z^2 such that every difference of
    two non-null Z avoids K (exhaustive over Hermite normal forms
    [[a, b], [0, d]], a d = index, 0 <= b < d).  Any additive (group) twirl has
    at least this many points.  Returns (index, [(a, b, d), ...]).  Treatment
    (A) only (2D labels)."""
    if dE_tol is not None:
        raise ValueError("exhaustive lattice search is for the 2D labels of treatment (A)")
    _, labs = nonnull_labels(modes)
    D = np.array(sorted({tuple(x - y) for x in labs for y in labs if tuple(x - y) != (0, 0)}))
    n = len(labs)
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


def find_label(modes, dE_tol=None, *, L=None, Ls=None, seed: int = 0, tries: int = 4000,
               L_max: int | None = None) -> tuple:
    """Additive label a (integer vector) and cyclic length L with
    feat @ a injective mod L on the non-null labels.

    L given: only that L; Ls given: the first L of that list that works (e.g.
    powers of 3); otherwise L = n, n+1, ...  2D labels (treatment A) are
    searched exhaustively over a in Z_L^2 (lexicographic: deterministic and
    minimal); higher-dimensional ones (B) by ``tries`` random a per L
    (default_rng(seed)).  Returns (a, L)."""
    feat, labs = nonnull_labels(modes, dE_tol)
    n, d = labs.shape
    if L is not None:
        cand = [int(L)]
    elif Ls is not None:
        cand = [int(x) for x in Ls if x >= n]
    else:
        cand = range(n, (L_max or 40 * n) + 1)
    rng = np.random.default_rng(seed)
    for LL in cand:
        if d == 2:
            ax, ay = np.meshgrid(np.arange(LL), np.arange(LL), indexing="ij")
            A = np.stack([ax.ravel(), ay.ravel()], axis=1)
        else:
            A = rng.integers(0, LL, size=(tries, d))
        for i0 in range(0, len(A), 20000):
            V = (A[i0:i0 + 20000] @ labs.T) % LL
            V.sort(axis=1)
            ok = np.all(np.diff(V, axis=1) > 0, axis=1)
            if ok.any():
                return A[i0 + int(np.argmax(ok))].astype(np.int64), LL
    raise RuntimeError("no injective additive label found in the searched range")


def find_label_product(modes, L1: int, L2: int) -> tuple:
    """C6d (opt-in): labels for a twirl over the product group Z_L1 x Z_L2.
    Exhaustive over (a1, a2) in Z_L1^2 x Z_L2^2 (lexicographic, deterministic):
    the first pair with (labs @ a1 mod L1, labs @ a2 mod L2) injective on the
    non-null Z.  With L1 = L2 = 9 every T_k is a product of single-trit phases
    in 2 pi / 9 units (exact Clifford+T), at the price of 81 points.  Treatment
    (A) only.  Returns (a1, a2)."""
    _, labs = nonnull_labels(modes)
    dl = labs.shape[1]   # 2 (C6d); 3 for 3D grids (C10i)
    A1 = np.array(list(itertools.product(range(L1), repeat=dl)), dtype=np.int64)
    A2 = np.array(list(itertools.product(range(L2), repeat=dl)), dtype=np.int64)
    V1 = (A1 @ labs.T) % L1                     # (L1^2, n)
    V2 = (A2 @ labs.T) % L2
    for i in range(len(A1)):
        V = V1[i][None, :] * L2 + V2            # combined label in Z_{L1 L2}
        V = np.sort(V, axis=1)
        ok = np.all(np.diff(V, axis=1) > 0, axis=1)
        if ok.any():
            return A1[i], A2[int(np.argmax(ok))]
    raise RuntimeError(f"no injective label on Z_{L1} x Z_{L2}")


# ----------------------------------------------------------------------------
# C10i: 3D labels (treatment A): exhaustive lattice search and cyclic label
# ----------------------------------------------------------------------------
def _z_differences(labs) -> np.ndarray:
    labs = np.asarray(labs, dtype=np.int64)
    D = {tuple(x - y) for x in labs for y in labs}
    D.discard((0,) * labs.shape[1])
    return np.array(sorted(D), dtype=np.int64)


def lattices_3d(modes, idx: int, labs=None) -> list:
    """C10i: every sublattice K of Z^3 of index ``idx`` (Hermite normal form,
    rows (a, b, c), (0, d, e), (0, 0, f); 0 <= b < d, 0 <= c, e < f; a d f =
    idx) that avoids every difference of two non-null Z."""
    if labs is None:
        _, labs = nonnull_labels(modes)
    if labs.shape[1] != 3:
        raise ValueError("3D labels expected")
    D = _z_differences(labs)
    res = []
    for a in range(1, idx + 1):
        if idx % a:
            continue
        m0 = D[:, 0] % a == 0
        Da = D[m0]
        x1 = Da[:, 0] // a
        r = idx // a
        for d in range(1, r + 1):
            if r % d:
                continue
            f = r // d
            for b in range(d):
                v1 = Da[:, 1] - x1 * b
                m1 = v1 % d == 0
                x2 = v1[m1] // d
                x1m, v2 = x1[m1], Da[m1, 2]
                cc = np.arange(f)
                for e in range(f):   # all c at once: (n_diff, f)
                    hit = ((v2 - x2 * e)[:, None] - x1m[:, None] * cc[None, :]) % f == 0
                    for c in np.nonzero(~hit.any(axis=0))[0]:
                        res.append(((a, b, int(c)), (0, d, e), (0, 0, f)))
    return res


def min_lattice_index_3d(modes, max_index: int | None = None) -> tuple:
    """C10i: smallest index of a sublattice K of Z^3 such that every
    difference of two non-null Z avoids K, exhaustive over Hermite normal
    forms (:func:`lattices_3d`).  Any additive (group) twirl has at least this
    many points.  Returns (index, [((a, b, c), (0, d, e), (0, 0, f)), ...])."""
    _, labs = nonnull_labels(modes)
    n = len(labs)
    top = max_index or 8 * n
    for idx in range(n, top + 1):
        res = lattices_3d(modes, idx, labs)
        if res:
            return idx, res
    raise RuntimeError("no lattice up to max_index")


def lattice_invariants(H) -> tuple:
    """Invariant factors (d1 | d2 | d3) of Z^3 / K for K spanned by the rows of
    H (Smith normal form from gcds of minors).  Cyclic iff d1 = d2 = 1."""
    H = [[int(x) for x in r] for r in H]
    g1 = 0
    for r in H:
        for x in r:
            g1 = math.gcd(g1, x)
    g2 = 0
    for i, j in itertools.combinations(range(3), 2):
        for k, l in itertools.combinations(range(3), 2):
            g2 = math.gcd(g2, H[i][k] * H[j][l] - H[i][l] * H[j][k])
    det = abs(int(round(np.linalg.det(np.array(H, dtype=float)))))
    d1, d2 = g1, g2 // g1
    return (d1, d2, det // (g2 if g2 else 1))


def find_label_3d(modes, *, L=None, L_max: int | None = None, chunk: int = 50000) -> tuple:
    """C10i: cyclic additive label for 3D treatment (A), exhaustive over
    a in Z_L^3 (lexicographic: deterministic and minimal in L).  Returns (a, L)."""
    _, labs = nonnull_labels(modes)
    n = len(labs)
    cand = [int(L)] if L is not None else range(n, (L_max or 40 * n) + 1)
    for LL in cand:
        A = np.array(list(itertools.product(range(LL), repeat=3)), dtype=np.int64)
        for i0 in range(0, len(A), chunk):
            V = (A[i0:i0 + chunk] @ labs.T) % LL
            V.sort(axis=1)
            ok = np.all(np.diff(V, axis=1) > 0, axis=1)
            if ok.any():
                return A[i0 + int(np.argmax(ok))].astype(np.int64), LL
    raise RuntimeError("no injective additive 3D label found in the searched range")


def _basis_3d(modes) -> tuple:
    """C10i: (det, half, e1, e2) for 3D modes.  F = conj f = sqrt2 (a (x) b -
    b (x) a) with a_p = conj chi_0(p) = e^{i phi} sin(theta/2), b_p = conj
    chi_1(p) = cos(theta/2) (:func:`qnu.weights.spinor`), so span(a, b)
    replaces span(1, u) and det = ||F||^2 = 4 (|a|^2 |b|^2 - |a^dag b|^2)
    (2D: M^2 - |sum u|^2).  No half-angle frame (half = 0): e1 = b / |b|
    (real), e2 = the Gram-Schmidt rest of a (complex)."""
    X = np.array([Wt.spinor(z) for z in modes]).conj()      # (M, 2): columns a, b
    a, b = X[:, 0], X[:, 1]
    det = float(4.0 * ((np.vdot(a, a).real * np.vdot(b, b).real) - abs(np.vdot(b, a)) ** 2))
    e1 = b / np.linalg.norm(b)
    r = a - np.vdot(e1, a) * e1
    e2 = r / np.linalg.norm(r)
    return det, np.zeros(len(modes)), e1.astype(complex), e2.astype(complex)


# ----------------------------------------------------------------------------
# the twirl and its groups
# ----------------------------------------------------------------------------
@dataclass
class Twirl:
    """Collective-twirl data for one grid.

    ell: per-mode integer labels (feat @ a); T_k = diag(exp(2 pi i k ell / L)).
    chat, shat: real orthonormal basis of span(cos(phi/2), sin(phi/2));
    half = phi/2 (D_h = diag(e^{i half})); e1 = D_h chat, e2 = D_h shat span
    span(1, u).  weight = detGram / L: H' = 2 mu weight sum_{k,g} sum_{i<j} O_kg."""
    modes: list
    dE_tol: object
    a: np.ndarray
    L: int
    ell: np.ndarray
    det: float
    half: np.ndarray
    chat: np.ndarray
    shat: np.ndarray
    n_labels: int
    a_out: np.ndarray | None = None
    L_in: int = 0
    ell_out: np.ndarray | None = None

    @property
    def M(self) -> int:
        return len(self.modes)

    @property
    def weight(self) -> float:
        return self.det / self.L

    @property
    def n_groups(self) -> int:
        return N_GROUPS * self.L

    @property
    def L_inner(self) -> int:
        """Order of the generator T_1 applied between consecutive points
        (L for a cyclic twirl; L_in for a product twirl, C6d)."""
        return self.L_in or self.L

    @property
    def L_outer(self) -> int:
        """Order of the outer generator of a product twirl (1 if cyclic)."""
        return self.L // self.L_inner

    def T(self, k: int) -> np.ndarray:
        """Diagonal of T_k on the M modes.  Product twirl (C6d): point k is the
        character (k mod L_in, k // L_in) of Z_{L_in} x Z_{L_outer}."""
        if self.a_out is None:
            return np.exp(2j * np.pi * k * self.ell / self.L)
        ki, ko = k % self.L_in, k // self.L_in
        return np.exp(2j * np.pi * (ki * self.ell / self.L_in + ko * self.ell_out / self.L_outer))

    def Dh(self) -> np.ndarray:
        return np.exp(1j * self.half)

    def columns(self, k: int, g: int, frame: str = "phys") -> np.ndarray:
        """(M, 2) orthonormal basis of group (k, g); frame 'phys' (span of
        T_k(1, u)) or 'real' (D_h^dag times that)."""
        b1, b2 = self.chat.astype(complex), self.shat.astype(complex)
        if frame == "phys":
            b1, b2 = self.Dh() * b1, self.Dh() * b2
        elif frame != "real":
            raise ValueError(frame)
        t = self.T(k)
        b1, b2 = t * b1, t * b2
        r = math.sqrt(0.5)
        if g == 0:
            return np.stack([b1, b2], axis=1)
        if g == 1:
            return np.stack([r * (b1 + b2), r * (b1 - b2)], axis=1)
        if g == 2:
            return np.stack([r * (b1 + 1j * b2), r * (b1 - 1j * b2)], axis=1)
        raise ValueError(g)

    def groups(self, frame: str = "phys"):
        """Yield (k, g, columns (M, 2), phi (2, 2)) in step order (k outer)."""
        for k in range(self.L):
            for g in range(N_GROUPS):
                yield k, g, self.columns(k, g, frame), PHI[g]


def build_twirl(modes, dE_tol=None, *, a=None, L=None, product=None, **kw) -> Twirl:
    """Twirl for a grid: label search (:func:`find_label`, keywords passed on)
    unless ``a`` and ``L`` are given, and the half-angle real basis.
    ``product=(L1, L2)`` (C6d, opt-in, treatment (A)): twirl over
    Z_L1 x Z_L2 (:func:`find_label_product`), L = L1 L2 points; consecutive
    points differ by the inner generator T_1, and every L1-th point also by
    the outer one (:func:`T_layer_outer`)."""
    grid.check_modes(modes)
    feat, labs = nonnull_labels(modes, dE_tol)
    a_out = ell_out = None
    L_in = 0
    if product is not None:
        if dE_tol is not None:
            raise ValueError("product twirls are implemented for treatment (A) only")
        L1, L2 = map(int, product)
        if a is None:
            a, a_out = find_label_product(modes, L1, L2)
        else:
            a, a_out = a
        a_out = np.asarray(a_out, dtype=np.int64)
        L, L_in = L1 * L2, L1
        ell_out = feat @ a_out
        V = ((labs @ np.asarray(a, dtype=np.int64)) % L1) * L2 + (labs @ a_out) % L2
        if len(set(V.tolist())) != len(V):
            raise ValueError("product label not injective")
    d3 = len(tuple(modes[0])) == 3   # C10i
    if a is None:
        if d3 and dE_tol is None:
            a, L = find_label_3d(modes, L=L, **kw)
        else:
            a, L = find_label(modes, dE_tol, L=L, **kw)
    a = np.asarray(a, dtype=np.int64)
    ell = feat @ a
    V = (labs @ a) % L
    if product is None and len(set(V.tolist())) != len(V):
        raise ValueError("label not injective mod L")
    if d3:
        det, half, ch, sh = _basis_3d(modes)
        return Twirl(list(map(tuple, modes)), dE_tol, a, int(L), ell, det, half, ch, sh,
                     len(labs), a_out=a_out, L_in=L_in, ell_out=ell_out)
    phi = np.array([Wt.azimuth(z) for z in modes])
    u = np.exp(1j * phi)
    M = len(modes)
    det = float(M * M - abs(u.sum()) ** 2)
    half = phi / 2
    c, s = np.cos(half), np.sin(half)
    ch = c / np.linalg.norm(c)
    s2 = s - (ch @ s) * ch
    sh = s2 / np.linalg.norm(s2)
    return Twirl(list(map(tuple, modes)), dE_tol, a, int(L), ell, det, half, ch, sh, len(labs),
                 a_out=a_out, L_in=L_in, ell_out=ell_out)


def mom_G(modes, dE_tol=None, *, allow_large: bool = False) -> np.ndarray:
    """Momentum pair operator G (M^2 x M^2, index p*M + q) with
    H_nunu = 2 mu G (x) Pi_sym.  Guarded."""
    M = len(modes)
    check_dense(M * M, allow_large=allow_large, what="momentum pair operator G")
    G = np.zeros((M * M, M * M), dtype=complex)
    for m1, m2, u in HM._block_sets(modes, dE_tol, Wt.EQ_TOL):
        idx = m1 * M + m2
        G[np.ix_(idx, idx)] += np.outer(u, u.conj())
    return G


def reconstruct_G(tw: Twirl, *, allow_large: bool = False) -> np.ndarray:
    """weight * sum_{k,g} (R (x) R) phi (R (x) R)^dag (M^2 x M^2)."""
    M = tw.M
    check_dense(M * M, allow_large=allow_large, what="reconstructed G")
    G = np.zeros((M * M, M * M), dtype=complex)
    for _, _, R, phi in tw.groups():
        RR = np.einsum("pa,qb->pqab", R, R).reshape(M * M, 4)
        G += (RR * phi.ravel()) @ RR.conj().T
    return tw.weight * G


def check_reconstruction(tw: Twirl, params: HM.Params | None = None) -> dict:
    """max |G_rec - G| and, on the two-neutrino antisymmetric space,
    max |Q^dag (2 mu G_rec (x) 1_flavor - H_nunu) Q| (product dim (3M)^2)."""
    params = HM.Params() if params is None else params
    G = mom_G(tw.modes, tw.dE_tol)
    Gr = reconstruct_G(tw)
    out = {"max_err_G": float(np.abs(Gr - G).max()), "max_G": float(np.abs(G).max())}
    M = tw.M
    n = 3 * M
    if n * n <= 4096:
        import scipy.sparse as sp
        Gr4 = Gr.reshape(M, M, M, M)
        Hp = np.einsum("pqrs,ab,cd->apcqbrds", Gr4, np.eye(3), np.eye(3)).reshape(n * n, n * n)
        Hp *= 2 * params.mu
        H = HM.H_nunu(tw.modes, params, dE_tol=tw.dE_tol).toarray()
        Q = HM.antisym_isometry(n)
        D = Q.conj().T @ (sp.csr_matrix(Hp - H) @ Q)
        out["max_err_H_antisym"] = float(np.abs(D.toarray()).max())
        out["max_diff_H_full"] = float(np.abs(Hp - H).max())
    return out


# ----------------------------------------------------------------------------
# circuits: W by Givens elimination
# ----------------------------------------------------------------------------
_TOL = 1e-12


def _code_index(code) -> int:
    i = 0
    for c in code:
        i = 3 * i + int(c)
    return i


def _ladder_perm(lad, p: int, nq: int) -> np.ndarray:
    """Index permutation code -> ladder(code) on Z_3^nq."""
    codes = np.array(list(itertools.product(range(3), repeat=nq)), dtype=np.int64)
    out = codes.copy()
    for q, c in lad:
        out[:, q] = (out[:, q] + c * codes[:, p]) % 3
    return out @ (3 ** np.arange(nq - 1, -1, -1))


def _frame(v: np.ndarray, lvl: int, levels) -> np.ndarray:
    """Single-qutrit unitary V with V|lvl> = v, acting only on ``levels``."""
    levels = sorted(levels)
    if len(levels) == 2:
        other = levels[1] if levels[0] == lvl else levels[0]
        return SP._two_level_unitary(lvl, other, np.array([v[lvl], v[other]]))
    X = np.concatenate([v[:, None], np.eye(3, dtype=complex)], axis=1)
    Q, r = np.linalg.qr(X)
    Q = Q[:, :3] * (np.diag(r)[:3] / np.abs(np.diag(r)[:3]))
    Q[:, 0] = v
    V = np.roll(Q, lvl, axis=1)                   # column lvl = v
    Vq, r2 = np.linalg.qr(V)
    V = Vq * (np.diag(r2) / np.abs(np.diag(r2)))
    return V


@dataclass
class _Step:
    piv: int
    lad: list
    ctrls: list            # [(position, value)]
    V: np.ndarray
    lvl: int
    gamma: float
    label: str
    #: L3h axis step (optional): the pivot operator G (3 x 3) as a product of
    #: Clifford-axis rotations [(C, (t1, t2))] (matrix order,
    #: :func:`qnu.phasegrad.axis_matrix`); V, lvl, gamma are then unused
    G: np.ndarray | None = None
    ops: list | None = None

    def pivot_op(self) -> np.ndarray:
        if self.G is not None:
            return self.G
        v = self.V[:, self.lvl]
        return np.eye(3, dtype=complex) + (np.exp(1j * self.gamma) - 1) * np.outer(v, v.conj())

    def inverse(self) -> "_Step":
        if self.G is not None:
            return _Step(self.piv, self.lad, self.ctrls, self.V, self.lvl, 0.0, self.label,
                         self.G.conj().T.copy(), [(C, -np.asarray(t)) for C, t in reversed(self.ops)])
        return _Step(self.piv, self.lad, self.ctrls, self.V, self.lvl, -self.gamma, self.label)


def _track(vecs, st: _Step, nq: int) -> list:
    """Apply one step to dense code-space vectors (shape (3**nq,))."""
    perm = _ladder_perm(st.lad, st.piv, nq)
    G1 = st.pivot_op()
    out = []
    for x in vecs:
        y = np.empty_like(x)
        y[perm] = x                                   # ladder
        Y = y.reshape((3,) * nq)
        idx = [slice(None)] * nq
        for q, val in st.ctrls:
            idx[q] = val
        sub = np.moveaxis(Y[tuple(idx)], st.piv - sum(1 for q, _ in st.ctrls if q < st.piv), 0)
        sub[...] = np.tensordot(G1, sub, axes=([1], [0]))
        y = Y.reshape(-1)
        z = y[perm]                                   # inverse ladder
        out.append(z)
    return out


def _emit(C: Circuit, st: _Step, wires, mode: str, pool, k, frames: str = "nondiag") -> None:
    lad_c = Circuit(k)
    for q, cq in st.lad:
        lad_c.gate(SUM if cq == 1 else SUM_DAG, [wires[st.piv], wires[q]],
                   label="SUM" if cq == 1 else "SUM^dag")
    C.extend(lad_c)
    if st.G is not None:
        if frames != "pg" or mode != "ft":
            raise NotImplementedError("axis steps (L3h) are emitted with frames='pg', mode 'ft'")
        _emit_axis(C, st, wires, pool, k)
        C.extend(lad_c.inverse())
        return
    if frames == "pg":
        _emit_pg(C, st, wires, mode, pool, k)
        C.extend(lad_c.inverse())
        return
    if frames != "nondiag":
        raise ValueError("frames must be 'nondiag' or 'pg'")
    C.gate(st.V.conj().T, [wires[st.piv]], label=f"{st.label}:V^dag")
    SP._ctrl_phase(C, [(wires[q], v) for q, v in st.ctrls], wires[st.piv], st.lvl, st.gamma,
                   mode, pool, k, f"{st.label}:gamma")
    C.gate(st.V, [wires[st.piv]], label=f"{st.label}:V")
    C.extend(lad_c.inverse())


def _emit_pg(C: Circuit, st: _Step, wires, mode: str, pool, k) -> None:
    """L3h frames (``frames='pg'``): the same step operator
    1 + (e^{i gamma} - 1)|v><v| (v = V|lvl>) with no non-diagonal rotation.
    * no controls: the whole single-qutrit gate V P(gamma) V^dag as one word
      (:func:`qnu.phasegrad.df_gate`);
    * controls: A, A^dag around the controlled phase on level 0, with A a
      column word, A|0> ~ v (:func:`qnu.phasegrad.df_column`): diagonals and
      Cliffords only.  The operator does not depend on the rest of A."""
    from . import phasegrad as PGm
    t = wires[st.piv]
    if not st.ctrls:
        P = np.diag(np.exp(1j * st.gamma * (np.arange(3) == st.lvl)))
        U = st.V @ P @ st.V.conj().T
        PGm.word_emit(C, PGm.df_gate(U), t, f"{st.label}:pgR")
        return
    A = PGm.df_column(st.V[:, st.lvl])
    PGm.word_emit(C, PGm.word_inverse(A), t, f"{st.label}:pgA^dag")
    SP._ctrl_phase(C, [(wires[q], v) for q, v in st.ctrls], t, 0, st.gamma, mode, pool, k,
                   f"{st.label}:gamma")
    PGm.word_emit(C, A, t, f"{st.label}:pgA")


def _product_into(C: Circuit, i: int, t: int, g: int, k, inverse: bool = False) -> None:
    """g += i * t (mod 3) into a clean g, exactly: 2 (i + t)^2 + i^2 + t^2 = i t,
    three C'(X) (9 T) and two SUM."""
    from . import arith_bcrs as bcm
    P = Circuit(k)
    P.gate(SUM, [i, t], label="SUM")
    P.extend(bcm.cprime_x_p9(t, g, k, inverse=True))
    P.gate(SUM_DAG, [i, t], label="SUM^dag")
    P.extend(bcm.cprime_x_p9(i, g, k))
    P.extend(bcm.cprime_x_p9(t, g, k))
    C.extend(P.inverse() if inverse else P)


def _emit_axis(C: Circuit, st: _Step, wires, pool, k) -> None:
    """L3h axis step on the pivot t (FT): G = prod C_i diag(1, e^{i t_i}) C_i^dag.
    No controls: C^dag, the diagonal rotation, C per factor.  Controls: the
    indicator ind = [controls match] in {0, 1} on an ancilla (zero test, then
    1 - (y - y_v)^2), and per factor C^dag on t, g = ind * t on a clean
    ancilla, the rotation diag(1, e^{i t_1}, e^{i t_2}) on g, g uncomputed,
    C on t: one PG rotation per factor, controlled or not."""
    t = wires[st.piv]
    lab = f"{st.label}:ax"
    if not st.ctrls:
        for Cf, th in reversed(st.ops):
            C.gate(Cf.conj().T, [t], label=lab + ":C")
            C.gate(qs.phase(np.r_[0.0, th]), [t], label=lab + ":D")
            C.gate(Cf, [t], label=lab + ":C")
        return
    m = len(st.ctrls)
    cw = [wires[q] for q, _ in st.ctrls]
    cv = [v for _, v in st.ctrls]
    anc = pool.take(max(m - 1, 0) + 2)
    tree, ((yw, yv),) = fl.zero_flag_tree(cw, cv, anc[:max(m - 1, 0)], k, n_out=1) \
        if m > 1 else (Circuit(k), [(cw[0], cv[0])])
    h, g = anc[-2], anc[-1]
    ind = Circuit(k).extend(tree)
    SP._sq_into(ind, yw, yv, h, k)                 # h = (y - y_v)^2: 0 on a match
    ind.gate(np.roll(np.eye(3), 1, axis=0) @ np.eye(3)[[0, 2, 1]], [h], label="1-h")
    C.extend(ind)
    for Cf, th in reversed(st.ops):
        C.gate(Cf.conj().T, [t], label=lab + ":C")
        _product_into(C, h, t, g, k)
        C.gate(qs.phase(np.r_[0.0, th]), [g], label=lab + ":D")
        _product_into(C, h, t, g, k, inverse=True)
        C.gate(Cf, [t], label=lab + ":C")
    C.extend(ind.inverse())
    pool.give(anc)


def _min_ctrls(conflicts, pattern, cand):
    """Smallest subset of positions ``cand`` on which every conflict code
    differs from ``pattern`` (exhaustive)."""
    for r in range(len(cand) + 1):
        for S in itertools.combinations(cand, r):
            if all(any(c[q] != pattern[q] for q in S) for c in conflicts):
                return list(S)
    return None


def _step_cost(m: int, nlad: int, mode: str) -> int:
    return SP._ctrl_cost(m, mode, "phase") + (2 * nlad if mode == "nt" else 0)


def synth_isometry(cols, nq: int, mode: str = "nt", *, col_order=None, keep=None,
                   max_ctrls: int | None = None) -> tuple:
    """Givens elimination for a few columns on an nq-qutrit register.

    cols: [(start code, target vector (3**nq,))], targets orthonormal.  Finds
    steps E_1..E_m (each: SUM ladder onto a pivot, a frame V on the pivot, a
    single-level phase controlled on a pruned set of the other trits, V^dag,
    ladder^-1) with E target_j = e^{i b_j} |start_j>; returns
    (steps of W = E^-1 in time order, phases a_j with W|start_j> = e^{i a_j} target_j).
    Steps act on 2 or 3 pivot levels; controls separate the step's line from
    every other occupied code of every column (finished columns stay put).
    Greedy: minimal (cost / codes removed), cost = :func:`_step_cost`.

    ``keep`` (C6c, optional): extra codes that carry amplitude of states the
    caller needs preserved (e.g. the whole frame space of a junction,
    analysis/c6c/junction.py); they count as occupied, so no step moves amplitude
    from a ``keep`` code onto a code outside ``keep`` and the occupied set.
    ``max_ctrls``: reject steps with more controls (ancilla budget)."""
    starts = [tuple(int(x) for x in c) for c, _ in cols]
    vecs = [np.asarray(v, dtype=complex).copy() for _, v in cols]
    allc = list(itertools.product(range(3), repeat=nq))
    order = list(range(len(cols))) if col_order is None else list(col_order)
    steps = []
    finished = []
    for j in order:
        cj = starts[j]
        for _guard in range(10 * 3 ** nq):
            occ = [allc[i] for i in np.nonzero(np.abs(vecs[j]) > _TOL)[0]]
            if occ == [cj]:
                break
            occ_all = set() if keep is None else {tuple(int(x) for x in c) for c in keep}
            for jj, v in enumerate(vecs):
                for i in np.nonzero(np.abs(v) > _TOL)[0]:
                    occ_all.add(allc[i])
            fin_codes = {starts[f] for f in finished}
            best = None
            for a in occ:
                if a == cj:
                    continue
                for b in set(occ) | {cj}:
                    if b == a:
                        continue
                    for p in range(nq):
                        if a[p] == b[p]:
                            continue
                        lad = SP._ladder(a, b, p)
                        ta = SP._apply_ladder(a, lad, p)
                        tb = SP._apply_ladder(b, lad, p)
                        pattern = list(ta)
                        img = {c: SP._apply_ladder(c, lad, p) for c in occ_all | {cj}}
                        for S in ((ta[p], tb[p]), (0, 1, 2)):
                            on = [c for c, ic in img.items()
                                  if all(ic[q] == ta[q] for q in range(nq) if q != p)
                                  and ic[p] in S]
                            if any(c in fin_codes for c in on):
                                continue
                            if cj in on and b != cj:
                                continue
                            colj_on = [c for c in on if abs(vecs[j][_code_index(c)]) > _TOL]
                            red = len([c for c in colj_on if c != cj]) - (0 if b == cj else 1)
                            if red < 1:
                                continue
                            confl = [img[c] for c in occ_all if c not in on and img[c][p] in S]
                            cand = [q for q in range(nq) if q != p]
                            ch = _min_ctrls(confl, pattern, cand)
                            if ch is None or (max_ctrls is not None and len(ch) > max_ctrls):
                                continue
                            cost = _step_cost(len(ch), len(lad), mode)
                            key = (cost / red, cost, len(S), p, a, b)
                            if best is None or key < best[0]:
                                best = (key, p, lad, [(q, pattern[q]) for q in ch], S, on, b)
            if best is None:
                raise RuntimeError("no elimination step found")
            _, p, lad, ctrls, S, on, b = best
            x = np.zeros(3, dtype=complex)
            for c in on:
                x[SP._apply_ladder(c, lad, p)[p]] = vecs[j][_code_index(c)]
            lb = SP._apply_ladder(b, lad, p)[p]
            nx = np.linalg.norm(x)
            w = np.zeros(3, dtype=complex)
            w[lb] = nx * (x[lb] / abs(x[lb]) if abs(x[lb]) > _TOL else 1.0)
            v, gam = SP.phase_reflection(x / nx, w / nx)
            if v is None:
                raise RuntimeError("degenerate elimination step")
            lvl = int(np.argmax(np.abs(v)))
            V = _frame(v, lvl, S)
            st = _Step(p, lad, ctrls, V, lvl, gam, "fix")
            vecs = _track(vecs, st, nq)
            steps.append(st)
        else:
            raise RuntimeError("elimination did not converge")
        finished.append(j)
    phases = []
    for j, cj in enumerate(starts):
        a = vecs[j][_code_index(cj)]
        if abs(abs(a) - 1) > 1e-9:
            raise RuntimeError("elimination lost norm")
        phases.append(-float(np.angle(a)))
    # W = E^-1: reversed steps, each inverted (gamma -> -gamma)
    wsteps = [_Step(s.piv, s.lad, s.ctrls, s.V, s.lvl, -s.gamma, s.label) for s in reversed(steps)]
    return wsteps, phases


def _reflection_steps(modes, n: int, vecs) -> tuple:
    """Fixed split Y: |zx, +m> -> (|+m> + |-m>)/sqrt2, |zx, -m> ->
    (|+m> - |-m>)/sqrt2 for m = 1..max|zy| (acting on the zy trits only, so
    the same gate serves every zx).  Each split is a two-level Hadamard on a
    pivot (frame V with gamma = pi), controls pruned against the codes
    occupied by ``vecs`` (code-space vectors, evolved along).  Returns
    (steps on the 2n trits, evolved vecs)."""
    nq = 2 * n
    allc = list(itertools.product(range(3), repeat=nq))
    zys = sorted({int(z[1]) for z in modes if z[1] > 0})
    steps = []
    for m in zys:
        ap = tuple(grid.encode_levels(m, n))
        am = tuple(grid.encode_levels(-m, n))
        best = None
        for pl in range(n):
            if ap[pl] == am[pl]:
                continue
            lad = SP._ladder(ap, am, pl)
            ta = SP._apply_ladder(ap, lad, pl)
            tb = SP._apply_ladder(am, lad, pl)
            occ_zy = set()
            for v in vecs:
                for i in np.nonzero(np.abs(v) > _TOL)[0]:
                    occ_zy.add(allc[i][n:])
            occ_zy -= {ap, am}
            S = (ta[pl], tb[pl])
            confl = [SP._apply_ladder(c, lad, pl) for c in occ_zy]
            confl = [c for c in confl if c[pl] in S]
            ch = _min_ctrls(confl, list(ta), [q for q in range(n) if q != pl])
            if ch is None:
                continue
            key = (len(ch), len(lad), pl)
            if best is None or key < best[0]:
                best = (key, pl, lad, ch, ta, tb)
        if best is None:
            raise RuntimeError("reflection split not separable")
        _, pl, lad, ch, ta, tb = best
        # H2 on (ta, tb): |ta> -> (|ta> + |tb>)/sqrt2, |tb> -> (|ta> - |tb>)/sqrt2
        # = 1 - 2|w><w|, w = (sin(pi/8) |ta> - cos(pi/8) |tb>)  (the -1 eigenvector)
        w = np.zeros(3, dtype=complex)
        w[ta[pl]], w[tb[pl]] = math.sin(math.pi / 8), -math.cos(math.pi / 8)
        lvl = ta[pl]
        V = _frame(w, lvl, (ta[pl], tb[pl]))
        st = _Step(n + pl, [(n + q, c) for q, c in lad], [(n + q, ta[q]) for q in ch],
                   V, lvl, math.pi, "fix")
        vecs = _track(vecs, st, nq)
        steps.append(st)
    return steps, vecs


@dataclass
class WData:
    """Fixed basis change W of one register (momentum trits only).
    W|c1> = e^{i alpha[0]} chat, W|c2> = e^{i alpha[1]} shat (real frame)."""
    steps: list
    c1: tuple
    c2: tuple
    piv: int
    alpha: tuple
    n_anc: int
    info: dict = field(default_factory=dict)


def build_W(tw: Twirl, mode: str = "nt", *, reflect="auto", c1=None, c2=None) -> WData:
    """W on the 2n momentum trits of one register (see module docstring).
    reflect=True uses the zy -> -zy split (requires chat even and shat odd,
    true on the flux grids; on the 28-mode grid the mode (-z, 0) is its own
    mirror with shat != 0); False: a generic two-column elimination; 'auto':
    True when possible.  Default special codes:
    c1 = (1, 1), c2 = (1, -1) (they differ only in the zy LSB trit)."""
    modes = tw.modes
    n = grid.n_trits_needed(modes)
    dm = len(tuple(modes[0]))   # C10i: 3 on 3D grids
    nq = dm * n
    code = {tuple(z): SP.z1_code(z, n) for z in modes}
    if dm == 3:   # C10i: special codes (1, 1, 0), (1, -1, 0) (any codes do; no reflection)
        c1 = SP.z1_code((1, 1, 0), n) if c1 is None else tuple(c1)
        c2 = SP.z1_code((1, -1, 0), n) if c2 is None else tuple(c2)
        reflect = False
    c1 = code[(1, 1)] if c1 is None else tuple(c1)
    c2 = code[(1, -1)] if c2 is None else tuple(c2)
    diff = [q for q in range(nq) if c1[q] != c2[q]]
    if len(diff) != 1:
        raise ValueError("c1 and c2 must differ in exactly one trit")
    piv = diff[0]
    dim = 3 ** nq

    def vec(amps):
        v = np.zeros(dim, dtype=complex)
        for z, a in zip(modes, amps):
            v[_code_index(code[tuple(z)])] = a
        return v

    ch, sh = vec(tw.chat), vec(tw.shat)
    info = {}
    if reflect:
        mir = {tuple(z): (z[0], -z[1]) for z in modes}
        sym = all(m in mir.values() for m in mir) and \
            all(abs(tw.chat[i] - tw.chat[tw.modes.index(mir[tuple(z)])]) < 1e-12 and
                abs(tw.shat[i] + tw.shat[tw.modes.index(mir[tuple(z)])]) < 1e-12
                for i, z in enumerate(modes))
        if not sym and reflect == "auto":
            reflect = False
        elif not sym:
            raise ValueError("reflect=True needs a zy-symmetric grid (chat even, shat odd)")
    if reflect:
        r2 = math.sqrt(2)
        cp = np.array([a * (r2 if z[1] > 0 else 1.0) if z[1] >= 0 else 0.0
                       for z, a in zip(modes, tw.chat)])
        sm = np.array([r2 * tw.shat[tw.modes.index(mir[tuple(z)])] if z[1] < 0 else 0.0
                       for z in modes])
        Psteps, alpha = synth_isometry([(c1, vec(cp)), (c2, vec(sm))], nq, mode)
        # evolve the prepared columns through Y and read off the result
        Ysteps, out = _reflection_steps(modes, n, [vec(cp), vec(sm)])
        steps = Psteps + Ysteps
        info.update(n_P=len(Psteps), n_Y=len(Ysteps))
        for o, t in zip(out, (ch, sh)):
            if np.abs(o - t).max() > 1e-10:
                raise RuntimeError("reflection split does not reproduce chat/shat")
    else:
        steps, alpha = synth_isometry([(c1, ch), (c2, sh)], nq, mode)
        info.update(n_P=len(steps), n_Y=0)
    info["reflect"] = bool(reflect)
    m_max = max([len(s.ctrls) for s in steps] + [0])
    n_anc = (m_max if mode == "ft" else max(m_max - 2, 0))
    info["ctrl_hist"] = {}
    for s in steps:
        info["ctrl_hist"][len(s.ctrls)] = info["ctrl_hist"].get(len(s.ctrls), 0) + 1
    return WData(steps, c1, c2, piv, tuple(alpha), n_anc, info)


def W_circuit(Wd: WData, wires, pool_wires, k, mode: str = "nt", *,
              frames: str = "nondiag") -> Circuit:
    """W in time order on the momentum ``wires`` with clean ancillas ``pool_wires``.
    ``frames='pg'`` (L3h, opt-in) emits every frame as Clifford + diagonal
    gates (:func:`_emit_pg`); the operator of every step is unchanged."""
    C = Circuit(k)
    pool = SP._AncPool(pool_wires)
    for st in Wd.steps:
        _emit(C, st, list(wires), mode, pool, k, frames)
    return C


# ----------------------------------------------------------------------------
# circuits: one twirl point on N registers
# ----------------------------------------------------------------------------
@dataclass
class RegLayout:
    """N registers [flavor, zx trits, zy trits] followed by a clean ancilla
    pool per register (flag tree, f, and W's ancillas)."""
    N: int
    n: int
    regs: list
    anc: list
    k: int
    #: momentum components (C10i: 3 for [flavor, zx, zy, zz] registers)
    d: int = 2

    def mom(self, r: int) -> list:
        return self.regs[r][1:]

    def flag_wires(self, r: int) -> tuple:
        """(tree ancillas, f wire)."""
        a = self.anc[r]
        m = self.d * self.n
        return a[:m - 2], a[m - 2]


def make_layout(N: int, n: int, n_pool: int, d: int = 2) -> RegLayout:
    if d != 2:   # C10i
        w = 1 + d * n
        P = max(n_pool, d * n - 1)
        regs = [list(range(r * w, (r + 1) * w)) for r in range(N)]
        anc = [list(range(N * w + r * P, N * w + (r + 1) * P)) for r in range(N)]
        return RegLayout(N, n, regs, anc, N * w + N * P, d)
    w = 1 + 2 * n
    P = max(n_pool, 2 * n - 1)
    regs = [list(range(r * w, (r + 1) * w)) for r in range(N)]
    anc = [list(range(N * w + r * P, N * w + (r + 1) * P)) for r in range(N)]
    return RegLayout(N, n, regs, anc, N * w + N * P)


def _flag_circuit(Wd: WData, L: RegLayout, r: int, mode: str) -> Circuit:
    """Zero test of the non-pivot trits (tree -> flag y; only the trits in
    ``Wd.info['flag_ctrls']`` if set, C6c), then the move
    f += [y = yv] h(t), t -= h^-1(f): special codes become (t = t3, f in {1, 2})
    (f = 1 for c1, 2 for c2); every other code keeps f = 0."""
    k = L.k
    mom = L.mom(r)
    tree_anc, f = L.flag_wires(r)
    nq = L.d * L.n
    ctr = [q for q in range(nq) if q != Wd.piv]
    if Wd.info.get("flag_ctrls") is not None:
        # C6c (qnu.twirl_opt.flag_controls): only the trits that separate c1, c2
        # from the codes physical states occupy in the W frame (exact there)
        ctr = [q for q in ctr if q in Wd.info["flag_ctrls"]]
    tree, ((yw, yv),) = fl.zero_flag_tree([mom[q] for q in ctr], [Wd.c1[q] for q in ctr],
                                          tree_anc, k, n_out=1)
    t = mom[Wd.piv]
    p1, p2 = Wd.c1[Wd.piv], Wd.c2[Wd.piv]
    t3 = 3 - p1 - p2
    s = pow((p1 - t3) % 3, -1, 3)

    def g(y, tt):
        return ((1 - (y - yv) ** 2) * s * (tt - t3)) % 3

    C = Circuit(k).extend(tree)
    nat = ar.multiplexed_shift(g, [yw, t], f, k)
    cub = bc.shift2_cubic_p9(g, yw, t, f, k)
    if mode == "nt":
        from . import resources as rs
        C.extend(nat if rs.nearterm_counts(nat)["n2"] <= rs.nearterm_counts(cub)["n2"] else cub)
    else:
        C.extend(cub)
    sinv = pow(s, -1, 3)                       # t -= sinv * f
    C.gate(SUM_DAG if sinv == 1 else SUM, [f, t], label="move")
    return C


def _ug(alpha, g: int) -> np.ndarray:
    """Single-qutrit U_g on f: |0> fixed, |1>, |2> -> the group-g basis in
    code space (column phases of W removed)."""
    e1, e2 = np.exp(-1j * alpha[0]), np.exp(-1j * alpha[1])
    U = np.zeros((3, 3), dtype=complex)
    U[0, 0] = 1.0
    r = math.sqrt(0.5)
    if g == 0:
        U[1, 1], U[2, 2] = e1, e2
    elif g == 1:
        U[1, 1], U[2, 1], U[1, 2], U[2, 2] = r * e1, r * e2, r * e1, -r * e2
    else:
        U[1, 1], U[2, 1], U[1, 2], U[2, 2] = r * e1, 1j * r * e2, r * e1, -1j * r * e2
    return U


def _pair_layer(fw: Sequence[int], g: int, angle: float, k, pairs: str = "pairwise") -> Circuit:
    """exp(-i angle sum_{i<j} phi_g(f_i, f_j)) on the flag wires ``fw``
    (phi_g on levels {1, 2}, 0 if either flag is 0): one two-qutrit diagonal per
    pair (SUM walk over its lines, :func:`qnu.arith_bcrs.diagonal_2q`) and one
    merged one-body phase per wire.  Angles are dt-dependent (label rot:)."""
    if pairs != "pairwise":
        raise ValueError("only pairs='pairwise' is implemented")
    psi = np.zeros((3, 3))
    psi[1:, 1:] = -angle * PHI[g]
    one = {w: np.zeros(3) for w in fw}
    C = Circuit(k)
    for i in range(len(fw)):
        for j in range(i + 1, len(fw)):
            D = bc.diagonal_2q(psi, fw[i], fw[j], k)
            for op in D.ops:
                if op.label == "Ph_x":
                    one[fw[i]] += np.angle(np.diag(op.U))
                elif op.label == "Ph_t":
                    one[fw[j]] += np.angle(np.diag(op.U))
                else:
                    if len(op.targets) == 1:
                        op.label = "rot:pair"
                    C.ops.append(op)
    for w in fw:
        th = one[w]
        if np.max(np.abs(np.angle(np.exp(1j * (th - th[0]))))) > 1e-13 or abs(th[0]) > 1e-13:
            C.gate(qs.phase(th), [w], label="rot:onebody")
    return C


def _T_layer(tw: Twirl, L: RegLayout, sign: int = -1, outer: bool = False) -> Circuit:
    """T_1^{sign} on every register: single-trit phases 2 pi a_c 3^j b / L
    (balanced digit b; fixed angles).  Product twirl (C6d): the inner
    generator (a, L_in), or with ``outer`` the outer one (a_out, L_outer)."""
    C = Circuit(L.k)
    n = L.n
    a, mod = (tw.a_out, tw.L_outer) if outer else (tw.a, tw.L_inner)
    for r in range(L.N):
        mom = L.mom(r)
        for c in range(L.d):
            for j in range(n):
                th = sign * 2 * np.pi * int(a[c]) * 3 ** j / mod
                ph = np.array([0.0, th, -th])
                if np.max(np.abs(np.angle(np.exp(1j * ph)))) < 1e-13:
                    continue
                C.gate(qs.phase(ph), [mom[c * n + j]], label="fix:T")
    return C


def T_layer_outer(tw: Twirl, L: RegLayout, sign: int = -1) -> Circuit:
    """C6d: the outer generator T_out^{sign} of a product twirl on every
    register (inserted after every L_in-th point, :func:`outer_after`)."""
    if tw.a_out is None:
        raise ValueError("cyclic twirl: no outer generator")
    return _T_layer(tw, L, sign, outer=True)


def outer_after(tw: Twirl, m: int) -> bool:
    """True if the outer generator follows point m (0-based, step order) of a
    product twirl: then point m + 1 is the character (0, (m + 1) / L_in)."""
    return tw.a_out is not None and (m + 1) % tw.L_inner == 0


def point_pieces(tw: Twirl, params: HM.Params, dt: float, N: int, mode: str = "nt", *,
                 Wd: WData | None = None, pairs: str = "pairwise", layout=None,
                 frames: str = "nondiag") -> tuple:
    """The pieces of one twirl point in time order:
    W^dag, flags, [D_1, U_2^dag, D_2, U_3^dag U_2, D_3, U_3], flags^dag, W, T_1^dag.
    ``frames='pg'`` (L3h, opt-in): the fixed frames of W and the U pieces are
    emitted as Clifford + diagonal words (:mod:`qnu.phasegrad`); same operators.
    Returns (list of (name, Circuit), layout, WData)."""
    if tw.dE_tol is not None:
        raise NotImplementedError("circuits implement treatment (A) only (T_1 for B0 needs "
                                  "an extra energy diagonal per register)")
    n = grid.n_trits_needed(tw.modes)
    dm = len(tuple(tw.modes[0]))   # C10i
    Wd = build_W(tw, mode) if Wd is None else Wd
    if layout is not None:
        L = layout
    elif dm == 2:
        L = make_layout(N, n, max(Wd.n_anc, 2 * n - 1))
    else:
        L = make_layout(N, n, max(Wd.n_anc, dm * n - 1), d=dm)
    k = L.k
    nq = dm * n
    Wloc = W_circuit(Wd, list(range(nq)), list(range(nq, nq + Wd.n_anc)), nq + Wd.n_anc, mode,
                     frames=frames)
    Wr = [SP.remap(Wloc, {**{q: L.mom(r)[q] for q in range(nq)},
                          **{nq + i: L.anc[r][i] for i in range(Wd.n_anc)}}, k)
          for r in range(N)]
    pieces = []
    C = Circuit(k)
    for r in range(N):
        C.extend(Wr[r].inverse())
    pieces.append(("W^dag", C))
    F = [_flag_circuit(Wd, L, r, mode) for r in range(N)]
    C = Circuit(k)
    for r in range(N):
        C.extend(F[r])
    pieces.append(("flags", C))
    fw = [L.flag_wires(r)[1] for r in range(N)]
    ang = dt * 2.0 * params.mu * tw.weight
    U2, U3 = _ug(Wd.alpha, 1), _ug(Wd.alpha, 2)
    pieces.append(("D1", _pair_layer(fw, 0, ang, k, pairs)))
    for name, U in (("U2^dag", U2.conj().T), ("D2", None), ("U3^dag U2", U3.conj().T @ U2),
                    ("D3", None), ("U3", U3)):
        if U is None:
            pieces.append((name, _pair_layer(fw, 1 if name == "D2" else 2, ang, k, pairs)))
            continue
        C = Circuit(k)
        if frames == "pg":
            from . import phasegrad as PGm
            word = PGm.df_gate(U)
            for w in fw:
                PGm.word_emit(C, word, w, "fix:pgU")
        else:
            for w in fw:
                C.gate(U, [w], label="fix:U")
        pieces.append((name, C))
    C = Circuit(k)
    for r in reversed(range(N)):
        C.extend(F[r].inverse())
    pieces.append(("flags^dag", C))
    C = Circuit(k)
    for r in range(N):
        C.extend(Wr[r])
    pieces.append(("W", C))
    pieces.append(("T^dag", _T_layer(tw, L, -1)))
    return pieces, L, Wd


def point_circuit(tw: Twirl, params: HM.Params, dt: float, N: int, mode: str = "nt",
                  **kw) -> tuple:
    """One twirl point (real frame): T_1^dag W X W^dag on N registers, with
    X = exp of the three groups of point k = 0.  Returns (Circuit, layout, WData)."""
    pieces, L, Wd = point_pieces(tw, params, dt, N, mode, **kw)
    C = Circuit(L.k)
    for _, P in pieces:
        C.extend(P)
    return C, L, Wd


def _complete(B: np.ndarray) -> np.ndarray:
    """Unitary M x M whose first two columns are B (orthonormal)."""
    M = B.shape[0]
    Q, r = np.linalg.qr(np.concatenate([B, np.eye(M)], axis=1))
    Q = Q[:, :M] * (np.diag(r)[:M] / np.abs(np.diag(r)[:M]))
    Q[:, :2] = B
    return Q


def _axis_apply(T, U1, N):
    for ax in range(N):
        X = np.moveaxis(T, ax, 0)
        sh = X.shape
        T = np.moveaxis((U1 @ X.reshape(sh[0], -1)).reshape(sh), 0, ax)
    return T


def point_target_apply(tw: Twirl, params: HM.Params, dt: float, N: int, psi: np.ndarray, *,
                       k: int = 0, frame: str = "real", with_T: bool = True) -> np.ndarray:
    """Exact target of one point on product-space states ((3M)^N, batch):
    T_1^dag G_3 G_2 G_1 with G_g = exp(-i dt 2 mu weight sum_{i<j} O_{k,g})
    built from :meth:`Twirl.columns` (frame 'real' for the circuits)."""
    M = tw.M
    n_sp = 3 * M
    psi = np.asarray(psi, dtype=complex)
    batch = psi.shape[1:]
    T = psi.reshape((n_sp,) * N + batch)
    lab = np.full(n_sp, 2)
    mm = np.arange(n_sp) % M
    lab[mm < 2] = mm[mm < 2]
    ang = dt * 2.0 * params.mu * tw.weight
    for g in range(N_GROUPS):
        R = np.kron(np.eye(3), _complete(tw.columns(k, g, frame)))
        ph = np.zeros((3, 3))
        ph[:2, :2] = PHI[g]
        Phi = ph[lab][:, lab]
        E = np.zeros((n_sp,) * N)
        for i in range(N):
            for j in range(i + 1, N):
                shp = [1] * N
                shp[i], shp[j] = n_sp, n_sp
                E = E + Phi.reshape(shp)
        T = _axis_apply(T, R.conj().T, N)
        T = T * np.exp(-1j * ang * E).reshape(E.shape + (1,) * len(batch))
        T = _axis_apply(T, R, N)
    if with_T:
        d = np.tile(np.exp(-2j * np.pi * tw.ell / tw.L_inner), 3)
        T = _axis_apply(T, np.diag(d), N)
    return T.reshape(psi.shape)


def phys_rows_N(tw: Twirl, L: RegLayout, inputs) -> np.ndarray:
    """Register rows for product basis inputs; ``inputs``: (n_in, N) array of
    single-particle indices s = alpha M + m."""
    M = tw.M
    codes = [SP.z1_code(z, L.n) for z in tw.modes]
    inputs = np.asarray(inputs, dtype=np.int64).reshape(-1, L.N)
    rows = np.zeros((len(inputs), L.k), dtype=np.int8)
    for r in range(L.N):
        a, m = inputs[:, r] // M, inputs[:, r] % M
        rows[:, L.regs[r][0]] = a
        rows[:, L.mom(r)] = np.array(codes)[m]
    return rows


def decode_rows(tw: Twirl, L: RegLayout, rows: np.ndarray) -> tuple:
    """(product-space index or -1 if unphysical / dirty ancilla) per row."""
    M = tw.M
    lut = {SP.z1_code(z, L.n): i for i, z in enumerate(tw.modes)}
    n_sp = 3 * M
    idx = np.zeros(len(rows), dtype=np.int64)
    ok = np.ones(len(rows), dtype=bool)
    allanc = [w for a in L.anc for w in a]
    if allanc:
        ok &= ~np.any(rows[:, allanc], axis=1)
    for r in range(L.N):
        mcode = rows[:, L.mom(r)]
        m = np.array([lut.get(tuple(int(x) for x in c), -1) for c in mcode])
        ok &= m >= 0
        idx = idx * n_sp + rows[:, L.regs[r][0]].astype(np.int64) * M + np.maximum(m, 0)
    return np.where(ok, idx, -1)


def verify_circuit(C: Circuit, tw: Twirl, L: RegLayout, inputs, target_fn, *,
                   chunk: int = 64) -> dict:
    """Run product basis inputs through C (sparse simulator) and compare with
    ``target_fn(psi (dim, batch)) -> (dim, batch)`` exactly (global phase
    included).  Leak = norm^2 on unphysical codes or dirty ancillas."""
    inputs = np.asarray(inputs, dtype=np.int64).reshape(-1, L.N)
    n_sp = 3 * tw.M
    dim = n_sp ** L.N
    err = leak = 0.0
    for i0 in range(0, len(inputs), chunk):
        inp = inputs[i0:i0 + chunk]
        rows0 = phys_rows_N(tw, L, inp)
        rows, amps, tags = SP.sim_sparse(C, rows0, np.ones(len(inp)), np.arange(len(inp)))
        idx = decode_rows(tw, L, rows)
        bad = idx < 0
        lk = np.zeros(len(inp))
        np.add.at(lk, tags[bad], np.abs(amps[bad]) ** 2)
        leak = max(leak, float(lk.max()))
        got = np.zeros((dim, len(inp)), dtype=complex)
        np.add.at(got, (idx[~bad], tags[~bad]), amps[~bad])
        e = np.zeros((dim, len(inp)), dtype=complex)
        flat = np.zeros(len(inp), dtype=np.int64)
        for r in range(L.N):
            flat = flat * n_sp + inp[:, r]
        e[flat, np.arange(len(inp))] = 1.0
        ref = target_fn(e)
        err = max(err, float(np.abs(got - ref).max()))
    return {"max_err": err, "max_leak": leak, "n_inputs": len(inputs)}


def verify_point(tw: Twirl, params: HM.Params, dt: float, N: int, mode: str = "nt", *,
                 inputs=None, n_inputs: int | None = None, seed: int = 0,
                 all_inputs: bool = False, **kw) -> dict:
    """Build one point (:func:`point_circuit`) and check it against
    :func:`point_target_apply` on product basis inputs: every physical one
    (``all_inputs``, (3M)^N), or every momentum combination with random
    flavors (default; ``n_inputs`` subsamples it)."""
    C, L, Wd = point_circuit(tw, params, dt, N, mode, **kw)
    M = tw.M
    rng = np.random.default_rng(seed)
    if inputs is None and all_inputs:
        inputs = np.array(list(itertools.product(range(3 * M), repeat=N)))
    if inputs is None:
        ms = np.array(list(itertools.product(range(M), repeat=N)))
        if n_inputs is not None and n_inputs < len(ms):
            ms = ms[np.sort(rng.choice(len(ms), n_inputs, replace=False))]
        inputs = rng.integers(0, 3, size=ms.shape) * M + ms
    out = verify_circuit(C, tw, L, inputs,
                         lambda e: point_target_apply(tw, params, dt, N, e))
    out["k"] = L.k
    return out


def simulate_states(C: Circuit, tw: Twirl, L: RegLayout, states: np.ndarray, *,
                    tol: float = 1e-14) -> tuple:
    """Run product-space states ((3M)^N, n_states; any superposition) through C
    with the sparse simulator.  Returns (outputs (dim, n_states), leak norm^2
    per state)."""
    states = np.asarray(states, dtype=complex)
    if states.ndim == 1:
        states = states[:, None]
    n_sp = 3 * tw.M
    dim = n_sp ** L.N
    rows_l, amps_l, tags_l = [], [], []
    for j in range(states.shape[1]):
        nz = np.nonzero(np.abs(states[:, j]) > tol)[0]
        sidx = np.array(np.unravel_index(nz, (n_sp,) * L.N)).T
        rows_l.append(phys_rows_N(tw, L, sidx))
        amps_l.append(states[nz, j])
        tags_l.append(np.full(len(nz), j))
    rows, amps, tags = SP.sim_sparse(C, np.concatenate(rows_l), np.concatenate(amps_l),
                                     np.concatenate(tags_l))
    idx = decode_rows(tw, L, rows)
    bad = idx < 0
    leak = np.zeros(states.shape[1])
    np.add.at(leak, tags[bad], np.abs(amps[bad]) ** 2)
    out = np.zeros((dim, states.shape[1]), dtype=complex)
    np.add.at(out, (idx[~bad], tags[~bad]), amps[~bad])
    return out, leak


def Dh_layer(tw: Twirl, L: RegLayout, sign: int = 1) -> Circuit:
    """D_h^{sign} = diag(e^{i sign phi_p/2}) on every momentum register (phase 0
    on unphysical codes; :func:`qnu.stateprep.diagonal_walk`).  Applied once at
    the start and once at the end of a whole evolution, not per step."""
    nq = L.d * L.n
    phi = np.zeros((3,) * nq)
    for z, h in zip(tw.modes, tw.half):
        phi[SP.z1_code(z, L.n)] = sign * h
    C = Circuit(L.k)
    for r in range(L.N):
        D = SP.diagonal_walk(phi, L.mom(r), L.k, label="fix:Dh")
        C.extend(D)
    return C


def collective_step_circuit(tw: Twirl, params: HM.Params, dt: float, N: int,
                            mode: str = "nt", *, kinetic: bool = True, mass_basis: bool = False,
                            frame: str = "phys", Wd: WData | None = None) -> tuple:
    """One first-order collective step in the order of
    :func:`qnu.evolution.trotter_evolve_collective`: kinetic (``kinetic.kinetic_step``,
    design 'walk', on every register; ``mass_basis`` keeps only its diagonal D,
    valid because the collective interaction acts as the identity on flavor, so
    the whole run may stay in the mass basis), then the 3L groups as L copies
    of the point circuit.  frame 'phys' wraps the groups in D_h^dag ... D_h
    (needed to compare with H; in a real run these are applied once per
    evolution); 'real' omits them.  Returns (Circuit, layout, WData)."""
    from . import kinetic as KN
    P, L, Wd = point_circuit(tw, params, dt, N, mode, Wd=Wd)
    C = Circuit(L.k)
    if kinetic:
        for r in range(N):
            C.extend(KN.kinetic_step(tw.modes, params, dt, L.n, design="walk",
                                     wires=L.regs[r], k=L.k, mass_basis=mass_basis))
    if frame == "phys":
        C.extend(Dh_layer(tw, L, -1))
    Tout = T_layer_outer(tw, L, -1) if tw.a_out is not None else None
    for m in range(tw.L):
        C.extend(P)
        if outer_after(tw, m):
            C.extend(Tout)
    if frame == "phys":
        C.extend(Dh_layer(tw, L, +1))
    return C, L, Wd


# ----------------------------------------------------------------------------
# cost census
# ----------------------------------------------------------------------------
def _nonexact(U) -> bool:
    from . import resources as rs
    return rs.classify_1q(U)["kind"] in ("approx", "other")


def merge_1q(C: Circuit) -> Circuit:
    """Exact peephole for the FT census: multiply consecutive uncontrolled
    single-qutrit gates on the same wire (nothing in between touches it) when
    BOTH need synthesis (not Clifford, T or zeta9-class), so exact gates are
    never absorbed into synthesized ones.  The merged gate is labelled 'rot:'
    if any factor was, else 'fix:'.  SUM counts are unchanged."""
    ops = []
    last = {}                                   # wire -> index of pending non-exact 1q op
    for op in C.ops:
        if op.kind != "gate":
            raise ValueError("permutation ops not supported")
        w = tuple(op.controls) + tuple(op.targets)
        if len(w) == 1 and not op.controls:
            ne = _nonexact(op.U)
            i = last.get(w[0])
            if ne and i is not None:
                prev = ops[i]
                lab = "rot:merged" if (prev.label.startswith("rot") or op.label.startswith("rot")) \
                    else "fix:merged"
                ops[i] = qs.Op("gate", U=op.U @ prev.U, targets=prev.targets, label=lab)
                if not _nonexact(ops[i].U):
                    last.pop(w[0], None)
                continue
            ops.append(op)
            if ne:
                last[w[0]] = len(ops) - 1
            else:
                last.pop(w[0], None)
            continue
        for q in w:
            last.pop(q, None)
        ops.append(op)
    from . import resources as rs
    out = [o for o in ops if not (len(o.targets) == 1 and not o.controls
                                  and rs.is_identity_1q(o.U, atol=1e-13))]
    return Circuit(C.k, out)


def _ctrl_positions(U: np.ndarray, n: int) -> tuple:
    """Positions i (0..n-1) of the n target wires on which U is block diagonal
    (|l><l| on wire i commutes with U for every l)."""
    T = U.reshape((3,) * (2 * n))
    out = []
    for i in range(n):
        X = np.moveaxis(T, (i, n + i), (0, 1)).reshape(3, 3, -1)
        off = X[~np.eye(3, dtype=bool)]
        if np.all(np.abs(off) < 1e-13):
            out.append(i)
    return tuple(out)


def sink_diagonals(C: Circuit, *, absorb_exact: bool = True) -> Circuit:
    """Exact peephole for the FT census (L3h): carry every single-qutrit
    diagonal rotation (a non-exact diagonal) forward in time and multiply it
    into the next diagonal on its wire.  A pending diagonal on wire q passes
    * any gate on which q is block diagonal (q a control, e.g. the control of
      a SUM ladder or of C'(X); any diagonal gate);
    * a single-qutrit monomial gate (permutation times phases), permuted;
    and is emitted just before the first gate that does not commute with it
    (or at the end).  Exact diagonals (Clifford, T, zeta9 class) that meet a
    pending rotation are absorbed into it if ``absorb_exact`` (they cost
    nothing extra there); otherwise they are kept.  A pending rotation that
    meets a non-exact non-diagonal gate is multiplied into it.  Labels: 'rot:'
    if any merged factor was dt-dependent.  SUM gates are untouched."""
    pend: dict = {}
    ops: list = []
    cache: dict = {}

    def flush(q):
        th, rot = pend.pop(q)
        U = np.diag(np.exp(1j * th))
        if np.allclose(U, np.eye(3), atol=1e-13):
            return
        ops.append(qs.Op("gate", U=U, targets=(q,), label="rot:sunk" if rot else "fix:sunk"))

    for op in C.ops:
        if op.kind != "gate":
            raise ValueError("permutation ops not supported")
        if len(op.targets) == 1 and not op.controls:
            q = op.targets[0]
            U = op.U
            rot = op.label.startswith("rot")
            if np.all(np.abs(U - np.diag(np.diag(U))) < 1e-14):
                th = np.angle(np.diag(U))
                if q in pend and (absorb_exact or _nonexact(U)):
                    pend[q][0] = pend[q][0] + th
                    pend[q][1] |= rot
                elif q not in pend and _nonexact(U):
                    pend[q] = [th, rot]
                else:
                    ops.append(op)
                continue
            if q in pend:
                nz = np.abs(U) > 1e-12
                if np.all(nz.sum(axis=0) == 1) and np.all(nz.sum(axis=1) == 1):
                    r = np.argmax(nz, axis=0)              # column x -> row r[x]
                    th = np.empty(3)
                    th[r] = pend[q][0]
                    pend[q][0] = th
                    ops.append(op)
                    continue
                if _nonexact(U):
                    th, r0 = pend.pop(q)
                    ops.append(qs.Op("gate", U=U @ np.diag(np.exp(1j * th)), targets=(q,),
                                     label=op.label if (r0 is False or rot) else "rot:sunk"))
                    continue
                flush(q)
            ops.append(op)
            continue
        if any(q in pend for q in op.targets):
            key = id(op.U)
            if key not in cache:
                cache[key] = _ctrl_positions(op.U, len(op.targets))
            safe = {op.targets[i] for i in cache[key]}
            for q in op.targets:
                if q in pend and q not in safe:
                    flush(q)
        ops.append(op)
    for q in sorted(pend):
        flush(q)
    return Circuit(C.k, ops)


def census(C: Circuit) -> dict:
    """Near-term (SUM count, two-qutrit depth) and fault-tolerant census by
    single-qutrit gate type, as analysis/c5/recount_by_type.py: T (T-count 1),
    zeta9 (exact Clifford+T with <= 2 ancillas), single (non-exact diagonal
    with one free relative phase), general (two free phases), nondiag
    (non-Clifford non-diagonal).  rot / fix split the non-Clifford+T gates
    into dt-dependent (label 'rot:') and fixed ones."""
    from . import resources as rs
    nt = rs.nearterm_counts(C)
    ft = rs.ft_counts(C)
    c = dict(sum=nt["n2"], depth2=nt["depth2"], native=nt["native"], T=0, t_depth=ft["t_depth"],
             zeta9=0, single=0, general=0, nondiag=0, rot=0, fix=0, n1=nt["n1"])
    for op in C.ops:
        if op.U is None or op.U.shape != (3, 3) or op.controls:
            continue
        r = rs.classify_1q(op.U)
        kind = r["kind"]
        if kind == "clifford":
            continue
        if kind == "T":
            c["T"] += 1
            continue
        if kind == "zeta9":
            c["zeta9"] += 1
        elif kind == "approx":
            d = np.diag(op.U)
            eq = any(abs(d[i] - d[j]) < 1e-9 for i, j in ((0, 1), (0, 2), (1, 2)))
            c["single" if eq else "general"] += 1
        else:
            c["nondiag"] += 1
        c["rot" if op.label.startswith("rot") else "fix"] += 1
    c["units_i"] = c["zeta9"] + c["single"] + c["general"] + c["nondiag"]
    c["units_ii"] = c["single"] + 2 * c["general"] + 2 * c["nondiag"]
    return c


def count_point(tw: Twirl, params: HM.Params, dt: float, N: int, mode: str = "nt", *,
                merge: bool = True, with_step: bool = True, **kw) -> dict:
    """Census of one twirl point (total and per piece, as built) and of one
    step: L copies of the point concatenated, then :func:`merge_1q` (if
    ``merge``; adjacent single-qutrit gates fuse, also across points), so
    'step' is measured on the actual step circuit and 'per_point' = step / L.
    Kinetic and the once-per-evolution D_h layers are excluded."""
    pieces, L, Wd = point_pieces(tw, params, dt, N, mode, **kw)
    C = Circuit(L.k)
    per = {}
    for name, P in pieces:
        C.extend(P)
        per[name] = census(P)
    step, pp = None, None
    if with_step:
        S = Circuit(L.k)
        Tout = T_layer_outer(tw, L, -1) if tw.a_out is not None else None
        for m in range(tw.L):
            S.extend(C)
            if outer_after(tw, m):
                S.extend(Tout)
        step = census(merge_1q(S) if merge else S)
        pp = {key: v / tw.L for key, v in step.items() if isinstance(v, (int, float))
              and not isinstance(v, bool)}
    return {"point": census(C), "pieces": per, "step": step, "per_point": pp, "L": tw.L,
            "N": N, "mode": mode, "merge": merge, "qutrits": L.k,
            "ancillas": L.k - N * (1 + L.d * L.n), "W_steps": len(Wd.steps),
            "W_info": Wd.info}
