"""C5: Z-controlled state preparation W (notes task C5, eq:pair-evolution).

W maps the reference |Z, r> of the relative register to |Z, fhat_Z> for every
non-null block.  Only this column matters: for ANY unitary W that preserves Z
and returns its ancillas to |0>,

    W [1 + sum_Z |Z,r><Z,r| (x) (U_F(phi_Z) - 1)] W^dag = 1 + sum_Z P_Z (x) (U_F - 1),
    P_Z = W|Z,r><Z,r|W^dag = |Z,fhat_Z><Z,fhat_Z|,

provided the middle factor is the identity on every physical state with a
null Z (phi = 0 there).  Hence (i) the global phase of W|Z,r> is free (it
cancels in P_Z), (ii) W may do anything to other inputs (no "identity on
the complement" is needed), (iii) null and unphysical Z values are
don't-cares.  These freedoms are what the designs below exploit.

Building blocks (C5.0 - C5.5)
-----------------------------
* :func:`prep_1q`: |0> -> (a, b, c) exactly (global phase included) with
  R^{(01)}, R^{(12)} (:func:`qnu.qutrit_sim.givens`) and one phase.
* :func:`uc_rotation`: sum_c |c><c| (x) R^{(jk)}(theta_c, phi_c) on any number
  of control qutrits.  R(theta, 0) = V diag(e^{-i theta/2}, e^{i theta/2}, 1) V^dag
  with V the (fixed) eigenbasis of sigma_x^{jk}; phi_c enters as a diagonal
  conjugation.  Each diagonal on (controls, target) has zero mean over the
  target, so only lines with the target as pivot appear: a closed SUM walk
  through 3^c points, i.e. 3^c SUM for fixed phi (the qutrit analogue of the
  2^c CNOTs of a uniformly controlled qubit rotation), 3 x 3^c in general.
* :func:`prep_2q` (Mottonen tree for two qutrits) and :func:`prep_2q_mux`
  (the same multiplexed on one more qutrit).

Full W (C5a, C5b)
-----------------
* Design (i), :func:`build_W_mux`: Mottonen tree on the 2n z1 trits, every
  rotation uniformly controlled on all Z trits and the trits above it, then
  one diagonal phase on (Z, z1).  Don't-cares (unphysical / null Z, zero
  marginals, the free phase per Z) are used to choose a SPARSE Fourier
  support (:func:`fit_sparse_fourier`); each line costs one SUM-walk step and
  one arbitrary phase gate.
* Design (ii), :func:`build_W_givens`: per block, a value flag on a pruned
  subset of the Z trits (square-sum tree, :func:`qnu.flavor.zero_flag_tree`),
  then a chain of two-level steps between register codes.  Each step is a
  Clifford SUM ladder that aligns the two codes on all but one pivot trit, a
  single-qutrit operation on the pivot controlled on the flag and on the few
  z1 trits needed to separate the two codes from everything else currently
  occupied (control pruning in the sense of arXiv:2503.08866), and the inverse
  ladder.  Steps: one Clifford transfer r -> u_1, u - 1 data-dependent splits
  among unordered-pair representatives, and u FIXED antisymmetrising splits
  u -> (u - E u)/sqrt2 (E: z1 -> Z - z1; fhat(E u) = -fhat(u) exactly), so the
  antisymmetry needs no adder.  Each split is a phase reflection
  U = V diag(e^{i gamma}, 1, 1) V^dag (V a two-level rotation on the pivot),
  which maps the current amplitude onto the exact target; only the one-level
  phase is controlled.
  ``mode='nt'``: the controlled phase/shift by direct diagonal synthesis
  (<= 2 controls) or a flag tree to two flags; ``mode='ft'``: a flag tree to
  one flag y, then h = (y - v)^2 + (t - l)^2 (0 iff y = v and t = l, two exact
  C'(X)) and the phase on h: 12 T per extra control + 12 T per split,
  one arbitrary angle (plus V, V^dag).  Transfers are exact C_v(X) (3 T).
  ``flags='shared'`` (one pruned Z flag per Z) or ``'joint'`` (every step
  prunes over Z and z1 trits together, no shared flag).

Labels: gates whose matrix depends on the data carry the prefix ``rot:``,
data-independent non-Clifford gates ``fix:`` (see :func:`cost_summary`).
"""
from __future__ import annotations

import functools
import itertools
import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from . import grid
from . import qutrit_sim as qs
from . import weights as Wt
from . import arith as ar
from . import arith_bcrs as bc
from . import resources as rs
from . import flavor as fl
from .qutrit_sim import Circuit, SUM, SUM_DAG, X_PLUS, X_MINUS

__all__ = [
    "prep_1q_angles", "prep_1q", "rotation_eig", "uc_rotation", "uc_rotation_target",
    "prep_2q", "prep_2q_mux", "diagonal_walk", "tsp_walk", "fit_sparse_fourier",
    "PrepTerm", "z1_code", "Z_code", "prep_terms", "unphysical_codes", "Layout",
    "build_W_mux", "build_W_givens", "check_W", "cost_summary", "remap",
    "phase_reflection", "WInfo", "sim_sparse",
]

TOL = 1e-12


# ----------------------------------------------------------------------------
# C5.0 single-qutrit preparation
# ----------------------------------------------------------------------------
def prep_1q_angles(v) -> tuple:
    """(theta01, theta12, phases) with
    diag(e^{i phases}) R^{(12)}(theta12, pi/2) R^{(01)}(theta01, pi/2) |0> = v / |v|
    exactly (the two rotations are real; the phase gate carries arg v, global
    phase included)."""
    v = np.asarray(v, dtype=complex)
    v = v / np.linalg.norm(v)
    t1, t2 = _split_angles(np.abs(v) ** 2)
    return t1, t2, np.angle(v)


def prep_1q(v, target: int = 0, k: int | None = None) -> Circuit:
    """C5.0: |0> -> v on ``target``: R^{(01)}, R^{(12)} (real), then one phase."""
    t1, t2, ph = prep_1q_angles(v)
    C = Circuit(k)
    C.gate(qs.givens(0, 1, t1, math.pi / 2), [target], label="rot:R01")
    C.gate(qs.givens(1, 2, t2, math.pi / 2), [target], label="rot:R12")
    C.gate(qs.phase(ph), [target], label="rot:Ph")
    return C


# ----------------------------------------------------------------------------
# diagonal synthesis with a short walk (generalises flavor.diagonal_nq)
# ----------------------------------------------------------------------------
def _hamming(p, q) -> int:
    return sum(1 for a, b in zip(p, q) if a != b)


def tsp_walk(points: Sequence[tuple], m: int, max_states: int = 200_000) -> list:
    """Closed walk on the torus Z_3^m from 0 through all ``points``, one
    coordinate +-1 per step (= one SUM/SUM^dag into the pivot).  Hop cost =
    Hamming distance.  Exact BFS (:func:`qnu.arith.shift_walk`) when its state
    space 3^m 2^(#points) is at most ``max_states``, otherwise nearest
    neighbour + 2-opt (a heuristic: SUM counts are upper bounds).  Memoized on
    the point set (a fresh list per call)."""
    pts = tuple(sorted(set(tuple(int(x) for x in p) for p in points)))
    return list(_tsp_walk_cached(pts, int(m), int(max_states)))


@functools.lru_cache(maxsize=4096)
def _tsp_walk_cached(pts: tuple, m: int, max_states: int) -> tuple:
    return tuple(_tsp_walk(list(pts), m, max_states))


def _tsp_walk(pts: list, m: int, max_states: int) -> list:
    zero = (0,) * m
    if 3 ** m * 2 ** len(pts) <= max_states:
        return ar.shift_walk(pts, m, max_bfs=len(pts))
    rest = [p for p in pts if p != zero]
    tour = [zero]
    left = set(rest)
    cur = zero
    while left:
        nxt = min(left, key=lambda q: (_hamming(cur, q), q))
        tour.append(nxt)
        left.remove(nxt)
        cur = nxt
    tour.append(zero)
    # 2-opt on the closed tour (endpoints fixed at 0)
    improved = True
    n = len(tour)
    while improved:
        improved = False
        for i in range(1, n - 2):
            for j in range(i + 1, n - 1):
                d0 = _hamming(tour[i - 1], tour[i]) + _hamming(tour[j], tour[j + 1])
                d1 = _hamming(tour[i - 1], tour[j]) + _hamming(tour[i], tour[j + 1])
                if d1 < d0:
                    tour[i:j + 1] = tour[i:j + 1][::-1]
                    improved = True
    # expand hops into unit steps
    path = [tour[0]]
    for q in tour[1:]:
        p = list(path[-1])
        for j in range(m):
            if p[j] != q[j]:
                p[j] = q[j]
                path.append(tuple(p))
    return path


def diagonal_walk(phi: np.ndarray, wires: Sequence[int], k: int | None = None,
                  tol: float = 1e-9, label: str = "Ph") -> Circuit:
    """exp(i phi[x]) on ``wires`` (first wire = first index), global phase
    included.  Same Fourier-line construction as :func:`qnu.flavor.diagonal_nq`,
    but the SUM walk per pivot is a short tour through the needed lines only
    (:func:`tsp_walk`) instead of the full Gray cycle when there are many lines.
    Phase gates carry ``label``."""
    wires = tuple(int(w) for w in wires)
    n = len(wires)
    phi = np.asarray(phi, dtype=float).reshape((3,) * n)
    ph = np.fft.fftn(phi) / 3 ** n
    scale = max(1.0, float(np.max(np.abs(phi))))
    w3 = np.exp(2j * np.pi / 3)
    s = np.arange(3)
    lines: dict = {}
    nz = np.argwhere(np.abs(ph) > tol * scale)
    for kv in map(tuple, nz):
        if not any(kv):
            continue
        l, p = fl._norm_line(kv)
        lines.setdefault(p, {})[l] = None
    C = Circuit(k)
    c0 = float(np.real(ph[(0,) * n]))
    if abs(c0) > tol * scale:
        C.gate(qs.phase([c0] * 3), [wires[0]], label="global")
    for p in sorted(lines):
        th = {}
        for l in lines[p]:
            v = np.zeros(3)
            for mult in (1, 2):
                kk = tuple((mult * li) % 3 for li in l)
                v = v + np.real(ph[kk] * w3 ** (mult * s))
            if np.max(np.abs(v - v[0])) > tol * scale or abs(v[0]) > tol * scale:
                th[l[:p]] = v
        if not th:
            continue
        if p == 0:
            C.gate(qs.phase(th[()]), [wires[0]], label=label)
            continue
        path = tsp_walk(list(th), p)
        done = set()
        for i, q in enumerate(path):
            if i > 0:
                prv = path[i - 1]
                j = next(jj for jj in range(p) if prv[jj] != q[jj])
                g = SUM if (q[j] - prv[j]) % 3 == 1 else SUM_DAG
                C.gate(g, [wires[j], wires[p]], label="SUM" if g is SUM else "SUM^dag")
            if q in th and q not in done:
                C.gate(qs.phase(th[q]), [wires[p]], label=label)
                done.add(q)
    return C


# ----------------------------------------------------------------------------
# C5.2 / C5.3 uniformly controlled two-level rotation
# ----------------------------------------------------------------------------
def rotation_eig(j: int, k: int) -> np.ndarray:
    """V with R^{(jk)}(theta, 0) = V diag(e^{-i theta/2}, e^{i theta/2}, 1) V^dag:
    columns (|j>+|k>)/sqrt2, (|j>-|k>)/sqrt2, |third>  (sigma_x^{jk} eigenbasis)."""
    third = 3 - j - k
    V = np.zeros((3, 3), dtype=complex)
    r = math.sqrt(0.5)
    V[j, 0], V[k, 0] = r, r
    V[j, 1], V[k, 1] = r, -r
    V[third, 2] = 1.0
    return V


def _phase_k_zero_mean(phis, kk: int) -> np.ndarray:
    """phi_c ([t = k] - 1/3) on (controls..., t): the diagonal part of
    D(phi) = diag(e^{i phi} on level k); its t-average cancels between D and D^dag."""
    phis = np.asarray(phis, dtype=float)
    g = -np.ones(3) / 3.0
    g[kk] += 1.0
    return phis[..., None] * g


def uc_rotation(j: int, kk: int, thetas, controls: Sequence[int], target: int,
                k: int | None = None, phis=None, *, label: str = "rot:Ph") -> Circuit:
    """C5.2/C5.3: sum_c |c><c| (x) R^{(jk)}(thetas[c], phis[c]) with
    R = :func:`qnu.qutrit_sim.givens`.  ``thetas`` (and ``phis``) have shape
    (3,)*len(controls) (first control = first index).

    R(theta, phi) = D(phi) R(theta, 0) D(phi)^dag with D = e^{i phi} on level k,
    R(theta, 0) = V diag(e^{-i theta/2}, e^{i theta/2}, 1) V^dag."""
    controls = [int(c) for c in controls]
    nc = len(controls)
    th = np.asarray(thetas, dtype=float).reshape((3,) * nc)
    V = rotation_eig(j, kk)
    wires = controls + [int(target)]
    g = np.array([-0.5, 0.5, 0.0])
    C = Circuit(k)
    varphi = phis is not None and np.ptp(np.asarray(phis, dtype=float)) > TOL
    if phis is not None and not varphi:
        ph0 = float(np.asarray(phis, dtype=float).ravel()[0])
    if varphi:
        C.extend(diagonal_walk(-_phase_k_zero_mean(phis, kk), wires, k, label=label))
    elif phis is not None and abs(ph0) > TOL:
        C.gate(qs.phase([-ph0 * (l == kk) for l in range(3)]), [target], label="rot:D")
    C.gate(V.conj().T, [target], label="fix:V^dag")
    C.extend(diagonal_walk(th[..., None] * g, wires, k, label=label))
    C.gate(V, [target], label="fix:V")
    if varphi:
        C.extend(diagonal_walk(_phase_k_zero_mean(phis, kk), wires, k, label=label))
    elif phis is not None and abs(ph0) > TOL:
        C.gate(qs.phase([ph0 * (l == kk) for l in range(3)]), [target], label="rot:D")
    return C


def uc_rotation_target(j: int, kk: int, thetas, nc: int, phis=None) -> np.ndarray:
    """Dense block-diagonal target on [controls..., target]."""
    th = np.asarray(thetas, dtype=float).reshape(-1)
    ph = np.zeros_like(th) if phis is None else np.asarray(phis, dtype=float).reshape(-1)
    from scipy.linalg import block_diag
    return block_diag(*[qs.givens(j, kk, a, b) for a, b in zip(th, ph)])


# ----------------------------------------------------------------------------
# C5.4 / C5.5 two-qutrit Mottonen preparation (and multiplexed)
# ----------------------------------------------------------------------------
def _split_angles(p3) -> tuple:
    """Real (theta01, theta12) with R12(theta12) R01(theta01)|0> = sqrt(p3)
    (R = givens(.., phi = pi/2), real)."""
    p3 = np.clip(np.asarray(p3, dtype=float), 0, None)
    s = p3.sum()
    if s <= TOL:
        return 0.0, 0.0
    p3 = p3 / s
    t1 = 2.0 * math.acos(min(1.0, math.sqrt(p3[0])))
    t2 = 2.0 * math.atan2(math.sqrt(p3[2]), math.sqrt(p3[1])) if p3[1] + p3[2] > TOL else 0.0
    return t1, t2


def prep_2q(v9, q0: int = 0, q1: int = 1, k: int | None = None) -> Circuit:
    """C5.4: |00> -> v9 on (q0, q1) (q0 most significant), up to nothing: exact
    incl. global phase.  Magnitudes: R01, R12 on q0, then the uniformly
    controlled R01, R12 on q1 (C5.2), then one diagonal on (q0, q1)."""
    return prep_2q_mux([v9], [], q0, q1, k)


def prep_2q_mux(vecs, zc: Sequence[int], q0: int, q1: int, k: int | None = None) -> Circuit:
    """C5.5: sum_z |z><z| (x) P_z with P_z|00> = vecs[z] on (q0, q1), z the
    levels of the multiplexing qutrits ``zc`` (len(vecs) = 3**len(zc); a missing
    vector is a don't-care and is set to |00>)."""
    zc = [int(c) for c in zc]
    L = len(zc)
    nz = 3 ** L
    vv = [np.asarray(v, dtype=complex).reshape(3, 3) / np.linalg.norm(v) for v in vecs]
    vv += [np.eye(3)[0][:, None] * np.eye(3)[0][None, :]] * (nz - len(vv))
    sh = (3,) * L
    th01_0, th12_0 = np.zeros(sh), np.zeros(sh)
    th01_1, th12_1 = np.zeros(sh + (3,)), np.zeros(sh + (3,))
    phase = np.zeros(sh + (3, 3))
    for zi, z in enumerate(itertools.product(range(3), repeat=L)):
        A = vv[zi]
        P = np.abs(A) ** 2
        th01_0[z], th12_0[z] = _split_angles(P.sum(axis=1))
        for a in range(3):
            th01_1[z + (a,)], th12_1[z + (a,)] = _split_angles(P[a])
        phase[z] = np.angle(A)
    pi2 = math.pi / 2
    C = Circuit(k)
    C.extend(uc_rotation(0, 1, th01_0, zc, q0, k, phis=np.full(sh, pi2)))
    C.extend(uc_rotation(1, 2, th12_0, zc, q0, k, phis=np.full(sh, pi2)))
    C.extend(uc_rotation(0, 1, th01_1, zc + [q0], q1, k, phis=np.full(sh + (3,), pi2)))
    C.extend(uc_rotation(1, 2, th12_1, zc + [q0], q1, k, phis=np.full(sh + (3,), pi2)))
    C.extend(diagonal_walk(phase, zc + [q0, q1], k, label="rot:Ph"))
    return C


# ----------------------------------------------------------------------------
# sparse Fourier interpolation with don't-cares
# ----------------------------------------------------------------------------
def _canon_pairs(m: int, max_weight: int | None = None):
    """Nonzero k in Z_3^m up to sign (first nonzero coordinate = 1), ordered by
    Hamming weight, then lexicographically."""
    mw = m if max_weight is None else max_weight
    for w in range(1, mw + 1):
        for pos in itertools.combinations(range(m), w):
            for vals in itertools.product((1, 2), repeat=w):
                if vals[0] != 1:
                    continue
                kv = [0] * m
                for p_, v_ in zip(pos, vals):
                    kv[p_] = v_
                yield tuple(kv)


def fit_sparse_fourier(points, values, m: int, *, groups=None, tol: float = 1e-9,
                       max_weight: int | None = None):
    """A real function theta on Z_3^m with theta(points[i]) = values[i]
    (+ alpha_{groups[i]}, alpha free, if ``groups`` is given) and a small
    Fourier support: characters are added greedily in order of Hamming weight
    while they raise the rank on the points.  Returns (theta, support) with
    theta of shape (3,)*m and support the list of k (both signs, and 0 if used)."""
    P = np.asarray(points, dtype=np.int64).reshape(-1, m)
    y = np.asarray(values, dtype=float)
    N = len(P)
    cols, keys = [], []
    # orthonormal basis Q = Qbuf[:, :nQ], grown by doubling (no O(N r) copy per column)
    Qbuf = np.zeros((N, min(N, 16)))
    nQ = 0
    if groups is not None:
        g = np.asarray(groups)
        for gv in np.unique(g):
            cols.append((g == gv).astype(float))
            keys.append(("g", gv))
    # orthonormalise group columns
    def add(col):
        nonlocal Qbuf, nQ
        Q = Qbuf[:, :nQ]
        r = col - Q @ (Q.T @ col)
        r = r - Q @ (Q.T @ r)
        nr = np.linalg.norm(r)
        if nr > tol * max(1.0, np.linalg.norm(col)):
            if nQ == Qbuf.shape[1]:
                nb = np.zeros((N, min(N, max(1, 2 * Qbuf.shape[1]))))
                nb[:, :nQ] = Qbuf[:, :nQ]
                Qbuf = nb
            Qbuf[:, nQ] = r / nr
            nQ += 1
            return True
        return False
    for c in cols:
        add(c)
    sel = []
    if nQ < N and add(np.ones(N)):
        sel.append((0,) * m)
    for kv in _canon_pairs(m, max_weight):
        if nQ >= N:
            break
        ph = 2 * np.pi * ((P @ np.array(kv)) % 3) / 3.0
        a1 = add(np.cos(ph))
        a2 = add(np.sin(ph))
        if a1 or a2:
            sel.append(kv)
    if nQ < N:
        raise RuntimeError("Fourier fit did not reach full rank")
    # solve on the selected columns
    A = [c for c in cols]
    for kv in sel:
        if not any(kv):
            A.append(np.ones(N))
        else:
            ph = 2 * np.pi * ((P @ np.array(kv)) % 3) / 3.0
            A += [np.cos(ph), np.sin(ph)]
    A = np.array(A).T
    x, *_ = np.linalg.lstsq(A, y, rcond=None)
    if np.max(np.abs(A @ x - y)) > 1e-8 * max(1.0, np.max(np.abs(y))):
        raise RuntimeError("Fourier fit is not exact")
    xs = x[len(cols):]
    grid_pts = np.array(list(itertools.product(range(3), repeat=m)), dtype=np.int64)
    theta = np.zeros(len(grid_pts))
    i = 0
    support = []
    for kv in sel:
        if not any(kv):
            theta += xs[i]
            i += 1
            support.append(kv)
        else:
            ph = 2 * np.pi * ((grid_pts @ np.array(kv)) % 3) / 3.0
            theta += xs[i] * np.cos(ph) + xs[i + 1] * np.sin(ph)
            i += 2
            support += [kv, tuple((-v) % 3 for v in kv)]
    return theta.reshape((3,) * m), support


# ----------------------------------------------------------------------------
# block data
# ----------------------------------------------------------------------------
N_Z_TRITS = 3


def z1_code(z, n: int) -> tuple:
    """Levels on the 2n z1 trits (zx LSB->MSB, then zy; C10i: a 3-component z
    gives 3n trits, then zz)."""
    return tuple(l for c in z for l in grid.encode_levels(int(c), n))


def Z_code(Z, nZ: int = N_Z_TRITS) -> tuple:
    """Balanced encoding of Z on 2 * nZ trits (Zx LSB->MSB, then Zy; C10i: 3 * nZ
    for a 3-component Z, then Zz)."""
    return tuple(l for c in Z for l in grid.encode_levels(int(c), nZ))


def unphysical_codes(modes, n: int) -> list:
    """All 2n-trit (d n for d-component modes, C10i) z1 codes that encode no
    grid mode, all-zero first, then by Hamming weight and lexicographic order
    (candidate references)."""
    phys = {z1_code(z, n) for z in modes}
    d = len(tuple(next(iter(modes))))
    out = [c for c in itertools.product(range(3), repeat=d * n) if c not in phys]
    return sorted(out, key=lambda c: (sum(1 for x in c if x), c))


@dataclass
class PrepTerm:
    """One rank-one term: W must map |Z, ref> to sum_i amps[i] |Z, codes[i]>."""
    Z: tuple
    key: tuple
    ref: tuple
    codes: list
    amps: np.ndarray
    partner: list          # index of the exchange partner (z1 -> Z - z1)
    lam: float
    zcode: tuple = ()


def prep_terms(modes, dE_tol=None, *, n: int | None = None, zcode=None,
               eq_tol: float = Wt.EQ_TOL) -> list:
    """Non-null terms of the pair interaction as :class:`PrepTerm` (zero
    amplitudes dropped).  dE_tol=None: one term per Z, reference z1 = 0
    (treatment A).  dE_tol given: one term per non-null (Z, class); the j-th
    non-null class of a Z uses the j-th code of :func:`unphysical_codes` as its
    reference (all-zero for j = 0), so one W serves every class.
    ``zcode(Z)`` gives the Z-register levels (default: balanced, 3 trits per
    component)."""
    n = grid.n_trits_needed(modes) if n is None else n
    zcode = Z_code if zcode is None else zcode
    refs = unphysical_codes(modes, n)
    out = []
    for b in Wt.z_blocks(modes):
        if b.null:
            continue
        classes = [list(range(b.size))] if dE_tol is None else \
            Wt.energy_classes(b.energies, dE_tol, eq_tol)
        j = 0
        for ci, c in enumerate(classes):
            lam, fh = (b.lam, b.fhat) if dE_tol is None else Wt.class_vectors(b, c)
            if lam <= 0:
                continue
            keep = [i for i, a in zip(c, fh) if abs(a) > 1e-12]
            amp = {i: a for i, a in zip(c, fh)}
            codes = [z1_code(b.pairs[i][0], n) for i in keep]
            idx = {b.pairs[i]: t for t, i in enumerate(keep)}
            partner = [idx[(b.pairs[i][1], b.pairs[i][0])] for i in keep]
            out.append(PrepTerm(Z=b.Z, key=b.Z if dE_tol is None else (b.Z, ci),
                                ref=refs[j], codes=codes,
                                amps=np.array([amp[i] for i in keep]), partner=partner,
                                lam=float(lam), zcode=tuple(zcode(b.Z))))
            j += 1
    return out


@dataclass
class Layout:
    """Wires of W: z1 (2n trits), Z (2 * nZ trits) and a pool of clean ancillas."""
    z1: list
    Z: list
    anc: list
    k: int

    @classmethod
    def standalone(cls, n: int, nZ: int = N_Z_TRITS, n_anc: int = 12, d: int = 2) -> "Layout":
        """``d`` (C10i): momentum components (3: z1 on 3n, Z on 3 nZ trits)."""
        z1 = list(range(d * n))
        Z = list(range(d * n, d * n + d * nZ))
        anc = list(range(d * n + d * nZ, d * n + d * nZ + n_anc))
        return cls(z1, Z, anc, d * n + d * nZ + n_anc)


@dataclass
class WInfo:
    design: str
    n_steps: int = 0
    n_transfer: int = 0
    n_data: int = 0
    n_fixed: int = 0
    max_anc: int = 0
    ctrl_hist: dict = field(default_factory=dict)
    zflag_sizes: list = field(default_factory=list)
    lines: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------
# design (i): multiplexed Mottonen tree with sparse don't-care fits
# ----------------------------------------------------------------------------
def build_W_mux(terms: Sequence[PrepTerm], layout: Layout, order: Sequence[int] | None = None,
                *, max_weight: int | None = None) -> tuple:
    """Design (i).  Requires every reference to be all-zero (treatment A).
    ``order``: the z1 trits (indices into layout.z1) in tree order (default:
    the order with the fewest specified points).  Returns (Circuit, WInfo)."""
    nz1 = len(layout.z1)
    if any(any(t.ref) for t in terms):
        raise ValueError("design (i) needs the all-zero reference for every term")
    if order is None:
        order = best_tree_order(terms, nz1)
    order = list(order)
    Zw = list(layout.Z)
    nZ = len(Zw)
    info = WInfo("mux")
    C = Circuit(layout.k)
    pi2 = math.pi / 2
    for lev in range(nz1):
        tw = layout.z1[order[lev]]
        pre = [layout.z1[o] for o in order[:lev]]
        m = nZ + lev
        pts01, v01, pts12, v12 = [], [], [], []
        for t in terms:
            P = np.abs(t.amps) ** 2
            groups: dict = {}
            for c, p in zip(t.codes, P):
                key = tuple(c[o] for o in order[:lev])
                groups.setdefault(key, np.zeros(3))[c[order[lev]]] += p
            for key, p3 in groups.items():
                if p3.sum() <= TOL:
                    continue
                t1, t2 = _split_angles(p3)
                pts01.append(t.zcode + key)
                v01.append(t1)
                if (p3[1] + p3[2]) / p3.sum() > TOL:
                    pts12.append(t.zcode + key)
                    v12.append(t2)
        for (j, kk), pts, vals in (((0, 1), pts01, v01), ((1, 2), pts12, v12)):
            if not pts:
                continue
            th, sup = fit_sparse_fourier(pts, vals, m, max_weight=max_weight)
            info.lines.append((f"L{lev}R{j}{kk}", len(pts), len(sup)))
            V = rotation_eig(j, kk)
            D = np.diag(np.exp(1j * np.array([pi2 * (l == kk) for l in range(3)])))
            # R(theta, pi/2) = D R(theta, 0) D^dag; D is diagonal on the target only
            Vt = D @ V
            g = np.array([-0.5, 0.5, 0.0])
            C.gate(Vt.conj().T, [tw], label="fix:V^dag")
            C.extend(diagonal_walk(th[..., None] * g, Zw + pre + [tw], layout.k,
                                   label="rot:Ph"))
            C.gate(Vt, [tw], label="fix:V")
    # phases on (Z, z1), one free offset per term
    pts, vals, grp = [], [], []
    for gi, t in enumerate(terms):
        for c, a in zip(t.codes, t.amps):
            pts.append(t.zcode + tuple(c))
            vals.append(float(np.angle(a)))
            grp.append(gi)
    th, sup = fit_sparse_fourier(pts, vals, nZ + nz1, groups=grp, max_weight=max_weight)
    info.lines.append(("phase", len(pts), len(sup)))
    C.extend(diagonal_walk(th, Zw + list(layout.z1), layout.k, label="rot:Ph"))
    info.extra["order"] = order
    return C, info


def tree_points(terms, nz1: int, order) -> int:
    """Number of specified (Z, prefix) points over all levels and both
    rotations of design (i), plus the phase points."""
    tot = 0
    for lev in range(nz1):
        for t in terms:
            P = np.abs(t.amps) ** 2
            groups: dict = {}
            for c, p in zip(t.codes, P):
                key = tuple(c[o] for o in order[:lev])
                groups.setdefault(key, np.zeros(3))[c[order[lev]]] += p
            for p3 in groups.values():
                if p3.sum() > TOL:
                    tot += 1
                    if (p3[1] + p3[2]) / p3.sum() > TOL:
                        tot += 1
    return tot + sum(len(t.codes) for t in terms)


def best_tree_order(terms, nz1: int) -> list:
    return list(min(itertools.permutations(range(nz1)),
                    key=lambda o: (tree_points(terms, nz1, o), o)))


# ----------------------------------------------------------------------------
# design (ii): flags + pruned two-level steps
# ----------------------------------------------------------------------------
def phase_reflection(a_vec: np.ndarray, w_vec: np.ndarray) -> tuple:
    """For unit vectors a, w in C^2 (a != w): (v, gamma) with
    (1 + (e^{i gamma} - 1)|v><v|) a = w  (a generalised Householder map)."""
    d = w_vec - a_vec
    nd = np.linalg.norm(d)
    if nd <= 1e-14:
        return None, 0.0
    v = d / nd
    c = np.vdot(w_vec, a_vec)
    e = -(1 - np.conj(c)) / (1 - c)
    return v, float(np.angle(e))


def _two_level_unitary(lvl_a: int, lvl_b: int, v2: np.ndarray) -> np.ndarray:
    """Single-qutrit V with V|lvl_a> = v2[0]|lvl_a> + v2[1]|lvl_b>, unitary on
    span{a, b}, identity on the third level."""
    V = np.eye(3, dtype=complex)
    x, y = v2
    V[lvl_a, lvl_a], V[lvl_b, lvl_a] = x, y
    V[lvl_a, lvl_b], V[lvl_b, lvl_b] = -np.conj(y), np.conj(x)
    return V


def _sq_into(C: Circuit, src: int, v: int, anc: int, k, sign: int = 1) -> None:
    """anc += sign * (x_src - v)^2 (one exact C'(X): 3 SUM, 3 T)."""
    if v % 3:
        C.gate(fl._xpow(-v), [src], label=f"X^{-v}")
    C.extend(bc.cprime_x_p9(src, anc, k, inverse=(sign < 0)))
    if v % 3:
        C.gate(fl._xpow(v), [src], label=f"X^{v}")


class _AncPool:
    def __init__(self, wires):
        self.free = list(wires)
        self.used_max = 0
        self.n0 = len(self.free)

    def take(self, m: int) -> list:
        if m > len(self.free):
            raise ValueError("ancilla pool exhausted")
        out, self.free = self.free[:m], self.free[m:]
        self.used_max = max(self.used_max, self.n0 - len(self.free))
        return out

    def give(self, ws) -> None:
        self.free = list(ws) + self.free


def _labelled(D: Circuit, label: str) -> Circuit:
    """Relabel the single-qutrit gates of a diagonal synthesis (they carry the angle)."""
    for op in D.ops:
        if op.kind == "gate" and len(op.targets) == 1 and not op.controls:
            op.label = label + "/" + op.label
    return D


def _ctrl_phase(C, ctrls, t, lvl, gamma, mode, pool, k, label):
    """exp(i gamma [controls match][t == lvl])."""
    m = len(ctrls)
    cw = [w for w, _ in ctrls]
    cv = [v for _, v in ctrls]
    if m == 0:
        C.gate(qs.phase([gamma * (l == lvl) for l in range(3)]), [t], label=label)
        return
    if mode == "nt":
        if m <= 2:
            phi = np.zeros((3,) * (m + 1))
            phi[tuple(cv) + (lvl,)] = gamma
            C.extend(_labelled(fl.diagonal_nq(phi, cw + [t], k), label))
            return
        anc = pool.take(m - 2)
        tree, flags = fl.zero_flag_tree(cw, cv, anc, k, n_out=2)
        C.extend(tree)
        phi = np.zeros((3,) * 3)
        phi[tuple(v for _, v in flags) + (lvl,)] = gamma
        C.extend(_labelled(fl.diagonal_nq(phi, [w for w, _ in flags] + [t], k), label))
        C.extend(tree.inverse())
        pool.give(anc)
        return
    # ft
    anc = pool.take(max(m - 1, 0) + 1)
    tree, ((yw, yv),) = fl.zero_flag_tree(cw, cv, anc[:max(m - 1, 0)], k, n_out=1) \
        if m > 1 else (Circuit(k), [(cw[0], cv[0])])
    h = anc[-1]
    hc = Circuit(k)
    _sq_into(hc, yw, yv, h, k)
    _sq_into(hc, t, lvl, h, k)
    C.extend(tree)
    C.extend(hc)
    C.gate(qs.phase([gamma, 0.0, 0.0]), [h], label=label)
    C.extend(hc.inverse())
    C.extend(tree.inverse())
    pool.give(anc)


def _ctrl_shift(C, ctrls, t, power, mode, pool, k):
    """X^power on t iff all controls match (power in {1, 2})."""
    m = len(ctrls)
    cw = [w for w, _ in ctrls]
    cv = [v for _, v in ctrls]
    pw = 1 if power % 3 == 1 else -1
    if m == 0:
        C.gate(fl._xpow(power), [t], label="X")
        return
    if mode == "nt":
        if m == 1:
            C.extend(bc.cx_native(cw[0], t, k, value=cv[0], power=pw))
            return
        if m == 2:
            C.extend(ar.cc_x(power % 3, cw, cv, t, k))
            return
        anc = pool.take(m - 2)
        tree, flags = fl.zero_flag_tree(cw, cv, anc, k, n_out=2)
        C.extend(tree)
        C.extend(ar.cc_x(power % 3, [w for w, _ in flags], [v for _, v in flags], t, k))
        C.extend(tree.inverse())
        pool.give(anc)
        return
    anc = pool.take(max(m - 1, 0))
    tree, ((yw, yv),) = fl.zero_flag_tree(cw, cv, anc, k, n_out=1) \
        if m > 1 else (Circuit(k), [(cw[0], cv[0])])
    C.extend(tree)
    C.extend(bc.cx_p9(yw, t, k, value=yv, power=pw))
    C.extend(tree.inverse())
    pool.give(anc)


def _ladder(a, b, p):
    """[(q, c)] with q += c * x_p making a and b agree on every q != p."""
    out = []
    for q in range(len(a)):
        if q == p or a[q] == b[q]:
            continue
        c = ((b[q] - a[q]) * pow(int((a[p] - b[p]) % 3), -1, 3)) % 3
        out.append((q, c))
    return out


def _apply_ladder(code, lad, p):
    c = list(code)
    for q, cq in lad:
        c[q] = (c[q] + cq * c[p]) % 3
    return tuple(c)


def _ctrl_cost(m: int, mode: str, kind: str) -> int:
    if m == 0:
        return 0
    if mode == "nt":
        if kind == "shift":
            return {0: 0, 1: 3, 2: 9}.get(m, 12 * (m - 2) + 9)
        return {0: 0, 1: 3, 2: 12}.get(m, 12 * (m - 2) + 12)
    base = 3 if kind == "shift" else 12
    return 12 * max(m - 1, 0) + base


def _prune(active, a, b, p, lad, support, cand_wires, pattern, zw_of, levels=None):
    """Greedy control pruning: choose wires (subset of ``cand_wires``) whose
    pattern values separate the active (Z, a) from every other occupied
    (track, Z, code) entry with pivot level in {a_p, b_p} after the ladder.
    ``support``: list of (track, zcode, code); pattern: dict wire -> value;
    zw_of(entry, wire) gives the entry's level on a wire."""
    levels = (a[p], b[p]) if levels is None else tuple(levels)
    confl = []
    for ent in support:
        tr, zc, code = ent
        if tr == active and code == a:
            continue
        tc = _apply_ladder(code, lad, p)
        if tc[p] not in levels:
            continue
        confl.append((zc, tc))
    chosen = []
    while confl:
        best, bestn = None, -1
        for w in cand_wires:
            if w in chosen:
                continue
            nk = sum(1 for e in confl if zw_of(e, w) != pattern[w])
            if nk > bestn:
                best, bestn = w, nk
        if best is None or bestn == 0:
            raise RuntimeError("pruning failed: entries not separable")
        chosen.append(best)
        confl = [e for e in confl if zw_of(e, best) == pattern[best]]
    return chosen


def _plan_term(t: PrepTerm) -> list:
    """Steps (kind, src_idx or None for ref, dst_idx, target amplitudes).
    Prim tree over unordered pairs with Hamming-distance edges; returns
    [('transfer', None, u1), ('data', a, b), ..., ('fixed', u, partner(u)), ...]."""
    s = len(t.codes)
    pairs = []
    seen = set()
    for i in range(s):
        j = t.partner[i]
        key = (min(i, j), max(i, j))
        if key not in seen:
            seen.add(key)
            pairs.append(key)
    # first representative: closest to the reference
    best = min(((_hamming(t.ref, t.codes[i]), i, pi) for pi, pr in enumerate(pairs) for i in pr))
    _, u1, p1 = best
    reps = {p1: u1}
    parent = {u1: None}
    order = [u1]
    left = set(range(len(pairs))) - {p1}
    while left:
        cand = []
        for pi in left:
            for i in pairs[pi]:
                for r in order:
                    cand.append((_hamming(t.codes[r], t.codes[i]), r, i, pi))
        d, r, i, pi = min(cand)
        reps[pi] = i
        parent[i] = r
        order.append(i)
        left.remove(pi)
    steps = [("transfer", None, u1)]
    for i in order[1:]:
        steps.append(("data", parent[i], i))
    for pi in range(len(pairs)):
        u = reps[pi]
        steps.append(("fixed", u, t.partner[u]))
    return steps, parent, order


def _subtree_mass(order, parent, g2):
    mass = {i: g2[i] for i in order}
    for i in reversed(order):
        if parent[i] is not None:
            mass[parent[i]] += mass[i]
    return mass


def build_W_givens(terms: Sequence[PrepTerm], layout: Layout, *, mode: str = "nt",
                   flags: str = "shared", all_zcodes=None) -> tuple:
    """Design (ii).  ``all_zcodes``: Z codes of every non-null term (default:
    from ``terms``) -- the shared Z flag separates its Z from these.
    Returns (Circuit, WInfo)."""
    if mode not in ("nt", "ft") or flags not in ("shared", "joint"):
        raise ValueError("mode in {nt, ft}, flags in {shared, joint}")
    k = layout.k
    z1w, Zw = list(layout.z1), list(layout.Z)
    nz1 = len(z1w)
    pool = _AncPool(layout.anc)
    info = WInfo(f"givens-{mode}-{flags}")
    C = Circuit(k)
    # tracks: one per term, current amplitudes {code: amp}
    tracks = {ti: {t.ref: 1.0 + 0j} for ti, t in enumerate(terms)}
    zcs = sorted({t.zcode for t in terms}) if all_zcodes is None else sorted(set(all_zcodes))
    byZ: dict = {}
    for ti, t in enumerate(terms):
        byZ.setdefault(t.zcode, []).append(ti)

    def support_entries(only_z=None):
        out = []
        for ti, amps in tracks.items():
            zc = terms[ti].zcode
            if only_z is not None and zc != only_z:
                continue
            for code, a in amps.items():
                if abs(a) > 1e-13:
                    out.append((ti, zc, code))
        return out

    def zw_of(ent, w):
        zc, tc = ent
        if w in Zw:
            return zc[Zw.index(w)]
        return tc[z1w.index(w)]

    info.extra["segments"] = []
    for zc, tis in byZ.items():
        i0 = len(C.ops)
        # ---- shared Z flag ----------------------------------------------
        if flags == "shared":
            others = [o for o in zcs if o != zc]
            S = _min_separating(zc, others)
            info.zflag_sizes.append(len(S))
            if len(S) == 1:
                ftree, fanc = Circuit(k), []
                fflag = (Zw[S[0]], zc[S[0]])
            elif len(S) == 0:
                raise RuntimeError("only one Z: flag not needed (not supported)")
            else:
                fanc = pool.take(len(S) - 1)
                ftree, ((fw, fv),) = fl.zero_flag_tree([Zw[s] for s in S], [zc[s] for s in S],
                                                       fanc, k, n_out=1)
                fflag = (fw, fv)
            C.extend(ftree)
        i1 = len(C.ops)
        for ti in tis:
            t = terms[ti]
            steps, parent, order = _plan_term(t)
            g = np.sqrt(2.0) * t.amps
            mass = _subtree_mass(order, parent, np.abs(g) ** 2)
            rem = dict(mass)      # remaining mass held at each placed rep
            for kind, src, dst in steps:
                a = t.ref if src is None else t.codes[src]
                b = t.codes[dst]
                amps = tracks[ti]
                # targets
                if kind == "transfer":
                    wa, wb = 0.0, 1.0
                elif kind == "data":
                    rem[src] -= mass[dst]
                    wa = math.sqrt(max(rem[src], 0.0)) * np.exp(1j * np.angle(g[src]))
                    wb = math.sqrt(mass[dst]) * np.exp(1j * np.angle(g[dst]))
                else:
                    cur = amps[a]
                    wa, wb = cur / math.sqrt(2), -cur / math.sqrt(2)
                # choose pivot + controls (transfers: X-shift moves all three
                # pivot levels; fall back to a two-level swap if not separable)
                best = None
                for p in range(nz1):
                    if a[p] == b[p]:
                        continue
                    lad = _ladder(a, b, p)
                    ta = _apply_ladder(a, lad, p)
                    pattern = {z1w[q]: ta[q] for q in range(nz1) if q != p}
                    if flags == "shared":
                        sup = support_entries(only_z=zc)
                        cand = [z1w[q] for q in range(nz1) if q != p]
                    else:
                        sup = support_entries()
                        cand = Zw + [z1w[q] for q in range(nz1) if q != p]
                        pattern.update({Zw[i]: zc[i] for i in range(len(Zw))})
                    for how in (("shift", "swap") if kind == "transfer" else ("phase",)):
                        try:
                            ch = _prune(ti, a, b, p, lad, sup, cand, pattern,
                                        lambda e, w: zw_of(e, w),
                                        levels=(0, 1, 2) if how == "shift" else None)
                        except RuntimeError:
                            continue
                        ctrls = [(w, pattern[w]) for w in ch]
                        if flags == "shared":
                            ctrls = [fflag] + ctrls
                        kd = "shift" if how == "shift" else "phase"
                        cost = _ctrl_cost(len(ctrls), mode, kd) + (2 * len(lad) if mode == "nt" else 0)
                        key = (cost, len(ctrls), len(lad), p, how)
                        if best is None or key < best[0]:
                            best = (key, p, lad, ctrls)
                if best is None:
                    raise RuntimeError("no pivot separates the step")
                how = best[0][-1]
                _, p, lad, ctrls = best
                info.ctrl_hist[len(ctrls)] = info.ctrl_hist.get(len(ctrls), 0) + 1
                tw = z1w[p]
                # ladder
                lad_c = Circuit(k)
                for q, cq in lad:
                    lad_c.gate(SUM if cq == 1 else SUM_DAG, [tw, z1w[q]],
                               label="SUM" if cq == 1 else "SUM^dag")
                C.extend(lad_c)
                ap, bp = a[p], b[p]
                if kind == "transfer" and how == "shift":
                    _ctrl_shift(C, ctrls, tw, (bp - ap) % 3, mode, pool, k)
                    amps.pop(a)
                    amps[b] = 1.0 + 0j
                    info.n_transfer += 1
                else:
                    cur = amps[a]
                    av = np.array([1.0, 0.0], dtype=complex)
                    wv = np.array([wa, wb], dtype=complex) / cur
                    v, gam = phase_reflection(av, wv)
                    V = _two_level_unitary(ap, bp, v)
                    lab = "rot" if kind == "data" else "fix"
                    C.gate(V.conj().T, [tw], label=f"{lab}:V^dag")
                    _ctrl_phase(C, ctrls, tw, ap, gam, mode, pool, k, f"{lab}:gamma")
                    C.gate(V, [tw], label=f"{lab}:V")
                    U = np.eye(3, dtype=complex) + (np.exp(1j * gam) - 1) * np.outer(
                        V[:, ap], V[:, ap].conj())
                    na = U[ap, ap] * cur
                    nb = U[bp, ap] * cur
                    amps[a], amps[b] = na, nb
                    if abs(na) < 1e-13:
                        amps.pop(a)
                    if kind == "data":
                        info.n_data += 1
                    elif kind == "transfer":
                        info.n_transfer += 1
                        info.extra["n_swap_transfer"] = info.extra.get("n_swap_transfer", 0) + 1
                    else:
                        info.n_fixed += 1
                C.extend(lad_c.inverse())
                info.n_steps += 1
        i2 = len(C.ops)
        if flags == "shared":
            C.extend(ftree.inverse())
            pool.give(fanc)
        info.extra["segments"].append(dict(zcode=zc, terms=list(tis), ops=(i0, i1, i2, len(C.ops)),
                                           flag=fflag if flags == "shared" else None))
    info.max_anc = pool.used_max
    return C, info


def _min_separating(zc, others) -> list:
    """Smallest set S of Z-trit positions such that every code in ``others``
    differs from ``zc`` on S (exhaustive by size, lexicographic)."""
    m = len(zc)
    for r in range(0, m + 1):
        for S in itertools.combinations(range(m), r):
            if all(any(o[s] != zc[s] for s in S) for o in others):
                return list(S)
    raise RuntimeError("duplicate Z code")


# ----------------------------------------------------------------------------
# verification and counting
# ----------------------------------------------------------------------------
def _op_table(op):
    """(targets, controls, values, U, perm, coef): perm/coef set iff U is monomial."""
    U = op.U
    nzm = np.abs(U) > 1e-14
    if np.all(nzm.sum(axis=0) == 1):
        perm = np.argmax(nzm, axis=0)
        coef = U[perm, np.arange(U.shape[1])]
        return perm, coef
    return None, None


def sim_sparse(C: Circuit, rows, amps, tags=None, tol: float = 1e-13):
    """Exact sparse simulation of C on a batch of (possibly superposed) basis
    states.  rows: (N, k) levels; amps: (N,); tags: (N,) ints that label
    independent input states (amplitudes with different tags never merge).
    Monomial gates (permutations x phases, e.g. SUM, X, diagonals) are applied
    without branching.  Returns (rows, amps, tags)."""
    rows = np.array(rows, dtype=np.int8)
    if rows.ndim == 1:
        rows = rows[None, :]
    amps = np.array(amps, dtype=complex).reshape(-1)
    tags = np.zeros(len(rows), dtype=np.int64) if tags is None else np.array(tags, dtype=np.int64)
    k = rows.shape[1]
    pw = 3 ** np.arange(k - 1, -1, -1, dtype=np.int64)
    ntag = int(tags.max()) + 1 if len(tags) else 1
    for op in C.ops:
        if op.kind != "gate":
            raise ValueError("permutation ops not supported")
        t = list(op.targets)
        m = len(t)
        if op.controls:
            on = np.all(rows[:, list(op.controls)] == np.array(op.control_values, dtype=np.int8),
                        axis=1)
            if not on.any():
                continue
        else:
            on = None
        col = np.zeros(len(rows), dtype=np.int64)
        for q in t:
            col = 3 * col + rows[:, q]
        perm, coef = _op_table(op)
        if perm is not None:
            if on is None:
                out = perm[col]
                amps = amps * coef[col]
                for j, q in enumerate(t):
                    rows[:, q] = (out // 3 ** (m - 1 - j)) % 3
            else:
                out = perm[col[on]]
                amps[on] = amps[on] * coef[col[on]]
                sub = rows[on]
                for j, q in enumerate(t):
                    sub[:, q] = (out // 3 ** (m - 1 - j)) % 3
                rows[on] = sub
            continue
        if on is None:
            on = np.ones(len(rows), dtype=bool)
        keep_r, keep_a, keep_t = rows[~on], amps[~on], tags[~on]
        r, a_, tg, cl = rows[on], amps[on], tags[on], col[on]
        new_r, new_a, new_t = [keep_r], [keep_a], [keep_t]
        for o in range(3 ** m):
            cf = op.U[o, cl]
            nz = np.abs(cf) > tol
            if not nz.any():
                continue
            rr = r[nz].copy()
            for j, q in enumerate(t):
                rr[:, q] = (o // 3 ** (m - 1 - j)) % 3
            new_r.append(rr)
            new_a.append(cf[nz] * a_[nz])
            new_t.append(tg[nz])
        rows = np.concatenate(new_r)
        amps = np.concatenate(new_a)
        tags = np.concatenate(new_t)
        key = (rows.astype(np.int64) @ pw) * ntag + tags
        uk, first, inv = np.unique(key, return_index=True, return_inverse=True)
        acc = np.zeros(len(uk), dtype=complex)
        np.add.at(acc, inv, amps)
        rows, tags = rows[first], tags[first]
        nz = np.abs(acc) > tol
        rows, amps, tags = rows[nz], acc[nz], tags[nz]
    return rows, amps, tags


def check_W(C: Circuit, terms: Sequence[PrepTerm], layout: Layout, tol: float = 1e-10) -> dict:
    """Sparse check: for every term, W|Z, ref, anc = 0> = e^{i a} |Z, fhat>
    (ancillas clean, Z untouched).  Returns max error, max leakage (norm off
    the target support or with an ancilla != 0) and the phases a.  All terms
    are simulated in one batch (tagged)."""
    k = layout.k
    rows0 = np.zeros((len(terms), k), dtype=np.int8)
    for i, t in enumerate(terms):
        rows0[i, layout.z1] = t.ref
        rows0[i, layout.Z] = t.zcode
    rows, amps, tags = sim_sparse(C, rows0, np.ones(len(terms)), np.arange(len(terms)))
    other = [w for w in range(k) if w not in layout.z1 and w not in layout.Z]
    errs, leaks, phases = [], [], []
    for i, t in enumerate(terms):
        sel = tags == i
        r, a = rows[sel], amps[sel]
        tgt = {tuple(c): x for c, x in zip(t.codes, t.amps)}
        got = {}
        leak = 0.0
        for rr, aa in zip(r, a):
            code = tuple(int(x) for x in rr[layout.z1])
            ok = tuple(int(x) for x in rr[layout.Z]) == tuple(t.zcode) and \
                not np.any(rr[other]) and code in tgt
            if ok:
                got[code] = aa
            else:
                leak += abs(aa) ** 2
        ov = sum(np.conj(tgt[c]) * got.get(c, 0) for c in tgt)
        ph = np.angle(ov)
        errs.append(max(abs(got.get(c, 0) - np.exp(1j * ph) * tgt[c]) for c in tgt))
        leaks.append(leak)
        phases.append(ph)
    return {"max_err": float(max(errs)), "max_leak": float(max(leaks)),
            "phases": np.array(phases), "ok": max(errs) < tol and max(leaks) < tol}


def cost_summary(C: Circuit, *, peephole: bool = False) -> dict:
    """Two-metric census (qnu.resources) plus a split of the non-exact
    single-qutrit gates into data-dependent (label ``rot:``) and fixed (``fix:``
    or anything else)."""
    nt = rs.nearterm_counts(C, peephole=peephole)
    ft = rs.ft_counts(C)
    n_rot = n_fix = 0
    for op in C.ops:
        if op.kind != "gate" or len(op.targets) + len(op.controls) != 1:
            continue
        cl = rs.classify_1q(op.U)
        if cl["kind"] in ("clifford", "T"):
            continue
        if op.label.startswith("rot"):
            n_rot += 1
        else:
            n_fix += 1
    return {"sum": nt["n2"], "depth2": nt["depth2"], "n1": nt["n1"], "native": nt["native"],
            "t_count": ft["t_count"], "t_depth": ft["t_depth"], "n_rot": n_rot,
            "n_fixed": n_fix, "n_nonexact": ft["n_zeta9"] + ft["n_approx"] + ft["n_other"],
            "n_ops": len(C.ops)}


def remap(C: Circuit, wmap, k: int) -> Circuit:
    """Copy of C with every wire w replaced by wmap[w], on k qutrits."""
    out = Circuit(k)
    for op in C.ops:
        if op.kind != "gate":
            raise ValueError("permutation ops cannot be remapped")
        out.ops.append(qs.Op("gate", U=op.U, targets=tuple(wmap[q] for q in op.targets),
                             controls=tuple(wmap[q] for q in op.controls),
                             control_values=op.control_values, label=op.label))
    return out
