"""One-neutrino kinetic step U_kin(t) = exp(-i t h_kin) (notes task C2).

h_kin = |z| 1 + U Mt2 U^dag / (2|z|) on one neutrino register
[flavor, z_x trits (LSB first), z_y trits (LSB first)] (CONVENTIONS.md sec. 4),
Mt2 = diag(0, dm21, dm31) - m2_shift.  |z| and the mass term commute, so

    U_kin(t) = U_PMNS . D(t) . U_PMNS^dag,
    D(t) = sum_{i, z} exp(-i t (|z| + m_i^2/(2|z|))) |i, z><i, z|,

with the PMNS rotation UNCONTROLLED on the flavor qutrit and all z dependence
in one diagonal D on (mass index i = flavor qutrit, 2n momentum trits).

C2.0  PMNS from single-qutrit Givens rotations (:func:`pmns_circuit`):
      U = R^{(12)}(2 th23) R^{(02)}(2 th13, delta) R^{(01)}(2 th12) with
      :func:`qnu.qutrit_sim.givens` phases phi = -pi/2, delta - pi/2, -pi/2.
      Reproduces :func:`qnu.hamiltonians.pmns` exactly (tested).

Mass basis.  H_nunu = 2 mu G (x) Pi_sym is invariant under U (x) U (Pi_sym is
flavor-SU(3) invariant), and so is the one-body piece; only h_kin is not
diagonal in the mass basis.  An N-neutrino simulation can therefore run
entirely in the mass basis: U_PMNS^{(x)N} is applied once to the initial state
and once before measurement, and each Trotter step needs only D on each
neutrino (tested on the 11-mode two-neutrino space).

The diagonal D (C2a, C2b).  D is diagonal, so it maps every z-code to itself:
nothing can leak from physical to unphysical codes (z = 0, |z| > zmax, z_x <= 0
on flux grids).  Unphysical codes are therefore *don't-cares* for D.

``design='identity'``  (C2b, literal) :func:`qnu.flavor.diagonal_nq` on all
    2n+1 qutrits with phase 0 on unphysical codes: <= (3^{2n+1}-3)/2 SUM.
``design='walk'``      (C2b with don't-cares, chosen for near term)
    D = prod_l Ph_l(l . x) over lines l of Z_3^{2n+1}, as in diagonal_nq, but
    the line set is chosen so the line functions span ALL functions on the 3M
    physical codes (so one circuit structure serves every t and every Params;
    only the angles change, and they are linear in t).  All lines but the
    single-wire ones share one pivot qutrit, visited by one closed SUM walk
    (:func:`find_walk`); the angles are a least-squares solve on the physical
    rows, so unphysical codes get whatever phases the solve gives.
    Lower bound within {SUM, single-qutrit diagonal} circuits without
    ancillas: a SUM creates at most one new linear form and a closed walk of
    L steps visits at most L-1, so #SUM >= ceil((3M - 1 - 2W)/2) + 1,
    W = 2n+1 (12, 38, 46 for 11, 28, 35 modes).
``design='flags'``     (ancilla; chosen for FT) energy-class flags.  For each
    distinct |z| (class j) an ancilla u_j = 1 - sum_{z in S_j} [z-reg = z] is
    built from square-sum zero-flag trees (:func:`qnu.flavor.zero_flag_tree`,
    exact Clifford+T, C'(X) = 3 SUM + 3 T each); then single-angle rotations
    diag(e^{i a}, 1, 1) on u_j (mass-independent part) and on
    h = u_j^2 + (i - c)^2 (0 iff u_j = 0 and i = c) for c = 1, 2; uncompute.
    Exactly one arbitrary angle per distinct physical phase (3K, fewer if
    masses are degenerate), everything else exact Clifford+T.

All three are exact including the global phase on the physical subspace.
Costs: ``analysis/c2/RESULTS.md``.
"""
from __future__ import annotations

import functools
import itertools
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from . import grid
from . import qutrit_sim as qs
from .qutrit_sim import Circuit, SUM, SUM_DAG, X_PLUS, X_MINUS
from . import flavor as FL
from . import arith_bcrs as bc
from .hamiltonians import Params

# ----------------------------------------------------------------------------
# C2.0 PMNS
# ----------------------------------------------------------------------------
_PMNS_PHI = {"01": -math.pi / 2, "12": -math.pi / 2}


def pmns_factors(params: Params) -> list:
    """[(levels (j, k), theta, phi)] for U = R^{(12)} R^{(02)} R^{(01)} in
    OPERATOR order (leftmost first); R^{(jk)} = qutrit_sim.givens(j, k, theta, phi).

    givens(j,k,2th,-pi/2) = [[c, s], [-s, c]] on {j, k}; the delta_CP factor
    needs phi = delta - pi/2 so that R[0,2] = s13 e^{-i delta}."""
    th12, th13, th23 = params.angles
    return [((1, 2), 2 * th23, -math.pi / 2),
            ((0, 2), 2 * th13, params.deltaCP - math.pi / 2),
            ((0, 1), 2 * th12, -math.pi / 2)]


def pmns_circuit(params: Params, wire: int = 0, k: int | None = None, *,
                 dagger: bool = False) -> Circuit:
    """U_PMNS (or U_PMNS^dag) on the flavor qutrit ``wire``: three Givens
    rotations, time order R^{(01)}, R^{(02)}, R^{(12)} for U (reversed and
    inverted for U^dag).  Rotations with angle 0 are skipped."""
    C = Circuit(k)
    fac = pmns_factors(params)
    if dagger:
        for (j, kk), th, ph in fac:          # U^dag = R01^dag R02^dag R12^dag: R12^dag first
            if th:
                C.gate(qs.givens(j, kk, th, ph).conj().T, [wire], label=f"R{j}{kk}^dag")
    else:
        for (j, kk), th, ph in reversed(fac):
            if th:
                C.gate(qs.givens(j, kk, th, ph), [wire], label=f"R{j}{kk}")
    return C


# ----------------------------------------------------------------------------
# the diagonal: targets
# ----------------------------------------------------------------------------
def mass_spectrum(params: Params) -> np.ndarray:
    """Eigenvalues of the flavor mass term Mt2: (0, dm21, dm31) - m2_shift."""
    return np.array([0.0, params.dm21, params.dm31]) - params.m2_shift


def kinetic_phases(modes: Sequence, params: Params, t: float) -> np.ndarray:
    """phi[i, m] = -t (|z_m| + m_i^2 / (2|z_m|)), shape (3, M)."""
    grid.check_modes(modes)
    e = grid.kinetic_energies(modes)
    m2 = mass_spectrum(params)
    return -t * (e[None, :] + m2[:, None] / (2.0 * e[None, :]))


def physical_levels(modes: Sequence, n: int) -> np.ndarray:
    """(3M, 2n+1) register levels of |i, z>, rows in physical order s = i*M + m."""
    return np.array([grid.register_levels(i, z, n) for i in range(3) for z in modes],
                    dtype=np.int64)


def energy_classes(modes: Sequence, tol: float = 1e-9) -> list:
    """[(|z|, [mode indices])] for each distinct |z|, ascending."""
    e = grid.kinetic_energies(modes)
    out: list = []
    for m in np.argsort(e, kind="stable"):
        if out and abs(e[m] - out[-1][0]) <= tol:
            out[-1][1].append(int(m))
        else:
            out.append((float(e[m]), [int(m)]))
    return out


def distinct_phase_count(modes: Sequence, params: Params, tol: float = 1e-12) -> int:
    """Number of distinct physical phases of D (one per (class, distinct m_i^2))."""
    K = len(energy_classes(modes))
    m2 = mass_spectrum(params)
    nm = len({round(float(x) / tol) for x in m2}) if tol else 3
    return K * nm


# ----------------------------------------------------------------------------
# design 'identity': diagonal_nq, phase 0 off the grid
# ----------------------------------------------------------------------------
def diag_identity(modes: Sequence, params: Params, t: float, n: int, *,
                  wires: Sequence[int] | None = None, k: int | None = None) -> Circuit:
    """D by :func:`qnu.flavor.diagonal_nq` on all 2n+1 qutrits; unphysical
    codes get phase 0 (D = 1 there)."""
    W = 1 + 2 * n
    wires = list(range(W)) if wires is None else list(wires)
    phi = np.zeros((3,) * W)
    ph = kinetic_phases(modes, params, t)
    for s, lv in enumerate(physical_levels(modes, n)):
        phi[tuple(lv)] = ph[s // len(modes), s % len(modes)]
    return FL.diagonal_nq(phi, wires, k)


# ----------------------------------------------------------------------------
# design 'walk': one closed SUM walk on a pivot, lines spanning the physical rows
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class KineticWalk:
    """Structure of the 'walk' diagonal (independent of t and Params).

    walks : tuple of (pivot, path, lines), executed in order.  pivot is a
            register position (0 .. 2n); path is a closed walk of prefix
            vectors (length-W tuples, pivot entry 0) from 0 back to 0, one
            SUM/SUM^dag (other wire -> pivot) per step; lines are the walk
            points that carry a phase gate on the pivot (the line is the
            prefix vector with coefficient 1 on the pivot).
    """
    n: int
    walks: tuple
    free: tuple = ()      # C2d/C2e: forms (length W) whose phase another circuit carries
    width: int = 0        # C10i: register width when it is not 1 + 2n (3D, even 1 + 3n)

    @property
    def n_sum(self) -> int:
        return sum(len(path) - 1 for _, path, _ in self.walks)

    @property
    def n_lines(self) -> int:
        return sum(len(lines) for _, _, lines in self.walks)

    @property
    def W(self) -> int:
        return self.width or 1 + 2 * self.n


def _indicator(vals: np.ndarray) -> np.ndarray:
    return (vals[:, None] == np.arange(3)[None, :]).astype(float)


def _single_features(X: np.ndarray) -> list:
    return [_indicator(X[:, w]) for w in range(X.shape[1])]


def _line_vals(X: np.ndarray, q: tuple, pivot: int) -> np.ndarray:
    l = np.array(q)
    l[pivot] = 1
    return (X @ l) % 3


def _orth_add(Q: np.ndarray, F: np.ndarray, tol: float = 1e-9):
    """Columns of F orthogonal to span(Q), orthonormalised (may be empty)."""
    Rm = F - Q @ (Q.T @ F) if Q.size else F.copy()
    U, s, _ = np.linalg.svd(Rm, full_matrices=False)
    return U[:, s > tol]


def _step(p: tuple, j: int, d: int) -> tuple:
    q = list(p)
    q[j] = (q[j] + d) % 3
    return tuple(q)


def _greedy_pivot_walk(X: np.ndarray, Q: np.ndarray, pivot: int,
                       rng: np.random.Generator) -> tuple:
    """Greedy closed walk for one pivot: add lines while some reachable point
    raises the rank of the feature span; returns (path, lines, Q)."""
    R, W = X.shape
    dirs = [j for j in range(W) if j != pivot]
    origin = (0,) * W
    path, lines = [origin], []
    cur = origin

    def gain(q):
        return _orth_add(Q, _indicator(_line_vals(X, q, pivot)))

    while Q.shape[1] < R:
        nb = [_step(cur, j, d) for j in dirs for d in (1, -1)]
        rng.shuffle(nb)
        best, bq, bG = 0, None, None
        for q in nb:
            if q == origin or q in lines:
                continue
            G = gain(q)
            if G.shape[1] > best:
                best, bq, bG = G.shape[1], q, G
        if bq is not None:
            cur = bq
            path.append(cur)
            lines.append(cur)
            Q = np.concatenate([Q, bG], 1)
            continue
        prev = {cur: None}          # BFS to the nearest point with positive gain
        frontier, target = [cur], None
        while frontier and target is None:
            nxt = []
            for p in frontier:
                cand = [_step(p, j, d) for j in dirs for d in (1, -1)]
                rng.shuffle(cand)
                for q in cand:
                    if q in prev:
                        continue
                    prev[q] = p
                    if q != origin and q not in lines and gain(q).shape[1] > 0:
                        target = q
                        break
                    nxt.append(q)
                if target is not None:
                    break
            frontier = nxt
        if target is None:
            break                   # this pivot is exhausted
        seg, p = [], target
        while p != cur:
            seg.append(p)
            p = prev[p]
        for q in reversed(seg):
            cur = q
            path.append(cur)
            if q != origin and q not in lines:
                G = gain(q)
                if G.shape[1]:
                    lines.append(q)
                    Q = np.concatenate([Q, G], 1)
    order = list(dirs)              # back to 0, shorter direction per coordinate
    rng.shuffle(order)
    for j in order:
        while cur[j]:
            cur = _step(cur, j, 1 if cur[j] == 2 else -1)
            path.append(cur)
    return tuple(path), tuple(lines), Q


def _greedy_walks(X: np.ndarray, first: int, rng: np.random.Generator) -> tuple:
    """Walks on successive pivots (``first``, then the pivot with the largest
    one-step gain) until the features span all functions on the rows of X."""
    R, W = X.shape
    Q = np.zeros((R, 0))
    for F in _single_features(X):
        Q = np.concatenate([Q, _orth_add(Q, F)], 1)
    walks, used, pivot = [], set(), first
    while Q.shape[1] < R:
        path, lines, Q = _greedy_pivot_walk(X, Q, pivot, rng)
        if lines:
            walks.append((pivot, path, lines))
        used.add(pivot)
        if Q.shape[1] >= R:
            break
        rest = [p for p in range(W) if p not in used]
        if not rest:
            raise RuntimeError("line features cannot span the physical rows")
        pivot = rest[int(rng.integers(len(rest)))]
    return tuple(walks)


@functools.lru_cache(maxsize=32)
def _walk_rows_cached(rows_key: tuple, n: int, restarts: int, seed: int) -> KineticWalk:
    X = np.array(rows_key, dtype=np.int64)
    W = X.shape[1]
    rng = np.random.default_rng(seed)
    best = None
    for rep in range(restarts):
        for first in range(W):
            cand = KineticWalk(n, _greedy_walks(X, first, rng)) if W == 1 + 2 * n else \
                KineticWalk(n, _greedy_walks(X, first, rng), width=W)
            if best is None or cand.n_sum < best.n_sum:
                best = cand
    return best


def walk_for_rows(X: np.ndarray, *, restarts: int = 4, seed: int = 0) -> KineticWalk:
    """:func:`find_walk` for arbitrary rows X (codes on which ALL functions must
    be reachable), e.g. the z-only rows of the |z| phase (C2a).  The returned
    KineticWalk has n = (W - 1) // 2 as a label only."""
    X = np.asarray(X, dtype=np.int64)
    return _walk_rows_cached(tuple(map(tuple, X.tolist())), (X.shape[1] - 1) // 2,
                             int(restarts), int(seed))


def find_walk(modes: Sequence, n: int | None = None, *, restarts: int = 4,
              seed: int = 0) -> KineticWalk:
    """Shortest greedy set of closed SUM walks (over all first pivots and
    ``restarts`` random tie-breaks; deterministic for fixed ``seed``) whose
    lines, with the 2n+1 single-wire lines, span all functions on the 3M
    physical codes."""
    grid.check_modes(modes)
    n = grid.n_trits_needed(modes) if n is None else n
    return walk_for_rows(physical_levels(modes, int(n)), restarts=restarts, seed=seed)


def walk_lower_bound(M: int, n: int) -> int:
    """ceil((3M - 1 - 2W)/2) + 1 SUM, W = 2n+1 (see module docstring)."""
    return rows_lower_bound(3 * M, 1 + 2 * n)


def rows_lower_bound(n_rows: int, W: int) -> int:
    """Fewest SUMs of a {SUM, single-qutrit diagonal} circuit on W qutrits whose
    phase can be ANY function on n_rows codes: ceil((n_rows - 1 - 2W)/2) + 1
    (0 if the single-wire lines already suffice)."""
    need = math.ceil((n_rows - 1 - 2 * W) / 2)
    return need + 1 if need > 0 else 0


def walk_angles(modes: Sequence, params: Params, t: float, walk: KineticWalk) -> tuple:
    """Least-squares phases: (single-wire phases (W, 3), line phases (L, 3)).
    Exact on the physical rows (asserted); arbitrary on unphysical codes."""
    if walk.free:
        raise ValueError("walk has free forms: use walk_angles_free")
    single, lph, _ = walk_angles_free(modes, params, t, walk)
    return single, lph


def walk_angles_free(modes: Sequence, params: Params, t: float, walk: KineticWalk) -> tuple:
    """As :func:`walk_angles`, plus the phases of the free forms (C2e):
    (single (W, 3), lines (L, 3), free (F, 3)); free phase v is the 3-vector
    applied to the value f.x of free form f."""
    n, W = walk.n, walk.W
    if len(modes[0]) != 2:   # C10i: walk.n is the label (W - 1) // 2; trits per component
        n = (W - 1) // len(modes[0])
    X = physical_levels(modes, n)
    feats = _single_features(X) + [_indicator(_line_vals(X, q, piv))
                                  for piv, _, lines in walk.walks for q in lines]
    feats += [_indicator((X @ np.array(f)) % 3) for f in walk.free]
    A = np.concatenate(feats, 1)
    b = kinetic_phases(modes, params, t).reshape(-1)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    res = np.max(np.abs(A @ x - b)) if b.size else 0.0
    if res > 1e-9 * max(1.0, np.max(np.abs(b))):
        raise RuntimeError(f"walk lines do not reproduce the phases (residual {res:g})")
    x = x.reshape(-1, 3)
    nl = walk.n_lines
    return x[:W], x[W:W + nl], x[W + nl:]


def diag_walk(modes: Sequence, params: Params, t: float, n: int, *,
              walk: KineticWalk | None = None, wires: Sequence[int] | None = None,
              k: int | None = None) -> Circuit:
    """D from one closed SUM walk (``walk`` defaults to :func:`find_walk`)."""
    walk = find_walk(modes, n) if walk is None else walk
    if walk.free:
        raise ValueError("walk has free forms (C2e): build it with qnu.kinmerge")
    W = walk.W
    wires = list(range(W)) if wires is None else list(wires)
    single, lph = walk_angles(modes, params, t, walk)
    C = Circuit(k)
    for w in range(W):
        C.gate(qs.phase(single[w]), [wires[w]], label="Ph")
    j0 = 0
    for piv, path, lines in walk.walks:
        th = {q: lph[j0 + j] for j, q in enumerate(lines)}
        j0 += len(lines)
        P = wires[piv]
        for a, b in zip(path[:-1], path[1:]):
            j = next(jj for jj in range(W) if a[jj] != b[jj])
            g = SUM if (b[j] - a[j]) % 3 == 1 else SUM_DAG
            C.gate(g, [wires[j], P], label="SUM" if g is SUM else "SUM^dag")
            if b in th:
                C.gate(qs.phase(th.pop(b)), [P], label="Ph_line")
    return C


# ----------------------------------------------------------------------------
# C2d: walks that span only the phase space of D (opt-in; find_walk unchanged)
# ----------------------------------------------------------------------------
SPANS = ("all", "V4", "V3", "params")


def span_targets(modes: Sequence, span: str = "V4", params: Params | None = None) -> np.ndarray:
    """(3M, d) matrix whose column span a walk must reach on the physical rows.
    'all': every function (find_walk's condition); 'V4': span{|z|, 1/|z|,
    [i=1]/|z|, [i=2]/|z|} (every t and Params); 'V3': as V4 with m2_shift = 0
    (span{|z|, [i=1]/|z|, [i=2]/|z|}); 'params': the one function
    phi(t = 1) of ``params`` (every t, these Params only)."""
    M = len(modes)
    if span == "all":
        return np.eye(3 * M)
    e = grid.kinetic_energies(modes)
    z, ie = np.zeros(M), 1.0 / e
    cat = lambda a, b, c: np.concatenate([a, b, c])
    if span == "V4":
        return np.stack([cat(e, e, e), cat(ie, ie, ie), cat(z, ie, z), cat(z, z, ie)], 1)
    if span == "V3":
        return np.stack([cat(e, e, e), cat(z, ie, z), cat(z, z, ie)], 1)
    if span == "params":
        if params is None:
            raise ValueError("span='params' needs params")
        return kinetic_phases(modes, params, 1.0).reshape(-1)[:, None]
    raise ValueError(f"span must be one of {SPANS}")


def _orth(A: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    if A.shape[1] == 0:
        return A
    try:
        U, s, _ = np.linalg.svd(A, full_matrices=False)
    except np.linalg.LinAlgError:          # rare gesdd failure: slower, robust driver
        import scipy.linalg as sla
        U, s, _ = sla.svd(A, full_matrices=False, lapack_driver="gesvd")
    return U[:, s > tol * max(1.0, s[0])]


def _expand_tour(pts, m: int) -> list:
    """Closed unit-step path 0 -> pts -> 0 (coordinates changed in index order)."""
    zero = (0,) * m
    path = [zero]
    for q in list(pts) + [zero]:
        cur = list(path[-1])
        for j in range(m):
            if cur[j] != q[j]:
                cur[j] = q[j]
                path.append(tuple(cur))
    return path


class _SpanCheck:
    """Is span(V) inside span(single-wire, free and visited forms) on rows X?"""

    def __init__(self, X: np.ndarray, V: np.ndarray, free=()):
        self.X, self.W = X, X.shape[1]
        B = _orth(np.concatenate(_single_features(X), 1))
        self.P = np.eye(len(X)) - B @ B.T
        self.r0 = self.P @ V
        self.tol = 1e-8 * max(1.0, float(np.abs(V).max()))
        self.cache: dict = {}
        self.free = [tuple(int(x) for x in f) for f in free]

    def col(self, f):
        g = self.cache.get(f)
        if g is None:
            g = self.cache[f] = self.P @ _indicator((self.X @ np.array(f)) % 3)
        return g

    def ok(self, forms) -> bool:
        fs = sorted(set(forms) | set(self.free))
        if not fs:
            return float(np.abs(self.r0).max()) < self.tol
        Q = _orth(np.concatenate([self.col(f) for f in fs], 1))
        return float(np.abs(self.r0 - Q @ (Q.T @ self.r0)).max()) < self.tol

    def forms(self, tours) -> set:
        out = set()
        for p, pts in tours.items():
            for q in _expand_tour(pts, self.W - 1):
                if any(q):
                    out.add(tuple(q[:p]) + (1,) + tuple(q[p:]))
        return out

    def cost(self, tours) -> int:
        return sum(len(_expand_tour(pts, self.W - 1)) - 1 for pts in tours.values() if pts)


def _anneal(chk: _SpanCheck, start: dict, iters: int, rng, T0: float = 1.0, T1: float = 0.02):
    W = chk.W
    cur = {p: list(t) for p, t in start.items() if t}
    c = chk.cost(cur)
    best = (c, {p: list(t) for p, t in cur.items()})
    for it in range(iters):
        T = T0 * (T1 / T0) ** (it / max(1, iters - 1))
        new = {p: list(t) for p, t in cur.items()}
        if rng.random() < 0.15 or not new:
            piv = int(rng.integers(W))
            new.setdefault(piv, [])
        else:
            piv = list(new)[int(rng.integers(len(new)))]
        t = new[piv]
        mv = rng.random()
        if mv < 0.35 and t:
            del t[int(rng.integers(len(t)))]
        elif mv < 0.6:
            q = list(t[int(rng.integers(len(t)))] if t else (0,) * (W - 1))
            j = int(rng.integers(W - 1))
            q[j] = (q[j] + 1 + int(rng.integers(2))) % 3
            t.insert(int(rng.integers(len(t) + 1)), tuple(q))
        elif mv < 0.8 and t:
            i = int(rng.integers(len(t)))
            q = list(t[i])
            j = int(rng.integers(W - 1))
            q[j] = (q[j] + 1 + int(rng.integers(2))) % 3
            t[i] = tuple(q)
        elif len(t) > 2:
            i, k = sorted(int(x) for x in rng.choice(len(t), 2, replace=False))
            t[i:k + 1] = t[i:k + 1][::-1]
        new = {p: v for p, v in new.items() if v}
        cn = chk.cost(new)
        if cn > c + 30 * T or not chk.ok(chk.forms(new)):
            continue
        if cn <= c or rng.random() < math.exp(-(cn - c) / T):
            cur, c = new, cn
            if c < best[0]:
                best = (c, {p: list(v) for p, v in cur.items()})
    return best


def _tours_to_walk(chk: _SpanCheck, n: int, tours: dict) -> KineticWalk:
    """KineticWalk from pivot tours; lines = a minimal subset of the visited
    forms (greedy removal, deterministic order) that still spans V."""
    W = chk.W
    walks = []
    for p in sorted(tours):
        path = [tuple(q[:p]) + (0,) + tuple(q[p:]) for q in _expand_tour(tours[p], W - 1)]
        walks.append((p, path))
    visited = [(p, q) for p, path in walks for q in dict.fromkeys(path[1:-1]) if any(q)]
    form = lambda p, q: tuple(q[:p]) + (1,) + tuple(q[p + 1:])
    keep = list(dict.fromkeys(visited))
    for item in list(reversed(keep)):
        trial = [x for x in keep if x != item]
        if chk.ok([form(*x) for x in trial]):
            keep = trial
    out = []
    for p, path in walks:
        lines = tuple(q for (pp, q) in keep if pp == p)
        if lines:
            out.append((p, tuple(path), lines))
    return KineticWalk(n, tuple(out), tuple(chk.free))


@functools.lru_cache(maxsize=32)
def _search_cached(modes_key, n, span, pkey, free, iters, reps, seed):
    modes = [tuple(z) for z in modes_key]
    params = Params(*pkey) if pkey is not None else None
    X = physical_levels(modes, n)
    chk = _SpanCheck(X, span_targets(modes, span, params), free)
    base = find_walk(modes, n)
    start = {int(p): [tuple(x for j, x in enumerate(q) if j != p) for q in path[1:-1]]
             for p, path, _ in base.walks}
    rng = np.random.default_rng(seed)
    best = (chk.cost(start), start)
    for rep in range(reps):
        b = _anneal(chk, best[1] if rep % 2 else start, iters, rng)
        if b[0] < best[0]:
            best = b
    return _tours_to_walk(chk, n, best[1])


def search_walk(modes: Sequence, n: int | None = None, *, span: str = "V4",
                params: Params | None = None, free: Sequence = (), iters: int = 20000,
                reps: int = 4, seed: int = 0) -> KineticWalk:
    """C2d (opt-in): a short set of closed single-pivot SUM walks whose forms,
    with the 2n+1 single-wire forms and the ``free`` forms (C2e: forms whose
    phase another diagonal already carries), span :func:`span_targets`
    (``span``) on the physical rows.  Simulated annealing over pivot tours
    (delete / insert / mutate / reverse), started from :func:`find_walk`, so it
    is never longer; deterministic for fixed ``seed``.  ``span='V4'`` serves
    every t and Params, 'params' only the given Params (the structure then
    depends on them; :func:`walk_angles_free` asserts exactness either way)."""
    grid.check_modes(modes)
    n = grid.n_trits_needed(modes) if n is None else int(n)
    pkey = None
    if params is not None:
        pkey = (params.mu, params.dm21, params.dm31, tuple(params.angles), params.deltaCP,
                params.m2_shift)
    return _search_cached(tuple(map(tuple, modes)), n, span, pkey,
                          tuple(tuple(int(x) for x in f) for f in free),
                          int(iters), int(reps), int(seed))


# ----------------------------------------------------------------------------
# design 'flags': energy-class flags (exact Clifford+T + one angle per phase)
# ----------------------------------------------------------------------------
def flags_ancillas(n: int) -> int:
    """Ancillas of :func:`diag_flags`: 2n-1 (flag tree) + u + h."""
    return 2 * n + 1


def _sq(C: Circuit, src: int, v: int, anc: int, k, sign: int = 1) -> None:
    """anc += sign (x_src - v)^2 (one C'(X): 3 SUM, 3 T; exact)."""
    if v % 3:
        C.gate(np.linalg.matrix_power(X_PLUS, (-v) % 3), [src], label=f"X^{-v}")
    C.extend(bc.cprime_x_p9(src, anc, k, inverse=(sign < 0)))
    if v % 3:
        C.gate(np.linalg.matrix_power(X_PLUS, v % 3), [src], label=f"X^{v}")


def diag_flags(modes: Sequence, params: Params, t: float, n: int, *,
               wires: Sequence[int] | None = None, ancillas: Sequence[int] | None = None,
               k: int | None = None, tol: float = 1e-12) -> Circuit:
    """D with energy-class flags (module docstring).  ``ancillas``: 2n+1 clean
    qutrits (default: the 2n+1 wires right after the register)."""
    W = 1 + 2 * n
    wires = list(range(W)) if wires is None else list(wires)
    anc = list(range(W, W + flags_ancillas(n))) if ancillas is None else list(ancillas)
    if len(anc) < flags_ancillas(n):
        raise ValueError(f"need {flags_ancillas(n)} ancillas")
    tree_anc, u, h = anc[:2 * n - 1], anc[2 * n - 1], anc[2 * n]
    fw, zw = wires[0], wires[1:]
    m2 = mass_spectrum(params)
    C = Circuit(k)
    for e, idx in energy_classes(modes):
        uc = Circuit(k)
        uc.gate(X_PLUS, [u], label="X")                     # u = 1
        for m in idx:                                        # u -= [z == z_m]
            vals = grid.register_levels(0, modes[m], n)[1:]
            tc, ((yw, yv),) = FL.zero_flag_tree(zw, vals, tree_anc, k)
            uc.extend(tc)
            _sq(uc, yw, yv, u, k)                            # u += y^2 ...
            uc.gate(X_MINUS, [u], label="X^-1")              # ... - 1
            uc.extend(tc.inverse())
        C.extend(uc)
        a = -t * (e + m2[0] / (2 * e))                       # common (i = 0) phase
        if abs(np.angle(np.exp(1j * a))) > tol:
            C.gate(qs.phase([a, 0.0, 0.0]), [u], label="Rz(class)")
        for c in (1, 2):
            b = -t * (m2[c] - m2[0]) / (2 * e)
            if abs(np.angle(np.exp(1j * b))) <= tol:
                continue
            hc = Circuit(k)
            _sq(hc, u, 0, h, k)                              # h = u^2 + (i - c)^2
            _sq(hc, fw, c, h, k)
            C.extend(hc)
            C.gate(qs.phase([b, 0.0, 0.0]), [h], label="Rz(mass)")
            C.extend(hc.inverse())
        C.extend(uc.inverse())
    return C


# ----------------------------------------------------------------------------
# design 'flagsq' (L1c2): one quadratic class indicator per class
# ----------------------------------------------------------------------------
def _forms(m: int):
    """Nonzero linear forms on Z_3^m up to sign (first nonzero coefficient 1)."""
    for q in itertools.product(range(3), repeat=m):
        nz = [v for v in q if v]
        if nz and nz[0] == 1:
            yield q


def class_indicators(modes: Sequence, n: int | None = None) -> list:
    """For every energy class j (:func:`energy_classes`) the cheapest exact
    indicator on the physical z codes, as (kind, s, form, lin, c):
    value s form(z)^2 + lin . z + c (mod 3), with

    * kind 'bin0': affine (s = 0), values 0 on class j and 1 elsewhere: 0 T;
    * kind 'bin1': rank one, values 0 / 1: one C'(X) (3 T);
    * kind 'u1':   rank one, 0 exactly on class j (any nonzero value
      elsewhere); the binary indicator is then a = u^2 (two C'(X), 6 T).

    Unphysical codes are don't-cares.  Raises if some class has none (then
    use design 'flags')."""
    grid.check_modes(modes)
    n = grid.n_trits_needed(modes) if n is None else n
    X = physical_levels(modes, n)[:len(modes), 1:].astype(np.int64)
    m = X.shape[1]
    affs = np.array(list(itertools.product(range(3), repeat=m + 1)), dtype=np.int64)
    Aval = (affs[:, :m] @ X.T + affs[:, m:]) % 3                  # (n_aff, M)
    forms = list(_forms(m))
    Fv = [(np.array(q) @ X.T) % 3 for q in forms]
    out = []
    for e, idx in energy_classes(modes):
        mk = np.isin(np.arange(len(modes)), idx)
        best = None
        for s in (0, 1, 2):
            for qi, q in enumerate(forms if s else [None]):
                base = 0 if s == 0 else (s * Fv[qi] ** 2) % 3
                V = (Aval + base) % 3
                zero_ok = np.all((V == 0) == mk[None, :], axis=1)
                if not zero_ok.any():
                    continue
                for kind_val, kind in ((1, "bin"), (2, "bin2")):
                    ok = zero_ok & np.all(mk[None, :] | (V == kind_val), axis=1)
                    if ok.any():
                        i = int(np.argmax(ok))
                        a = affs[i]
                        sc = 1 if kind_val == 1 else 2      # scale to values {0, 1}
                        cand = ("bin0" if s == 0 else "bin1", (s * sc) % 3, q,
                                tuple(int(v) for v in (sc * a[:m]) % 3), int(sc * a[m] % 3))
                        cost = 0 if s == 0 else 3
                        if best is None or cost < best[0]:
                            best = (cost, cand)
                if s and (best is None or best[0] > 6):
                    i = int(np.argmax(zero_ok))
                    a = affs[i]
                    best = (6, ("u1", s, q, tuple(int(v) for v in a[:m]), int(a[m])))
            if best is not None and best[0] == 0:
                break
        if best is None:
            raise RuntimeError(f"no rank <= 1 indicator for class |z| = {e:g}")
        out.append(best[1])
    return out


# --- K20: shared square features (fallback when class_indicators raises) ---
def _null_f3(A: np.ndarray) -> np.ndarray:
    """Rows spanning {x : A x = 0 (mod 3)}."""
    A = np.array(A, dtype=np.int64) % 3
    R, C = A.shape
    piv, r = [], 0
    for c in range(C):
        p = next((i for i in range(r, R) if A[i, c]), None)
        if p is None:
            continue
        A[[r, p]] = A[[p, r]]
        A[r] = (A[r] * A[r, c]) % 3                       # 1^-1 = 1, 2^-1 = 2
        for i in range(R):
            if i != r and A[i, c]:
                A[i] = (A[i] - A[i, c] * A[r]) % 3
        piv.append(c)
        r += 1
    out = []
    for f in (c for c in range(C) if c not in piv):
        v = np.zeros(C, dtype=np.int64)
        v[f] = 1
        for i, pc in enumerate(piv):
            v[pc] = (-A[i, f]) % 3
        out.append(v)
    return np.array(out, dtype=np.int64).reshape(len(out), C)


@functools.lru_cache(maxsize=None)
def _f3_points(d: int) -> np.ndarray:
    return np.array(list(itertools.product(range(3), repeat=d)), dtype=np.int64).reshape(-1, d)


def _affine_indicator(Xe: np.ndarray, mk: np.ndarray):
    """Affine a . (x, 1) on the rows Xe = [X | 1] that is 0 exactly on the rows
    ``mk``: ('bin0', coeffs) with values 0 / 1, else ('u0', coeffs) (any
    nonzero value off the class), else None.  First solution in enumeration
    order of the null-space coordinates (deterministic)."""
    B = _null_f3(Xe[mk])
    if not len(B):
        return None
    P = (_f3_points(len(B)) @ B) % 3                        # all solutions
    V = (P @ Xe[~mk].T) % 3
    ok = np.all(V != 0, axis=1)
    if not ok.any():
        return None
    for val in (1, 2):
        b = ok & np.all(V == val, axis=1)
        if b.any():
            return "bin0", (val * P[int(np.argmax(b))]) % 3     # scale to {0, 1}
    return "u0", P[int(np.argmax(ok))]


def _feature_rows(Z: np.ndarray, features) -> np.ndarray:
    """[Z | L_1(Z)^2 .. L_r(Z)^2 | 1] (mod 3)."""
    M = len(Z)
    cols = [Z] + [((((Z @ np.array(q)) % 3) ** 2) % 3)[:, None] for q in features]
    return np.concatenate(cols + [np.ones((M, 1), dtype=np.int64)], 1)


def _feature_plan(Z: np.ndarray, masks, features, bound=None):
    """(cost, indicators) for a fixed feature set, cost = 3 r + 3 #u0 (+100
    per class without an affine indicator, indicator None); stops early once
    cost >= ``bound``."""
    Xe = _feature_rows(Z, features)
    cost, inds = 3 * len(features), []
    for mk in masks:
        res = _affine_indicator(Xe, mk)
        if res is None:
            cost += 100
            inds.append(None)
        else:
            cost += 0 if res[0] == "bin0" else 3
            inds.append((res[0], 0, None, tuple(int(v) for v in res[1][:-1]), int(res[1][-1])))
        if bound is not None and cost >= bound:
            break
    return cost, inds


def _setup_features(modes, n):
    grid.check_modes(modes)
    n = grid.n_trits_needed(modes) if n is None else n
    Z = physical_levels(modes, n)[:len(modes), 1:].astype(np.int64)
    masks = [np.isin(np.arange(len(modes)), idx) for _, idx in energy_classes(modes)]
    return Z, masks


def search_features(modes: Sequence, n: int | None = None, *, starts: str = "singles") -> tuple:
    """Local search for the K20 feature set (:func:`feature_indicators`):
    from each start (the empty set and, for ``starts='singles'``, every single
    square L^2, L in :func:`_forms` order) take the best add / swap / remove
    move while 3 r + sum of class costs drops; keep the cheapest result (first
    in start order on ties).  Deterministic; seconds to ~2 min (20 modes).
    Returns (cost, features)."""
    Z, masks = _setup_features(modes, n)
    forms = list(_forms(Z.shape[1]))
    memo: dict = {}

    def cost(S, bound=None):
        if S not in memo:
            c, _ = _feature_plan(Z, masks, [forms[i] for i in S], bound)
            if bound is not None and c >= bound:
                return c
            memo[S] = c
        return memo[S]

    best = None
    seeds = [()] + ([(i,) for i in range(len(forms))] if starts == "singles" else [])
    for S in seeds:
        c = cost(S)
        while True:
            moves = []
            for i in range(len(forms)):
                if i not in S:
                    moves.append(tuple(sorted(S + (i,))))
                    moves += [tuple(sorted(tuple(x for x in S if x != j) + (i,))) for j in S]
            moves += [tuple(x for x in S if x != j) for j in S]
            nb = None
            for mv in moves:
                cm = cost(mv, c if nb is None else nb[0])
                if cm < (c if nb is None else nb[0]):
                    nb = (cm, mv)
            if nb is None:
                break
            c, S = nb
        if best is None or c < best[0]:
            best = (c, tuple(forms[i] for i in S))
    return best


# Production grids: search_features(..., starts='singles') results (analysis/k20),
# re-checked whenever used.
_K20_FEATURES = {
    (4, True): ((0, 0, 0, 1), (0, 1, 1, 2), (1, 0, 0, 1)),               # 20 modes
    (3, False): ((0, 1, 0, 2), (1, 0, 1, 0), (1, 0, 2, 0), (1, 1, 1, 1)),  # 28 modes
}


def feature_indicators(modes: Sequence, n: int | None = None, *, features=None) -> tuple:
    """K20 fallback for grids where :func:`class_indicators` raises (20-mode
    flux, 28-mode full).  Shared features f_k = L_k(z)^2 (linear forms L_k on
    the z trits; one C'(X) = 3 T each, computed once per diagonal) extend the
    variables to v = (z trits, f_1 .. f_r); every class then gets an AFFINE
    indicator in v: 'bin0' (values 0 / 1, 0 T) or 'u0' (0 exactly on the
    class, a = u^2: 3 T).  ``features``: the forms L_k; default: the stored
    search result for the 20- and 28-mode grids, else :func:`search_features`.
    Returns (features, indicators), indicators in the
    :func:`class_indicators` tuple format with s = 0 and ``lin`` over v.
    Unphysical codes are don't-cares."""
    Z, masks = _setup_features(modes, n)
    if features is None:
        ml = [tuple(z) for z in modes]
        features = next((f for (zm, fl), f in _K20_FEATURES.items()
                         if Z.shape[1] == 4 and ml == grid.modes(zm, fl)), None)
        if features is None:
            features = search_features(modes, n)[1]
    features = tuple(tuple(int(v) for v in q) for q in features)
    _, inds = _feature_plan(Z, masks, features)
    if any(i is None for i in inds):
        raise RuntimeError("some class has no affine indicator in (z, features)")
    return features, inds


INDICATOR_MODES = ("auto", "rank1", "features")


def flagsq_plan(modes: Sequence, n: int | None = None, indicators: str = "auto") -> tuple:
    """(features, indicators) of :func:`diag_flagsq`.  'rank1': L1c2's
    :func:`class_indicators`, no features (raises on 20 / 28 modes);
    'features': :func:`feature_indicators`; 'auto' (default): 'rank1' if it
    exists, else 'features' (so 11-mode circuits are unchanged)."""
    if indicators not in INDICATOR_MODES:
        raise ValueError(f"indicators must be one of {INDICATOR_MODES}")
    n = grid.n_trits_needed(modes) if n is None else n
    if indicators != "features":
        try:
            return (), class_indicators(modes, n)
        except RuntimeError:
            if indicators == "rank1":
                raise
    return feature_indicators(modes, n)


def _ind_value_circuit(C: Circuit, ind: tuple, zw: Sequence[int], tgt: int, k, sign: int = 1):
    """tgt += sign (s form(z)^2 + lin . z + c) (s != 0: one C'(X), the form
    prepared in place on a z trit and undone)."""
    kind, s, q, lin, c = ind
    sg = 1 if sign > 0 else 2
    if s:
        piv = next(i for i, v in enumerate(q) if v)            # q[piv] = 1
        prep = Circuit(k)
        for i, v in enumerate(q):
            if i != piv and v:
                prep.gate(SUM if v == 1 else SUM_DAG, [zw[i], zw[piv]], label="SUM")
        C.extend(prep)
        C.extend(bc.cprime_x_p9(zw[piv], tgt, k, inverse=((s * sg) % 3 == 2)))
        C.extend(prep.inverse())
    for i, v in enumerate(lin):
        v = (v * sg) % 3
        if v:
            C.gate(SUM if v == 1 else SUM_DAG, [zw[i], tgt], label="SUM")
    if (c * sg) % 3:
        C.gate(np.linalg.matrix_power(X_PLUS, (c * sg) % 3), [tgt], label="X")


def _ind_phase(ind: tuple, zw: Sequence[int], cm: int, k) -> Circuit:
    """w^{cm (s form(z)^2 + lin . z + c)} (Clifford)."""
    from . import ftmbu as FM
    kind, s, q, lin, c = ind
    C = Circuit(k)
    if s:
        piv = next(i for i, v in enumerate(q) if v)
        prep = Circuit(k)
        for i, v in enumerate(q):
            if i != piv and v:
                prep.gate(SUM if v == 1 else SUM_DAG, [zw[i], zw[piv]], label="SUM")
        C.extend(prep)
        C.gate(FM._wdiag(lambda x: cm * s * x * x), [zw[piv]], label="fix:mbu")
        C.extend(prep.inverse())
    for i, v in enumerate(lin):
        if (cm * v) % 3 or (i == 0 and (cm * c) % 3):
            C.gate(FM._wdiag(lambda x, v=v, i=i: cm * v * x + (cm * c if i == 0 else 0)),
                   [zw[i]], label="fix:mbu")
    return C


def flagsq_ancillas(n: int, modes: Sequence | None = None, indicators: str = "auto") -> int:
    """q1, q2, u, a, h, plus one per shared feature (:func:`flagsq_plan`;
    none without ``modes``, the L1c2 count)."""
    if modes is None:
        return 5
    return 5 + len(flagsq_plan(modes, n, indicators)[0])


def diag_flagsq(modes: Sequence, params: Params, t: float, n: int, *,
                wires: Sequence[int] | None = None, ancillas: Sequence[int] | None = None,
                k: int | None = None, mbu: bool = False, tol: float = 1e-12,
                indicators: str = "auto") -> Circuit:
    """D with one quadratic class indicator per energy class
    (:func:`class_indicators`, don't-cares on unphysical codes) and
    q_c = (i - c)^2 computed once (L1c2).  Per class j: a_j in {0, 1} (0 iff
    |z| = e_j), diag(e^{i alpha_j}, 1, 1) on a_j, and for c = 1, 2:
    h = a_j + q_c (two SUM; 0 iff a_j = 0 and i = c), diag(e^{i beta_jc}, 1, 1)
    on h, undo.  Same 3K single-level angles as 'flags'.  ``mbu``: every
    ancilla is cleared by Fourier measurement with Clifford corrections
    (:mod:`qnu.ftmbu`; deferred form, cost on ``ftmbu.realize``); otherwise
    by exact inverses.  T (11 modes): 36 with mbu, 72 without (flags: 1002).

    ``indicators`` (K20, :func:`flagsq_plan`): where some class has no rank
    <= 1 indicator (20-mode flux, 28-mode full) 'auto' first computes shared
    features f_k = L_k(z)^2 on extra ancillas (one C'(X) each; cleared at the
    end by inverse or MBU with a Clifford quadratic-phase correction) and
    uses indicators affine in (z, f).  11 modes: unchanged."""
    from . import ftmbu as FM
    W = 1 + 2 * n
    feats, inds = flagsq_plan(modes, n, indicators)
    na = 5 + len(feats)
    wires = list(range(W)) if wires is None else list(wires)
    anc = list(range(W, W + na)) if ancillas is None else list(ancillas)
    if len(anc) < na:
        raise ValueError(f"need {na} ancillas")
    q_w, u, a, h = anc[:2], anc[2], anc[3], anc[4]
    fw, zw = wires[0], wires[1:]
    f_w = anc[5:na]
    feat_inds = [("bin1", 1, q, (0,) * len(zw), 0) for q in feats]   # f_k += L_k(z)^2
    m2 = mass_spectrum(params)
    classes = energy_classes(modes)
    betas = [[-t * (m2[c] - m2[0]) / (2 * e) for c in (1, 2)] for e, _ in classes]
    used_c = [c for c in (1, 2) if any(abs(np.angle(np.exp(1j * b[c - 1]))) > tol for b in betas)]
    C = Circuit(k)
    qc = {}
    for c in used_c:
        w_ = q_w[c - 1]
        qc[c] = w_
        FL._sq_into(C, fw, c, w_, k)                               # q_c = (i - c)^2
    for fi, wf in zip(feat_inds, f_w):
        _ind_value_circuit(C, fi, zw, wf, k)                      # f_k = L_k(z)^2
    vw = list(zw) + list(f_w)                                       # indicator variables
    for (e, idx), ind in zip(classes, inds):
        comp = Circuit(k)
        if ind[0] in ("u0", "u1"):
            _ind_value_circuit(comp, ind, vw, u, k)               # u (0 iff class)
            comp.extend(bc.cprime_x_p9(u, a, k))                  # a = u^2
        else:
            _ind_value_circuit(comp, ind, vw, a, k)
        C.extend(comp)
        al = -t * (e + m2[0] / (2 * e))
        if abs(np.angle(np.exp(1j * al))) > tol:
            C.gate(qs.phase([al, 0.0, 0.0]), [a], label="Rz(class)")
        for c in used_c:
            b = betas[classes.index((e, idx))][c - 1]
            if abs(np.angle(np.exp(1j * b))) <= tol:
                continue
            hc = Circuit(k).gate(SUM, [a, h], label="SUM").gate(SUM, [qc[c], h], label="SUM")
            C.extend(hc)
            C.gate(qs.phase([b, 0.0, 0.0]), [h], label="Rz(mass)")
            C.extend(hc.inverse())
        if not mbu:
            C.extend(comp.inverse())
            continue
        if ind[0] in ("u0", "u1"):
            C.extend(FM.mbu_clear(a, lambda mm: Circuit(k).gate(
                FM._wdiag(lambda x, mm=mm: -mm * x * x), [u], label="fix:mbu"), k))
            C.extend(FM.mbu_clear(u, lambda mm, ind=ind: _ind_phase(ind, vw, -mm, k), k))
        else:
            C.extend(FM.mbu_clear(a, lambda mm, ind=ind: _ind_phase(ind, vw, -mm, k), k))
    for fi, wf in reversed(list(zip(feat_inds, f_w))):
        if mbu:
            C.extend(FM.mbu_clear(wf, lambda mm, fi=fi: _ind_phase(fi, zw, -mm, k), k))
        else:
            _ind_value_circuit(C, fi, zw, wf, k, sign=-1)
    for c in reversed(used_c):
        if mbu:
            C.extend(FM.mbu_clear(qc[c], lambda mm, c=c: FM._qp([(fw, c, -mm)], k), k))
        else:
            FL._sq_into(C, fw, c, qc[c], k, sign=-1)
    return C


# ----------------------------------------------------------------------------
# the full step
# ----------------------------------------------------------------------------
DESIGNS = ("identity", "walk", "flags", "flagsq")


def kinetic_diag(modes: Sequence, params: Params, t: float, n: int | None = None, *,
                 design: str = "walk", wires: Sequence[int] | None = None,
                 ancillas: Sequence[int] | None = None, k: int | None = None,
                 walk: KineticWalk | None = None, mbu: bool = False,
                 indicators: str = "auto") -> Circuit:
    """The mass-basis diagonal D(t) on (mass index, z) by ``design``
    (``mbu``, ``indicators``: design 'flagsq' only)."""
    n = grid.n_trits_needed(modes) if n is None else n
    if design == "identity":
        return diag_identity(modes, params, t, n, wires=wires, k=k)
    if design == "walk":
        return diag_walk(modes, params, t, n, walk=walk, wires=wires, k=k)
    if design == "flags":
        return diag_flags(modes, params, t, n, wires=wires, ancillas=ancillas, k=k)
    if design == "flagsq":
        return diag_flagsq(modes, params, t, n, wires=wires, ancillas=ancillas, k=k, mbu=mbu,
                           indicators=indicators)
    raise ValueError(f"design must be one of {DESIGNS}")


def kinetic_step(modes: Sequence, params: Params, t: float, n: int | None = None, *,
                 design: str = "walk", wires: Sequence[int] | None = None,
                 ancillas: Sequence[int] | None = None, k: int | None = None,
                 walk: KineticWalk | None = None, mass_basis: bool = False,
                 mbu: bool = False, indicators: str = "auto") -> Circuit:
    """U_kin(t) = U_PMNS D(t) U_PMNS^dag on one neutrino register
    (``wires`` = [flavor, zx..., zy...], default 0..2n).  ``mass_basis=True``
    returns D alone (the per-Trotter-step cost when the whole simulation runs
    in the mass basis, see module docstring)."""
    n = grid.n_trits_needed(modes) if n is None else n
    wires = list(range(1 + 2 * n)) if wires is None else list(wires)
    D = kinetic_diag(modes, params, t, n, design=design, wires=wires,
                     ancillas=ancillas, k=k, walk=walk, mbu=mbu, indicators=indicators)
    if mass_basis:
        return D
    C = pmns_circuit(params, wires[0], k, dagger=True)
    C.extend(D)
    return C.extend(pmns_circuit(params, wires[0], k))




# ----------------------------------------------------------------------------
# verification helper (sparse, any number of ancillas)
# ----------------------------------------------------------------------------
def verify_sparse(C: Circuit, modes: Sequence, U_target: np.ndarray, n: int, k: int, *,
                  inputs: Sequence[int] | None = None, wires: Sequence[int] | None = None) -> dict:
    """Column-by-column check of a one-neutrino circuit C on k qutrits (register
    on ``wires``, default 0..2n; every other wire a |0> ancilla) against the
    physical-space target U_target (3M x 3M, e.g. evolution.U_kin_1).

    For each physical input s (default: all), the output of C on |s>|0..0> is
    simulated exactly (:func:`qnu.flavor.apply_sparse`).  Returns
    {'max_err': max |out - V U_target e_s| over all register amplitudes
    (global phase NOT fitted), 'leak': max norm^2 outside (ancillas = 0,
    physical z) i.e. on dirty ancillas or unphysical codes, 'n_inputs'}."""
    W = 1 + 2 * n
    wires = list(range(W)) if wires is None else list(wires)
    phys = grid.physical_indices(modes, n)
    pos = {int(r): s for s, r in enumerate(phys)}
    X = physical_levels(modes, n)
    inputs = range(len(phys)) if inputs is None else inputs
    cols, leak = FL.restricted_columns(C, k, wires, [X[s] for s in inputs])
    err, lk = 0.0, leak
    for s, col in zip(inputs, cols):
        tgt = U_target[:, s]
        out = np.zeros(len(phys), dtype=complex)
        off = 0.0
        for idx, a in col.items():
            if idx in pos:
                out[pos[idx]] += a
            else:
                off += abs(a) ** 2
        lk = max(lk, off)
        err = max(err, float(np.max(np.abs(out - tgt))), math.sqrt(off))
    return {"max_err": err, "leak": lk, "n_inputs": len(list(inputs))}


__all__ = [
    "pmns_factors", "pmns_circuit", "mass_spectrum", "kinetic_phases", "physical_levels",
    "energy_classes", "distinct_phase_count", "diag_identity", "KineticWalk", "find_walk", "walk_for_rows",
    "walk_lower_bound", "rows_lower_bound", "walk_angles", "diag_walk", "flags_ancillas", "diag_flags",
    "class_indicators", "search_features", "feature_indicators", "INDICATOR_MODES", "flagsq_plan",
    "flagsq_ancillas", "diag_flagsq",
    "DESIGNS", "kinetic_diag", "kinetic_step", "verify_sparse",
]
