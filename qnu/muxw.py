"""C5w: a cheaper multiplexed-tree W and the (B) pair term built from it.

Additive to :mod:`qnu.stateprep` (design (i), ``build_W_mux``) and
:mod:`qnu.pairterm` (``pair_term_circuit(design='mux')``); the defaults there
are unchanged.  Everything here is exact (no approximation), checked by
simulation in ``tests/test_muxw.py`` and ``analysis/c5w``.

1. Half-line rotations (``lines='half'``)
-----------------------------------------
A uniformly controlled rotation of the tree is V^dag D V on the target with
D = exp(i F(c, t)) diagonal on (controls c, target t).  The old construction
uses F = theta(c) g(t), g = (-1/2, 1/2, 0): its Fourier lines (k, 1) and
(-k, 1) both carry the SAME real pair (Re, Im theta^(k)), so every line gate
(a general diagonal with two free phases) carries one real parameter.

Only F(c, 1) - F(c, 0) = theta(c) matters for the magnitudes the tree
prepares: the mean (F(c,0) + F(c,1))/2 is a phase on the branch c, and F(c, 2)
acts on the third eigenvector (level 2 for R01, which is empty; level 0 for
R12, a relative phase between level 0 and levels {1,2}).  Both are diagonal
in the computational basis of trits that are already set, so they only
multiply the leaf amplitudes by phases, which the final phase diagonal Phi
absorbs (it is fitted to arg fhat - arg(actual leaf amplitude), obtained by
simulating the tree).  With the constraint relaxed to one real number per
point, a line F_q(c, t) = v_q(t + q.c) (any real 3-vector v_q) contributes
u_q(q.c) with u_q(s) = v_q(s+1) - v_q(s), an arbitrary zero-mean function:
two real parameters per line.  The fit (:func:`fit_lines`, greedy in Hamming
order, as :func:`qnu.stateprep.fit_sparse_fourier`) therefore needs half the
lines of the old one.

2. One shared Phi for all layers (``phase='union'``)
---------------------------------------------------
Phi is diagonal in (Z, z1) and so commutes with every flavor stage M_j (which
is controlled on (Z, z1 = 0)).  If ONE Phi is fitted on the leaves of every
layer (different classes of a Z have disjoint leaves), then W_j = Phi T_j for
every layer j and

    prod_j W_j M_j W_j^dag = Phi [prod_j T_j M_j T_j^dag] Phi^dag:

Phi appears twice per pair term instead of twice per layer.

3. Shared flavor frame (``flavor_share=True``)
----------------------------------------------
The fitted flavor stage of :func:`qnu.pairterm.flavor_stage` is
relmap, B12, [z1 = 0 flag tree], h += (y - v)^2 - (b + 1)^2, D(label, h),
inverses.  relmap, B12 and the b-part of h act on the flavor wires and h only,
so they commute with the trees T_j and are applied once around all layers.

4. Free label offsets (``label_offsets=True``)
----------------------------------------------
Each layer's D only needs D(l, 1) - D(l, 0) = 0 and D(l, 2) - D(l, 0) = -theta
per physical label l: the offset alpha_j(l) = D(l, 0) is a Z-only phase, which
commutes with everything in the pair term.  The sum c(Z) = -sum_j alpha_j is
removed once, merged into the closing Phi (its Z-only lines are mostly
already in Phi's support).

5. Depth (``n_pivots``)
-----------------------
A line walk adds q.c into one pivot, so its SUMs are serial.  With
``n_pivots = r`` the target is copied into r - 1 clean ancillas (one SUM
each), the lines are split over the r pivots and the r closed walks run
interleaved (a control feeds one pivot per layer), then the copies are
uncomputed.  Costs 2(r - 1) SUM plus the extra closing steps, and lowers the
two-qutrit depth.

6. Grid reflections (``sym='y'`` or ``'xy'``)
--------------------------------------------
|fhat_Z| is invariant under z_a -> -z_a (f(Rp, Rq) = conj f(p, q) for the
y reflection, -conj f for x), and the class structure and lambda are too.
S computes f_a = [Z_a < 0] into a clean ancilla (a fitted shift lookup on
the Z_a trits, 4-6 SUM) and negates the Z_a and z1_a trits controlled on f_a
(2 SUM per trit); in that frame only Z with Z_a >= 0 occur, so the trees and
the flavor labels serve about half (y) or a quarter (xy) of the blocks.  Phi
(the conjugated phases) stays outside S, in the original frame.  S and
S^dag sit once per pair term, around all layers.

7. Value-aware fits (``fit='best'``) and order search (``order='search'``)
-------------------------------------------------------------------------
The angles of one multiplexed rotation take only 2-3 distinct values on the
11-mode grid (few |fhat| patterns).  The rank-greedy fit ignores the values;
OMP (:func:`omp_blocks`) picks lines by residual reduction and is much
sparser but may pick high-weight lines; 'best' keeps the cheapest SUM walk
among the rank fit and OMP capped at weight 1, 2, ....  'search' builds the
tree for every z1-trit order and keeps the cheapest.

8. Single-level line gates (``line_gate='single'``)
--------------------------------------------------
For the fault-tolerant count: v_q restricted to one nonzero level (a
single-level phase diag(1, 1, e^{ix}) up to level order).  One real parameter
per line, so twice the lines of ``'half'``, but every walk phase is a
single-level phase (C5g).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from . import grid
from . import qutrit_sim as qs
from . import stateprep as SP
from . import flavor as fl
from .qutrit_sim import Circuit, SUM, SUM_DAG

__all__ = ["fit_lines", "line_walk", "build_tree", "search_tree", "leaf_amplitudes", "fit_phase",
           "reflection_circuit",
           "build_W_mux2", "TreeInfo", "pair_term_mux2",
           "flag_support", "flag_forms", "support_flag", "junction_merge",
           "prune_label_free", "inert_terms", "frame_map", "frame_circuit", "framed_terms",
           "flag_tree_search", "inactive_ok"]

TOL = 1e-12

# ----------------------------------------------------------------------------
# C5i: transform engine for the OMP fits (opt-in; default 'dense' = unchanged)
# ----------------------------------------------------------------------------
# Every OMP candidate here is a character block on Z_3^m (a Fourier line), so
# the products the greedy loop needs (block^T v for all candidates, and the
# Gram blocks) are character sums sum_i v_i w^(q . c_i) for all q at once: one
# m-dimensional FFT of size 3^m per product instead of K x N dense work, and no
# (K, N, w) block array.  The projected Gram blocks are kept incrementally
# (G_k -= c_k c_k^T per new basis vector); block^T res needs no projection
# because res is orthogonal to the basis.  Same candidates, weights and tie
# rule as :func:`omp_blocks`; the final least-squares solve and the exactness
# check are unchanged.
OMP_ENGINE = "dense"
FFT_MAX_M = 15


def set_omp_engine(name: str) -> str:
    """Select the OMP engine ('dense': :func:`omp_blocks`, the default;
    'fft': :func:`_omp_fft`).  Returns the previous engine."""
    global OMP_ENGINE
    if name not in ("dense", "fft"):
        raise ValueError(name)
    old, OMP_ENGINE = OMP_ENGINE, name
    return old


_W3 = np.exp(2j * np.pi / 3)


def _flat(Q, m: int) -> np.ndarray:
    """C-order flat index of rows of Q in (3,)*m."""
    Q = np.asarray(Q, dtype=np.int64).reshape(-1, m)
    return (Q % 3) @ (3 ** np.arange(m - 1, -1, -1, dtype=np.int64))


def _char_sums(flat_pts: np.ndarray, wts: np.ndarray, m: int) -> np.ndarray:
    """g(q) = sum_i wts[i] w^(q . c_i) for every q in Z_3^m (flat C order),
    c_i the point with flat index flat_pts[i]."""
    h = np.zeros(3 ** m, dtype=complex)
    np.add.at(h, flat_pts, wts)
    if m == 0:
        return h
    return (np.fft.ifftn(h.reshape((3,) * m)) * 3 ** m).reshape(-1)


def _omp_fft(trans, gram0, col_of, y, *, weights=None, tol: float = 1e-9, fixed=None,
             dead_rel: float = 1e-10) -> list:
    """:func:`omp_blocks` with implicit blocks: ``trans(v)`` = (K, w) array of
    block_k^T v, ``gram0`` = (K, w, w) Gram blocks, ``col_of(k)`` = (N, w)
    columns of block k.  Candidates whose projected Gram trace fell below
    ``dead_rel`` x the original (in the span, up to rounding) are skipped."""
    G = np.array(gram0, dtype=float)
    K, w = G.shape[:2]
    y = np.asarray(y, dtype=float)
    N = len(y)
    scale = max(1.0, float(np.linalg.norm(y)))
    tr0 = np.maximum(np.trace(G, axis1=1, axis2=2), 1.0)
    res = y.copy()
    nQ = 0
    basis = []

    def add(u):
        nonlocal res, nQ
        res = res - u * (u @ res)
        c = trans(u)
        G[...] -= c[:, :, None] * c[:, None, :]
        nQ += 1

    def orth(cols):
        for c in np.asarray(cols, dtype=float).T:
            r = c.copy()
            for _ in range(2):
                for u in basis:
                    r = r - u * (u @ r)
            nr = np.linalg.norm(r)
            if nr > 1e-10 * max(1.0, np.linalg.norm(c)):
                u = r / nr
                basis.append(u)
                add(u)
    if fixed is not None and np.size(fixed):
        orth(np.asarray(fixed, dtype=float).reshape(N, -1))
    wts = np.zeros(K) if weights is None else np.asarray(weights, dtype=float)
    sel = []
    taken = np.zeros(K, dtype=bool)
    while True:
        rn = np.linalg.norm(res)
        if rn <= tol * scale:
            return sel
        if nQ >= N:
            raise RuntimeError("omp: full rank without an exact fit")
        red = _block_reduction(G, trans(res))
        red[np.trace(G, axis1=1, axis2=2) <= dead_rel * tr0] = 0.0
        red[taken] = 0.0
        best = red.max()
        if best <= (tol * scale) ** 2:
            raise RuntimeError("omp: no candidate reduces the residual")
        ok = np.where(red >= best * (1 - 1e-9) - 1e-18)[0]
        pick = int(ok[np.lexsort((ok, wts[ok]))][0])
        sel.append(pick)
        taken[pick] = True
        orth(col_of(pick))


def _lines_fft_ops(Pc, t1, t0, m, Qs):
    """(trans, gram0, col_of) of the line blocks (columns r = 1, 2:
    [t1 + q.c = r] - [t0 + q.c = r]) for the candidates Qs (K, m), rows at
    the points Pc (nC, m)."""
    fp = _flat(Pc, m)
    idx = _flat(Qs, m)
    e1 = _W3 ** t1 - _W3 ** t0

    def trans(v):
        g = _char_sums(fp, v * e1, m)[idx]
        return np.stack([(2.0 / 3.0) * np.real(_W3 ** (-r) * g) for r in (1, 2)], -1)

    def S(wv, t, r):   # sum_i wv_i [t_i + q.c_i = r], every candidate q
        g = _char_sums(fp, wv * _W3 ** t, m)[idx]
        return (wv.sum() + 2.0 * np.real(_W3 ** (-r) * g)) / 3.0
    d = (t1 - t0) % 3
    one = np.ones(len(t1))
    G = np.zeros((len(Qs), 2, 2))
    for a_, r in enumerate((1, 2)):
        for b_, rp in enumerate((1, 2)):
            v = -S((d == (r - rp) % 3).astype(float), t1, r) \
                - S((d == (rp - r) % 3).astype(float), t1, rp)
            if r == rp:
                v = v + S(one, t1, r) + S(one, t0, r)
            G[:, a_, b_] = v

    def col_of(k):
        s = (Pc @ Qs[k]) % 3
        return np.stack([((t1 + s) % 3 == r).astype(float) - ((t0 + s) % 3 == r).astype(float)
                         for r in (1, 2)], 1)
    return trans, G, col_of


def _fourier_fft_ops(P, m, Qs):
    """(trans, gram0, col_of) of the (cos, sin) character blocks of
    :func:`fit_fourier_omp` for the candidates Qs at the points P."""
    fp = _flat(P, m)
    idx = _flat(Qs, m)
    N = len(P)

    def trans(v):
        g = _char_sums(fp, v, m)[idx]
        return np.stack([g.real, g.imag], -1)
    g1 = _char_sums(fp, np.ones(N), m)[idx]
    G = np.zeros((len(Qs), 2, 2))
    G[:, 0, 0] = (N + g1.real) / 2
    G[:, 1, 1] = (N - g1.real) / 2
    G[:, 0, 1] = G[:, 1, 0] = -g1.imag / 2

    def col_of(k):
        ph = 2 * np.pi * ((P @ Qs[k]) % 3) / 3.0
        return np.stack([np.cos(ph), np.sin(ph)], 1)
    return trans, G, col_of


# ----------------------------------------------------------------------------
# line fits
# ----------------------------------------------------------------------------
def _all_chars(m: int, max_weight: int | None = None):
    """0, then every nonzero q in Z_3^m by Hamming weight, then lexicographic."""
    yield (0,) * m
    mw = m if max_weight is None else max_weight
    for w in range(1, mw + 1):
        for pos in itertools.combinations(range(m), w):
            for vals in itertools.product((1, 2), repeat=w):
                q = [0] * m
                for p_, v_ in zip(pos, vals):
                    q[p_] = v_
                yield tuple(q)


def fit_lines(points, cons, m: int, *, line_gate: str = "general", tol: float = 1e-9,
              max_weight: int | None = None, method: str = "rank") -> dict:
    """Lines {q: v_q (3-vector, v_q[0] = 0)} with

        F(c, t) = sum_q v_q[(t + q.c) mod 3],
        F(c_i, t1) - F(c_i, t0) = val   for every (i, t1, t0, val) in ``cons``,

    c_i = points[i] in Z_3^m.  Lines are added greedily (q = 0 first, then by
    Hamming weight) while they raise the rank; ``line_gate='single'``: each
    line carries one nonzero level of v_q (the level with the largest rank
    gain), i.e. a single-level phase gate.  ``method='omp'``: value-aware
    greedy (:func:`omp_blocks`) over all lines up to ``max_weight``; it
    exploits repeated angle values (few distinct |fhat| patterns) and is
    usually much sparser.  Exact (raises if not).

    Memoized on the exact inputs and the OMP engine (the tree searches refit
    the same levels for many orders); every call returns fresh arrays, and a
    failing fit raises again."""
    P = np.asarray(points, dtype=np.int64).reshape(-1, m)
    c = np.asarray([tuple(x) for x in cons], dtype=float).reshape(-1, 4)
    key = (P.shape, P.tobytes(), c.tobytes(), int(m), line_gate, float(tol), max_weight, method,
           OMP_ENGINE)
    hit = _FIT_MEMO.get(key)
    if hit is None:
        try:
            hit = (True, _fit_lines(points, cons, m, line_gate=line_gate, tol=tol,
                                    max_weight=max_weight, method=method))
        except RuntimeError as e:
            hit = (False, str(e))
        if len(_FIT_MEMO) >= 8192:
            _FIT_MEMO.clear()
        _FIT_MEMO[key] = hit
    ok, val = hit
    if not ok:
        raise RuntimeError(val)
    return {q: np.array(v, copy=True) for q, v in val.items()}


_FIT_MEMO: dict = {}


def _fit_lines(points, cons, m: int, *, line_gate: str = "general", tol: float = 1e-9,
               max_weight: int | None = None, method: str = "rank") -> dict:
    P = np.asarray(points, dtype=np.int64).reshape(-1, m)
    nC = len(cons)
    y = np.array([c[3] for c in cons], dtype=float)
    ci = np.array([c[0] for c in cons], dtype=np.int64)
    t1 = np.array([c[1] for c in cons], dtype=np.int64)
    t0 = np.array([c[2] for c in cons], dtype=np.int64)
    if method == "omp":
        return _fit_lines_omp(P, ci, t1, t0, y, m, line_gate, max_weight)
    if method == "best":
        return _fit_lines_best(points, cons, m, line_gate, max_weight)
    if method == "best_rot":   # C5k: fewest line gates (rotations) first, then SUM
        return _fit_lines_best(points, cons, m, line_gate, max_weight, key="rot")
    Q = np.zeros((nC, 0))

    def gain(col):
        r = col - Q @ (Q.T @ col)
        r = r - Q @ (Q.T @ r)
        return r, np.linalg.norm(r)

    sel, cols = [], []
    for q in _all_chars(m, max_weight):
        if Q.shape[1] >= nC:
            break
        s = (P[ci] @ np.array(q)) % 3
        cand = []
        for r in (1, 2):
            col = ((t1 + s) % 3 == r).astype(float) - ((t0 + s) % 3 == r).astype(float)
            cand.append((r, col))
        if line_gate == "single":
            best = None
            for r, col in cand:
                rr, nr = gain(col)
                if nr > tol * max(1.0, np.linalg.norm(col)) and (best is None or nr > best[2]):
                    best = (r, rr, nr, col)
            if best is not None:
                Q = np.hstack([Q, (best[1] / best[2])[:, None]])
                sel.append((q, (best[0],)))
                cols.append(best[3])
            continue
        used = []
        for r, col in cand:
            rr, nr = gain(col)
            if nr > tol * max(1.0, np.linalg.norm(col)):
                Q = np.hstack([Q, (rr / nr)[:, None]])
                used.append(r)
        if used:
            sel.append((q, (1, 2)))
            cols += [cand[0][1], cand[1][1]]
    if line_gate == "single" and Q.shape[1] < nC:
        # one level per line is not always enough: add the other level of a
        # line where it raises the rank (that line becomes a general phase,
        # 2 units in model (ii), the same as two single-level gates)
        lev = {q: lv[0] for q, lv in sel}
        for q, r0 in list(lev.items()):
            if Q.shape[1] >= nC:
                break
            r = 3 - r0
            s = (P[ci] @ np.array(q)) % 3
            col = ((t1 + s) % 3 == r).astype(float) - ((t0 + s) % 3 == r).astype(float)
            rr, nr = gain(col)
            if nr > tol * max(1.0, np.linalg.norm(col)):
                Q = np.hstack([Q, (rr / nr)[:, None]])
                sel.append((q, (r,)))
                cols.append(col)
    if Q.shape[1] < nC:
        raise RuntimeError("line fit did not reach full rank")
    A = np.array(cols).T if cols else np.zeros((nC, 0))
    x, *_ = np.linalg.lstsq(A, y, rcond=None)
    if nC and np.max(np.abs(A @ x - y)) > 1e-8 * max(1.0, np.max(np.abs(y))):
        raise RuntimeError("line fit is not exact")
    out = {}
    i = 0
    for q, lv in sel:
        v = out.get(q, np.zeros(3)).copy()
        for r in lv:
            v[r] = x[i]
            i += 1
        if np.max(np.abs(v)) > 1e-14:
            out[q] = v
    return out


def _block_reduction(G, b):
    """b^T G^+ b for a stack of 1x1 or 2x2 Gram matrices (vectorized)."""
    w = G.shape[-1]
    eps = 1e-12
    if w == 1:
        g = G[:, 0, 0]
        return np.where(g > eps, b[:, 0] ** 2 / np.maximum(g, eps), 0.0)
    g00, g01, g11 = G[:, 0, 0], G[:, 0, 1], G[:, 1, 1]
    det = g00 * g11 - g01 ** 2
    tr = g00 + g11
    full = det > 1e-9 * np.maximum(tr, eps) ** 2
    r_full = (g11 * b[:, 0] ** 2 - 2 * g01 * b[:, 0] * b[:, 1] + g00 * b[:, 1] ** 2) \
        / np.where(full, det, 1.0)
    # rank one: the span is the larger column
    use0 = g00 >= g11
    gd = np.where(use0, g00, g11)
    bd = np.where(use0, b[:, 0], b[:, 1])
    r_one = np.where(gd > eps, bd ** 2 / np.maximum(gd, eps), 0.0)
    return np.where(full, r_full, r_one)


def omp_blocks(blocks, y, *, weights=None, tol: float = 1e-9, fixed=None, exclusive=None) -> list:
    """Greedy exact sparse solve of y = sum_b A_b x_b over column blocks
    (orthogonal matching pursuit with block columns): ``blocks`` is an array
    (K, N, w) of K candidate blocks; at each step add the block that removes
    the most residual norm (ties within ``tol``: the smallest ``weights``,
    then the lowest index), until the residual vanishes.  ``fixed``: (N, f)
    columns that are always in the model (e.g. free offsets); ``exclusive``:
    (K,) ids, at most one block per id is chosen.  Returns the
    list of chosen block indices (raises if no exact solution)."""
    B = np.array(blocks, dtype=float)          # projected in place
    K, N, w = B.shape
    y = np.asarray(y, dtype=float)
    scale = max(1.0, float(np.linalg.norm(y)))
    res = y.copy()
    nQ = 0

    def add(u):
        nonlocal res, nQ
        res = res - u * (u @ res)
        B[...] -= np.einsum("n,kw->knw", u, np.einsum("n,knw->kw", u, B))
        nQ += 1
    basis = []

    def orth(cols):
        for c in np.asarray(cols, dtype=float).T:
            r = c.copy()
            for _ in range(2):
                for u in basis:
                    r = r - u * (u @ r)
            nr = np.linalg.norm(r)
            if nr > 1e-10 * max(1.0, np.linalg.norm(c)):
                u = r / nr
                basis.append(u)
                add(u)
    if fixed is not None and np.size(fixed):
        orth(np.asarray(fixed, dtype=float).reshape(N, -1))
    wts = np.zeros(K) if weights is None else np.asarray(weights, dtype=float)
    sel = []
    taken = np.zeros(K, dtype=bool)
    orig = np.asarray(blocks, dtype=float)
    while True:
        rn = np.linalg.norm(res)
        if rn <= tol * scale:
            return sel
        if nQ >= N:
            raise RuntimeError("omp: full rank without an exact fit")
        G = np.einsum("knw,knv->kwv", B, B)
        bvec = np.einsum("knw,n->kw", B, res)
        red = _block_reduction(G, bvec)
        red[taken] = 0.0
        best = red.max()
        if best <= (tol * scale) ** 2:
            raise RuntimeError("omp: no candidate reduces the residual")
        ok = np.where(red >= best * (1 - 1e-9) - 1e-18)[0]
        pick = int(ok[np.lexsort((ok, wts[ok]))][0])
        sel.append(pick)
        taken[pick] = True
        if exclusive is not None:
            taken[np.asarray(exclusive) == exclusive[pick]] = True
        orth(orig[pick])

def walk_cost(lines: dict, m: int) -> int:
    """SUM count of the closed walk through the lines (as :func:`line_walk`)."""
    pts = [q for q in lines if any(q)]
    if not pts:
        return 0
    return len(SP.tsp_walk(pts, m)) - 1


def _fit_lines_best(points, cons, m, line_gate, max_weight, key: str = "sum"):
    """The cheapest walk among the rank fit and OMP fits capped at weight
    1, 2, ... (each exact).  ``key='rot'`` (C5k): the fewest line gates
    (synthesized rotations), then the cheapest walk."""
    mw = m if max_weight is None else max_weight
    cands = [fit_lines(points, cons, m, line_gate=line_gate, max_weight=max_weight)]
    for w in range(1, mw + 1):
        try:
            cands.append(fit_lines(points, cons, m, line_gate=line_gate, max_weight=w,
                                   method="omp"))
        except RuntimeError:
            continue
    if key == "rot":   # only fits exact to 1e-11 (a sparse OMP fit can pass at ~1e-9)
        good = [L for L in cands if _line_residual(L, points, cons, m) <= RES_TOL_ROT] or cands[:1]
        return min(good, key=lambda L: (len(L), walk_cost(L, m)))
    return min(cands, key=lambda L: (walk_cost(L, m), len(L)))


RES_TOL_ROT = 1e-11


def _line_residual(lines: dict, points, cons, m: int) -> float:
    """max |F(c_i, t1) - F(c_i, t0) - val| over the constraints, relative to
    max(1, max |val|)."""
    if not cons:
        return 0.0
    P = np.asarray(points, dtype=np.int64).reshape(-1, m)
    ci = np.array([c[0] for c in cons], dtype=np.int64)
    t1 = np.array([c[1] for c in cons], dtype=np.int64)
    t0 = np.array([c[2] for c in cons], dtype=np.int64)
    y = np.array([c[3] for c in cons], dtype=float)
    d = -y
    for q, v in lines.items():
        s = (P[ci] @ np.array(q, dtype=np.int64)) % 3
        v = np.asarray(v, dtype=float)
        d = d + v[(t1 + s) % 3] - v[(t0 + s) % 3]
    return float(np.max(np.abs(d)) / max(1.0, float(np.max(np.abs(y)))))


def _fit_lines_omp(P, ci, t1, t0, y, m, line_gate, max_weight):
    nC = len(y)
    if nC == 0 or np.max(np.abs(y)) < 1e-14:
        return {}
    cands = list(_all_chars(m, max_weight))
    Qs = np.array(cands, dtype=np.int64).reshape(-1, m)
    if OMP_ENGINE == "fft" and line_gate != "single" and m <= FFT_MAX_M:   # C5i
        trans, G0, col_of = _lines_fft_ops(P[ci], t1, t0, m, Qs)
        wts = np.array([sum(1 for v in q if v) for q in cands], dtype=float)
        sel = _omp_fft(trans, G0, col_of, y, weights=wts)
        A = np.concatenate([col_of(i) for i in sel], 1)
        x, *_ = np.linalg.lstsq(A, y, rcond=None)
        if np.max(np.abs(A @ x - y)) > 1e-8 * max(1.0, np.max(np.abs(y))):
            raise RuntimeError("omp line fit is not exact")
        out: dict = {}
        for i, b_ in enumerate(sel):
            v = out.setdefault(cands[b_], np.zeros(3))
            v[1] += x[2 * i]
            v[2] += x[2 * i + 1]
        return {q: v for q, v in out.items() if np.max(np.abs(v)) > 1e-14}
    S = (P[ci] @ Qs.T) % 3                                   # (nC, K)
    cols = []
    for r in (1, 2):
        cols.append((((t1[:, None] + S) % 3 == r).astype(float)
                     - ((t0[:, None] + S) % 3 == r).astype(float)))
    if line_gate == "single":
        blocks = np.concatenate([cols[0].T[:, :, None], cols[1].T[:, :, None]], 0)
        keys = [(q, 1) for q in cands] + [(q, 2) for q in cands]
    else:
        blocks = np.stack([cols[0].T, cols[1].T], -1)           # (K, nC, 2)
        keys = [(q, None) for q in cands]
    wts = np.array([sum(1 for v in q if v) for q, _ in keys], dtype=float)
    excl = np.array([hash(q) for q, _ in keys]) if line_gate == "single" else None
    sel = omp_blocks(blocks, y, weights=wts, exclusive=excl)
    A = np.concatenate([blocks[i] for i in sel], 1)
    x, *_ = np.linalg.lstsq(A, y, rcond=None)
    if np.max(np.abs(A @ x - y)) > 1e-8 * max(1.0, np.max(np.abs(y))):
        raise RuntimeError("omp line fit is not exact")
    out: dict = {}
    i = 0
    for b_ in sel:
        q, lv = keys[b_]
        v = out.setdefault(q, np.zeros(3))
        if lv is None:
            v[1] += x[i]
            v[2] += x[i + 1]
            i += 2
        else:
            v[lv] += x[i]
            i += 1
    return {q: v for q, v in out.items() if np.max(np.abs(v)) > 1e-14}


def _lines_to_F(lines: dict, m: int) -> np.ndarray:
    """F(c, t) on the full grid (3,)*(m+1) (for checks)."""
    grid_c = np.array(list(itertools.product(range(3), repeat=m)), dtype=np.int64).reshape(-1, m)
    F = np.zeros((len(grid_c), 3))
    for q, v in lines.items():
        s = (grid_c @ np.array(q)) % 3
        for t in range(3):
            F[:, t] += v[(t + s) % 3]
    return F.reshape((3,) * m + (3,))


# ----------------------------------------------------------------------------
# line walks (with optional pivot copies for depth)
# ----------------------------------------------------------------------------
def _tour(points: list, m: int) -> list:
    return SP.tsp_walk(points, m) if points else [(0,) * m]


def _walk_ops(path, ctrl, piv, th, label):
    """[(kind, payload)] of one closed walk: ('sum', (ctrl_wire, piv, gate)) or
    ('ph', (piv, vec))."""
    ops = []
    done = set()
    for i, q in enumerate(path):
        if i > 0:
            prv = path[i - 1]
            j = next(jj for jj in range(len(q)) if prv[jj] != q[jj])
            g = SUM if (q[j] - prv[j]) % 3 == 1 else SUM_DAG
            ops.append(("sum", (ctrl[j], piv, g)))
        if q in th and q not in done:
            ops.append(("ph", (piv, th[q])))
            done.add(q)
    return ops


def line_walk(lines: dict, ctrl: Sequence[int], target: int, k: int, *, label: str = "rot:Ph",
              n_pivots: int = 1, anc: Sequence[int] = ()) -> Circuit:
    """exp(i sum_q v_q[(t + q.c) mod 3]) on (ctrl, target) as SUM walk(s).

    ``n_pivots`` > 1: the target is copied (SUM) into n_pivots - 1 clean
    ancillas from ``anc``; the lines are split into contiguous chunks of the
    tour and walked on the copies in parallel (interleaved op order, so the
    ASAP depth sees the parallelism), then the copies are uncomputed."""
    ctrl = [int(c) for c in ctrl]
    m = len(ctrl)
    C = Circuit(k)
    th = {tuple(int(x) for x in q): np.asarray(v, dtype=float) for q, v in lines.items()}
    zero = (0,) * m
    if zero in th:
        C.gate(qs.phase(list(th[zero])), [target], label=label)
        th.pop(zero)
    if not th:
        return C
    r = max(1, min(int(n_pivots), len(th), 1 + len(anc)))
    pts = sorted(th)
    if r == 1:
        path = _tour(pts, m)
        for kind, pl in _walk_ops(path, ctrl, target, th, label):
            if kind == "sum":
                c_, p_, g = pl
                C.gate(g, [c_, p_], label="SUM" if g is SUM else "SUM^dag")
            else:
                C.gate(qs.phase(list(pl[1])), [pl[0]], label=label)
        return C
    # split the single tour into r chunks of consecutive points
    full = _tour(pts, m)
    order = []
    for q in full:
        if q in th and q not in order:
            order.append(q)
    sz = math.ceil(len(order) / r)
    chunks = [order[i * sz:(i + 1) * sz] for i in range(r)]
    chunks = [c for c in chunks if c]
    pivs = [target] + [int(a) for a in anc[:len(chunks) - 1]]
    for p_ in pivs[1:]:
        C.gate(SUM, [target, p_], label="SUM")
    seqs = []
    for ch, p_ in zip(chunks, pivs):
        path = _tour(ch, m)
        seqs.append(_walk_ops(path, ctrl, p_, {q: th[q] for q in ch}, label))
    # interleave: round robin, one op per walk per round
    idx = [0] * len(seqs)
    while any(idx[i] < len(seqs[i]) for i in range(len(seqs))):
        for i, s in enumerate(seqs):
            if idx[i] < len(s):
                kind, pl = s[idx[i]]
                idx[i] += 1
                if kind == "sum":
                    c_, p_, g = pl
                    C.gate(g, [c_, p_], label="SUM" if g is SUM else "SUM^dag")
                else:
                    C.gate(qs.phase(list(pl[1])), [pl[0]], label=label)
    for p_ in pivs[1:]:
        C.gate(SUM_DAG, [target, p_], label="SUM^dag")
    return C


# ----------------------------------------------------------------------------
# the tree
# ----------------------------------------------------------------------------
@dataclass
class TreeInfo:
    order: list
    lines: list = field(default_factory=list)       # (name, n_points, n_lines)
    extra: dict = field(default_factory=dict)


def _tree_points(terms, order, lev):
    pts01, v01, pts12, v12 = [], [], [], []
    for t in terms:
        P = np.abs(t.amps) ** 2
        groups: dict = {}
        for c, p in zip(t.codes, P):
            key = tuple(c[o] for o in order[:lev])
            groups.setdefault(key, np.zeros(3))[c[order[lev]]] += p
        for key, p3 in groups.items():
            if p3.sum() <= SP.TOL:
                continue
            t1, t2 = SP._split_angles(p3)
            pts01.append(t.zcode + key)
            v01.append(t1)
            if (p3[1] + p3[2]) / p3.sum() > SP.TOL:
                pts12.append(t.zcode + key)
                v12.append(t2)
    return pts01, v01, pts12, v12


def build_tree(terms, layout: SP.Layout, order=None, *, lines: str = "half",
               line_gate: str = "general", n_pivots: int = 1, anc: Sequence[int] = (),
               max_weight: int | None = None, fit: str = "rank",
               classical: bool = False) -> tuple:
    """The magnitude tree T of design (i): T|Z, 0> = sum |fhat_Z(z1)| e^{i junk} |Z, z1>.
    ``lines='full'``: the old rotations (F = theta g, no junk; then T|Z,0> is
    real and nonnegative); ``'half'``: :func:`fit_lines` with one constraint
    per point.  ``classical=True`` (C5k2, ``lines='half'`` only): a block whose
    angles are all 0 or pi on its points is a classical step and is built in
    exact Clifford+T without V gates (:func:`classical_level`).  Returns
    (Circuit, TreeInfo)."""
    if any(any(t.ref) for t in terms):
        raise ValueError("the tree needs the all-zero reference")
    nz1 = len(layout.z1)
    if isinstance(order, str):
        if order != "search":
            raise ValueError(order)
        return search_tree(terms, layout, lines=lines, line_gate=line_gate, n_pivots=n_pivots,
                           anc=anc, max_weight=max_weight, fit=fit)
    order = SP.best_tree_order(terms, nz1) if order is None else list(order)
    Zw = list(layout.Z)
    info = TreeInfo(list(order))
    C = Circuit(layout.k)
    pi2 = math.pi / 2
    g = np.array([-0.5, 0.5, 0.0])
    for lev in range(nz1):
        tw = layout.z1[order[lev]]
        pre = [layout.z1[o] for o in order[:lev]]
        m = len(Zw) + lev
        pts01, v01, pts12, v12 = _tree_points(terms, order, lev)
        plan = None
        if classical and lines == "half":
            plan = classical_level(pts01, v01, pts12, v12, m, n_anc=len(anc))
        if plan is not None and plan["pre"] is not None:   # C5k2: target += f(c) or h(c)
            start = len(C.ops)
            C.extend(plan["pre"](Zw + pre, tw, layout.k))
            info.lines.append((f"L{lev}C{plan['kind']}", len(pts01), plan["sq_pre"]))
            info.extra.setdefault("blocks", []).append({"start": start, "tw": tw, "classical": True})
        for (j, kk), pts, vals in (((0, 1), pts01, v01), ((1, 2), pts12, v12)):
            if not pts or (plan is not None and (j, kk) in plan["skip"]):
                continue
            V = SP.rotation_eig(j, kk)
            D = np.diag(np.exp(1j * np.array([pi2 * (l == kk) for l in range(3)])))
            Vt = D @ V
            start = len(C.ops)
            C.gate(Vt.conj().T, [tw], label="fix:V^dag")
            if lines == "full":
                th, sup = SP.fit_sparse_fourier(pts, vals, m, max_weight=max_weight)
                info.lines.append((f"L{lev}R{j}{kk}", len(pts), len(sup)))
                C.extend(SP.diagonal_walk(th[..., None] * g, Zw + pre + [tw], layout.k,
                                          label="rot:Ph"))
            else:
                cons = [(i, 1, 0, float(v)) for i, v in enumerate(vals)]
                L = fit_lines(pts, cons, m, line_gate=line_gate, max_weight=max_weight,
                              method=fit)
                info.lines.append((f"L{lev}R{j}{kk}", len(pts), len(L)))
                C.extend(line_walk(L, Zw + pre, tw, layout.k, n_pivots=n_pivots, anc=anc))
                # C5h: record the block (for junction merges)
                info.extra.setdefault("blocks", []).append(
                    {"start": start, "tw": tw, "rot": (j, kk), "ctrl": list(Zw + pre),
                     "lines": L, "Vt": Vt})
            C.gate(Vt, [tw], label="fix:V")
        if plan is not None and plan["post"] is not None:   # C5k2: t -> -t iff g(c) = 1
            start = len(C.ops)
            C.extend(plan["post"](Zw + pre, tw, layout.k, list(anc[:2])))
            info.lines.append((f"L{lev}Cg", len(pts12), plan["sq_post"]))
            info.extra.setdefault("blocks", []).append({"start": start, "tw": tw, "classical": True})
    return C, info


# ----------------------------------------------------------------------------
# C5k2: classical tree levels (exact Clifford+T, no V gates)
# ----------------------------------------------------------------------------
def gf3_solve(A, y):
    """x with A x = y over F_3 (pivots in column order, free variables 0), or None."""
    A = np.asarray(A, dtype=np.int64) % 3
    y = np.asarray(y, dtype=np.int64) % 3
    n, m = A.shape
    M = np.concatenate([A, y[:, None]], 1)
    piv, r = [], 0
    for c in range(m):
        if r == n:
            break
        nz = np.nonzero(M[r:, c])[0]
        if not len(nz):
            continue
        i = r + int(nz[0])
        if i != r:
            M[[r, i]] = M[[i, r]]
        M[r] = (M[r] * M[r, c]) % 3          # a^-1 = a in F_3
        for i in np.nonzero(M[:, c])[0]:
            if i != r:
                M[i] = (M[i] - M[i, c] * M[r]) % 3
        piv.append(c)
        r += 1
    if np.any(M[r:, -1]):
        return None
    x = np.zeros(m, dtype=np.int64)
    for i, c in enumerate(piv):
        x[c] = M[i, -1]
    return x


def gf3_poly2_fit(points, y, m: int):
    """f(x) = x^T A x + b.x + c0 over F_3 with f = y on the points (degree <= 2,
    affine monomials preferred), as (c0, b, A symmetric) or None."""
    P = np.asarray(points, dtype=np.int64).reshape(-1, m) % 3
    quad = [(i, j) for i in range(m) for j in range(i, m)]
    cols = [np.ones(len(P), dtype=np.int64)] + [P[:, i] for i in range(m)] + \
        [P[:, i] * P[:, j] for i, j in quad]
    x = gf3_solve(np.stack(cols, 1), y)
    if x is None:
        return None
    A = np.zeros((m, m), dtype=np.int64)
    for (i, j), a in zip(quad, x[1 + m:]):
        if i == j:
            A[i, i] = a
        else:   # a x_i x_j = 2a x_i x_j + 2a x_j x_i (2 * 2 = 1)
            A[i, j] = A[j, i] = (2 * a) % 3
    return int(x[0]), x[1:1 + m] % 3, A % 3


def gf3_squares(A) -> list:
    """x^T A x = sum_k d_k (l_k . x)^2 over F_3 (A symmetric); [(d, l)]."""
    A = np.asarray(A, dtype=np.int64) % 3
    m = len(A)
    out = []
    while np.any(A):
        dg = np.nonzero(np.diag(A))[0]
        u = np.zeros(m, dtype=np.int64)
        if len(dg):
            u[int(dg[0])] = 1
        else:
            i, j = (int(v) for v in np.argwhere(A)[0])
            u[i] = u[j] = 1                       # u^T A u = 2 A_ij != 0
        d = int(u @ A @ u) % 3
        l_ = (A @ u * d) % 3                      # A u / d
        out.append((d, l_))
        A = (A - d * np.outer(l_, l_)) % 3
    return out


def poly_shift(c0: int, b, A, ctrl: Sequence[int], t: int, k: int, sign: int = 1) -> Circuit:
    """t += sign (x^T A x + b.x + c0), x = ctrl (exact Clifford+T): each square
    (l.x)^2 by one C'(X) (3 T) with l.x formed in place on one control (SUMs),
    the affine part by SUMs and X."""
    from . import arith_bcrs as bc
    C = Circuit(k)
    s = sign % 3
    for d, l_ in gf3_squares(A):
        nz = [i for i in range(len(l_)) if l_[i]]
        p = nz[0]
        l_ = (l_ * l_[p]) % 3                     # l_p = 1; (l / l_p)^2 = l^2
        F = Circuit(k)
        for i in nz[1:]:
            F.gate(SUM if l_[i] == 1 else SUM_DAG, [ctrl[i], ctrl[p]], label="SUM")
        C.extend(F)
        C.extend(bc.cprime_x_p9(ctrl[p], t, k, inverse=(s * d) % 3 == 2))
        C.extend(F.inverse())
    for i, bi in enumerate(np.asarray(b) % 3):
        e = (s * int(bi)) % 3
        if e:
            C.gate(SUM if e == 1 else SUM_DAG, [ctrl[i], t], label="SUM")
    for _ in range((s * c0) % 3):
        C.gate(qs.X_PLUS, [t], label="X")
    return C


def _is_classical(vals, tol: float = 1e-9) -> bool:
    th = np.mod(np.asarray(vals, dtype=float), 2 * math.pi)
    return bool(len(th)) and bool(np.all(np.minimum(np.abs(th - math.pi),
                                                    np.minimum(th, 2 * math.pi - th)) < tol))


def _bits(vals) -> list:
    return [int(round(float(np.mod(v, 2 * math.pi)) / math.pi)) % 2 for v in vals]


def classical_level(pts01, v01, pts12, v12, m: int, *, n_anc: int = 0):
    """C5k2: the classical parts of one tree level.  The target starts in |0>
    on every point.  R01 with angles in {0, pi} maps |0> -> |f(c)>, R12 with
    angles in {0, pi} maps |1> -> |1 + g(c)>, f, g in {0, 1}.  If they are
    F_3 polynomials of degree <= 2 on the points (:func:`gf3_poly2_fit`):
      both classical: t += h(c), h = f (1 + g) (no V gate);
      R01 classical:  t += f(c), then the R12 block as usual (one V pair less);
      R12 classical:  the R01 block, then t -> -t iff g(c)^2 = 1 (g^2 is in
                      {0, 1} for every c, so the step is clean on all inputs;
                      g^2 on a clean ancilla by one C'(X),
                      :func:`qnu.ftmbu.ctrl_negate_ft` 12 T; needs 2 clean
                      ancillas).
    Returns None or {'kind', 'skip' (blocks not built as rotations), 'pre'
    (ctrl, t, k) -> Circuit, 'post' (ctrl, t, k, anc) -> Circuit, 'sq_pre',
    'sq_post' (number of squares)}."""
    c01 = _is_classical(v01)
    c12 = (not v12) or _is_classical(v12)
    if not c01 and not (v12 and c12):
        return None
    f = _bits(v01)
    g = _bits(v12) if v12 else []

    def pre_of(fit):
        c0, b, A = fit
        return lambda ctrl, t, k: poly_shift(c0, b, A, ctrl, t, k)
    if c01 and c12:
        gd = {tuple(p): x for p, x in zip(pts12, g)}
        h = [(1 + gd.get(tuple(p), 0)) if fv else 0 for p, fv in zip(pts01, f)]
        fit = gf3_poly2_fit(pts01, h, m)
        if fit is not None:
            return dict(kind="h", skip={(0, 1), (1, 2)}, pre=pre_of(fit), post=None,
                        sq_pre=len(gf3_squares(fit[2])), sq_post=0)
    plan = dict(kind="", skip=set(), pre=None, post=None, sq_pre=0, sq_post=0)
    if c01:
        fit = gf3_poly2_fit(pts01, f, m)
        if fit is not None:
            plan.update(kind="f", pre=pre_of(fit), sq_pre=len(gf3_squares(fit[2])))
            plan["skip"].add((0, 1))
    if v12 and c12 and n_anc >= 2:
        fit = gf3_poly2_fit(pts12, g, m)
        if fit is not None:
            from . import ftmbu as FM
            c0, b, A = fit

            def post(ctrl, t, k, anc, c0=c0, b=b, A=A):
                # p = g(c)^2 is in {0, 1} for EVERY c (g = 2 off the points), so the
                # negation is clean on all inputs: w = g, p += w^2, w = 0, negate, undo
                from . import arith_bcrs as bc
                w, p = anc
                G = poly_shift(c0, b, A, ctrl, w, k)
                Sq = Circuit(k).extend(G).extend(bc.cprime_x_p9(w, p, k)).extend(G.inverse())
                return Circuit(k).extend(Sq).extend(FM.ctrl_negate_ft(p, t, w, k)) \
                    .extend(Sq.inverse())
            plan.update(kind=plan["kind"] + "g", post=post, sq_post=len(gf3_squares(A)))
            plan["skip"].add((1, 2))
    return plan if plan["skip"] else None


def search_tree(terms, layout: SP.Layout, *, max_orders: int = 24, prefilter: int = 6,
                **kw) -> tuple:
    """Build the tree for the ``max_orders`` z1-trit orders with the fewest
    specified points (all 24 for n = 2) and keep the one with the fewest SUM
    (ties: two-qutrit depth, then order).  The fit and walk are greedy, so
    the point count is only a proxy for the cost."""
    from . import resources as rs
    nz1 = len(layout.z1)
    orders = sorted(itertools.permutations(range(nz1)),
                    key=lambda o: (SP.tree_points(terms, nz1, o), o))[:max_orders]
    if kw.get("fit", "rank") != "rank" and prefilter and len(orders) > prefilter:
        # rank the orders with the fast fit, keep the best few for the slow one
        kr = dict(kw, fit="rank")
        sc = []
        for o in orders:
            T, _ = build_tree(terms, layout, list(o), **kr)
            sc.append((rs.nearterm_counts(T)["n2"], o))
        orders = [o for _, o in sorted(sc)[:prefilter]]
    best = None
    for o in orders:
        T, ti = build_tree(terms, layout, list(o), **kw)
        nt = rs.nearterm_counts(T)
        key = (nt["n2"], nt["depth2"], o)
        if best is None or key < best[0]:
            best = (key, T, ti)
    return best[1], best[2]


def leaf_amplitudes(T: Circuit, terms, layout: SP.Layout, tol: float = 1e-10) -> list:
    """Simulate T on every |Z, 0>; returns per term the complex amplitudes on
    t.codes (checks magnitudes = |fhat|, no weight elsewhere, ancillas clean)."""
    k = layout.k
    rows0 = np.zeros((len(terms), k), dtype=np.int8)
    for i, t in enumerate(terms):
        rows0[i, layout.Z] = t.zcode
    rows, amps, tags = SP.sim_sparse(T, rows0, np.ones(len(terms)), np.arange(len(terms)))
    other = [w for w in range(k) if w not in layout.z1 and w not in layout.Z]
    out = []
    for i, t in enumerate(terms):
        sel = tags == i
        got = {}
        for rr, aa in zip(rows[sel], amps[sel]):
            ok = tuple(int(x) for x in rr[layout.Z]) == tuple(t.zcode) and not np.any(rr[other])
            code = tuple(int(x) for x in rr[layout.z1])
            if not ok:
                raise RuntimeError("tree leaks off the register")
            got[code] = got.get(code, 0) + aa
        a = np.array([got.pop(tuple(c), 0) for c in t.codes])
        rest = sum(abs(x) ** 2 for x in got.values())
        if rest > tol or np.max(np.abs(np.abs(a) - np.abs(t.amps))) > 1e-9:
            raise RuntimeError(f"tree magnitudes wrong for term {i}: rest {rest}")
        out.append(a)
    return out


def phase_targets(groups) -> tuple:
    """Points, values, group ids for Phi from [(terms, leaf amplitudes)]."""
    pts, vals, grp = [], [], []
    gi = 0
    for terms, acts in groups:
        for t, a in zip(terms, acts):
            for c, ft, at in zip(t.codes, t.amps, a):
                pts.append(tuple(t.zcode) + tuple(c))
                vals.append(float(np.angle(ft) - np.angle(at)))
                grp.append(gi)
            gi += 1
    return pts, vals, grp


def fit_fourier_omp(points, values, m: int, *, groups=None, max_weight=None) -> tuple:
    """As :func:`qnu.stateprep.fit_sparse_fourier` (theta on Z_3^m, exact on
    the points up to one free offset per group), but characters chosen by
    value-aware OMP (:func:`omp_blocks`).  Returns (theta grid, support)."""
    P = np.asarray(points, dtype=np.int64).reshape(-1, m)
    y = np.asarray(values, dtype=float)
    fixed = []
    if groups is not None:
        g = np.asarray(groups)
        fixed = [(g == gv).astype(float) for gv in np.unique(g)]
    else:
        fixed = [np.ones(len(y))]
    fixed = np.array(fixed).T
    cands = [q for q in SP._canon_pairs(m, max_weight)]
    if not cands:
        cands = []
    Qs = np.array(cands, dtype=np.int64).reshape(-1, m)
    wts = np.array([sum(1 for v in q if v) for q in cands], dtype=float)
    if OMP_ENGINE == "fft" and len(cands) and m <= FFT_MAX_M:   # C5i
        trans, G0, col_of = _fourier_fft_ops(P, m, Qs)
        sel = _omp_fft(trans, G0, col_of, y, weights=wts, fixed=fixed)
        A = np.concatenate([fixed] + [col_of(i) for i in sel], 1)
    else:
        ph = 2 * np.pi * ((P @ Qs.T) % 3) / 3.0                   # (N, K)
        blocks = np.stack([np.cos(ph).T, np.sin(ph).T], -1)       # (K, N, 2)
        sel = omp_blocks(blocks, y, weights=wts, fixed=fixed)
        A = np.concatenate([fixed] + [blocks[i] for i in sel], 1)
    x, *_ = np.linalg.lstsq(A, y, rcond=None)
    if np.max(np.abs(A @ x - y)) > 1e-8 * max(1.0, np.max(np.abs(y))):
        raise RuntimeError("omp Fourier fit is not exact")
    xs = x[fixed.shape[1]:]
    grid_pts = np.array(list(itertools.product(range(3), repeat=m)), dtype=np.int64)
    theta = np.zeros(len(grid_pts))
    sup = []
    for i, b_ in enumerate(sel):
        q = cands[b_]
        phg = 2 * np.pi * ((grid_pts @ np.array(q)) % 3) / 3.0
        theta += xs[2 * i] * np.cos(phg) + xs[2 * i + 1] * np.sin(phg)
        sup += [q, tuple((-v) % 3 for v in q)]
    return theta.reshape((3,) * m), sup


def fit_phase(groups, layout: SP.Layout, *, extra=None, max_weight=None,
              method: str = "rank") -> tuple:
    """Phi(Z, z1) with Phi = arg fhat - arg actual on every leaf (one free
    offset per term); ``extra``: optional grid function on (Z, z1) added
    exactly.  ``method``: 'rank' (fit_sparse_fourier), 'best' (cheapest of
    rank and OMP fits at several weight caps), 'best_rot' (C5k: the same
    candidates, fewest phase gates first).  Returns (Circuit, grid
    function, n_points, n_support)."""
    pts, vals, grp = phase_targets(groups)
    m = len(layout.Z) + len(layout.z1)
    wires = list(layout.Z) + list(layout.z1)
    vals = np.angle(np.exp(1j * np.array(vals)))
    cands = [SP.fit_sparse_fourier(pts, vals, m, groups=grp, max_weight=max_weight)]
    if method in ("best", "best_rot"):
        mw = m if max_weight is None else max_weight
        for w in range(1, min(mw, 6) + 1):
            try:
                cands.append(fit_fourier_omp(pts, vals, m, groups=grp, max_weight=w))
            except RuntimeError:
                continue
    elif method != "rank":
        raise ValueError(method)
    if method == "best_rot":   # C5k: only fits exact to 1e-11 on the points (mod offsets)
        P_ = np.asarray(pts, dtype=np.int64).reshape(-1, m)
        g_ = np.asarray(grp)

        def _res(th):
            d = th[tuple(P_.T)] - vals
            return max(float(np.ptp(d[g_ == gv])) for gv in np.unique(g_))
        cands = [c_ for c_ in cands if _res(c_[0]) <= RES_TOL_ROT * max(1.0, float(np.max(np.abs(vals))))] \
            or cands[:1]
    best = None
    for th, sup in cands:
        thx = th if extra is None else th + extra
        C = SP.diagonal_walk(thx, wires, layout.k, label="rot:Ph")
        from . import resources as rs
        c = rs.nearterm_counts(C)["n2"]
        if method == "best_rot":   # C5k: fewest phase gates first
            c = (sum(1 for o in C.ops if o.label == "rot:Ph"), c)
        if best is None or c < best[0]:
            best = (c, C, thx, sup)
    return best[1], best[2], len(pts), len(best[3])


def build_W_mux2(terms, layout: SP.Layout, order=None, **kw) -> tuple:
    """Standalone W = Phi T (treatment (A) or one layer): W|Z,0> = e^{ia}|Z, fhat_Z>.
    Returns (Circuit, TreeInfo)."""
    T, info = build_tree(terms, layout, order, **kw)
    acts = leaf_amplitudes(T, terms, layout)
    Ph, _, npt, nsup = fit_phase([(terms, acts)], layout)
    info.lines.append(("phase", npt, nsup))
    return Circuit(layout.k).extend(T).extend(Ph), info


# ----------------------------------------------------------------------------
# grid reflections (canonical Z)
# ----------------------------------------------------------------------------
_DFT = np.array([[np.exp(2j * np.pi * x * s_ / 3) for x in range(3)] for s_ in range(3)]) / math.sqrt(3)
_VNEG = np.array([[1, 0, 0], [0, 1 / math.sqrt(2), 1 / math.sqrt(2)],
                  [0, 1 / math.sqrt(2), -1 / math.sqrt(2)]], dtype=complex)   # X12 = V diag(1,1,-1) V^dag


def shift_lookup(ctrl: Sequence[int], table: dict, f: int, k: int) -> Circuit:
    """f += g(c) for every control code c in ``table`` ({code: g}), up to a
    phase that depends on c only: X^g = F^dag Z^g F on f, Z^g a diagonal on
    (c, f) fitted with :func:`fit_lines` (only differences over f are
    constrained).  Codes outside ``table`` are don't-cares.  The c-only phases
    cancel against the exact inverse."""
    codes = sorted(table)
    cons = []
    for i, c in enumerate(codes):
        g = table[c] % 3
        cons.append((i, 1, 0, 2 * np.pi * g / 3))
        cons.append((i, 2, 0, -2 * np.pi * g / 3))
    Lns = fit_lines(codes, cons, len(ctrl))
    C = Circuit(k).gate(_DFT, [f], label="F")
    C.extend(line_walk(Lns, ctrl, f, k, label="fix:Ph"))
    return C.gate(_DFT.conj().T, [f], label="F^dag")


def _lookup2_ft(F, x: int, y: int, t: int, k: int, anc: Sequence[int], *, sign: int = 1,
                mbu: bool = False) -> Circuit:
    """C5k: t += sign F[x, y] (F a full 3x3 table over F_3) in exact Clifford+T.
    F = q + c x^2 y^2 with q of degree <= 3 (:func:`qnu.ftmbu.shift2`, clean
    ancilla anc[0] if q is cubic); the x^2 y^2 part as a = y^2 into anc[1]
    (one C'(X)), t += c x^2 a (a cubic shift2 on (x, a)), a cleared (MBU: a
    Clifford phase; else the square again)."""
    from . import ftmbu as FM
    from . import arith_bcrs as bc
    F = np.asarray(F, dtype=np.int64) % 3
    c22 = bc.f3_poly2(lambda a_, b_: F[a_, b_]).get((2, 2), 0) % 3
    C = Circuit(k)
    q = lambda a_, b_: (F[a_, b_] - c22 * a_ * a_ * b_ * b_) % 3        # noqa: E731
    C.extend(FM.shift2(q, x, y, t, k, w=anc[0], sign=sign, mbu=mbu))
    if c22:
        a = anc[1]
        C.extend(FM.shift2(lambda u, v: v * v, x, y, a, k))
        C.extend(FM.shift2(lambda u, v: c22 * u * u * v, x, a, t, k, w=anc[0], sign=sign, mbu=mbu))
        if mbu:
            C.extend(FM.mbu_clear(a, lambda m: Circuit(k).gate(
                FM._wdiag(lambda v: -m * v * v), [y], label="fix:mbu"), k))
        else:
            C.extend(FM.shift2(lambda u, v: v * v, x, y, a, k, sign=-1))
    return C


def lookup_plan_ft(table: dict, m: int) -> tuple:
    """C5k: write a sign table {code (m trits): value} (don't-cares off the
    table) as t += F(x_i, x_j) + c x_l (m = 3; m = 2: l = None) with F a full
    3x3 table: the first consistent (i, j, l, c) in a fixed order, don't-cares
    of F set to 0.  Returns (i, j, l, c, F) or raises ValueError."""
    if m == 2:
        opts = [(0, 1, None, 0)]
    elif m == 3:
        opts = [(i, j, l_, c) for (i, j, l_) in ((0, 1, 2), (0, 2, 1), (1, 2, 0))
                for c in range(3)]
    else:
        raise ValueError(f"lookup_ft: {m} varying trits not supported")
    for i, j, l_, c in opts:
        F = {}
        ok = True
        for code, v in table.items():
            key = (code[i], code[j])
            val = (v - (c * code[l_] if l_ is not None else 0)) % 3
            if F.setdefault(key, val) != val:
                ok = False
                break
        if ok:
            Fm = np.zeros((3, 3), dtype=np.int64)
            for (a_, b_), v in F.items():
                Fm[a_, b_] = v
            return i, j, l_, c, Fm
    raise ValueError("lookup_ft: no (pair + linear) form")


def lookup_ft(ctrl: Sequence[int], table: dict, f: int, k: int, anc: Sequence[int], *,
              sign: int = 1, mbu: bool = False) -> Circuit:
    """C5k: f += sign g(c) for the codes of ``table`` (as :func:`shift_lookup`,
    but exact Clifford+T, no synthesized rotation): :func:`lookup_plan_ft`,
    :func:`_lookup2_ft`, and SUM^c from the linear trit."""
    i, j, l_, c, F = lookup_plan_ft(table, len(ctrl))
    C = _lookup2_ft(F, ctrl[i], ctrl[j], f, k, anc, sign=sign, mbu=mbu)
    cc = (sign * c) % 3
    if l_ is not None and cc:
        C.gate(SUM if cc == 1 else SUM_DAG, [ctrl[l_], f], label="SUM" if cc == 1 else "SUM^dag")
    return C


def ctrl_negate(fw: int, tw: int, k: int) -> Circuit:
    """t -> -t (levels 1 <-> 2) iff f = 1 (f in {0, 1}; f = 2 is a don't-care),
    up to a phase that depends on f only: V^dag, a fitted diagonal on (f, t'),
    V (2 SUM)."""
    cons = [(0, 1, 0, 0.0), (0, 2, 0, 0.0), (1, 1, 0, 0.0), (1, 2, 0, np.pi)]
    Lns = fit_lines([(0,), (1,)], cons, 1)
    C = Circuit(k).gate(_VNEG.conj().T, [tw], label="V^dag")
    C.extend(line_walk(Lns, [fw], tw, k, label="fix:Ph"))
    return C.gate(_VNEG, [tw], label="V")


def reflection_circuit(L, phys_z: Sequence[tuple], axes: str, zc, flag_wires: Sequence[int],
                       negate=None, inverse: bool = False, lookup=None):
    """S: for each axis a in ``axes`` ('x', 'y'), flag f_a = [Z_a < 0] (from
    the Z_a trits, exact on the physical Z), then Z_a -> -Z_a and z1_a -> -z1_a
    controlled on f_a.  On physical inputs S maps (Z, z1) to the canonical
    quadrant (Z_a >= 0) and keeps the flags; S^dag (the exact inverse)
    restores them and clears the flags.  Returns (Circuit, canon(Z) map).
    ``negate(f, t)`` (optional, L1c2): builder of the controlled negation
    (default :func:`ctrl_negate`); ``inverse=True`` builds S^dag explicitly
    (negations are involutions on f in {0, 1}; for builders that are not
    exactly invertible, e.g. with measurement-based uncompute).
    ``lookup(ctrl, table, f, sign)`` (optional, C5k): builder of the sign
    lookup (default :func:`shift_lookup`; the inverse is built with sign -1)."""
    k = L.k
    n = L.n
    neg = (lambda f_, t_: ctrl_negate(f_, t_, k)) if negate is None else negate
    C = Circuit(k)
    parts = []
    for ai, ax in enumerate(axes):
        comp = {"x": 0, "y": 1, "z": 2}[ax]
        if getattr(L, "Zz", None):   # C10i: 3D layout
            Zw = L.Zc[comp]
            z1w = L.z1[comp * n:(comp + 1) * n]
            off = sum(len(w_) for w_ in L.Zc[:comp])
        else:
            Zw = L.Zx if comp == 0 else L.Zy
            z1w = L.z1[:n] if comp == 0 else L.z1[n:]
            off = 0 if comp == 0 else len(L.Zx)
        codes = {}
        for Z in phys_z:
            code = tuple(zc(Z))[off:off + len(Zw)]
            sg = 1 if Z[comp] < 0 else 0
            if codes.get(code, sg) != sg:   # C10i: a wrapped label that aliases a reflected axis
                raise RuntimeError(f"sign of Z_{ax} is not a function of its (wrapped) code")
            codes[code] = sg
        vary = [i for i in range(len(Zw)) if len({c[i] for c in codes}) > 1]
        table = {}
        for c, g in codes.items():
            key = tuple(c[i] for i in vary)
            if table.get(key, g) != g:
                raise RuntimeError("sign not a function of the varying trits")
            table[key] = g
        fw = flag_wires[ai]
        lc = [Zw[i] for i in vary]
        if lookup is None:
            look = shift_lookup(lc, table, fw, k)
            look_inv = None
        else:
            look = lookup(lc, table, fw, 1)
            look_inv = lookup(lc, table, fw, -1) if inverse else None
        nonzero = [i for i in range(len(Zw)) if any(c[i] for c in codes)]
        tw = [Zw[i] for i in nonzero] + list(z1w)
        parts.append((look, fw, tw, look_inv))
    if not inverse:
        for look, fw, tw, _ in parts:
            C.extend(look)
            for w in tw:
                C.extend(neg(fw, w))
    else:
        for look, fw, tw, look_inv in reversed(parts):
            for w in reversed(tw):
                C.extend(neg(fw, w))
            C.extend(look.inverse() if look_inv is None else look_inv)

    def canon(Z):
        Z = list(Z)
        for ax in axes:
            comp = {"x": 0, "y": 1, "z": 2}[ax]
            Z[comp] = abs(Z[comp])
        return tuple(Z)
    return C, canon


# ----------------------------------------------------------------------------
# C5h: support-restricted zero flag, junction merges
# ----------------------------------------------------------------------------
def flag_support(T: Circuit, rows: np.ndarray, z1: Sequence[int], tol: float = 1e-12) -> list:
    """Nonzero z1 codes reached by T^dag from the basis rows ``rows`` (the
    physical (Z, z1) inputs of the Z that have a class in this layer)."""
    rr, aa, _ = SP.sim_sparse(T.inverse(), rows, np.ones(len(rows)), np.arange(len(rows)))
    sup = {tuple(int(x) for x in r[list(z1)]) for r, a in zip(rr, aa) if abs(a) > tol}
    return sorted(c for c in sup if any(c))


def _form_pivots(forms):
    """Pivot choice for in-place linear forms: pivot p_i with l_i[p_i] != 0,
    distinct, and l_i[p_j] = 0 for i != j (so the forms coexist in place and
    commute).  Returns [(pivot, form scaled to l[p] = 1)] or None."""
    opts = [[p for p, v in enumerate(f) if v] for f in forms]
    for piv in itertools.product(*opts):
        if len(set(piv)) < len(piv):
            continue
        if any(forms[i][piv[j]] for i in range(len(forms)) for j in range(len(forms)) if i != j):
            continue
        out = []
        for f, p in zip(forms, piv):
            s = 1 if f[p] == 1 else 2          # 2 * 2 = 1 mod 3
            out.append((p, tuple((s * v) % 3 for v in f)))
        return out
    return None


def flag_forms(nz_codes, m: int, max_k: int | None = None) -> tuple:
    """Cheapest set of linear forms l_1..l_k on the m z1 trits with
    [all l_i . c = 0] = [c = 0] on the codes ``nz_codes`` (all nonzero):
    each form is computed in place on its pivot trit (w_i - 1 SUM), and a
    zero-flag tree joins the k pivots (k - 1 nodes, 6 SUM each).  Cost per
    side: sum_i (w_i - 1) + 6 (k - 1).  k = m unit forms (the plain tree) is
    always valid.  Returns ([(pivot, form)], cost)."""
    nz = np.array(nz_codes, dtype=np.int64).reshape(-1, m)
    forms = [q for q in itertools.product(range(3), repeat=m)
             if any(q) and next(v for v in q if v) == 1]
    F = np.array(forms, dtype=np.int64)
    hit = (nz @ F.T) % 3 != 0                                    # (n_codes, n_forms)
    wt = np.array([sum(1 for v in q if v) for q in forms])
    best = ([(p, tuple(int(p == i) for i in range(m))) for p in range(m)], 6 * (m - 1))
    kmax = m if max_k is None else max_k
    for k in range(1, kmax + 1):
        if 6 * (k - 1) >= best[1]:
            break
        for idx in itertools.combinations(range(len(forms)), k):
            cost = int(wt[list(idx)].sum()) - k + 6 * (k - 1)
            if cost >= best[1]:
                continue
            if len(nz) and not hit[:, list(idx)].any(axis=1).all():
                continue
            pv = _form_pivots([forms[i] for i in idx])
            if pv is not None:
                best = (pv, cost)
    return best


def _inplace_forms(pf, z1: Sequence[int], k: int) -> Circuit:
    """z1[p] <- l . z1 for every (p, l) in ``pf`` (pivot coefficient 1)."""
    C = Circuit(k)
    for p, f in pf:
        for i, v in enumerate(f):
            if i != p and v:
                g = SUM if v == 1 else SUM_DAG
                C.gate(g, [z1[i], z1[p]], label="SUM" if v == 1 else "SUM^dag")
    return C


def support_flag(pf, z1: Sequence[int], anc: Sequence[int], k: int, *, mbu: bool = False):
    """The zero flag from the forms ``pf`` (:func:`flag_forms`): in-place
    forms, then a zero-flag tree over the pivots.  Returns (compute circuit,
    (flag wire, flag value), uncompute circuit); ``mbu``: the uncompute
    clears the nodes by Fourier measurement (0 T, 0 SUM) and undoes the forms."""
    from . import ftmbu as FM
    T_in = _inplace_forms(pf, z1, k)
    piv = [z1[p] for p, _ in pf]
    tree, ((yw, yv),) = fl.zero_flag_tree(piv, [0] * len(piv), anc, k, n_out=1)
    comp = Circuit(k).extend(T_in).extend(tree)
    if mbu:
        un = Circuit(k).extend(FM.tree_uncompute_mbu(piv, [0] * len(piv), anc, k))
    else:
        un = Circuit(k).extend(tree.inverse())
    un.extend(T_in.inverse())
    return comp, (yw, yv), un


def _merge_lines(b1, b2):
    """Lines of block b1 followed by block b2^dag on b1's control order, or
    None if the blocks are not the same rotation on the same trit."""
    if b1.get("classical") or b2.get("classical"):   # C5k2: classical steps are not merged
        return None
    if b1["tw"] != b2["tw"] or b1["rot"] != b2["rot"] or set(b1["ctrl"]) != set(b2["ctrl"]):
        return None
    pos = [list(b2["ctrl"]).index(c) for c in b1["ctrl"]]
    lines: dict = {}
    for q, v in b1["lines"].items():
        lines[tuple(q)] = np.asarray(v, dtype=float).copy()
    for q, v in b2["lines"].items():
        qq = tuple(q[p] for p in pos)
        lines[qq] = lines.get(qq, np.zeros(3)) - np.asarray(v, dtype=float)
    return {q: v for q, v in lines.items() if np.max(np.abs(v)) > 1e-14}


def junction_merge(T1: Circuit, i1: TreeInfo, T2: Circuit, i2: TreeInfo, k: int):
    """T1 followed by T2^dag with the trailing rotation blocks merged: while
    the last block of T1 and the first block of T2^dag are the same rotation
    on the same trit with the same controls, Vt Vt^dag cancel and the two
    line walks become one walk over the union of lines (v = v1 - v2); if
    that walk is empty the next pair of blocks is tried.  Trees built with
    lines='half' only (blocks recorded in TreeInfo.extra).  Returns (T1 head,
    merged block, T2^dag tail) or None."""
    B1, B2 = i1.extra.get("blocks") or [], i2.extra.get("blocks") or []
    n1, n2 = len(B1), len(B2)
    if not n1 or not n2:
        return None
    lines = None
    while n1 and n2:
        L_ = _merge_lines(B1[n1 - 1], B2[n2 - 1])
        if L_ is None:
            break
        n1, n2 = n1 - 1, n2 - 1
        lines = L_
        if L_:
            break
    if lines is None:
        return None
    b1, b2 = B1[n1], B2[n2]
    blk = Circuit(k)
    if lines:
        blk.gate(b1["Vt"].conj().T, [b1["tw"]], label="fix:V^dag")
        blk.extend(line_walk(lines, list(b1["ctrl"]), b1["tw"], k))
        blk.gate(b1["Vt"], [b1["tw"]], label="fix:V")
    head = Circuit(k)
    head.ops = list(T1.ops[:b1["start"]])
    t2 = Circuit(k)
    t2.ops = list(T2.ops[:b2["start"]])
    return head, blk, t2.inverse()


# ----------------------------------------------------------------------------
# C5j: free inactive labels, flag-aware tree search, a global z1 frame
# ----------------------------------------------------------------------------
def prune_label_free(wires: Sequence[int], labels: dict, active) -> list:
    """As :func:`qnu.pairterm.prune_label`, but only the ``active`` labels
    have to stay apart by value (inactive labels are wildcards)."""
    act = {lab: v for lab, v in labels.items() if lab in active}
    from . import pairterm as PTm
    return PTm.prune_label(wires, act) if act else []


def inert_terms(zcodes, nz1: int) -> list:
    """Fake terms that pin a tree to |Z, 0> -> |Z, 0> (up to a phase) for the
    Z in ``zcodes``: every R01 on the all-zero prefix gets angle 0."""
    return [SP.PrepTerm(Z=("inert",) + tuple(z), key=("inert",), ref=(0,) * nz1,
                        codes=[(0,) * nz1], amps=np.ones(1), partner=[0], lam=0.0,
                        zcode=tuple(z)) for z in zcodes]


def frame_map(ops, code) -> tuple:
    """z1 code after the in-place frame ``ops`` = [(i, j, s)]: z1[i] += s z1[j]."""
    c = list(code)
    for i, j, s in ops:
        c[i] = (c[i] + s * c[j]) % 3
    return tuple(c)


def frame_circuit(ops, z1: Sequence[int], k: int) -> Circuit:
    """The in-place linear frame ``ops`` on the z1 wires (one SUM / SUM^dag each)."""
    C = Circuit(k)
    for i, j, s in ops:
        if i == j or s % 3 == 0:
            raise ValueError((i, j, s))
        g = SUM if s % 3 == 1 else SUM_DAG
        C.gate(g, [z1[j], z1[i]], label="SUM" if s % 3 == 1 else "SUM^dag")
    return C


def framed_terms(terms, ops) -> list:
    """Copies of ``terms`` with every z1 code moved to the frame ``ops``."""
    import copy
    out = []
    for t in terms:
        u = copy.copy(t)
        u.codes = [frame_map(ops, c) for c in t.codes]
        u.ref = frame_map(ops, t.ref)
        out.append(u)
    return out


def inactive_ok(T: Circuit, rows: np.ndarray, z1: Sequence[int], forms=None,
                tol: float = 1e-12) -> bool:
    """True if T^dag, from the basis ``rows`` (the physical inputs of one Z),
    never reaches z1 = 0 and every code it reaches is nonzero on one of the
    flag ``forms`` ([(pivot, form)]; None: the full zero test).  Then h = 2
    never occurs for this Z, and its label value at h = 2 is a don't-care."""
    rr, aa, _ = SP.sim_sparse(T.inverse(), rows, np.ones(len(rows)), np.arange(len(rows)))
    for r, a in zip(rr, aa):
        if abs(a) <= tol:
            continue
        c = np.array([int(x) for x in r[list(z1)]])
        if not c.any():
            return False
        if forms is not None and not any(int(np.dot(f, c)) % 3 for _, f in forms):
            return False
    return True


def flag_tree_search(terms, layout: SP.Layout, rows: np.ndarray, *, fits=("best", "rank"),
                     orders=None, tree_weight: float = 2.0, flag_weight: float = 2.0,
                     extra=None, **kw) -> tuple:
    """Flag-aware tree choice (C5j): build the tree for every z1-trit order
    (all 24 for 4 trits) and every fit in ``fits``, find its flag support on
    ``rows`` (:func:`flag_support`) and its cheapest forms
    (:func:`flag_forms`), and keep the minimum of
    tree_weight * SUM(T) + flag_weight * (flag cost per side) (ties: fewer
    flag nodes, tree depth, order).  The defaults count T and T^dag and both
    sides of the flag (near-term SUM).  Returns (T, TreeInfo, (forms, cost,
    n_support), table of every candidate).  ``extra(T, forms)``: an optional
    further cost added to the objective (e.g. the label diagonal)."""
    nz1 = len(layout.z1)
    orders = list(itertools.permutations(range(nz1))) if orders is None else orders
    tasks = [(o, f) for o in orders for f in fits]
    global _FTS_CTX
    _FTS_CTX = (terms, layout, rows, extra, kw)
    try:
        if SEARCH_PROCS > 1 and len(tasks) > 1:
            import multiprocessing as mp
            with mp.get_context("fork").Pool(min(SEARCH_PROCS, len(tasks))) as pool:
                results = pool.map(_fts_one, tasks, chunksize=1)
        else:
            results = [_fts_one(t) for t in tasks]
    finally:
        _FTS_CTX = None
    best, table = None, []
    for (o, f), (T, ti, nt, nzc, pf, fc, ex) in zip(tasks, results):
        obj = tree_weight * nt["n2"] + flag_weight * fc + ex
        table.append({"order": list(o), "fit": f, "tree_sum": nt["n2"], "flag_cost": fc,
                      "nodes": len(pf) - 1, "n_support": len(nzc), "extra": ex,
                      "obj": obj})
        key = (obj, len(pf), nt["depth2"], tuple(o), f)
        if best is None or key < best[0]:
            ti.extra["spec"] = (list(o), f)
            best = (key, T, ti, (pf, fc, len(nzc)))
    return best[1], best[2], best[3], table


#: worker processes of :func:`flag_tree_search` (1 = serial; the result does
#: not depend on it: candidates are reduced in the serial order)
SEARCH_PROCS = 1
_FTS_CTX = None


def set_search_procs(n: int) -> int:
    """Set :data:`SEARCH_PROCS` (fork pool size of :func:`flag_tree_search`);
    returns the previous value."""
    global SEARCH_PROCS
    old, SEARCH_PROCS = SEARCH_PROCS, max(1, int(n))
    return old


def _fts_one(task):
    """One (order, fit) candidate of :func:`flag_tree_search` (reads _FTS_CTX)."""
    from . import resources as rs
    o, f = task
    terms, layout, rows, extra, kw = _FTS_CTX
    T, ti = build_tree(terms, layout, list(o), fit=f, **kw)
    nt = rs.nearterm_counts(T)
    nzc = flag_support(T, rows, layout.z1)
    pf, fc = flag_forms(nzc, len(layout.z1))
    ex = 0 if extra is None else extra(T, pf)
    return T, ti, nt, nzc, pf, fc, ex


# ----------------------------------------------------------------------------
# pair term
# ----------------------------------------------------------------------------
def _label_diag(th_p: dict, lw: Sequence[int], h: int, k: int, offsets: bool,
                line_gate: str = "general", fit: str = "rank", free=()):
    """D(label, h): -theta(l) on h = 2, 0 on h = 0, 1, plus (offsets) a free
    alpha(l).  ``free`` (C5j, offsets only): labels whose h = 2 value is a
    don't-care (only D(l, 1) = D(l, 0) is imposed).  Returns (Circuit, alpha
    dict, n_lines)."""
    labs = sorted(th_p)
    m = len(lw)
    free = set(free)
    if free and not offsets:
        raise ValueError("free labels need label_offsets")
    if not offsets:
        pts, vals = [], []
        for lab in labs:
            for hv in range(3):
                pts.append(tuple(lab) + (hv,))
                vals.append(-th_p[lab] if hv == 2 else 0.0)
        phi, sup = SP.fit_sparse_fourier(pts, vals, m + 1)
        return SP.diagonal_walk(phi, list(lw) + [h], k, label="rot:Ph"), \
            {lab: 0.0 for lab in labs}, len(sup)
    if m == 0:   # one label: a single phase gate on h
        v = np.zeros(3)
        if () not in free:
            v[2] = -float(th_p[()])
        L = {(): v} if np.any(v) else {}
        return line_walk(L, [], h, k, label="rot:Ph"), {(): 0.0}, len(L)
    cons = []
    for i, lab in enumerate(labs):
        cons.append((i, 1, 0, 0.0))
        if lab not in free:
            cons.append((i, 2, 0, -float(th_p[lab])))
    L = fit_lines(labs, cons, m, line_gate=line_gate, method=fit)
    F = {}
    for lab in labs:
        F[lab] = sum(v[(0 + int(np.dot(q, lab))) % 3] for q, v in L.items())
    return line_walk(L, lw, h, k, label="rot:Ph"), F, len(L)


def pair_term_mux2(modes, params, t: float, *, dE_tol=None, adder: str = "ours",
                   n_pool: int = 4, lines: str = "half", phase: str = "union",
                   flavor_share: bool = True, label_offsets: bool = True,
                   line_gate: str = "general", n_pivots: int = 1, order=None, sym: str = "",
                   fit: str = "rank", W_cache=None, ft_opt: str | None = None,
                   ft_negate: bool = False, flag: str = "tree", junction: bool = False,
                   inactive: str = "fixed", z1_frame=None, tree_spec=None,
                   z_label: str = "balanced", ft_lookup: bool = False,
                   tree_classical: bool = False):
    """A^dag Phi [prod_j T_j M_j T_j^dag] Phi^dag A (time order: A, Phi^dag,
    flavor head, per layer T_j^dag, flag, D_j, flag^dag, T_j, flavor tail,
    Phi (+ label-offset compensation), A^dag).  ``phase='layer'``: one Phi_j
    per layer (W_j = Phi_j T_j) instead of the shared one.  ``order``: tree
    order (None: fewest points; 'search': fewest SUM, :func:`search_tree`).
    ``sym`` ('', 'y', 'xy'): canonicalize Z by grid reflections
    (:func:`reflection_circuit`, flags on the adder ancillas) right after
    Phi^dag and undo it before Phi; the trees and flavor stages then only
    serve the canonical Z (|fhat| is reflection invariant; the phases, which
    are conjugated, stay in Phi, which acts in the original frame).  Returns a
    :class:`qnu.pairterm.PairTerm` with the same layout conventions as
    ``pair_term_circuit``.

    L1c2 fault-tolerant options (``adder='ours_ft'`` only; :mod:`qnu.ftmbu`):
    ``ft_opt='exact'``: the adder with one-product carry shifts (192 instead of
    288 T); ``ft_opt='mbu'``: in addition measurement-based uncomputation
    (deferred form in the circuit; cost on ``ftmbu.realize``) of the adder
    carries and pads, of the z1 = 0 flag tree, and of h (which is then
    computed per layer: h = (y - v)^2 - (b + 1)^2, cleared by measurement).
    ``ft_negate=True``: the controlled negations of S by
    :func:`qnu.ftmbu.ctrl_negate_ft` (Clifford+T) instead of the fixed
    non-Clifford V gates.  ``ft_lookup=True`` (C5k): the sign lookups of S by
    :func:`lookup_ft` (exact Clifford+T, ancillas pool[1], pool[2]) instead of
    the fitted line walk (whose phases are synthesized rotations).

    C5h options (defaults = the C5w / L1c2 circuit):
    ``flag='support'``: the z1 = 0 flag of layer j only has to be right on the
    z1 codes that T_j^dag reaches from the physical inputs of the Z with a
    class in layer j (other Z see a D_j that does not depend on h); those
    codes are found by simulation and the cheapest set of in-place linear
    forms + zero-flag nodes is used (:func:`flag_forms`, :func:`support_flag`).
    ``junction=True``: T_j T_{j+1}^dag with the last rotation blocks merged
    when they act on the same trit (:func:`junction_merge`).

    C5j options (defaults = the C5h circuit):
    ``inactive='free'``: in layer j, the Z without a class in layer j
    (inactive) keep D_j(l, 1) = D_j(l, 0) but their h = 2 value is a
    don't-care (one constraint per label instead of two; inactive labels are
    wildcards for the label pruning).  This is exact because T_j is pinned to
    |Z, 0> -> |Z, 0> on inactive Z (:func:`inert_terms`), so T_j^dag never
    reaches z1 = 0 from a physical input there, and the flag support then
    covers every canonical Z (not only the active ones), so h = 2 never occurs
    for inactive Z.  ``order='flag'`` (with ``flag='support'``): per layer,
    the tree order and fit with the fewest 2 SUM(T) + 2 flag SUM
    (:func:`flag_tree_search`); ``tree_spec``: explicit per-layer
    [(order, fit)] (e.g. the result of that search, kept in
    ``info['tree'][j].extra['spec']``).  ``z1_frame``: [(i, j, s)], an
    in-place linear change of the z1 trits (z1[i] += s z1[j]) applied once
    after S (and undone once before S^dag); the trees are built for the
    framed leaf codes.  The z1 = 0 test is frame invariant.

    C10g option (default = the C5j circuit op for op):
    ``z_label='wrapped'`` (adder 'ours' / 'ours_ft'): the adder works mod
    3^nZ_a per component with the fewest trits nZ_a >= n for which the
    wrapped label is injective on every block Z of the grid
    (:func:`qnu.pairterm.wrapped_z_trits`; 11 modes (2, 2), 20 modes (2, 3),
    28 modes (3, 3) = no change), and the unused Z pad wires are dropped from
    the layout.  Every consumer of the Z register is a lookup on the label
    (trees, inert terms, D_j and its pruning, Phi and the offset compensation,
    the sign lookup of S) or commutes with the wrap (the negation of S:
    trit-wise negation is -Z mod 3^nZ_a), so the pair term stays exact on all
    physical columns.

    C5k2 option (default = the C10g / C5k circuit op for op):
    ``tree_classical=True``: the trees' classical levels (angles 0 or pi on
    every point) in exact Clifford+T without V gates (:func:`build_tree`
    ``classical``, :func:`classical_level`)."""
    if flag not in ("tree", "support"):
        raise ValueError(flag)
    if inactive not in ("fixed", "free", "auto"):
        raise ValueError(inactive)
    if inactive != "fixed" and not label_offsets:
        raise ValueError("inactive='free'/'auto' needs label_offsets")
    if order == "flag" and flag != "support":
        raise ValueError("order='flag' needs flag='support'")
    fops = [tuple(int(x) for x in o) for o in (z1_frame or [])]
    if ft_opt not in (None, "exact", "mbu"):
        raise ValueError(ft_opt)
    if (ft_opt or ft_negate or ft_lookup) and adder != "ours_ft":
        raise ValueError("ft_opt / ft_negate / ft_lookup need adder='ours_ft'")
    mbu = ft_opt == "mbu"
    from . import ftmbu as FM
    from . import pairterm as PTm
    n = grid.n_trits_needed(modes)
    if z_label == "balanced":
        nZ_w = None
    elif z_label == "wrapped":
        if adder not in ("ours", "ours_ft"):
            raise ValueError("z_label='wrapped' needs adder 'ours' / 'ours_ft'")
        nZ_w = PTm.wrapped_z_trits(modes)
    else:
        raise ValueError(z_label)
    dm = len(tuple(modes[0]))   # C10i: 3 for 3D grids
    if dm != 2:   # the z1 = 0 flag tree needs 3n - 1 pool ancillas plus h
        n_pool = max(n_pool, dm * n)
    L = PTm.make_layout(n, n_pool, nZ=nZ_w) if dm == 2 else \
        PTm.make_layout(n, n_pool, nZ=nZ_w, d=dm)
    zc = PTm.zcode_fn(adder, n, nZ=nZ_w)
    terms = SP.prep_terms(modes, dE_tol, n=n, zcode=zc)
    cnt: dict = {}
    layers: dict = {}
    for tm in terms:
        j = cnt.get(tm.Z, 0)
        cnt[tm.Z] = j + 1
        tm.ref = (0,) * (dm * n)
        layers.setdefault(j, []).append(tm)
    groups = [layers[j] for j in sorted(layers)]
    blocks = SP.Wt.z_blocks(modes)
    phys_z = sorted({tuple(zc(b_.Z)) for b_ in blocks})
    k = L.k
    lay = SP.Layout(list(L.z1), list(L.Z), list(L.pool), k)
    a, b = L.a1, L.a2
    if sym:
        flag_w = list(L.add_anc[:len(sym)])
        negf = (lambda f_, t_: FM.ctrl_negate_ft(f_, t_, L.pool[0], L.k, mbu=mbu)) \
            if ft_negate else None
        lookf = (lambda c_, tb_, f_, s_: lookup_ft(c_, tb_, f_, L.k, [L.pool[1], L.pool[2]],
                                                   sign=s_, mbu=mbu)) if ft_lookup else None
        Sc, canon = reflection_circuit(L, [b_.Z for b_ in blocks], sym, zc, flag_w, negate=negf,
                                       lookup=lookf)
        Sc_dag = Sc.inverse() if not ((ft_negate or ft_lookup) and mbu) else reflection_circuit(
            L, [b_.Z for b_ in blocks], sym, zc, flag_w, negate=negf, inverse=True,
            lookup=lookf)[0]
        canon_ok = lambda Z: canon(Z) == tuple(Z)
        phys_c = sorted({tuple(zc(b_.Z)) for b_ in blocks if canon_ok(b_.Z)})
    else:
        flag_w, Sc, Sc_dag = [], None, None
        canon_ok = lambda Z: True
        phys_c = phys_z
    # ancillas: flag tree (len(z1) - 1) and h from the pool; depth copies from
    # the adder ancillas and the rest of the pool (all clean during T)
    ctrl_wires = list(L.z1)
    nca = len(ctrl_wires) - 1
    ranc, h = list(L.pool[:nca]), L.pool[nca]
    copy_anc = list(L.add_anc) + list(L.pool[nca + 1:]) + (list(ranc) if flavor_share else [])
    copy_anc = [w for w in copy_anc if w != h and w not in flag_w]
    key = (len(modes), tuple(map(tuple, modes)), "mux2", adder, dE_tol, n_pool, lines,
           line_gate, n_pivots, str(order), sym, fit)
    if inactive == "free" or order == "flag" or fops or tree_spec is not None:   # C5j
        key = key + (inactive, str(fops), str(tree_spec))
    if nZ_w is not None:   # C10g
        key = key + ("z_label", nZ_w)
    if tree_classical:   # C5k2
        key = key + ("tree_classical",)
    if flag == "support" or inactive != "fixed":   # C5h: physical (Z, z1) rows, by Z
        prow: dict = {}
        for p_ in modes:
            for q_ in modes:
                Zs = (p_[0] + q_[0], p_[1] + q_[1]) if dm == 2 else \
                    tuple(int(u_) + int(v_) for u_, v_ in zip(p_, q_))
                if canon_ok(Zs):
                    r_ = np.zeros(k, dtype=np.int8)
                    r_[list(L.Z)] = zc(Zs)
                    r_[list(L.z1)] = frame_map(fops, SP.z1_code(p_, n))
                    prow.setdefault(tuple(zc(Zs)), {})[tuple(r_)] = r_

    def _rows(grp):   # rows the flag of this layer must handle
        if inactive == "free":
            zs = set(prow)
        else:
            zs = {tuple(tm.zcode) for tm in grp if canon_ok(tm.Z)}
        return np.array([r_ for zz in sorted(zs) for r_ in prow[zz].values()])

    def _label_stage(grp, T_, pf, tt):   # D_j (and its labels) for tree T_, forms pf
        theta = {tuple(zcode): 0.0 for zcode in phys_c}
        for tm in grp:
            if canon_ok(tm.Z):
                theta[tuple(tm.zcode)] = 2.0 * params.mu * tm.lam * tt
        if sym:   # the reflected terms must carry the same angle as their image
            for tm in grp:
                if not canon_ok(tm.Z):
                    ref = tuple(zc(canon(tm.Z)))
                    if abs(theta[ref] - 2.0 * params.mu * tm.lam * tt) > 1e-12:
                        raise RuntimeError("layer angles not reflection invariant")
        if inactive != "fixed":   # C5j: free inactive labels are wildcards
            act_z = {tuple(tm.zcode) for tm in grp if canon_ok(tm.Z)}
            ina = [z for z in phys_c if tuple(z) not in act_z]
            if inactive == "auto":   # only the inactive Z the tree and flag already serve
                good = {tuple(z) for z in ina
                        if inactive_ok(T_, np.array(list(prow[tuple(z)].values())),
                                       L.z1, pf)}
            else:
                good = {tuple(z) for z in ina}
            act_z = {tuple(z) for z in phys_c} - good
            S = prune_label_free(list(L.Z), theta, act_z)
            th_p, free = {}, set()
            for lab, v in theta.items():
                kk = tuple(lab[s] for s in S)
                if lab in act_z:
                    th_p[kk] = v
                else:
                    th_p.setdefault(kk, 0.0)
                    free.add(kk)
            free -= {tuple(lab[s] for s in S) for lab in act_z}
        else:
            S = PTm.prune_label(list(L.Z), theta)
            th_p, free = {}, set()
            for lab, v in theta.items():
                th_p[tuple(lab[s] for s in S)] = v
        lw = [L.Z[s] for s in S]
        D, alpha, nl = _label_diag(th_p, lw, h, k, label_offsets, line_gate, fit, free=free)
        return D, alpha, nl, S, th_p, free

    Gc = frame_circuit(fops, L.z1, k) if fops else None
    if W_cache is not None and key in W_cache:
        trees, acts, tinfo = W_cache[key]
    else:
        trees, acts, tinfo = [], [], []
        for jl, grp in enumerate(groups):
            cg = [tm for tm in grp if canon_ok(tm.Z)]
            if fops:
                cg = framed_terms(cg, fops)
            if inactive == "free":
                act_z = {tuple(tm.zcode) for tm in cg}
                cg = cg + inert_terms([z for z in phys_c if tuple(z) not in act_z], len(L.z1))
            tkw = dict(lines=lines, line_gate=line_gate, n_pivots=n_pivots, anc=copy_anc)
            if tree_classical:   # C5k2
                tkw["classical"] = True
            if tree_spec is not None:
                o_, f_ = tree_spec[jl]
                T, ti = build_tree(cg, lay, list(o_), fit=f_, **tkw)
                ti.extra["spec"] = (list(o_), f_)
            elif order == "flag":
                from . import resources as rs_
                dcost = None
                if inactive == "auto":   # the label diagonal depends on the tree
                    dcost = lambda T_, pf_, grp=grp: rs_.nearterm_counts(
                        _label_stage(grp, T_, pf_, 1.0)[0])["n2"]
                T, ti, _, tab = flag_tree_search(cg, lay, _rows(grp), extra=dcost, **tkw)
                ti.extra["search"] = tab
            else:
                T, ti = build_tree(cg, lay, order, fit=fit, **tkw)
            trees.append(T)
            Tf = T if Gc is None else Circuit(k).extend(Gc).extend(T).extend(Gc.inverse())
            if Sc is not None:
                Tf = Circuit(k).extend(Sc).extend(Tf).extend(Sc.inverse())
            acts.append(leaf_amplitudes(Tf, grp, lay))
            tinfo.append(ti)
        if W_cache is not None:
            W_cache[key] = (trees, acts, tinfo)
    # flavor cores and label offsets
    head = Circuit(k).extend(fl.relmap(a, b, k))
    head.gate(fl.B12, [b], label="fix:B12^dag")
    hb = Circuit(k)
    SP._sq_into(hb, b, 2, h, k, sign=-1)
    head.extend(hb)
    tail = Circuit(k).extend(hb.inverse())
    tail.gate(fl.B12, [b], label="fix:B12")
    tail.extend(fl.relmap(a, b, k).inverse())
    tree_y, ((yw, yv),) = fl.zero_flag_tree(ctrl_wires, [0] * len(ctrl_wires), ranc, k, n_out=1)
    hy = Circuit(k)
    SP._sq_into(hy, yw, yv, h, k)
    if mbu:   # h per layer, cleared by measurement; the tree by measurement
        head = Circuit(k).extend(fl.relmap(a, b, k))
        head.gate(fl.B12, [b], label="fix:B12^dag")
        tail = Circuit(k).gate(fl.B12, [b], label="fix:B12")
        tail.extend(fl.relmap(a, b, k).inverse())
        hy = Circuit(k).extend(hb).extend(hy)
        h_clear = FM.mbu_clear(h, lambda m: FM._qp([(b, 2, m), (yw, yv, -m)], k), k)
        tree_clear = FM.tree_uncompute_mbu(ctrl_wires, [0] * len(ctrl_wires), ranc, k)
    comp = {zcode: 0.0 for zcode in phys_c}
    cores, finfo = [], []
    for jl, grp in enumerate(groups):
        fdesc = None
        pf = None
        if flag == "support":
            nzc = flag_support(trees[jl], _rows(grp), L.z1)
            pf, fcost = flag_forms(nzc, len(L.z1))
            tree_y, (yw, yv), un_y = support_flag(pf, L.z1, ranc, k, mbu=mbu)
            hy = Circuit(k)
            SP._sq_into(hy, yw, yv, h, k)
            if mbu:
                hy = Circuit(k).extend(hb).extend(hy)
                h_clear = FM.mbu_clear(h, lambda m, yw=yw, yv=yv: FM._qp(
                    [(b, 2, m), (yw, yv, -m)], k), k)
                tree_clear = un_y
            fdesc = {"forms": [(int(p_), list(f_)) for p_, f_ in pf], "cost": fcost,
                     "n_support": len(nzc)}
        D, alpha, nl, S, th_p, free = _label_stage(grp, trees[jl], pf, t)
        lw = [L.Z[s] for s in S]
        for zcode in phys_c:
            comp[zcode] -= alpha[tuple(zcode[s] for s in S)]
        if mbu:
            core = Circuit(k).extend(tree_y).extend(hy).extend(D).extend(h_clear) \
                .extend(tree_clear)
        else:
            un_t = tree_y.inverse() if flag == "tree" else un_y
            core = Circuit(k).extend(tree_y).extend(hy).extend(D).extend(hy.inverse()) \
                .extend(un_t)
        if not flavor_share:
            core = Circuit(k).extend(head).extend(core).extend(tail)
        cores.append(core)
        finfo.append({"label_pruned": len(lw), "lines": nl,
                      "d_sum": sum(1 for o in D.ops if len(o.targets) + len(o.controls) == 2)})
        if inactive != "fixed":
            finfo[-1]["labels"], finfo[-1]["free_labels"] = len(th_p), len(free)
        if fdesc is not None:
            finfo[-1]["flag"] = fdesc
    # compensation of the label offsets, as a grid function of Z (exact on phys Z)
    nZ, nz1 = len(L.Z), len(L.z1)
    extra = None
    if sym:   # Phi acts in the original frame: c(Z) = c(canon Z)
        cmap = {tuple(zc(b_.Z)): tuple(zc(canon(b_.Z))) for b_ in blocks}
        comp = {zcode: comp[cmap[zcode]] for zcode in phys_z}
    if label_offsets and any(abs(v) > 1e-14 for v in comp.values()):
        cz, _ = SP.fit_sparse_fourier(list(comp), [comp[z] for z in comp], nZ)
        extra = np.broadcast_to(cz.reshape((3,) * nZ + (1,) * nz1), (3,) * (nZ + nz1)).copy()
    if ft_opt:
        A, A_dag = FM.adder_pair(L, mbu=mbu)
    else:
        A = PTm.adder_circuit(L, adder)
        A_dag = A.inverse()
    C = Circuit(k).extend(A)
    pieces = {"adder": A}
    info = {"n_terms": len(terms), "n_groups": len(groups), "tree": tinfo, "flavor": finfo}
    if phase == "union":
        pm = fit if fit in ("best", "best_rot") else "rank"
        Ph, th, npt, nsup = fit_phase(list(zip(groups, acts)), lay, method=pm)
        Ph_end = Ph if extra is None else SP.diagonal_walk(th + extra, list(L.Z) + list(L.z1), k,
                                                         label="rot:Ph")
        info["phase"] = (npt, nsup)
        C.extend(Ph.inverse())
        pieces["Phi^dag"] = Ph.inverse()
        if Sc is not None:
            C.extend(Sc)
            pieces["S"] = Sc
        if Gc is not None:
            C.extend(Gc)
            pieces["frame"] = Gc
        if flavor_share:
            C.extend(head)
            pieces["flavor_head"] = head
        jm = [None] * len(trees)
        if junction:   # C5h: merge T_j's last block with T_{j+1}^dag's first
            for j in range(len(trees) - 1):
                jm[j] = junction_merge(trees[j], tinfo[j], trees[j + 1], tinfo[j + 1], k)
        info["junctions_merged"] = sum(x is not None for x in jm)
        for j, (T, core) in enumerate(zip(trees, cores)):
            Tl = T.inverse()
            if j > 0 and jm[j - 1] is not None:
                Tl = jm[j - 1][2]
            Tr = T
            if jm[j] is not None:
                Tr = Circuit(k).extend(jm[j][0]).extend(jm[j][1])
            C.extend(Tl).extend(core).extend(Tr)
            pieces[f"T^dag[{j}]"] = Tl
            pieces[f"flavor[{j}]"] = core
            pieces[f"T[{j}]"] = Tr
        if flavor_share:
            C.extend(tail)
            pieces["flavor_tail"] = tail
        if Gc is not None:
            C.extend(Gc.inverse())
            pieces["frame^dag"] = Gc.inverse()
        if Sc is not None:
            C.extend(Sc_dag)
            pieces["S^dag"] = Sc_dag
        C.extend(Ph_end)
        pieces["Phi"] = Ph_end
    elif phase == "layer":
        if Sc is not None:
            raise ValueError("sym needs phase='union'")
        if Gc is not None:
            raise ValueError("z1_frame needs phase='union'")
        if flavor_share:
            C.extend(head)
            pieces["flavor_head"] = head
        info["phase"] = []
        for j, (grp, T, act, core) in enumerate(zip(groups, trees, acts, cores)):
            last = j == len(groups) - 1
            Ph, th, npt, nsup = fit_phase([(grp, act)], lay)
            info["phase"].append((npt, nsup))
            Phe = Ph if (extra is None or not last) else SP.diagonal_walk(
                th + extra, list(L.Z) + list(L.z1), k, label="rot:Ph")
            W = Circuit(k).extend(T).extend(Ph)
            C.extend(W.inverse()).extend(core).extend(T).extend(Phe)
            pieces[f"W^dag[{j}]"] = W.inverse()
            pieces[f"flavor[{j}]"] = core
            pieces[f"W[{j}]"] = Circuit(k).extend(T).extend(Phe)
        if flavor_share:
            C.extend(tail)
            pieces["flavor_tail"] = tail
    else:
        raise ValueError(phase)
    C.extend(A_dag)
    pieces["adder^dag"] = A_dag
    info["ft_opt"], info["ft_negate"] = ft_opt, ft_negate
    if ft_lookup:
        info["ft_lookup"] = True
    if nZ_w is not None:
        info["z_label"] = ("wrapped", nZ_w)
    return PTm.PairTerm(C, L, pieces, info)
