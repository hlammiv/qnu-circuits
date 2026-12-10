"""Flavor pair gate U_F = exp(-i theta Pi_sym) and its controlled and
multiplexed versions (notes task C3: C3.0, C3a, C3b.1, C3b.2).

Identities (primer E1-E3; checked in tests/test_flavor.py)
-----------------------------------------------------------
* V = SUM_{a->b} SUM_{b->a} (operator order; in time SUM_{b->a} first) maps
  |x, y> -> |x + y, x - y>, and V SWAP V^dag = 1 (x) X12.
* exp(-i theta Pi_sym) = exp(-i theta/2) exp(-i (theta/2) SWAP)
  = V^dag [1 (x) G(theta)] V,  G = Ph(-theta, -theta/2, -theta/2) R^{(12)}(theta)
  = exp(-i theta (1 + X12)/2).
* G = B12 diag(e^{-i theta}, e^{-i theta}, 1) B12^dag with B12 the Hadamard on
  levels {1, 2} (B12|1> = |+>, B12|2> = |->).  Hence every controlled or
  multiplexed version is

      V^dag (1 (x) B12) D (1 (x) B12^dag) V,
      D = exp(-i theta(x) [x in the control set] [t in {0, 1}]),

  a diagonal on (controls/label, flavor target t).  V, V^dag, B12, B12^dag are
  never controlled: they cancel wherever D acts trivially.

Constructions of the diagonal D
-------------------------------
``direct``      no ancilla: D synthesised by :func:`diagonal_nq` (Fourier lines
                over Z_3^n, one SUM/SUM^dag walk per pivot wire).
``anc_native``  ancillas: zero-flag tree.  For controls x_i with reference
                values v_i, y = (x_1 - v_1)^2 + (x_2 - v_2)^2 (mod 3) is 0 iff both
                match (squares are 0/1 and 1 + 1 != 0); each node is two C'(X)
                (6 SUM).  The tree stops at 2 flags (k - 2 ancillas) and D is a
                3-qutrit diagonal on (flag1, flag2, t) by :func:`diagonal_nq`
                (12 SUM); then the tree is uncomputed.
``anc_ft``      same nodes (C'(X): t += i^2, 3 P9 each, exact,
                :func:`qnu.arith_bcrs.cprime_x_p9`), tree down to one flag y,
                and the phase goes on one more ancilla h = y^2 - (t + 1)^2, which
                is 2 iff (y = 0 and t != 2): D = diag(1, 1, e^{-i theta}) on h.
                Exactly one arbitrary-angle diagonal rotation per distinct angle.

Clifford+T status (resources classifier and number theory, see analysis/c3)
--------------------------------------------------------------------------
U_F(theta) is exactly Clifford+T (any number of ancillas) iff theta = 0 or pi
(mod 2 pi), where it is 1 or -SWAP.  B12 is never exact (entries 1/sqrt2; 2 is
inert in Z[zeta_9], so no element of Q(zeta_9) has |x|^2 = 1/2).
"""
from __future__ import annotations

import itertools
from typing import Mapping, Sequence

import numpy as np

from . import qutrit_sim as qs
from .qutrit_sim import Circuit, SUM, SUM_DAG, X_PLUS, X_MINUS
from . import arith as ar
from . import arith_bcrs as bc

__all__ = [
    "B12", "g_gate", "g_tilde", "relmap", "pair_flavor_gate", "turro_gate",
    "turro_target", "diagonal_nq", "zero_flag_tree", "controlled_flavor_gate",
    "controlled_flavor_target", "multiplexed_flavor_gate", "multiplexed_flavor_target",
    "apply_sparse", "restricted_columns", "uf_exact_clifford_t",
]

#: Hadamard on levels {1, 2}: |0> -> |0>, |1> -> |+>, |2> -> |->
_R2 = np.sqrt(0.5)
#: columns |0>, |+>, |->; real symmetric involution (B12 = B12^dag = B12^-1)
B12 = np.array([[1, 0, 0], [0, _R2, _R2], [0, _R2, -_R2]], dtype=complex)


def g_gate(theta: float) -> np.ndarray:
    """G(theta) = Ph(-theta, -theta/2, -theta/2) R^{(12)}(theta) = exp(-i theta (1+X12)/2)."""
    return qs.phase([-theta, -theta / 2, -theta / 2]) @ qs.givens(1, 2, theta)


def g_tilde(theta: float) -> np.ndarray:
    """exp(-i theta X12 / 2) = e^{+i theta/2} G(theta) (determinant e^{-i theta/2})."""
    return np.exp(0.5j * theta) * g_gate(theta)


def relmap(a: int = 0, b: int = 1, k: int | None = None) -> Circuit:
    """V = SUM_{a->b} SUM_{b->a}: |x, y> -> |x + y, x - y> (2 SUM)."""
    return Circuit(k).gate(SUM, [b, a], label="SUM").gate(SUM, [a, b], label="SUM")


def pair_flavor_gate(theta: float, a: int = 0, b: int = 1, k: int | None = None, *,
                     split: bool = False) -> Circuit:
    """C3a: exp(-i theta Pi_sym) on flavor qutrits (a, b), global phase included.
    4 SUM, one single-qutrit gate G(theta) (``split=True``: Ph and R^{(12)})."""
    C = Circuit(k).extend(relmap(a, b, k))
    if split:
        C.gate(qs.givens(1, 2, theta), [b], label="R12")
        C.gate(qs.phase([-theta, -theta / 2, -theta / 2]), [b], label="Ph")
    else:
        C.gate(g_gate(theta), [b], label="G")
    return C.extend(relmap(a, b, k).inverse())


# ----------------------------------------------------------------------------
# Turro et al., arXiv:2407.13914, Fig. 2 (fig:qutrit_qc)
# ----------------------------------------------------------------------------
def _cx(c, t):
    return Circuit(2).gate(SUM, [c, t], label="CX")


def turro_gate(Jt: float, *, reading: str = "operator", x12: str = "fixed") -> Circuit:
    """Turro et al. Fig. 2 on wires (0, 1) = (top, bottom).

    Drawn left to right: CX(0->1), CX(1->0), X^{12} on 1, CX^dag(1->0),
    Ph(-2Jt, 0, 0) on 1, CX^dag(0->1).  ``reading='diagram'`` applies them in
    that order; ``'operator'`` reads the row as an operator product (rightmost
    gate first).  ``x12``: ``'fixed'`` = entries cos(2Jt), -i sin(2Jt) (their
    App. X^{12}_alpha at alpha = 4Jt); ``'printed'`` = the printed matrix
    cos(Jt), -i sin(Jt); ``'label'`` = their App. definition at the printed
    label alpha = -2Jt (cos(Jt), +i sin(Jt))."""
    ang = {"fixed": 4 * Jt, "printed": 2 * Jt, "label": -2 * Jt}[x12]
    c, s = np.cos(ang / 2), np.sin(ang / 2)
    X = np.array([[1, 0, 0], [0, c, -1j * s], [0, -1j * s, c]])
    seq = [("g", SUM, [0, 1]), ("g", SUM, [1, 0]), ("g", X, [1]), ("g", SUM_DAG, [1, 0]),
           ("g", qs.phase([-2 * Jt, 0, 0]), [1]), ("g", SUM_DAG, [0, 1])]
    if reading == "operator":
        seq = seq[::-1]
    elif reading != "diagram":
        raise ValueError(reading)
    C = Circuit(2)
    for _, U, w in seq:
        C.gate(U, w)
    return C


def turro_target(Jt: float) -> np.ndarray:
    """exp(-i Jt lambda.lambda), lambda.lambda = 2 SWAP - 2/3 (Gell-Mann)."""
    return np.exp(2j * Jt / 3) * (np.cos(2 * Jt) * np.eye(9) - 1j * np.sin(2 * Jt) * qs.SWAP)


# ----------------------------------------------------------------------------
# general n-qutrit diagonal (C0b generalised)
# ----------------------------------------------------------------------------
def _norm_line(kvec):
    """Scale a nonzero vector in Z_3^n so its last nonzero entry is 1."""
    piv = max(i for i, v in enumerate(kvec) if v % 3)
    inv = 1 if kvec[piv] % 3 == 1 else 2
    return tuple((inv * v) % 3 for v in kvec), piv


def diagonal_nq(phi: np.ndarray, wires: Sequence[int], k: int | None = None,
                tol: float = 1e-11) -> Circuit:
    """exp(i phi[x_0, .., x_{n-1}]) on ``wires`` (first wire = first index),
    global phase included, from SUM/SUM^dag and single-qutrit phases, no ancilla.

    phi = c + sum_l theta_l(l . x) over projective lines l (last nonzero
    coefficient 1, on the *pivot* wire p).  For each pivot, the pivot qutrit
    walks the values x_p + l'.x' (l' on earlier wires) along a shortest closed
    SUM walk (:func:`qnu.arith.shift_walk`), with a phase at each line.  At most
    sum_p 3^p = (3^n - 3)/2 SUM-type gates (Gray-code walk)."""
    wires = tuple(int(w) for w in wires)
    n = len(wires)
    phi = np.asarray(phi, dtype=float).reshape((3,) * n)
    ph = np.fft.fftn(phi) / 3 ** n
    w3 = np.exp(2j * np.pi / 3)
    s = np.arange(3)
    lines: dict = {}
    for kv in itertools.product(range(3), repeat=n):
        if not any(kv) or abs(ph[kv]) <= tol:
            continue
        l, p = _norm_line(kv)
        lines.setdefault(p, {})[l] = None
    C = Circuit(k)
    c0 = float(np.real(ph[(0,) * n]))
    if abs(c0) > tol:
        C.gate(qs.phase([c0] * 3), [wires[0]], label="global")
    for p in sorted(lines):
        th = {}
        for l in lines[p]:
            v = np.zeros(3)
            for mult in (1, 2):
                kk = tuple((mult * li) % 3 for li in l)
                v = v + np.real(ph[kk] * w3 ** (mult * s))
            if np.max(np.abs(v - v[0])) > tol or abs(v[0]) > tol:
                th[l[:p]] = v
        if not th:
            continue
        if p == 0:
            C.gate(qs.phase(th[()]), [wires[0]], label="Ph")
            continue
        path = ar.shift_walk(list(th), p)
        done = set()
        for i, q in enumerate(path):
            if i > 0:
                prv = path[i - 1]
                j = next(jj for jj in range(p) if prv[jj] != q[jj])
                g = SUM if (q[j] - prv[j]) % 3 == 1 else SUM_DAG
                C.gate(g, [wires[j], wires[p]], label="SUM" if g is SUM else "SUM^dag")
            if q in th and q not in done:
                C.gate(qs.phase(th[q]), [wires[p]], label=f"Ph{q}")
                done.add(q)
    return C


# ----------------------------------------------------------------------------
# zero-flag tree (value controls via ancillas)
# ----------------------------------------------------------------------------
def _xpow(s):
    return np.linalg.matrix_power(X_PLUS, int(s) % 3)


def _sq_into(C: Circuit, src: int, v: int, anc: int, k, sign: int = 1):
    """anc += sign * (x_src - v)^2 with one C'(X) (3 SUM, 3 P9; exact Clifford+P9)."""
    if v % 3:
        C.gate(_xpow(-v), [src], label=f"X^{-v}")
    C.extend(bc.cprime_x_p9(src, anc, k, inverse=(sign < 0)))
    if v % 3:
        C.gate(_xpow(v), [src], label=f"X^{v}")


def _node(C, s1, v1, s2, v2, anc, k):
    """anc += (x1 - v1)^2 + (x2 - v2)^2: two C'(X), 6 SUM, 6 P9 (exact).
    (The one-shot multiplexed shift T_f for this f costs 9 SUM and is not
    Clifford+T, so it is not used.)"""
    _sq_into(C, s1, v1, anc, k)
    _sq_into(C, s2, v2, anc, k)


def zero_flag_tree(controls: Sequence[int], values: Sequence[int], ancillas: Sequence[int],
                   k: int | None = None, *, n_out: int = 1):
    """Circuit computing, into fresh |0> ancillas, flag wires such that every
    control equals its value iff every flag equals its flag value.  Binary tree
    of nodes y = (a - va)^2 + (b - vb)^2 (y = 0 iff both match), reduced until
    at most ``n_out`` flags remain; uses max(len(controls) - n_out, 0) ancillas.
    Returns (circuit, [(flag_wire, flag_value), ...]); an untouched control is
    its own flag, with its control value."""
    nodes = [(int(c), int(v) % 3) for c, v in zip(controls, values)]
    anc = list(ancillas)
    need = max(len(nodes) - n_out, 0)
    if len(anc) < need:
        raise ValueError(f"need {need} ancillas")
    C = Circuit(k)
    while len(nodes) > n_out:           # queue order = balanced binary tree
        (s1, v1), (s2, v2) = nodes[0], nodes[1]
        a = anc.pop(0)
        _node(C, s1, v1, s2, v2, a, k)
        nodes = nodes[2:] + [(a, 0)]
    return C, nodes


# ----------------------------------------------------------------------------
# C3b.1 controlled flavor gate
# ----------------------------------------------------------------------------
def controlled_flavor_gate(theta: float, controls: Sequence[int], values: Sequence[int],
                           a: int, b: int, k: int | None = None, *, method: str = "direct",
                           ancillas: Sequence[int] = ()) -> Circuit:
    """C3b.1: U_F(theta) on flavors (a, b) iff controls == values, identity
    otherwise (global phase exact).

    method: 'direct' (no ancilla, :func:`diagonal_nq`), 'phase_on_control'
    (one control only: C(G~) via :func:`qnu.arith_bcrs.controlled_u_native`
    plus the phase e^{-i theta/2} on the control), 'anc_native',
    'anc_ft' (see module docstring; anc_ft needs len(controls) ancillas,
    anc_native max(len(controls) - 2, 0))."""
    controls = [int(c) for c in controls]
    values = [int(v) % 3 for v in values]
    C = Circuit(k).extend(relmap(a, b, k))
    if method == "phase_on_control":
        if len(controls) != 1:
            raise ValueError("phase_on_control takes one control")
        C.extend(bc.controlled_u_native(g_tilde(theta), controls[0], values[0], b, k))
        ph = np.zeros(3)
        ph[values[0]] = -theta / 2
        C.gate(qs.phase(ph), [controls[0]], label="Ph_ctrl")
        return C.extend(relmap(a, b, k).inverse())
    C.gate(B12, [b], label="B12^dag")
    if method == "direct":
        n = len(controls)
        phi = np.zeros((3,) * (n + 1))
        phi[tuple(values) + (0,)] = phi[tuple(values) + (1,)] = -theta
        C.extend(diagonal_nq(phi, controls + [b], k))
    elif method in ("anc_native", "anc_ft"):
        anc = list(ancillas)
        if method == "anc_native":
            # tree down to 2 flags, then a 3-qutrit diagonal (12 SUM): a third
            # tree node (12 SUM incl. uncompute) would save only 9
            comp, flags = zero_flag_tree(controls, values, anc, k, n_out=2)
            C.extend(comp)
            fw = [w for w, _ in flags]
            phi = np.zeros((3,) * (len(fw) + 1))
            fv = tuple(v for _, v in flags)
            phi[fv + (0,)] = phi[fv + (1,)] = -theta
            C.extend(diagonal_nq(phi, fw + [b], k))
        else:
            comp, ((fw, fv),) = zero_flag_tree(controls, values, anc, k, n_out=1)
            C.extend(comp)
            h = anc[len(controls) - 1]
            hc = Circuit(k)
            _sq_into(hc, fw, fv, h, k)            # h += (y - fv)^2
            _sq_into(hc, b, 2, h, k, sign=-1)     # h -= (t + 1)^2  [(t-2)^2 = (t+1)^2]
            C.extend(hc)
            C.gate(qs.phase([0.0, 0.0, -theta]), [h], label="Rz(theta)")
            C.extend(hc.inverse())
        C.extend(comp.inverse())
    else:
        raise ValueError(method)
    C.gate(B12, [b], label="B12")
    return C.extend(relmap(a, b, k).inverse())


def controlled_flavor_target(theta: float, n_controls: int, values: Sequence[int]) -> np.ndarray:
    """Dense target on [controls..., a, b] (guarded by the caller's size)."""
    dc = 3 ** n_controls
    idx = int(np.ravel_multi_index(tuple(int(v) for v in values), (3,) * n_controls)) \
        if n_controls else 0
    U = np.eye(dc * 9, dtype=complex)
    U[idx * 9:(idx + 1) * 9, idx * 9:(idx + 1) * 9] = qs.exp_pi_sym(theta)
    return U


# ----------------------------------------------------------------------------
# C3b.2 multiplexed flavor gate
# ----------------------------------------------------------------------------
def _fuse(thetas: Mapping, tol: float = 1e-12) -> list:
    """Group label values by angle: [(theta_j, [labels]), ...] (theta != 0)."""
    groups: list = []
    for lab, th in sorted(thetas.items()):
        if abs(np.angle(np.exp(1j * th))) <= tol:
            continue
        for g in groups:
            if abs(np.angle(np.exp(1j * (th - g[0])))) <= tol:
                g[1].append(tuple(lab))
                break
        else:
            groups.append([float(th), [tuple(lab)]])
    return [(t, labs) for t, labs in groups]


def multiplexed_flavor_gate(thetas: Mapping, label: Sequence[int], a: int, b: int,
                            k: int | None = None, *, controls: Sequence[int] = (),
                            values: Sequence[int] = (), method: str = "direct",
                            ancillas: Sequence[int] = ()) -> Circuit:
    """C3b.2: sum_z |z><z| (x) U_F(thetas[z]) on (label, a, b), optionally also
    controlled on ``controls == values`` (the relative-register reference).
    Labels missing from ``thetas`` get theta = 0.

    'direct': V^dag B12 D B12^dag V with D = diagonal_nq on (label, controls, b)
    (no ancilla).  'anc_native': controls -> zero flag (tree), D on (label, flag, b)
    by diagonal_nq.  'anc_ft': one arbitrary rotation per *distinct* angle
    (fused labels): for each group j, u = 1 - sum_{z in S_j} [label == z] (0 iff
    label in S_j; each [label == z] = 1 - y_z^2 from a label zero-flag tree),
    or u = sum_{z not in S_j} [label == z], whichever is shorter; w = u^2 + r^2
    with r the control flag (only if both exist), h = flag^2 - (t+1)^2 is 2 iff
    (flag = 0 and t != 2); diag(1, 1, e^{-i theta_j}) on h; uncompute.
    Ancillas for anc_ft: (L - 1) + max(k_c - 1, 0) + 3 (u, w, h)."""
    label = [int(x) for x in label]
    controls = [int(c) for c in controls]
    values = [int(v) % 3 for v in values]
    L = len(label)
    C = Circuit(k).extend(relmap(a, b, k))
    C.gate(B12, [b], label="B12^dag")
    if method in ("direct", "anc_native"):
        if method == "anc_native" and controls:
            comp, flags = zero_flag_tree(controls, values, ancillas, k, n_out=1)
            cw, cv = [w for w, _ in flags], [v for _, v in flags]
        else:
            comp, cw, cv = Circuit(k), controls, values
        C.extend(comp)
        nc = len(cw)
        phi = np.zeros((3,) * (L + nc + 1))
        for z in itertools.product(range(3), repeat=L):
            th = thetas.get(z, 0.0)
            phi[z + tuple(cv) + (0,)] = phi[z + tuple(cv) + (1,)] = -th
        C.extend(diagonal_nq(phi, label + list(cw) + [b], k))
        C.extend(comp.inverse())
    elif method == "anc_ft":
        anc = list(ancillas)
        if controls:
            nca = max(len(controls) - 1, 0)
            ccomp, ((rw, rv),) = zero_flag_tree(controls, values, anc[:nca], k)
            anc = anc[nca:]
        else:
            ccomp, rw, rv = Circuit(k), None, 0
        lab_anc, (u, w, h) = anc[:max(L - 1, 0)], anc[max(L - 1, 0):max(L - 1, 0) + 3]
        C.extend(ccomp)
        all_labs = set(itertools.product(range(3), repeat=L))
        for th, labs in _fuse(thetas):
            # u = 0 iff label in S_j: either 1 - sum_{S_j} [label == z] or
            # sum_{not S_j} [label == z], whichever needs fewer label matches
            comp_set = sorted(all_labs - set(labs))
            uc = Circuit(k)
            if len(labs) <= len(comp_set):
                uc.gate(X_PLUS, [u], label="X")                 # u = 1
                for z in labs:                                  # u -= [label == z]
                    tc, ((yw, yv),) = zero_flag_tree(label, z, lab_anc, k)
                    uc.extend(tc)
                    _sq_into(uc, yw, yv, u, k)                  # u += y^2 - 1
                    uc.gate(X_MINUS, [u], label="X^-1")
                    uc.extend(tc.inverse())
            else:
                for z in comp_set:                              # u += [label == z]
                    tc, ((yw, yv),) = zero_flag_tree(label, z, lab_anc, k)
                    uc.extend(tc)
                    uc.gate(X_PLUS, [u], label="X")
                    _sq_into(uc, yw, yv, u, k, sign=-1)         # u += 1 - y^2
                    uc.extend(tc.inverse())
            hc = Circuit(k).extend(uc)
            flags = ([(u, 0)] if uc.ops else []) + ([(rw, rv)] if rw is not None else [])
            if len(flags) == 2:
                _sq_into(hc, u, 0, w, k)
                _sq_into(hc, rw, rv, w, k)
                fw, fv = w, 0
            elif flags:
                fw, fv = flags[0]
            else:
                fw = None
            if fw is not None:
                _sq_into(hc, fw, fv, h, k)                      # h += flag^2
            _sq_into(hc, b, 2, h, k, sign=-1)                   # h -= (t + 1)^2
            C.extend(hc)
            C.gate(qs.phase([0.0, 0.0, -th]), [h], label="Rz(theta_j)")
            C.extend(hc.inverse())
        C.extend(ccomp.inverse())
    else:
        raise ValueError(method)
    C.gate(B12, [b], label="B12")
    return C.extend(relmap(a, b, k).inverse())


def multiplexed_flavor_target(thetas: Mapping, L: int, n_controls: int = 0,
                              values: Sequence[int] = ()) -> np.ndarray:
    """Block-diagonal dense target on [label (L), controls, a, b]."""
    dc = 3 ** n_controls
    cidx = int(np.ravel_multi_index(tuple(values), (3,) * n_controls)) if n_controls else 0
    blocks = []
    for z in itertools.product(range(3), repeat=L):
        Bz = np.eye(dc * 9, dtype=complex)
        Bz[cidx * 9:(cidx + 1) * 9, cidx * 9:(cidx + 1) * 9] = qs.exp_pi_sym(thetas.get(z, 0.0))
        blocks.append(Bz)
    from scipy.linalg import block_diag
    return block_diag(*blocks)


# ----------------------------------------------------------------------------
# sparse basis-state simulation (for registers beyond the dense guard)
# ----------------------------------------------------------------------------
def apply_sparse(C: Circuit, levels: Sequence[int], amp: complex = 1.0, tol: float = 1e-13):
    """Apply C to the basis state |levels>; returns (rows (N, k) int array, amps).
    Exact; cost grows only with the number of nonzero amplitudes."""
    k = len(levels)
    rows = np.array([levels], dtype=np.int64)
    amps = np.array([amp], dtype=complex)
    pw = 3 ** np.arange(k - 1, -1, -1, dtype=np.int64)
    for op in C.ops:
        if op.kind != "gate":
            raise ValueError("permutation ops not supported")
        t = list(op.targets)
        m = len(t)
        if op.controls:
            on = np.all(rows[:, list(op.controls)] == np.array(op.control_values), axis=1)
        else:
            on = np.ones(len(rows), dtype=bool)
        keep_r, keep_a = rows[~on], amps[~on]
        r, a_ = rows[on], amps[on]
        if len(r):
            col = np.zeros(len(r), dtype=np.int64)
            for j, q in enumerate(t):
                col = 3 * col + r[:, q]
            new_r, new_a = [], []
            for out in range(3 ** m):
                coef = op.U[out, col]
                nz = np.abs(coef) > tol
                if not nz.any():
                    continue
                rr = r[nz].copy()
                digs = np.unravel_index(out, (3,) * m)
                for j, q in enumerate(t):
                    rr[:, q] = digs[j]
                new_r.append(rr)
                new_a.append(coef[nz] * a_[nz])
            r = np.concatenate(new_r) if new_r else r[:0]
            a_ = np.concatenate(new_a) if new_a else a_[:0]
        rows = np.concatenate([keep_r, r])
        amps = np.concatenate([keep_a, a_])
        key = rows @ pw
        uk, inv = np.unique(key, return_inverse=True)
        acc = np.zeros(len(uk), dtype=complex)
        np.add.at(acc, inv, amps)
        first = np.zeros(len(uk), dtype=np.int64)
        first[inv[::-1]] = np.arange(len(inv))[::-1]
        rows = rows[first]
        nz = np.abs(acc) > tol
        rows, amps = rows[nz], acc[nz]
    return rows, amps


def restricted_columns(C: Circuit, k: int, data: Sequence[int], inputs, *,
                       tol: float = 1e-12) -> tuple:
    """For each data basis input (levels on ``data`` wires, all other wires
    |0>), return the output restricted to data wires (dict index -> amp over
    the data register) and the leaked norm (amplitude with an ancilla != 0)."""
    data = list(data)
    others = [q for q in range(k) if q not in data]
    cols, leak = [], 0.0
    for lv in inputs:
        full = [0] * k
        for q, v in zip(data, lv):
            full[q] = int(v)
        rows, amps = apply_sparse(C, full)
        ok = np.all(rows[:, others] == 0, axis=1) if others else np.ones(len(rows), bool)
        leak = max(leak, float(np.sum(np.abs(amps[~ok]) ** 2)))
        idx = np.zeros(int(ok.sum()), dtype=np.int64)
        for q in data:
            idx = 3 * idx + rows[ok][:, q]
        cols.append(dict(zip(idx.tolist(), amps[ok])))
    return cols, leak


# ----------------------------------------------------------------------------
# exactness of U_F in Clifford+T
# ----------------------------------------------------------------------------
def uf_exact_clifford_t(u_power: int, order: int = 18) -> bool:
    """For u = e^{-i theta} = e^{2 pi i u_power/order} a root of unity in
    Q(zeta_9) (order 18): is (1 + u)/2 in Z[1/3, zeta_9]?  Necessary for U_F
    to be exactly Clifford+T (any ancillas, any global phase in mu_18, see
    analysis/c3/RESULTS.md).  Test: the field norm N((1+u)/2) must lie in
    Z[1/3]; N(1+u) is computed as the product over Galois conjugates."""
    u = np.exp(2j * np.pi * u_power / order)
    if abs(1 + u) < 1e-12:
        return True  # (1+u)/2 = 0
    # Galois group of Q(zeta_18) = Q(zeta_9): zeta_18 -> zeta_18^j, gcd(j, 18) = 1
    js = [j for j in range(1, 18) if np.gcd(j, 18) == 1]
    N = np.prod([(1 + np.exp(2j * np.pi * u_power * j / order)) / 2 for j in js])
    N = float(np.real(N))
    # N in Z[1/3] <=> N * 3^e integer for some e; N = m / 2^6 with m | 3-power
    for e in range(0, 12):
        x = N * 3 ** e
        if abs(x - round(x)) < 1e-9 and round(x) != 0:
            return True
    return False
