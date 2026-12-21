"""L1c2: cheaper fault-tolerant (Clifford+T) pieces for the (B) Trotter step.

Everything here is exact.  Two levels, chosen by the callers' ``ft_opt``:

* ``'exact'``: unitary circuits with fewer T than the C1/C5 forms.
* ``'mbu'``: additionally, MEASUREMENT-BASED UNCOMPUTATION (mid-circuit
  measurement + classically controlled Clifford/T corrections) of ancillas
  that hold a computed function g(x) of other wires.

1. Measurement-based uncomputation (:func:`mbu_clear`)
------------------------------------------------------
An ancilla a holds |g(x)>.  Measure it in the Fourier basis (apply
DFT |g> = sum_m w^{mg}|m>/sqrt3, then measure m): the data pick up the phase
w^{m g(x)}, w = e^{2 pi i/3}; the correction w^{-m g(x)} is applied classically
controlled on m, and a is reset to |0>.  If g is a quadratic polynomial (e.g. a
zero-flag node (x1-v1)^2 + (x2-v2)^2, or any C'(X) output), the correction is
a product of single-qutrit Clifford phases: the uncompute costs **0 T**
(the qutrit analogue of Gidney's measured AND uncompute, arXiv:1709.06648).
If g is cubic (a carry) the correction costs one C'(X) (3 T) instead of the
shift's 9-18 T.

Circuits are built in the *deferred-measurement* form so that every check
is an ordinary unitary simulation: DFT on a ('mbu:meas'), every correction
op for outcome m controlled on a = m (label prefix 'mbu<m>|'), then DFT^dag on
a ('mbu:reset'; a is then |0> exactly, since after the corrections it is
sum_m |m>/sqrt3 independent of the data).  :func:`realize` turns such a
circuit into the circuit actually run for outcome m (default 1): resets are
dropped, outcome-m corrections lose their a-control, the others are dropped.
Costs are always counted on ``realize(C, 1)`` and checked equal for m = 2.

2. Cubic shifts with one product (:func:`shift2`)
-------------------------------------------------
A two-control shift t += f(x, y) with F_3-degree <= 3 (no x^2 y^2) is written
f = lam u^2 v + sum_k s_k l_k^2 + linear + const with linear forms u, v, l_k
(searched; :func:`cubic_rep`).  The balanced half carry has
c(a, b) = (b - a)^2 (a + b) - (a + b): ONE cubic monomial and no squares.
Circuit: (x, y) -> (u, v) in place (SUMs, free), w += u^2 into a clean
ancilla (C'(X), 3 T), t += lam w v = lam [(w + v)^2 - (w - v)^2] (2 C'(X), 6 T),
uncompute w (3 T, or 0 T by MBU), squares (3 T each), linear/const (free).
Carry shift: 12 T exact / 9 T with MBU, against 18 T for the C1 form
(:func:`qnu.arith_bcrs.shift2_cubic_p9`).  The phase w^{c f} (MBU correction)
costs 3 T (w = u^2; w^{c lam w v} is a Clifford CZ power; squares and linear
terms are Clifford phases).

3. Adder (:func:`adder_pair`)
-----------------------------
Our balanced ripple adder (half cells, :func:`qnu.arith.ripple_adder`) with
every carry shift by :func:`shift2`.  With MBU, every shift that clears an
ancilla (the carry wires; in A^dag also the Z pad trits) is replaced by a
Fourier measurement and cubic-phase corrections.  T per pair term (both
components, A and A^dag): 288 (C1) -> 192 ('exact') -> 96 ('mbu').

4. Controlled negation (:func:`ctrl_negate_ft`)
-----------------------------------------------
t -> -t iff f = 1 (f in {0, 1}) is t -> t (1 + f): p += f t into a clean
ancilla (2 C'(X), 6 T), t += p, then p = 2 f t is cleared (6 T exact; by MBU
the correction w^{-2m f t} is a Clifford CZ power, 0 T).  Replaces the two
fixed non-Clifford V gates of :func:`qnu.muxw.ctrl_negate`.

5. Zero-flag trees (:func:`tree_nodes`, :func:`tree_uncompute_mbu`): the
uncompute of a :func:`qnu.flavor.zero_flag_tree` by MBU costs 0 T.
"""
from __future__ import annotations

import functools
import itertools
import math
from typing import Callable, Sequence

import numpy as np

from . import qutrit_sim as qs
from . import arith as ar
from . import arith_bcrs as bc
from .qutrit_sim import Circuit, SUM, SUM_DAG, X_PLUS, X12

__all__ = ["DFT", "mbu_clear", "realize", "has_mbu", "cubic_rep", "shift2", "phase2",
           "adder_component", "adder_pair", "ctrl_negate_ft", "tree_nodes",
           "tree_uncompute_mbu", "quad_phase"]

OMEGA = np.exp(2j * np.pi / 3)
DFT = np.array([[OMEGA ** (x * s) for x in range(3)] for s in range(3)]) / math.sqrt(3)


def _wdiag(f: Callable[[int], int]) -> np.ndarray:
    """diag(w^{f(0)}, w^{f(1)}, w^{f(2)})."""
    return np.diag([OMEGA ** (int(f(x)) % 3) for x in range(3)]).astype(complex)


# ----------------------------------------------------------------------------
# 1. measurement-based uncompute (deferred form) and realization
# ----------------------------------------------------------------------------
def mbu_clear(anc: int, corr: Callable[[int], Circuit], k: int) -> Circuit:
    """Clear ancilla ``anc`` (holding g(x)) by Fourier measurement; ``corr(m)``
    must return a circuit implementing w^{-m g(x)} on the other wires (it may
    use clean ancillas, including nested :func:`mbu_clear`).  Deferred form
    (module docstring); run :func:`realize` for the executed branch."""
    C = Circuit(k).gate(DFT, [anc], label="mbu:meas")
    for m in (1, 2):
        for op in corr(m).ops:
            if anc in op.targets or anc in op.controls:
                raise ValueError("correction must not touch the measured ancilla")
            C.ops.append(qs.Op("gate", U=op.U, targets=op.targets,
                               controls=tuple(op.controls) + (anc,),
                               control_values=tuple(op.control_values) + (m,),
                               label=f"mbu{m}|" + op.label))
    return C.gate(DFT.conj().T, [anc], label="mbu:reset")


def has_mbu(C: Circuit) -> bool:
    return any(op.label.startswith(("mbu1|", "mbu2|", "mbu:")) for op in C.ops)


def _realize_op(op, m):
    while True:
        lab = op.label
        if lab.startswith("mbu:reset"):
            return None
        if lab.startswith("mbu1|") or lab.startswith("mbu2|"):
            if int(lab[3]) != m:
                return None
            op = qs.Op("gate", U=op.U, targets=op.targets, controls=tuple(op.controls[:-1]),
                       control_values=tuple(op.control_values[:-1]), label=lab[5:])
            continue
        return op


def realize(C: Circuit, m: int = 1) -> Circuit:
    """The circuit executed when every Fourier measurement gives outcome m
    (classical control resolved; resets dropped).  Identity on circuits
    without MBU gadgets."""
    if not has_mbu(C):
        return C
    out = Circuit(C.k)
    for op in C.ops:
        o = _realize_op(op, m)
        if o is not None:
            out.ops.append(o)
    return out


# ----------------------------------------------------------------------------
# linear algebra over F_3 on two wires
# ----------------------------------------------------------------------------
_GENS = {"x+=y": ((1, 1), (0, 1)), "x-=y": ((1, 2), (0, 1)), "y+=x": ((1, 0), (1, 1)),
         "y-=x": ((1, 0), (2, 1)), "-x": ((2, 0), (0, 1)), "-y": ((1, 0), (0, 2))}


def _mm(A, B):
    return tuple(tuple(sum(A[i][l] * B[l][j] for l in range(2)) % 3 for j in range(2))
                 for i in range(2))


@functools.lru_cache(maxsize=None)
def _gl2_words() -> dict:
    """Shortest word (list of generator names, applied in order) for every
    M in GL_2(F_3), acting on the column (x, y)."""
    I = ((1, 0), (0, 1))
    words = {I: []}
    frontier = [I]
    while frontier:
        nxt = []
        for M in frontier:
            for g, G in _GENS.items():
                M2 = _mm(G, M)
                if M2 not in words:
                    words[M2] = words[M] + [g]
                    nxt.append(M2)
        frontier = nxt
    return words


def _apply_gen(C: Circuit, g: str, x: int, y: int) -> None:
    if g == "x+=y":
        C.gate(SUM, [y, x], label="SUM")
    elif g == "x-=y":
        C.gate(SUM_DAG, [y, x], label="SUM^dag")
    elif g == "y+=x":
        C.gate(SUM, [x, y], label="SUM")
    elif g == "y-=x":
        C.gate(SUM_DAG, [x, y], label="SUM^dag")
    elif g == "-x":
        C.gate(X12, [x], label="X12")
    else:
        C.gate(X12, [y], label="X12")


_INV = {"x+=y": "x-=y", "x-=y": "x+=y", "y+=x": "y-=x", "y-=x": "y+=x", "-x": "-x", "-y": "-y"}


def lin_map(x: int, y: int, M, k) -> tuple:
    """(forward, backward) circuits with (x, y) <- M (x, y) in place (SUMs and
    X12, Clifford)."""
    M = tuple(tuple(int(v) % 3 for v in r) for r in M)
    w = _gl2_words()[M]
    F, B = Circuit(k), Circuit(k)
    for g in w:
        _apply_gen(F, g, x, y)
    for g in reversed(w):
        _apply_gen(B, _INV[g], x, y)
    return F, B


# ----------------------------------------------------------------------------
# 2. cubic shifts and phases
# ----------------------------------------------------------------------------
_FORMS = [(1, 0), (0, 1), (1, 1), (1, 2)]


def _table(f) -> np.ndarray:
    return np.array([[int(f(a, b)) % 3 for b in range(3)] for a in range(3)], dtype=np.int64)


@functools.lru_cache(maxsize=None)
def _cubic_rep_cached(key: tuple):
    F = np.array(key, dtype=np.int64).reshape(3, 3)
    A = np.arange(3)[:, None]
    B = np.arange(3)[None, :]
    best = None
    pairs = [(None, None)] + [((u0, u1), (v0, v1)) for u0, u1, v0, v1 in
                              itertools.product(range(3), repeat=4) if (u0 * v1 - u1 * v0) % 3]
    for uv in pairs:
        for lam in ((0,) if uv[0] is None else (1, 2)):
            R = F.copy()
            if lam:
                (u0, u1), (v0, v1) = uv
                U, V = (u0 * A + u1 * B) % 3, (v0 * A + v1 * B) % 3
                R = (R - lam * U * U * V) % 3
            c = bc.f3_poly2(lambda a, b: R[a, b])
            if any(c.get(key_, 0) for key_ in ((2, 1), (1, 2), (2, 2))):
                continue
            q = (c.get((2, 0), 0) % 3, c.get((0, 2), 0) % 3, c.get((1, 1), 0) % 3)
            sq = None
            for nsq in range(0, 4):
                for combo in itertools.product(_FORMS, repeat=nsq):
                    for pw in itertools.product((1, 2), repeat=nsq):
                        acc = [0, 0, 0]
                        for (x, y), p in zip(combo, pw):
                            acc[0] += p * x * x
                            acc[1] += p * y * y
                            acc[2] += p * 2 * x * y
                        if tuple(v % 3 for v in acc) == q:
                            sq = list(zip(combo, pw))
                            break
                    if sq is not None:
                        break
                if sq is not None:
                    break
            cost = (3 if lam else 0) + len(sq)
            if best is None or cost < best[0]:
                best = (cost, lam, uv, tuple(sq), c.get((1, 0), 0) % 3, c.get((0, 1), 0) % 3,
                        c.get((0, 0), 0) % 3)
    if best is None:
        raise ValueError("f has an x^2 y^2 term")
    return best[1:]


def cubic_rep(f) -> tuple:
    """f(x, y) = lam u^2 v + sum s (l)^2 + la x + lb y + c0 over F_3 with the
    fewest C'(X) in :func:`shift2` (lam != 0 costs 3, each square 1).
    Returns (lam, (u, v) or (None, None), ((form, s), ...), la, lb, c0);
    u = (u0, u1) means u0 x + u1 y."""
    return _cubic_rep_cached(tuple(_table(f).reshape(-1).tolist()))


def _sq_form(C: Circuit, form, s: int, x: int, y: int, t: int, k) -> None:
    """t += s (form . (x, y))^2 (one C'(X)^{+-1})."""
    bc._square_shift(C, form[0], form[1], x, y, t, k, 1 if s % 3 == 1 else -1)


def _quad_phase_form(C: Circuit, form, s: int, x: int, y: int, k, label="fix:Q") -> None:
    """w^{s (form . (x, y))^2}: prepare the form on one wire (SUMs), a Clifford
    diagonal, undo."""
    ca, cb = form[0] % 3, form[1] % 3
    if ca == 0:
        C.gate(_wdiag(lambda v: s * v * v), [y], label=label)
        return
    if ca == 2:
        ca, cb = 1, (-cb) % 3
    if cb:
        C.gate(SUM if cb == 1 else SUM_DAG, [y, x], label="SUM")
    C.gate(_wdiag(lambda v: s * v * v), [x], label=label)
    if cb:
        C.gate(SUM_DAG if cb == 1 else SUM, [y, x], label="SUM")


def quad_phase(C: Circuit, terms, k, const: int = 0, label="fix:Q") -> None:
    """w^{sum_i s_i (x_i - v_i)^2 + const} on single wires: terms [(wire, v, s)]
    (Clifford single-qutrit diagonals; ``const`` as a phase on the first wire)."""
    for i, (wv, v, s) in enumerate(terms):
        cc = const if i == 0 else 0
        C.gate(_wdiag(lambda x, v=v, s=s, cc=cc: s * (x - v) ** 2 + cc), [wv], label=label)


def _cz_pow(C: Circuit, a: int, b: int, c: int, k) -> None:
    """w^{c a b} = w^{c[(a+b)^2 - (a-b)^2]} (4 a b = a b): Clifford."""
    c %= 3
    if not c:
        return
    C.gate(SUM, [b, a], label="SUM")
    C.gate(_wdiag(lambda v: c * v * v), [a], label="fix:CZ")
    C.gate(SUM_DAG, [b, a], label="SUM^dag")
    C.gate(SUM_DAG, [b, a], label="SUM^dag")
    C.gate(_wdiag(lambda v: -c * v * v), [a], label="fix:CZ")
    C.gate(SUM, [b, a], label="SUM")


def _product_shift(C: Circuit, wq: int, v: int, t: int, c: int, k) -> None:
    """t += c w v (2 C'(X), 6 T): (w + v)^2 - (w - v)^2 = w v."""
    c %= 3
    if not c:
        return
    C.gate(SUM, [v, wq], label="SUM")
    C.extend(bc.cprime_x_p9(wq, t, k, inverse=(c == 2)))
    C.gate(SUM_DAG, [v, wq], label="SUM^dag")
    C.gate(SUM_DAG, [v, wq], label="SUM^dag")
    C.extend(bc.cprime_x_p9(wq, t, k, inverse=(c == 1)))
    C.gate(SUM, [v, wq], label="SUM")


def _uv_matrix(uv):
    (u0, u1), (v0, v1) = uv
    return ((u0, u1), (v0, v1))


def shift2(f, x: int, y: int, t: int, k, *, w: int | None = None, sign: int = 1,
           mbu: bool = False) -> Circuit:
    """t += sign f(x, y) exactly (module docstring, 2.); ``w``: a clean
    ancilla (needed if f is cubic)."""
    lam, uv, sq, la, lb, c0 = cubic_rep(f)
    s = 1 if sign > 0 else 2
    C = Circuit(k)
    if lam:
        if w is None:
            raise ValueError("cubic f needs a clean ancilla w")
        Fw, Bw = lin_map(x, y, _uv_matrix(uv), k)
        C.extend(Fw)                                     # x = u, y = v
        C.extend(bc.cprime_x_p9(x, w, k))                # w = u^2
        _product_shift(C, w, y, t, s * lam, k)
        if mbu:
            C.extend(mbu_clear(w, lambda m: Circuit(k).gate(_wdiag(lambda v: -m * v * v), [x],
                                                            label="fix:mbu"), k))
        else:
            C.extend(bc.cprime_x_p9(x, w, k, inverse=True))
        C.extend(Bw)
    for form, p in sq:
        _sq_form(C, form, s * p, x, y, t, k)
    for wire, cf in ((x, la), (y, lb)):
        cf = (s * cf) % 3
        if cf:
            C.gate(SUM if cf == 1 else SUM_DAG, [wire, t], label="SUM")
    if (s * c0) % 3:
        C.gate(np.linalg.matrix_power(X_PLUS, (s * c0) % 3), [t], label="X")
    return C


def phase2(f, x: int, y: int, c: int, k, *, w: int | None = None, mbu: bool = True) -> Circuit:
    """w^{c f(x, y)} (3 T if f is cubic, else Clifford)."""
    lam, uv, sq, la, lb, c0 = cubic_rep(f)
    c %= 3
    C = Circuit(k)
    if not c:
        return C
    if lam:
        if w is None:
            raise ValueError("cubic f needs a clean ancilla w")
        Fw, Bw = lin_map(x, y, _uv_matrix(uv), k)
        C.extend(Fw)
        C.extend(bc.cprime_x_p9(x, w, k))
        _cz_pow(C, w, y, c * lam, k)
        if mbu:
            C.extend(mbu_clear(w, lambda m: Circuit(k).gate(_wdiag(lambda v: -m * v * v), [x],
                                                            label="fix:mbu"), k))
        else:
            C.extend(bc.cprime_x_p9(x, w, k, inverse=True))
        C.extend(Bw)
    for form, p in sq:
        _quad_phase_form(C, form, c * p, x, y, k)
    if (c * la) % 3 or (c * c0) % 3:
        C.gate(_wdiag(lambda v: c * la * v + c * c0), [x], label="fix:lin")
    if lb:
        C.gate(_wdiag(lambda v: c * lb * v), [y], label="fix:lin")
    return C


# ----------------------------------------------------------------------------
# 3. adder
# ----------------------------------------------------------------------------
def _record_adder(n: int, n_a: int):
    """Our ripple adder (cell='half') as a step list on its own wires:
    [('shift', f, (c1, c2), t, sign)] / [('sum', c, t, +-1)] / [('x', t, s)]."""
    reg = []
    orig = ar.multiplexed_shift

    def rec(f, controls, target, k=None, *, native=True, label="T_f"):
        i = len(reg)
        reg.append(f)
        return Circuit(k).gate(np.eye(3), [target], label=f"SHIFT#{i}#" + ",".join(map(str, controls)))
    ar.multiplexed_shift = rec
    try:
        add = ar.ripple_adder(n, n_a, cell="half")
    finally:
        ar.multiplexed_shift = orig
    steps = []
    for op in add.circuit.ops:
        lab = op.label
        if lab.startswith("SHIFT#"):
            body = lab.split("^")[0]
            _, i, cs = body.split("#")
            sign = -1 if lab.endswith("^dag") else 1
            steps.append(("shift", reg[int(i)], tuple(int(c) for c in cs.split(",")),
                          op.targets[0], sign))
        elif lab.startswith("SUM"):
            steps.append(("sum", op.targets[0], op.targets[1], 1 if op.U is SUM or
                          np.allclose(op.U, SUM) else -1))
        else:
            raise RuntimeError(f"unexpected adder op {lab}")
    return add, steps


def _invert_steps(steps):
    out = []
    for st in reversed(steps):
        if st[0] == "shift":
            out.append(("shift", st[1], st[2], st[3], -st[4]))
        else:
            out.append(("sum", st[1], st[2], -st[3]))
    return out


def _build_steps(steps, wmap, k, w, mbu: bool, zero_end: Sequence[int]) -> Circuit:
    """Steps on global wires.  With ``mbu``: for every wire t in ``zero_end``
    the trailing run of steps that only subtract from t (t no longer used as a
    control) becomes one Fourier measurement of t (before the run) and phase
    corrections in place of those steps."""
    G = lambda q: wmap[q]
    meas_at = {}
    if mbu:
        for t in zero_end:
            last_use = -1
            for i, st in enumerate(steps):
                if st[0] == "shift":
                    if t in st[2] or (st[3] == t and st[4] > 0):
                        last_use = i
                else:
                    if st[1] == t or (st[2] == t and st[3] > 0):
                        last_use = i
            run = [i for i, st in enumerate(steps) if i > last_use and
                   ((st[0] == "shift" and st[3] == t) or (st[0] == "sum" and st[2] == t))]
            if run:
                meas_at[t] = run
    owner = {i: t for t, run in meas_at.items() for i in run}
    C = Circuit(k)
    # in deferred form a measured wire's corrections must sit inside its gadget:
    # build each gadget lazily: corrections at their own positions, controlled
    # on the measured wire.  We emit DFT at the first step of the run, the
    # controlled corrections in place, and the reset after the last step.
    first = {run[0]: t for t, run in meas_at.items()}
    lastr = {run[-1]: t for t, run in meas_at.items()}
    for i, st in enumerate(steps):
        if i in first:
            C.gate(DFT, [G(first[i])], label="mbu:meas")
        if i in owner:
            t = owner[i]
            for m in (1, 2):
                if st[0] == "shift":
                    _, f, cs, _, sign = st
                    # this step would add sign*f to t: correction w^{m sign f}
                    sub = phase2(f, G(cs[0]), G(cs[1]), m * sign, k, w=w, mbu=True)
                else:
                    _, cw, _, sg = st
                    sub = Circuit(k).gate(_wdiag(lambda v, m=m, sg=sg: m * sg * v), [G(cw)],
                                          label="fix:mbu")
                for op in sub.ops:
                    C.ops.append(qs.Op("gate", U=op.U, targets=op.targets,
                                       controls=tuple(op.controls) + (G(t),),
                                       control_values=tuple(op.control_values) + (m,),
                                       label=f"mbu{m}|" + op.label))
        elif st[0] == "shift":
            _, f, cs, t, sign = st
            C.extend(shift2(f, G(cs[0]), G(cs[1]), G(t), k, w=w, sign=sign, mbu=mbu))
        else:
            _, c, t, sg = st
            C.gate(SUM if sg > 0 else SUM_DAG, [G(c), G(t)], label="SUM")
        if i in lastr:
            C.gate(DFT.conj().T, [G(lastr[i])], label="mbu:reset")
    return C


def adder_component(n: int, n_a: int, a_w, b_w, anc_w, w: int, k: int, *, mbu: bool = False,
                    pad_clean: Sequence[int] = ()) -> tuple:
    """(A, A^dag) of our balanced ripple adder |a>|b>|0> -> |a>|a + b>|0> on
    global wires (a_w: n_a trits, b_w: n trits, anc_w: n - 2 carries), every
    shift by :func:`shift2` (clean ancilla ``w``).  ``mbu``: carries (and in
    A^dag the b trits in ``pad_clean``, which are 0 on every input of A) are
    cleared by Fourier measurement.  Without mbu, A^dag = A.inverse()."""
    add, steps = _record_adder(n, n_a)
    wmap = {**{add.a[i]: a_w[i] for i in range(n_a)}, **{add.b[i]: b_w[i] for i in range(n)},
            **{add.anc[i]: anc_w[i] for i in range(len(add.anc))}}
    A = _build_steps(steps, wmap, k, w, mbu, list(add.anc))
    if not mbu:
        return A, A.inverse()
    inv = {b_w[i]: add.b[i] for i in range(n)}
    pads = [inv[p] for p in pad_clean]
    Ad = _build_steps(_invert_steps(steps), wmap, k, w, mbu, list(add.anc) + pads)
    return A, Ad


def adder_pair(L, *, mbu: bool = False, w: int | None = None) -> tuple:
    """(A, A^dag) on a :class:`qnu.pairterm.PairLayout` (both components;
    the Z pad trits above the register trits are clean before A)."""
    n = L.n
    w = L.pool[0] if w is None else w
    A, Ad = Circuit(L.k), Circuit(L.k)
    parts = []
    comps = ((L.z1[:n], L.Zx, L.add_anc[0]), (L.z1[n:], L.Zy, L.add_anc[1]))
    if getattr(L, "Zz", None):   # C10i: 3D layout
        comps = tuple((L.z1[c * n:(c + 1) * n], Zw, L.add_anc[c]) for c, Zw in enumerate(L.Zc))
    for zw, Zw, anc in comps:
        nz = len(Zw)   # N_Z, or fewer for a wrapped Z label (C10g)
        a_, d_ = adder_component(nz, n, list(zw), list(Zw), [anc][:max(nz - 2, 0)], w, L.k,
                                 mbu=mbu, pad_clean=list(Zw[n:]))
        A.extend(a_)
        parts.append(d_)
    for d_ in reversed(parts):
        Ad.extend(d_)
    return A, Ad


# ----------------------------------------------------------------------------
# 4. controlled negation
# ----------------------------------------------------------------------------
def ctrl_negate_ft(f: int, t: int, p: int, k: int, *, mbu: bool = False) -> Circuit:
    """t -> -t iff f = 1 (f in {0, 1}; f = 2 is a don't-care that leaves p
    dirty); ``p`` a clean ancilla.  Exact Clifford+T: 6 T + (6 T, or 0 T by
    MBU)."""
    C = Circuit(k)
    _product_shift(C, f, t, p, 1, k)                 # p = f t
    C.gate(SUM, [p, t], label="SUM")                 # t' = t (1 + f)
    if mbu:                                          # p = 2 f t'
        C.extend(mbu_clear(p, lambda m: _cz_c(f, t, -2 * m, k), k))
    else:
        _product_shift(C, f, t, p, -2, k)
    return C


def _cz_c(a, b, c, k):
    C = Circuit(k)
    _cz_pow(C, a, b, c, k)
    return C


# ----------------------------------------------------------------------------
# 5. zero-flag trees
# ----------------------------------------------------------------------------
def tree_nodes(controls: Sequence[int], values: Sequence[int], ancillas: Sequence[int],
               n_out: int = 1) -> list:
    """Nodes of :func:`qnu.flavor.zero_flag_tree` in build order:
    [(anc, (s1, v1), (s2, v2))]."""
    nodes = [(int(c), int(v) % 3) for c, v in zip(controls, values)]
    anc = list(ancillas)
    out = []
    while len(nodes) > n_out:
        (s1, v1), (s2, v2) = nodes[0], nodes[1]
        a = anc.pop(0)
        out.append((a, (s1, v1), (s2, v2)))
        nodes = nodes[2:] + [(a, 0)]
    return out


def tree_uncompute_mbu(controls, values, ancillas, k, n_out: int = 1) -> Circuit:
    """The uncompute of zero_flag_tree(controls, values, ancillas) by Fourier
    measurements (reverse node order); corrections are single-qutrit Clifford
    phases (0 T, 0 SUM)."""
    C = Circuit(k)
    for a, (s1, v1), (s2, v2) in reversed(tree_nodes(controls, values, ancillas, n_out)):
        C.extend(mbu_clear(a, lambda m, s1=s1, v1=v1, s2=s2, v2=v2: _qp(
            [(s1, v1, -m), (s2, v2, -m)], k), k))
    return C


def _qp(terms, k, const=0):
    C = Circuit(k)
    quad_phase(C, terms, k, const)
    return C
