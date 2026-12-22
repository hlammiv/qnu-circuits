"""Balanced-ternary arithmetic circuits (notes task C1a, C1c).

Encoding (see CONVENTIONS.md and :mod:`qnu.grid`): a trit with value
-1, 0, +1 is stored as qutrit level 2, 0, 1, so ``level = digit mod 3``.  An
n-trit register is listed least-significant trit first, the same order as
:func:`qnu.grid.encode_levels`.  Wire 0 is the leftmost Kronecker factor
(:mod:`qnu.qutrit_sim`).

Building block: the multiplexed shift
-------------------------------------
Every gate the adders need has the form

    T_f : |x_1 .. x_m>|t>  ->  |x_1 .. x_m>|t + f(x) mod 3>,

a shift of one target qutrit by an amount ``f(x)`` that depends on the levels of
``m`` control qutrits.  Examples:

* ``f = s * [x == v]`` is the value-controlled shift ``C..C-X^{s}`` (C1c);
* ``f = carry(x_1, x_2)`` is the balanced half-adder carry (C1a.1);
* ``f = carry(x_1, x_2, x_3)`` is the balanced full-adder carry (C1a.3).

``native=False`` emits ``T_f`` as value-controlled ``X^{f}`` gates (composite
gates, one per control pattern with ``f != 0``).  ``native=True`` emits it in
the native set {single-qutrit gates, SUM, SUM^dagger}:

1. ``X^{f} = F Z^{-f} F^dagger`` with ``F`` = :data:`qnu.qutrit_sim.HADAMARD`,
   so ``T_f`` is ``F^dagger`` on the target, the diagonal phase
   ``exp(i phi(x, t))`` with ``phi = -(2 pi/3) f(x) t_bal`` (``t_bal`` in
   {0, 1, -1}), then ``F``.
2. ``phi`` has zero mean over ``t``, so its Fourier transform on Z_3^{m+1} lives
   on frequencies ``(k, k_t)`` with ``k_t != 0``.  Grouping each frequency with
   its negative gives one *line* ``l = k / k_t`` in Z_3^m, and
   ``phi(x, t) = sum_l theta_l(t + l.x)`` for real one-variable functions
   ``theta_l``.  Every function phi of this kind decomposes this way.
3. Walk the target through the values ``y = t + l.x`` of the lines in the
   support: one SUM (``l_j += 1``) or SUM^dagger (``l_j -= 1``) from control
   ``j`` per step, applying ``diag(exp(i theta_l))`` at each line.  The walk is
   the shortest closed walk from ``l = 0`` on the torus Z_3^m through all lines
   in the support (BFS over (position, visited set)).

This is the qutrit version of the phase-polynomial / Gray-code synthesis of
diagonal gates, with Fourier analysis over Z_3.  No ancilla is used.  The
two-qutrit cost equals the walk length:

==========================================  =======  ============
f                                           support  SUM-type gates
==========================================  =======  ============
``[x == (v1, v2)]`` (CC-X^{+-1}, C1c)        9 lines  9
``carry(x1, x2)`` (half-adder carry, fused)  6 lines  7
``carry(x1, x2, x3)`` (full-adder carry)     8 lines  13
==========================================  =======  ============

The two half-adder shifts ``CC-X^{+1}`` on (1,1) and ``CC-X^{-1}`` on (2,2)
cost 18 as separate gates and 7 as one fused ``T_carry``.

Adders
------
:func:`ripple_adder` maps ``|z1>|z2>|0..0> -> |z1>|z1+z2>|0..0>`` for n-trit
balanced-ternary registers.  The result wraps modulo 3^n into the signed range
``[-(3^n-1)/2, (3^n-1)/2]``, because the final carry is dropped.  The carries
``c_1 .. c_{n-2}`` are held on ancillas.  The last carry ``c_{n-1}`` is never
stored: it is added straight into ``b_{n-1}``, so the adder uses
``max(n-2, 0)`` ancillas.  The carries are computed with ``b`` untouched,
then each digit is summed and the carries are uncomputed in reverse order.

``z1`` may be shorter than ``z2`` (``n_a < n``).  Padding with zero trits
keeps the value of a balanced-ternary number, negative ones included, so the
narrower ``z1`` is implicitly zero-extended.  Physics sizing on the zmax = 3
grids: each component of ``z1`` fits in 2 trits (|z| <= 3 <= 4), and
``Z = z1 + z2`` needs ``|Z| <= 6``, i.e. 3 trits.  Use ``ripple_adder(3,
n_a=2)``, with ``z2`` padded by one ``|0>`` trit.  ``|Z| <= 8 <= 13``, so this
never wraps.
"""
from __future__ import annotations

import functools
import itertools
from collections import deque
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from . import qutrit_sim as qs
from .qutrit_sim import Circuit, SUM, SUM_DAG, HADAMARD, X_PLUS, X12

__all__ = [
    "bal", "bt_carry", "shift_matrix", "multiplexed_shift", "shift_support",
    "shift_walk", "cc_x", "one_trit_add", "half_carry", "adder_2trit",
    "full_adder_cell", "Adder", "ripple_adder", "negation", "gate_counts",
    "adder_count_formula", "classical_apply", "is_permutation_circuit",
    "apply_to_basis_batch",
]


# ----------------------------------------------------------------------------
# classical balanced-ternary helpers
# ----------------------------------------------------------------------------
def bal(level: int) -> int:
    """Balanced digit of a qutrit level: 0, 1, 2 -> 0, +1, -1."""
    level = int(level) % 3
    return level if level < 2 else -1


def bt_carry(*levels: int) -> int:
    """Balanced carry of a digit sum: with t = sum of the balanced digits of
    ``levels``, the carry c is in {-1, 0, 1} and the sum digit is s = t - 3c,
    also in {-1, 0, 1}.  Valid for up to 4 summands (|t| <= 4)."""
    t = sum(bal(l) for l in levels)
    if abs(t) > 4:
        raise ValueError("bt_carry is defined for |sum| <= 4")
    return int(np.round(t / 3.0))


def shift_matrix(s: int) -> np.ndarray:
    """X^{s}: |j> -> |j + s mod 3>."""
    return np.linalg.matrix_power(X_PLUS, int(s) % 3)


# ----------------------------------------------------------------------------
# multiplexed shift T_f and its native (SUM + single-qutrit) synthesis
# ----------------------------------------------------------------------------
def _phase_table(f: Callable[..., int], m: int) -> np.ndarray:
    """phi(x, t) = -(2 pi / 3) f_bal(x) t_bal on Z_3^{m+1}, indexed by levels
    (f is reduced to its balanced representative in {-1, 0, 1})."""
    phi = np.zeros((3,) * (m + 1))
    for idx in itertools.product(range(3), repeat=m + 1):
        phi[idx] = -2.0 * np.pi / 3.0 * bal(int(f(*idx[:m]))) * bal(idx[m])
    return phi


def _line_functions(f: Callable[..., int], m: int, tol: float = 1e-10) -> dict:
    """Lines l in Z_3^m with the one-variable phases theta_l (length-3 real
    arrays) such that phi(x, t) = sum_l theta_l[(t + l.x) mod 3]."""
    phi = _phase_table(f, m)
    ph = np.fft.fftn(phi) / 3 ** (m + 1)  # phi(x) = sum_k ph[k] omega^{k.x}
    lines = {}
    for k in itertools.product(range(3), repeat=m + 1):
        if abs(ph[k]) <= tol:
            continue
        kt = k[m]
        if kt == 0:
            raise AssertionError("phi has a t-independent Fourier part")
        inv = 1 if kt == 1 else 2  # kt^{-1} mod 3
        lines.setdefault(tuple((inv * kk) % 3 for kk in k[:m]), None)
    out = {}
    w = np.exp(2j * np.pi / 3)
    for l in lines:
        th = np.zeros(3)
        for mult in (1, 2):
            k = tuple((mult * li) % 3 for li in l) + (mult,)
            th = th + np.real(ph[k] * w ** (mult * np.arange(3)))
        out[l] = th
    return out


def shift_support(f: Callable[..., int], m: int) -> list:
    """Sorted list of the lines l in Z_3^m needed to synthesise T_f."""
    return sorted(_line_functions(f, m))


def _gray_cycle(m: int) -> list:
    """Modular ternary Gray code: a Hamiltonian cycle of the torus Z_3^m
    (3^m steps), returned closed (first point repeated at the end)."""
    out = []
    for i in range(3 ** m):
        d = [(i // 3 ** j) % 3 for j in range(m)] + [0]
        out.append(tuple((d[j] - d[j + 1]) % 3 for j in range(m)))
    return out + [out[0]]


def shift_walk(lines: Sequence[tuple], m: int, max_bfs: int = 12) -> list:
    """Shortest closed walk on the torus Z_3^m from 0 through every point in
    ``lines``, one coordinate +-1 per step.  Returns the visited points,
    starting and ending at 0 (length = number of steps + 1).  Above
    ``max_bfs`` points the exact search is skipped and the full Gray cycle
    (3^m steps) is used.

    The BFS over (position, visited set) runs level by level in numpy and
    visits the states in the same FIFO order as a deque BFS (neighbours in the
    order coordinate j = 0..m-1, step +1 then -1), so it returns the same walk
    as :func:`_shift_walk_dict`.  Results are memoized (a fresh list per call)."""
    pts = tuple(sorted(set(tuple(int(x) for x in p) for p in lines)))
    return list(_shift_walk_cached(pts, int(m), int(max_bfs)))


@functools.lru_cache(maxsize=4096)
def _shift_walk_cached(pts: tuple, m: int, max_bfs: int) -> tuple:
    if len(pts) > max_bfs:
        return tuple(_gray_cycle(m))
    n = len(pts)
    if m == 0:
        return ((),)
    w = 3 ** np.arange(m - 1, -1, -1, dtype=np.int64)
    allp = np.array(list(itertools.product(range(3), repeat=m)), dtype=np.int64)
    nb = np.empty((3 ** m, 2 * m), dtype=np.int64)
    for j in range(m):
        for di, d in enumerate((1, -1)):
            q = allp.copy()
            q[:, j] = (q[:, j] + d) % 3
            nb[:, 2 * j + di] = q @ w
    pbit = np.zeros(3 ** m, dtype=np.int64)
    for i, p in enumerate(pts):
        pbit[int(np.dot(p, w))] = 1 << i
    full = (1 << n) - 1
    s0 = int(pbit[0])                      # start = 0 (flat index 0)
    goal = full                            # (position 0, every point visited)
    prev = np.full(3 ** m << n, -2, dtype=np.int64)
    prev[s0] = -1
    F = np.array([s0], dtype=np.int64)
    while F.size and prev[goal] == -2:
        Q = nb[F >> n]
        S = ((Q << n) | ((F & full)[:, None] | pbit[Q])).ravel()
        par = np.repeat(F, 2 * m)
        new = prev[S] == -2
        S, par = S[new], par[new]
        _, first = np.unique(S, return_index=True)
        first.sort()                       # FIFO order of first discovery
        S, par = S[first], par[first]
        prev[S] = par
        F = S
    if prev[goal] == -2:
        raise RuntimeError("no closed walk found")
    path = []
    s = goal
    while s != -1:
        path.append(tuple(int(x) for x in allp[s >> n]))
        s = int(prev[s])
    return tuple(path[::-1])


def _shift_walk_dict(lines: Sequence[tuple], m: int, max_bfs: int = 12) -> list:
    """Reference deque BFS of :func:`shift_walk` (kept for the tests)."""
    pts = sorted(set(tuple(p) for p in lines))
    start = (0,) * m
    if len(pts) > max_bfs:
        return _gray_cycle(m)
    pos = {p: i for i, p in enumerate(pts)}
    full = (1 << len(pts)) - 1
    s0 = (start, (1 << pos[start]) if start in pos else 0)
    prev = {s0: None}
    dq = deque([s0])
    goal = (start, full)
    while dq:
        s = dq.popleft()
        if s == goal:
            break
        p, mask = s
        for j in range(m):
            for d in (1, -1):
                q = list(p)
                q[j] = (q[j] + d) % 3
                q = tuple(q)
                nm = mask | (1 << pos[q]) if q in pos else mask
                if (q, nm) not in prev:
                    prev[(q, nm)] = s
                    dq.append((q, nm))
    if goal not in prev:
        raise RuntimeError("no closed walk found")
    path = []
    s = goal
    while s is not None:
        path.append(s[0])
        s = prev[s]
    return path[::-1]


def multiplexed_shift(f: Callable[..., int], controls: Sequence[int], target: int,
                      k: int | None = None, *, native: bool = True,
                      label: str = "T_f") -> Circuit:
    """Circuit for T_f: |x>|t> -> |x>|t + f(x)> (x = levels of ``controls``).

    ``native=False``: one value-controlled X^{f(x)} per control pattern with
    f(x) != 0 (composite gates).  ``native=True``: F^dagger, a closed walk of
    SUM / SUM^dagger gates from the controls into the target with a
    single-qutrit diagonal at each line, then F (see module docstring)."""
    controls = tuple(int(c) for c in controls)
    m = len(controls)
    C = Circuit(k)
    if not native:
        for x in itertools.product(range(3), repeat=m):
            s = int(f(*x)) % 3
            if s:
                C.controlled(shift_matrix(s), controls, x, [target], label=f"{label}[{x}]")
        return C
    thetas = _line_functions(f, m)
    if not thetas:  # f == 0 mod 3
        return C
    path = shift_walk(list(thetas), m)
    C.gate(HADAMARD.conj().T, [target], label="F^dag")
    done = set()
    for i, p in enumerate(path):
        if i > 0:
            prv = path[i - 1]
            j = next(jj for jj in range(m) if prv[jj] != p[jj])
            if (p[j] - prv[j]) % 3 == 1:
                C.gate(SUM, [controls[j], target], label="SUM")
            else:
                C.gate(SUM_DAG, [controls[j], target], label="SUM^dag")
        if p in thetas and p not in done:
            C.gate(qs.phase(thetas[p]), [target], label=f"Ph{p}")
            done.add(p)
    C.gate(HADAMARD, [target], label="F")
    return C


# ----------------------------------------------------------------------------
# C1c, C1a.0 - C1a.3
# ----------------------------------------------------------------------------
def cc_x(power: int, controls: Sequence[int], control_values: Sequence[int], target: int,
         k: int | None = None, *, native: bool = True) -> Circuit:
    """C1c: value-controlled shift X^{power} on ``target`` iff every control
    is at its level in ``control_values`` (2 controls give CC-X^{+-1})."""
    vals = tuple(int(v) for v in control_values)
    f = lambda *x: int(power) if tuple(x) == vals else 0  # noqa: E731
    return multiplexed_shift(f, controls, target, k, native=native, label=f"CX^{power}")


def one_trit_add(a: int = 0, b: int = 1, k: int | None = 2) -> Circuit:
    """C1a.0: |a>|b> -> |a>|a+b mod 3> is SUM (level = digit mod 3)."""
    return Circuit(k).gate(SUM, [a, b], label="SUM")


def half_carry(a: int, b: int, target: int, k: int | None = None, *, native: bool = True,
               fused: bool = True) -> Circuit:
    """C1a.1: |a>|b>|t> -> |a>|b>|t + c(a,b)>, with c = +1 on (a,b) = (+1,+1),
    -1 on (-1,-1) and 0 otherwise.  ``fused=False`` with ``native=False`` gives
    the two separate gates CC-X^{+1}[(1,1)] and CC-X^{-1}[(2,2)].  Natively those
    cost 9 + 9 SUMs; the fused T_carry costs 7."""
    if fused:
        return multiplexed_shift(bt_carry, [a, b], target, k, native=native, label="Tc2")
    C = Circuit(k)
    C.extend(cc_x(+1, [a, b], [1, 1], target, k, native=native))
    C.extend(cc_x(-1, [a, b], [2, 2], target, k, native=native))
    return C


def adder_2trit(*, native: bool = True, fused: bool = True) -> Circuit:
    """C1a.2: 2-trit modular adder without ancilla on wires [a0, a1, b0, b1]:
    SUM(a1->b1), CC-X^{+1}, CC-X^{-1} (the carry of (a0, b0) into b1),
    SUM(a0->b0).  Gives |a>|b> -> |a>|a+b mod 9>."""
    a0, a1, b0, b1 = 0, 1, 2, 3
    C = Circuit(4)
    C.gate(SUM, [a1, b1], label="SUM")
    C.extend(half_carry(a0, b0, b1, 4, native=native, fused=fused))
    C.gate(SUM, [a0, b0], label="SUM")
    return C


def _carry_f_prime(a, bp):
    """Half carry as a function of (a, b' = a + b): c(a, b' - a)."""
    return bt_carry(a, (bp - a) % 3)


def full_adder_cell(*, native: bool = True, cell: str = "fused") -> Circuit:
    """C1a.3: balanced full adder on wires [a, b, c_in, c_out]:
    |a, b, c_in, 0> -> |a, s, c_in, c_out> with a + b + c_in = s + 3 c_out
    (as balanced digits).  ``cell='fused'``: T_carry3(a,b,c_in -> c_out),
    SUM(a->b), SUM(c_in->b).  ``cell='half'``: T_c2(a,b->c_out), SUM(a->b),
    T_c2(b',c_in->c_out), SUM(c_in->b)."""
    a, b, ci, co = 0, 1, 2, 3
    C = Circuit(4)
    if cell == "fused":
        C.extend(multiplexed_shift(bt_carry, [a, b, ci], co, 4, native=native, label="Tc3"))
        C.gate(SUM, [a, b], label="SUM").gate(SUM, [ci, b], label="SUM")
    elif cell == "half":
        C.extend(half_carry(a, b, co, 4, native=native))
        C.gate(SUM, [a, b], label="SUM")
        C.extend(half_carry(b, ci, co, 4, native=native))
        C.gate(SUM, [ci, b], label="SUM")
    else:
        raise ValueError("cell must be 'fused' or 'half'")
    return C


# ----------------------------------------------------------------------------
# C1a.4: n-trit ripple adder
# ----------------------------------------------------------------------------
@dataclass
class Adder:
    """A ripple adder and its wire layout (all lists LSB first)."""
    circuit: Circuit
    n: int
    n_a: int
    a: list
    b: list
    anc: list

    @property
    def k(self) -> int:
        return len(self.a) + len(self.b) + len(self.anc)


def ripple_adder(n: int, n_a: int | None = None, *, native: bool = True,
                 cell: str = "fused") -> Adder:
    """C1a.4: |z1>_a |z2>_b |0>_anc -> |z1>_a |z1 + z2 (wrapped mod 3^n)>_b |0>_anc.

    Wires: a = 0..n_a-1, b = n_a..n_a+n-1, ancillas (carries c_1..c_{n-2})
    after that.  Requires 1 <= n_a <= n.  ``cell`` selects the carry logic
    ('fused': one T_carry3 per cell; 'half': two T_carry2 per cell)."""
    n = int(n)
    n_a = n if n_a is None else int(n_a)
    if not 1 <= n_a <= n:
        raise ValueError("need 1 <= n_a <= n")
    if cell not in ("fused", "half"):
        raise ValueError("cell must be 'fused' or 'half'")
    a = list(range(n_a))
    b = list(range(n_a, n_a + n))
    anc = list(range(n_a + n, n_a + n + max(n - 2, 0)))
    k = n_a + n + len(anc)
    C = Circuit(k)
    car = {i: anc[i - 1] for i in range(1, n - 1)}  # wire holding carry c_i

    def tgt(i):  # where carry c_{i+1} goes
        return car[i + 1] if i + 1 <= n - 2 else b[n - 1]

    def has_a(i):
        return i < n_a

    def sum_(c, t):
        C.gate(SUM, [c, t], label="SUM")

    def T(f, ctrls, t, inverse=False, lbl="T"):
        sub = multiplexed_shift(f, ctrls, t, k, native=native, label=lbl)
        C.extend(sub.inverse() if inverse else sub)

    # ---- forward: carries ------------------------------------------------
    for i in range(n - 1):
        ops = ([a[i]] if has_a(i) else []) + [b[i]] + ([car[i]] if i >= 1 else [])
        if cell == "fused":
            if len(ops) >= 2:
                T(bt_carry, ops, tgt(i), lbl=f"Tc{len(ops)}")
        else:
            if has_a(i):
                T(bt_carry, [a[i], b[i]], tgt(i), lbl="Tc2")
                sum_(a[i], b[i])
            if i >= 1:
                T(bt_carry, [b[i], car[i]], tgt(i), lbl="Tc2")
    # ---- top digit --------------------------------------------------------
    if has_a(n - 1):
        sum_(a[n - 1], b[n - 1])

    # ---- backward: digits and carry uncompute ----------------------------
    def finalize(i):  # digit i < n-1
        if cell == "fused" and has_a(i):
            sum_(a[i], b[i])
        if i >= 1:
            sum_(car[i], b[i])

    def uncompute(i):  # carry c_{i+1}, computed by cell i
        if cell == "fused":
            ops = ([a[i]] if has_a(i) else []) + [b[i]] + ([car[i]] if i >= 1 else [])
            T(bt_carry, ops, tgt(i), inverse=True, lbl=f"Tc{len(ops)}")
        else:
            if i >= 1:
                T(bt_carry, [b[i], car[i]], tgt(i), inverse=True, lbl="Tc2")
            if has_a(i):  # b_i now holds a_i + b_i
                T(_carry_f_prime, [a[i], b[i]], tgt(i), inverse=True, lbl="Tc2'")

    for i in range(n - 2, -1, -1):
        if i + 1 <= n - 2:
            finalize(i + 1)
        if i + 1 <= n - 2:
            uncompute(i)
    if n >= 2:
        finalize(0)
    # (n == 1: the top-digit SUM(a_0 -> b_0) above is the whole adder)
    return Adder(C, n, n_a, a, b, anc)


def negation(wires: Sequence[int], k: int | None = None) -> Circuit:
    """C1b: z -> -z is X12 (levels 1 <-> 2) on every trit."""
    C = Circuit(k)
    for w in wires:
        C.gate(X12, [w], label="X12")
    return C


# ----------------------------------------------------------------------------
# counting and classical evaluation
# ----------------------------------------------------------------------------
def gate_counts(C: Circuit) -> dict:
    """Gate census of a circuit.

    n1: single-qutrit gates; n2: two-qutrit gates (SUM, SUM^dag, or a
    one-control controlled single-qutrit gate); n_multi: gates on >= 3 wires
    (composite, e.g. value-controlled CC-X); native: n_multi == 0.  depth /
    depth2: ASAP depth over all gates / over the two-qutrit gates (single-qutrit
    gates take no time in depth2)."""
    n1 = n2 = nm = 0
    t_all: dict = {}
    t_2: dict = {}
    depth = depth2 = 0
    for op in C.ops:
        if op.kind != "gate":
            raise ValueError("gate_counts does not count full-register permutations")
        wires = tuple(op.targets) + tuple(op.controls)
        w = len(wires)
        if w == 1:
            n1 += 1
        elif w == 2:
            n2 += 1
        else:
            nm += 1
        d = 1 + max(t_all.get(q, 0) for q in wires)
        for q in wires:
            t_all[q] = d
        depth = max(depth, d)
        if w >= 2:
            d2 = 1 + max(t_2.get(q, 0) for q in wires)
            for q in wires:
                t_2[q] = d2
            depth2 = max(depth2, d2)
    return {"n1": n1, "n2": n2, "n_multi": nm, "native": nm == 0,
            "depth": depth, "depth2": depth2}


def adder_count_formula(n: int, n_a: int | None = None, cell: str = "fused") -> dict:
    """Closed-form two-qutrit count of the native :func:`ripple_adder` with
    n_a = n (checked against :func:`gate_counts` in the tests):
    fused: 1, 9, 28 n - 53 (n >= 3); half: 1, 9, 30 n - 58 (n >= 3).
    Ancillas: max(n-2, 0)."""
    if n_a not in (None, n):
        raise ValueError("formula given for n_a = n only")
    if n == 1:
        n2 = 1
    elif n == 2:
        n2 = 9
    else:
        n2 = 28 * n - 53 if cell == "fused" else 30 * n - 58
    return {"n2": n2, "ancillas": max(n - 2, 0)}


def _perm_of(U: np.ndarray) -> np.ndarray | None:
    """Column -> row map if U is a permutation matrix (up to phases of 1)."""
    A = np.abs(U)
    if not (np.allclose(A, np.round(A)) and np.allclose(A.sum(0), 1) and np.allclose(A.sum(1), 1)):
        return None
    if not np.allclose(U[A > 0.5], 1.0):
        return None
    return np.argmax(A, axis=0)


def is_permutation_circuit(C: Circuit) -> bool:
    return all(op.kind == "gate" and _perm_of(op.U) is not None for op in C.ops)


def classical_apply(C: Circuit, levels: np.ndarray) -> np.ndarray:
    """Push a batch of basis states (int array, shape (N, k), one row of
    levels per state) through a circuit whose every gate is a permutation
    matrix (e.g. a ``native=False`` adder).  Cost O(N * len(C)), no dense
    statevector."""
    L = np.array(levels, dtype=np.int64, copy=True)
    for op in C.ops:
        if op.kind != "gate":
            raise ValueError("full-register permutations not supported")
        p = _perm_of(op.U)
        if p is None:
            raise ValueError(f"gate {op.label!r} is not a permutation")
        t = list(op.targets)
        mask = np.ones(L.shape[0], dtype=bool)
        for c, v in zip(op.controls, op.control_values):
            mask &= L[:, c] == v
        idx = np.zeros(L.shape[0], dtype=np.int64)
        for q in t:
            idx = 3 * idx + L[:, q]
        new = p[idx]
        for j in range(len(t) - 1, -1, -1):
            q = t[j]
            L[mask, q] = (new % 3)[mask]
            new = new // 3
    return L


def apply_to_basis_batch(C: Circuit, k: int, levels: np.ndarray) -> np.ndarray:
    """Statevector simulation of a batch of basis states (shape (N, k)); returns
    the output states as an array of shape (N, 3**k).  Memory N * 3**k."""
    levels = np.asarray(levels, dtype=np.int64)
    N = levels.shape[0]
    psi = np.zeros((3 ** k, N), dtype=complex)
    idx = np.zeros(N, dtype=np.int64)
    for q in range(k):
        idx = 3 * idx + levels[:, q]
    psi[idx, np.arange(N)] = 1.0
    out = C._apply_tensor(psi.reshape((3,) * k + (N,)), k)
    return out.reshape(3 ** k, N).T
