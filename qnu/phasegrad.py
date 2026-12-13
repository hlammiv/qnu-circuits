"""L3f: qutrit phase-gradient rotation synthesis (built, exact Clifford+T).

The L3 fault-tolerant cost model "PG" assumed that every synthesized
single-qutrit diagonal rotation could be done by adding a constant into a
qutrit phase-gradient register (Gidney, Quantum 2, 74 (2018), qubit version).
This module builds that construction and counts it exactly.

Phase-gradient state
--------------------
N = 3^b.  The register holds a balanced-ternary integer k (trits LSB first,
level = digit mod 3, as in :mod:`qnu.arith`) in

    |Phi_b> = 3^{-b/2} sum_k  w_N^{-k} |k>,      w_N = exp(2 pi i / N).

Adding an integer a into it (mod N) gives  |Phi_b> -> w_N^{a} |Phi_b>: the
register is unchanged and the phase 2 pi a / N is kicked back.  |Phi_b> is a
product state: trit j is  F|0>  followed by  diag(w_N^{-3^j bal(l)})_l.  For
j = b-1 this is Clifford, for j = b-2 it is the exact T-class gate
diag(1, zeta9^-1, zeta9) (1 T), the other b-2 trits need one synthesized
special-form rotation diag(1, e^{-i t}, e^{i t}) each, ONCE per run.  If the
prepared state has error e, the whole computation has error <= |e| however
often the register is used (the ideal part factorizes exactly).

The top trit is never a control of the adder: it is an X-eigenstate,
X^v |top> = w^v |top>, so it is not stored at all ("virtual top trit").  Every
adder step that would add v into it becomes the phase w^v instead: a Clifford
phase for the top-digit SUM, and a 3-T cubic phase (:func:`qnu.ftmbu.phase2`)
instead of a 9-T shift for the two carries into it.  The physical register
has b - 1 trits.

One rotation (:func:`pg_rotation`)
----------------------------------
Target qutrit x, phases phi = (phi_0, phi_1, phi_2) (any diagonal; a
single-level phase is the case of two equal entries).

1. a(x) = round(N phi_x / 2 pi + mu) mod N (integers; the shift mu is chosen
   so that the worst rounding error is smallest, :func:`quantize`; with
   ``keep_global=True`` mu = 0 and the global phase is kept too).
2. s = x^2 into a clean ancilla (C'(X), 3 T).  Every balanced digit of a(x),
   as a level, is a function F_3 -> F_3, i.e. alpha + beta x + gamma x^2, so
   loading a(x) into a clean b-trit register r costs only SUMs from x and s and
   X powers (Clifford).  If every gamma is 0 (e.g. the special form
   diag(1, e^{-it}, e^{it})), s is skipped.
3. Add r into Phi with our balanced ripple adder (half cells), every carry
   shift by :func:`qnu.ftmbu.shift2` (9 T with MBU of its product ancilla),
   carries cleared by Fourier measurement (``mbu=True``, as
   :func:`qnu.ftmbu.adder_component`), virtual top trit.  Steps whose addend
   digit is identically 0 are dropped (``skip_zero``; a constant-adder
   simplification).
4. Unload r (Clifford); clear s by Fourier measurement (correction w^{-m x^2}
   is Clifford: 0 T) or by C'(X)^dag (3 T, ``mbu=False``).

T count (b >= 3, no zero digits; :func:`t_count_formula`): with MBU
24 b - 51 (adder 24 b - 54, s 3); unitary (no MBU) 48 b - 102 (adder
48 b - 108, s 3 + 3).  b = 2: 6 / 12.  For comparison the plain forward adder
of :mod:`qnu.ftmbu` costs 24 n - 42 / 48 n - 96 and the C1 exact adder
72 n - 144: the virtual top trit saves 12 T.  Circuits with MBU are in deferred-measurement form
(:mod:`qnu.ftmbu`): unitary, so every check is an ordinary simulation; counts
are taken on :func:`qnu.ftmbu.realize`.

Wires (:class:`PGLayout`): x, s, r (b trits), phi (b - 1 trits), carries
(b - 2), w (shift2 product ancilla): 3 b + 1 qutrits counting x.  r, the
carries and w are reused by every rotation; Phi is persistent.

Precision: the implemented diagonal differs from the target (mod global
phase) by delta <= 2 sin(pi / (3 N)) (three distinct phases) or
2 sin(pi / (4 N)) (single-level phase), :func:`delta_bound`.

Non-diagonal gates (:func:`pg_unitary`): U = D_0 F D_1 F ... F D_4 (F the
qutrit Fourier gate, Clifford), i.e. five general PG rotations; the phases come
from a numerical decomposition (:func:`df_decompose`).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from . import qutrit_sim as qs
from . import arith as ar
from . import arith_bcrs as bc
from . import ftmbu as FM
from .qutrit_sim import Circuit, SUM, SUM_DAG, X_PLUS, HADAMARD

__all__ = ["PGLayout", "layout", "gradient_vector", "prep_circuit", "prep_counts", "quantize",
           "digit_levels", "digit_coeffs", "pg_rotation", "t_count_formula", "delta_bound",
           "b_for_delta", "t_per_rotation", "bal_digits", "df_product", "df_decompose",
           "pg_unitary", "word_matrix", "word_inverse", "word_counts", "word_emit", "df_gate",
           "df_column", "axis_frames", "axis_matrix", "axis_solve", "axis_solve_cols"]

OMEGA = np.exp(2j * np.pi / 3)


# ----------------------------------------------------------------------------
# layout and the gradient state
# ----------------------------------------------------------------------------
@dataclass
class PGLayout:
    b: int
    x: int
    s: int
    r: list
    phi: list            # b - 1 physical trits, LSB first (the top trit is virtual)
    carry: list          # b - 2 carry ancillas
    w: int               # product ancilla of ftmbu.shift2
    k: int
    extra: list = field(default_factory=list)


def layout(b: int, x: int = 0, start: int | None = None, k: int | None = None) -> PGLayout:
    """Default wire layout: target x, then s, r, phi, carries, w (from
    ``start``, default x + 1)."""
    if b < 2:
        raise ValueError("need b >= 2")
    q = x + 1 if start is None else start
    s = q
    r = list(range(q + 1, q + 1 + b))
    phi = list(range(r[-1] + 1, r[-1] + b))
    carry = list(range(phi[-1] + 1, phi[-1] + 1 + max(b - 2, 0)))
    w = (carry[-1] if carry else phi[-1]) + 1
    kk = w + 1 if k is None else k
    return PGLayout(b, x, s, r, phi, carry, w, kk)


def bal(level: int) -> int:
    return ar.bal(int(level) % 3)


def bal_digits(a: int, n: int) -> list:
    """Balanced-ternary digits (LSB first) of a mod 3^n, a in the signed range."""
    N = 3 ** n
    a = int(a) % N
    if a > (N - 1) // 2:
        a -= N
    out = []
    for _ in range(n):
        d = ((a + 1) % 3) - 1
        out.append(d)
        a = (a - d) // 3
    assert a == 0
    return out


def gradient_vector(b: int, physical: bool = True) -> tuple:
    """(rows, amps) of |Phi_b> on its trits (LSB first, levels); with
    ``physical`` only the b - 1 stored trits (the virtual top trit dropped)."""
    N = 3 ** b
    m = b - 1 if physical else b
    rows, amps = [], []
    for idx in range(3 ** m):
        lv = [(idx // 3 ** j) % 3 for j in range(m)]
        kval = sum(bal(l) * 3 ** j for j, l in enumerate(lv))
        rows.append(lv)
        amps.append(np.exp(-2j * np.pi * kval / N) / math.sqrt(3 ** m))
    return np.array(rows, dtype=np.int64), np.array(amps)


def _trit_phase(j: int, b: int) -> np.ndarray:
    N = 3 ** b
    return np.diag([np.exp(-2j * np.pi * 3 ** j * bal(l) / N) for l in range(3)])


def prep_circuit(L: PGLayout) -> Circuit:
    """|0..0> -> |Phi_b> on L.phi (the b - 1 stored trits): F then a diagonal
    per trit; trit b-2 is T-class (1 T), trits 0..b-3 are approximate
    special-form rotations (one-time)."""
    C = Circuit(L.k)
    for j, q in enumerate(L.phi):
        C.gate(HADAMARD, [q], label="H")
        C.gate(_trit_phase(j, L.b), [q], label=f"pg:prep{j}")
    return C


def prep_counts(b: int) -> dict:
    """One-time cost of |Phi_b> (stored trits 0..b-2): trit b-2 has angles
    multiples of 2 pi/9 (exact, 1 T); trits j <= b-3 have 2 pi 3^j / 3^b, not
    a multiple of 2 pi/9, so each is one synthesized special-form rotation
    (those with angle below the target precision may be dropped)."""
    return {"T": 1 if b >= 2 else 0, "rotations": max(b - 2, 0)}


# ----------------------------------------------------------------------------
# quantization and digit loading
# ----------------------------------------------------------------------------
def quantize(phases: Sequence[float], b: int, *, keep_global: bool = False) -> dict:
    """Integers a_x with 2 pi a_x / N ~ phi_x + const.  Returns a (signed
    range), the implemented phases, the global offset gamma (implemented =
    target + gamma + err) and delta = min over global phase of
    ||diag(e^{i phi}) - e^{i g} diag(e^{2 pi i a / N})||."""
    N = 3 ** b
    u = np.asarray(phases, dtype=float) * N / (2 * np.pi)
    eq = [(i, j) for i, j in ((0, 1), (0, 2), (1, 2))
          if abs(np.angle(np.exp(1j * (phases[i] - phases[j])))) < 1e-12]
    if keep_global:
        shifts = [0.0]
    elif eq:
        # single-level phase: the two equal entries get a = 0 exactly (error u/4
        # after centring, and the zero entries let the adder drop steps)
        shifts = [-u[eq[0][0]]]
    else:
        f = np.sort(np.mod(u, 1.0))
        # put the rounding cut in the largest circular gap between fractional parts
        gaps = np.diff(np.r_[f, f[0] + 1])
        i = int(np.argmax(gaps))
        mid = f[i] + gaps[i] / 2
        shifts = [0.5 - mid]            # then every u + shift has fractional part away from .5
    best = None
    for sh in shifts:
        a = np.round(u + sh).astype(np.int64)
        e = (a - (u + sh)) * 2 * np.pi / N        # rounding errors (radians)
        g = (e.max() + e.min()) / 2
        dev = np.abs(e - g).max()
        delta = 2 * math.sin(dev / 2)
        if best is None or delta < best["delta"]:
            best = {"a": a, "shift": sh, "err": e, "delta": delta}
    a = np.mod(best["a"], N)
    a = np.where(a > (N - 1) // 2, a - N, a)
    return {"a": [int(v) for v in a], "phases_impl": [2 * np.pi * int(v) / N for v in a],
            "delta": best["delta"], "global": -best["shift"] * 2 * np.pi / N, "N": N}


def digit_levels(a: Sequence[int], b: int) -> list:
    """levels[i][x] = level of balanced digit i of a[x]."""
    D = [bal_digits(v, b) for v in a]
    return [[D[x][i] % 3 for x in range(3)] for i in range(b)]


def digit_coeffs(lv: Sequence[int]) -> tuple:
    """(alpha, beta, gamma) with level(x) = alpha + beta x + gamma x^2 mod 3."""
    al = lv[0] % 3
    d1, d2 = (lv[1] - al) % 3, (lv[2] - al) % 3
    be = (d2 - d1) % 3
    ga = (2 * d1 - d2) % 3
    return al, be, ga


def _load(C: Circuit, coeffs, L: PGLayout, sign: int) -> None:
    for (al, be, ga), q in zip(coeffs, L.r):
        for src, c in ((L.x, be), (L.s, ga)):
            c = (sign * c) % 3
            if c:
                C.gate(SUM if c == 1 else SUM_DAG, [src, q], label="SUM")
        c = (sign * al) % 3
        if c:
            C.gate(np.linalg.matrix_power(X_PLUS, c), [q], label="X")


# ----------------------------------------------------------------------------
# the adder r -> Phi with a virtual top trit
# ----------------------------------------------------------------------------
def _wdiag(f) -> np.ndarray:
    return np.diag([OMEGA ** (int(f(v)) % 3) for v in range(3)]).astype(complex)


def _adder_steps(b: int, zero_digits: Sequence[int] = ()):
    """Steps of our ripple adder (cell='half', n = n_a = b) on its own wires;
    steps controlled by a digit wire a_i with a_i == 0 identically are
    dropped when they act trivially (f(0, y) == 0 / SUM from a_i)."""
    add, steps = FM._record_adder(b, b)
    zero = {add.a[i] for i in zero_digits}
    out = []
    for st in steps:
        if st[0] == "shift" and st[2][0] in zero:
            f = st[1]
            if all(int(f(0, y)) % 3 == 0 for y in range(3)):
                continue
            raise RuntimeError("unexpected nonzero shift with a zero addend digit")
        if st[0] == "sum" and st[1] in zero:
            continue
        out.append(st)
    return add, out


def _build(steps, wmap, top, L: PGLayout, mbu: bool, zero_end: Sequence[int]) -> Circuit:
    """As qnu.ftmbu._build_steps, plus: every step adding into the virtual
    ``top`` wire becomes a phase."""
    k, w = L.k, L.w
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
    first = {run[0]: t for t, run in meas_at.items()}
    lastr = {run[-1]: t for t, run in meas_at.items()}
    C = Circuit(k)
    for i, st in enumerate(steps):
        tgt = st[3] if st[0] == "shift" else st[2]
        if i in first:
            C.gate(FM.DFT, [G(first[i])], label="mbu:meas")
        if tgt == top:
            # X^v on the virtual top trit = phase w^v
            if st[0] == "shift":
                _, f, cs, _, sign = st
                C.extend(FM.phase2(f, G(cs[0]), G(cs[1]), sign, k, w=w, mbu=mbu))
            else:
                _, cw, _, sg = st
                C.gate(_wdiag(lambda v, sg=sg: sg * v), [G(cw)], label="pg:top")
        elif i in owner:
            t = owner[i]
            for m in (1, 2):
                if st[0] == "shift":
                    _, f, cs, _, sign = st
                    sub = FM.phase2(f, G(cs[0]), G(cs[1]), m * sign, k, w=w, mbu=True)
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
            C.extend(FM.shift2(f, G(cs[0]), G(cs[1]), G(t), k, w=w, sign=sign, mbu=mbu))
        else:
            _, c, t, sg = st
            C.gate(SUM if sg > 0 else SUM_DAG, [G(c), G(t)], label="SUM")
        if i in lastr:
            C.gate(FM.DFT.conj().T, [G(lastr[i])], label="mbu:reset")
    return C


def pg_adder(L: PGLayout, *, mbu: bool = True, zero_digits: Sequence[int] = ()) -> Circuit:
    """|r>|Phi> -> w_N^{r}|r>|Phi> (r: b-trit balanced register on L.r)."""
    b = L.b
    add, steps = _adder_steps(b, zero_digits)
    top = add.b[b - 1]
    wmap = {**{add.a[i]: L.r[i] for i in range(b)},
            **{add.b[i]: L.phi[i] for i in range(b - 1)},
            **{add.anc[i]: L.carry[i] for i in range(len(add.anc))}}
    return _build(steps, wmap, top, L, mbu, list(add.anc))


# ----------------------------------------------------------------------------
# one rotation
# ----------------------------------------------------------------------------
def pg_rotation(phases: Sequence[float], L: PGLayout, *, mbu: bool = True,
                keep_global: bool = False, skip_zero: bool = True) -> tuple:
    """Circuit applying diag(e^{2 pi i a_x / N}) to L.x (a = quantize(phases)),
    with Phi on L.phi returned unchanged and every other ancilla clean.
    Returns (circuit, info)."""
    b = L.b
    q = quantize(phases, b, keep_global=keep_global)
    lv = digit_levels(q["a"], b)
    coeffs = [digit_coeffs(v) for v in lv]
    need_s = any(c[2] for c in coeffs)
    zero = [i for i, v in enumerate(lv) if not any(v)] if skip_zero else []
    C = Circuit(L.k)
    if need_s:
        C.extend(bc.cprime_x_p9(L.x, L.s, L.k))                 # s = x^2  (3 T)
    _load(C, coeffs, L, +1)
    C.extend(pg_adder(L, mbu=mbu, zero_digits=zero))
    _load(C, coeffs, L, -1)
    if need_s:
        if mbu:
            C.extend(FM.mbu_clear(L.s, lambda m: Circuit(L.k).gate(
                _wdiag(lambda v: -m * v * v), [L.x], label="fix:mbu"), L.k))
        else:
            C.extend(bc.cprime_x_p9(L.x, L.s, L.k, inverse=True))
    info = dict(q, need_s=need_s, zero_digits=zero, coeffs=coeffs)
    return C, info


# ----------------------------------------------------------------------------
# cost and precision formulas
# ----------------------------------------------------------------------------
def t_count_formula(b: int, *, mbu: bool = True, need_s: bool = True, n_zero: int = 0) -> int:
    """Exact T count of :func:`pg_rotation` (tests: b = 2..5; analysis/l3f: 2..8)
    when no addend digit is identically zero (n_zero = 0)."""
    if n_zero:
        raise NotImplementedError("count the circuit (depends on which digits vanish)")
    s = (3 if mbu else 6) if need_s else 0
    if b == 2:
        return (3 if mbu else 6) + s
    return (24 * b - 54 if mbu else 48 * b - 108) + s


def delta_bound(b: int, kind: str = "general") -> float:
    """Worst-case distance (mod global phase) after :func:`quantize`."""
    N = 3 ** b
    return 2 * math.sin(math.pi / (4 * N)) if kind == "single" else 2 * math.sin(math.pi / (3 * N))


def b_for_delta(delta: float, kind: str = "general") -> int:
    b = 2
    while delta_bound(b, kind) > delta:
        b += 1
    return b


def t_per_rotation(delta: float, kind: str = "general", *, mbu: bool = True) -> int:
    """T per diagonal rotation at precision delta (worst case over angles)."""
    return t_count_formula(b_for_delta(delta, kind), mbu=mbu)


# ----------------------------------------------------------------------------
# non-diagonal gates: diagonals separated by the Clifford F
# ----------------------------------------------------------------------------
def df_product(diags: Sequence[Sequence[float]]) -> np.ndarray:
    """D_0 F D_1 F ... F D_m (matrix product, D_0 leftmost = applied last)."""
    U = np.diag(np.exp(1j * np.asarray(diags[0], dtype=float)))
    for d in diags[1:]:
        U = U @ HADAMARD @ np.diag(np.exp(1j * np.asarray(d, dtype=float)))
    return U


def df_decompose(U: np.ndarray, n_diag: int = 5, *, restarts: int = 200, tol: float = 1e-10,
                 seed: int = 0):
    """Phases of n_diag diagonals with U = D_0 F D_1 ... F D_{n-1} exactly
    (global phase included), by Levenberg-Marquardt with random restarts.
    Numerically every Haar-random U tried needs at most 5 (most need 4); see
    analysis/l3f.  Returns the list of phase triples or None."""
    from scipy.optimize import least_squares
    U = np.asarray(U, dtype=complex)
    rng = np.random.default_rng(seed)

    def unpack(p):
        return [p[0:3]] + [np.r_[0.0, p[3 + 2 * i:5 + 2 * i]] for i in range(n_diag - 1)]

    def res(p):
        d = (df_product(unpack(p)) - U).ravel()
        return np.r_[d.real, d.imag]

    for _ in range(restarts):
        s = least_squares(res, rng.uniform(0, 2 * np.pi, 3 + 2 * (n_diag - 1)), method="lm",
                          xtol=1e-15, ftol=1e-15)
        if np.linalg.norm(df_product(unpack(s.x)) - U, 2) < tol:
            return [list(map(float, d)) for d in unpack(s.x)]
    return None


def pg_unitary(U: np.ndarray, L: PGLayout, *, n_diag: int = 5, mbu: bool = True,
               seed: int = 0) -> tuple:
    """A non-diagonal single-qutrit U on L.x as n_diag phase-gradient
    rotations separated by F (Clifford), up to a global phase.  Returns
    (circuit, info) with the implemented 3x3 matrix in info['U_impl']."""
    diags = df_decompose(U, n_diag, seed=seed)
    if diags is None:
        raise RuntimeError("no D F D ... decomposition found")
    C = Circuit(L.k)
    impl = []
    for j, d in enumerate(reversed(diags)):          # rightmost acts first
        Cj, inf = pg_rotation(d, L, mbu=mbu)    # each D up to its own global phase
        C.extend(Cj)
        impl.append(inf["phases_impl"])
        if j < len(diags) - 1:
            C.gate(HADAMARD, [L.x], label="H")
    U_impl = df_product(list(reversed(impl)))
    return C, {"diags": diags, "U_impl": U_impl}


# ----------------------------------------------------------------------------
# L3h: fixed non-diagonal gates as Clifford + diagonal "words"
# ----------------------------------------------------------------------------
# A word is a list of factors in MATRIX order (the leftmost factor acts last):
# ("D", phases) is diag(e^{i phases}) (a PG rotation unless it happens to be
# exact), ("C", M) a single-qutrit Clifford.  Every Clifford separator between
# two diagonals reduces to F once monomial Cliffords are pushed outward through
# the diagonals, so the searched forms are
#
#   gate    U = D_l M_1 F D_1 F ... D_{m-1} F M_2 D_r   (m - 1 interior diagonals)
#   column  v ~ [D_l] M F D_1 F ... D_m F |0>           (A |0> ~ v)
#
# with M monomial Cliffords.  The boundary diagonals D_l, D_r are separate
# factors so that :func:`qnu.twirl.sink_diagonals` can merge them into
# neighbouring diagonals.  Interior diagonals cannot move.

def _perm_mats() -> list:
    out = []
    for u in (1, 2):
        for a in range(3):
            P = np.zeros((3, 3), dtype=complex)
            for x in range(3):
                P[(u * x + a) % 3, x] = 1.0
            out.append(P)
    return out


_PERMS = _perm_mats()
#: diagonal Cliffords mod phase: omega^{b x + c x^2}
_DIAGC = [np.diag([OMEGA ** ((b * x + c * x * x) % 3) for x in range(3)]) for b in range(3)
          for c in range(3)]
_MONO = [D @ P for P in _PERMS for D in _DIAGC]
_WORD_CACHE: dict = {}


def word_matrix(word) -> np.ndarray:
    """3 x 3 matrix of a word (matrix order)."""
    U = np.eye(3, dtype=complex)
    for kind, x in word:
        U = U @ (np.diag(np.exp(1j * np.asarray(x, dtype=float))) if kind == "D" else x)
    return U


def word_inverse(word) -> list:
    return [("D", -np.asarray(x, dtype=float)) if kind == "D" else ("C", x.conj().T.copy())
            for kind, x in reversed(word)]


def word_counts(word) -> dict:
    """Diagonal factors: total, boundary (first / last factor), interior."""
    nd = sum(1 for kind, _ in word if kind == "D")
    nb = sum(1 for i in (0, len(word) - 1) if word and word[i][0] == "D") if len(word) > 1 else nd
    return {"diag": nd, "boundary": min(nb, nd), "interior": nd - min(nb, nd)}


def word_emit(C: Circuit, word, wire: int, label: str = "fix:pg") -> Circuit:
    """Append the word to C on ``wire`` in time order.  Diagonals that are a
    global phase are dropped; Cliffords that are the identity are dropped."""
    for kind, x in reversed(word):
        if kind == "D":
            th = np.asarray(x, dtype=float)
            if np.max(np.abs(np.angle(np.exp(1j * (th - th[0]))))) < 1e-14 and abs(th[0]) < 1e-14:
                continue
            C.gate(qs.phase(th), [wire], label=label + ":D")
        else:
            if np.allclose(x, np.eye(3), atol=1e-14):
                continue
            C.gate(x, [wire], label=label + ":C")
    return C


def _ph(p) -> np.ndarray:
    return np.exp(1j * np.r_[0.0, p])


def _lm(res, npar, rng, tries):
    from scipy.optimize import least_squares
    r0 = res(np.zeros(npar))
    if r0.size < npar:                      # LM needs as many residuals as parameters
        res0, pad = res, np.zeros(npar - r0.size)

        def res(p):
            return np.r_[res0(p), pad]
    for _ in range(tries):
        s = least_squares(res, rng.uniform(0, 2 * np.pi, npar), method="lm", xtol=1e-15,
                          ftol=1e-15, gtol=1e-15)
        if np.linalg.norm(res(s.x)) < 1e-12:
            return s.x
    return None


def _fix_global(word, target) -> list:
    """Put the global phase of ``target`` into the first diagonal factor (or
    prepend one), so that word_matrix(word) == target."""
    U = word_matrix(word)
    i = np.unravel_index(np.argmax(np.abs(target)), target.shape)
    g = float(np.angle(target[i] / U[i]))
    word = list(word)
    for j, (kind, x) in enumerate(word):
        if kind == "D":
            word[j] = ("D", np.asarray(x, dtype=float) + g)
            return word
    return [("D", np.full(3, g))] + word


def df_gate(U: np.ndarray, *, max_interior: int = 3, tries: int = 8, seed: int = 0) -> list:
    """Word for a single-qutrit unitary U (global phase included, error
    < 1e-12) with the fewest interior diagonals:
    U = D_l M_1 F D_1 F ... F M_2 D_r.  Diagonal U -> [D]; monomial U (a
    permutation times a diagonal) -> [D, P]; Clifford U -> [C] (times a phase).
    The search is numerical (Levenberg-Marquardt, random restarts, all 36
    permutation pairs (M_1, M_2)); 3 interior diagonals (5 in all) suffice for
    every U tried in analysis/l3f."""
    from . import resources as rs
    U = np.asarray(U, dtype=complex)
    key = ("g", rs._key(U, 10), max_interior)
    if key in _WORD_CACHE:
        return _fix_global(_WORD_CACHE[key], U)
    rng = np.random.default_rng(seed)
    word = None
    if rs.is_clifford_1q(U):
        word = [("D", np.zeros(3)), ("C", U)]
    elif np.allclose(U, np.diag(np.diag(U)), atol=1e-13):
        word = [("D", np.angle(np.diag(U)))]
    else:
        for P in _PERMS:
            Dm = U @ P.conj().T
            if np.allclose(Dm, np.diag(np.diag(Dm)), atol=1e-13):
                word = [("D", np.angle(np.diag(Dm))), ("C", P)]
                break
    # a zero entry (a gate that fixes a level, e.g. a two-level rotation)
    # needed 3 interior diagonals in every case tried (analysis/l3h): skip
    m0 = max_interior + 1 if word is None and np.any(np.abs(U) < 1e-12) else 1
    for m in range(m0, max_interior + 2):
        if word is not None:
            break
        for M1 in _PERMS:
            for M2 in _PERMS:
                def build(p, M1=M1, M2=M2):
                    w = [("D", np.r_[p[0], p[0] + p[1], p[0] + p[2]]), ("C", M1 @ HADAMARD)]
                    for i in range(m - 1):
                        w += [("D", np.r_[0.0, p[5 + 2 * i:7 + 2 * i]]), ("C", HADAMARD)]
                    w[-1] = ("C", w[-1][1] @ M2)
                    w += [("D", np.r_[0.0, p[3:5]])]
                    return w

                def res(p, build=build):
                    d = (word_matrix(build(p)) - U).ravel()
                    return np.r_[d.real, d.imag]

                x = _lm(res, 5 + 2 * (m - 1), rng, tries if m > max_interior else 2)
                if x is not None:
                    word = build(x)
                    break
            if word is not None:
                break
    if word is None:
        raise RuntimeError("df_gate: no word found")
    word = _fix_global(word, U)
    if np.abs(word_matrix(word) - U).max() > 1e-12:
        raise RuntimeError("df_gate: word inexact")
    _WORD_CACHE[key] = word
    return word


def df_column(v: np.ndarray, *, max_interior: int = 2, tries: int = 6, seed: int = 0) -> list:
    """Word A with A|0> = e^{i a} v (any a) and the fewest diagonals:
    v ~ [D_l] M F D_1 F ... D_m F |0>, M monomial (with its Clifford phases when
    there is no D_l).  Tried in order of total diagonals (interior + D_l):
    D_l F (v of equal moduli); M F D_1 F; D_l F D_1 F; M F D_1 F D_2 F;
    D_l F D_1 F D_2 F (always found for the vectors tried, analysis/l3h)."""
    v = np.asarray(v, dtype=complex)
    v = v / np.linalg.norm(v)
    key = ("c", tuple(np.round(np.concatenate([np.abs(v), np.angle(v * np.conj(
        v[np.argmax(np.abs(v))]) / abs(v[np.argmax(np.abs(v))]))]), 10)), max_interior)
    if key in _WORD_CACHE:
        return _WORD_CACHE[key]
    rng = np.random.default_rng(seed)
    e0 = np.array([1, 0, 0], dtype=complex)

    def res_of(build):
        def res(p):
            x = word_matrix(build(p)) @ e0
            ov = np.vdot(v, x)
            r = x - v * (ov / abs(ov) if abs(ov) > 1e-14 else 1.0)
            return np.r_[r.real, r.imag]
        return res

    word = None
    if np.sum(np.abs(v) > 1e-12) == 1:
        word = [("C", _PERMS[int(np.argmax(np.abs(v)))])]          # x -> x + l
    elif np.allclose(np.abs(v), 1 / math.sqrt(3), atol=1e-13):
        word = [("D", np.angle(v * math.sqrt(3))), ("C", HADAMARD)]
    plans = []
    # a zero of F D_1 F |0> forces a basis state: one interior diagonal cannot
    # reach a v with exactly one zero entry
    for m in range(2 if np.any(np.abs(v) < 1e-12) else 1, max_interior + 1):
        plans.append((m, False))
        plans.append((m, True))
    for m, outer in plans:
        if word is not None:
            break
        for M in (_PERMS if outer else _MONO):
            def build(p, M=M, m=m, outer=outer):
                w = [("D", np.r_[0.0, p[0:2]])] if outer else []
                w += [("C", M @ HADAMARD)]
                for i in range(m):
                    j = 2 + 2 * i if outer else 2 * i
                    w += [("D", np.r_[0.0, p[j:j + 2]]), ("C", HADAMARD)]
                return w
            x = _lm(res_of(build), 2 * m + (2 if outer else 0), rng,
                    tries if (outer and m == max_interior) else 2)
            if x is not None:
                word = build(x)
                break
    if word is None:
        raise RuntimeError("df_column: no word found")
    x = word_matrix(word) @ e0
    if abs(abs(np.vdot(v, x)) - 1) > 1e-12:
        raise RuntimeError("df_column: word inexact")
    _WORD_CACHE[key] = word
    return word


# ----------------------------------------------------------------------------
# L3h: Givens steps as products of Clifford-axis rotations
# ----------------------------------------------------------------------------
# An axis rotation is O = C diag(1, e^{i t1}, e^{i t2}) C^dag with C a
# non-monomial Clifford (the stabilizer bases other than the computational one,
# with a marked phase-free column).  It costs one PG rotation; controlled on a
# flag it still costs one, because diag(1, e^{i t1}, e^{i t2}) controlled on
# ind in {0, 1} is the uncontrolled rotation on g = ind * t (computed into a
# clean ancilla with three C'(X), :func:`qnu.twirl._emit_axis`).

_AXIS: list = []


def axis_frames() -> list:
    """The 9 non-monomial Cliffords C up to the choice that leaves
    C diag(1, *, *) C^dag unchanged (the phase-free column, and the order of
    the other two)."""
    if _AXIS:
        return _AXIS
    from . import resources as rs

    def pk(v):
        Pm = np.outer(v, v.conj())
        return tuple(np.round(np.r_[Pm.real.ravel(), Pm.imag.ravel()], 6).tolist())
    seen = {}
    for C in rs.clifford_group_1q():
        if all(np.sum(np.abs(C[:, k]) > 1e-9) == 1 for k in range(3)):
            continue
        key = (pk(C[:, 0]), tuple(sorted([pk(C[:, 1]), pk(C[:, 2])])))
        if key not in seen:
            seen[key] = np.asarray(C, dtype=complex)
    _AXIS.extend(seen[k] for k in sorted(seen))
    return _AXIS


def axis_matrix(ops) -> np.ndarray:
    """prod_i C_i diag(1, e^{i t_i}) C_i^dag (matrix order)."""
    U = np.eye(3, dtype=complex)
    for C, t in ops:
        U = U @ C @ np.diag(np.exp(1j * np.r_[0.0, t])) @ C.conj().T
    return U


def axis_solve_cols(pairs, *, max_ops: int = 4, tries: int = 3, seed: int = 0) -> list:
    """Fewest axis rotations G = O_1 ... O_n with G x_i ~ y_i (each up to its
    own phase) for the given (x_i, y_i) pairs of unit vectors.  Numerical
    (Levenberg-Marquardt over all frame tuples, random restarts); returns
    [(C, (t1, t2))] in matrix order."""
    pairs = [(np.asarray(x, dtype=complex) / np.linalg.norm(x),
              np.asarray(y, dtype=complex) / np.linalg.norm(y)) for x, y in pairs]
    key = ("ac", tuple(tuple(np.round(np.r_[x.real, x.imag, y.real, y.imag], 10).tolist())
                       for x, y in pairs), max_ops)
    if key in _WORD_CACHE:
        return _WORD_CACHE[key]
    rng = np.random.default_rng(seed)
    AX = axis_frames()
    projs = [np.eye(3) - np.outer(y, y.conj()) for _, y in pairs]
    for n in range(1, max_ops + 1):
        for Cs in itertools.product(range(len(AX)), repeat=n):
            def res(p, Cs=Cs):
                U = axis_matrix([(AX[c], p[2 * i:2 * i + 2]) for i, c in enumerate(Cs)])
                r = np.concatenate([Pr @ (U @ x) for Pr, (x, _) in zip(projs, pairs)])
                return np.r_[r.real, r.imag]
            p = _lm(res, 2 * n, rng, tries)
            if p is not None:
                ops = [(AX[c], np.array(p[2 * i:2 * i + 2])) for i, c in enumerate(Cs)]
                _WORD_CACHE[key] = ops
                return ops
    raise RuntimeError("axis_solve_cols: no solution")


def axis_solve(x: np.ndarray, b: int, *, fix: int | None = None, max_ops: int = 4,
               tries: int = 3, seed: int = 0) -> list:
    """Fewest axis rotations G = O_1 ... O_n with G x ~ e_b (and, if ``fix``
    is a level, G e_fix ~ e_fix): :func:`axis_solve_cols`.  Two rotations
    sufficed for every two-level x with a free third level and three when the
    third level must be kept (analysis/l3h)."""
    e = np.eye(3, dtype=complex)
    pairs = [(x, e[b])] + ([] if fix is None else [(e[fix], e[fix])])
    return axis_solve_cols(pairs, max_ops=max_ops, tries=tries, seed=seed)
