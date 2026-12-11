"""Two-neutrino antisymmetric (fermionic) state preparation on qutrit registers
(notes task C9: C9.0, C9a.1-C9a.5, C9b).

The sign step (C9a.4)
---------------------
Input: a sorted product state |a>|b> (a < b in a fixed order), the sign
ancilla c and one scratch ancilla in |0>.

1. c: |0> -> |-> = (|0> - |1>)/sqrt2          (:data:`MINUS_PREP`, one rotation)
2. swap the two registers iff c = 1            (:func:`controlled_swap`)
       -> (|a b>|0> - |b a>|1>)/sqrt2
3. c -= [reg1 > reg2]                          (:func:`register_comparator`)
       -> (|a b> - |b a>)/sqrt2 (x) |0>|0>

This is :func:`sign_step` with ``design='lex'``.  The output equals the column
of :func:`qnu.hamiltonians.antisym_isometry` for the pair (a, b) **with no sign
map**, for two orders selected by ``key``:

* ``key='s'``  : lexicographic in (flavor, z_x, z_y) = the single-particle
  order s = alpha*M + m of the codebase (default ``order=None``).  This holds
  for any mode list sorted like :func:`qnu.grid.modes` (z_x outer, z_y inner,
  ascending; checked by :func:`key_matches_order`).
* ``key='csy'``: lexicographic in (z_y, z_x, flavor) = CSY's Fock order
  :func:`qnu.hamiltonians.csy_orbital_order`.
The two keys are the same circuit with the comparator's digits read in a
different order, so they cost the same.

Comparator (C9a.1, C9a.2)
-------------------------
BCRS (arXiv:1512.03824, Sec. "Comparison"): with B' = 3^L - 1 - B (S_{0,2} on
every digit, Clifford), the carry out of A + B' is [A > B].  The L carries are
computed with BCRS's 1-ancilla Carry cell (:func:`qnu.arith_bcrs.bcrs_carry`),
c_L is added into the target with one SUM, and the carries are uncomputed:
2L Carry cells, 1 SUM, 1 ancilla.  Balanced trits are made unsigned by X^{+1}
(level d mod 3 -> d + 1, i.e. digit -1, 0, 1 -> 0, 1, 2), which preserves the
order; the flavor digit is already unsigned (e < mu < tau).  A register is the
(1 + 2n)-digit unsigned number read in key order, so one comparator handles
flavor, signed trits, and unphysical codes (z = 0, off grid) alike.

Controlled register swap (C9a.3)
--------------------------------
Per qutrit pair (x, y): V = SUM(y->x) SUM(x->y) (= :func:`qnu.flavor.relmap`)
maps (x, y) -> (x + y, x - y) and V SWAP V^dag = 1 (x) X12, so

    C-SWAP = V^dag . C_1(X12 on y) . V          (4 SUM + one C_1(X12)).

The C_1(X12) gates of one register all share the control c.

Cheaper orientation (``design='diff'``)
---------------------------------------
After V the second register holds v = x - y digitwise.  Exchanging the
registers is v -> -v, so the ancilla can be uncomputed from v alone with
c -= sgn(v), sgn(v) = [the most significant nonzero digit of v is -1]
(balanced reading of the levels).  sgn is a ripple over the digits on one
scratch qutrit s: s_1 = [v_0 = 2] (one C_2(X)), then the two-way swap
S_{11,20} on (v_i, s) for i >= 1 (Clifford-equivalent to BCRS's S_{00,22}).
This replaces the 2L Carry cells by 2L two-qutrit reflections and the
comparator's operands are no longer (a, b) but v.  The price: the orientation
"x before y iff sgn(x - y) = 0" is a tournament, not the s order, so the
output is eps(a, b) times the antisym_isometry column, with eps = +-1 given by
:func:`diff_sign`.  For one basis-state input this is a global sign; for
superpositions (CSY's uniform state) it is a relative sign per pair.

Promise and failure modes
-------------------------
``design='lex'``: reg1 < reg2 in key order (any codes, physical or not).
* a = b: the swap does nothing, the comparator gives 0, and the sign ancilla is
  left in |-> (the input is returned unchanged with c not reset).
* a > b: the output is (|a b>|2> - |b a>|1>)/sqrt2 (ancilla not returned).
Physical inputs give physical outputs (the circuit only permutes the two
registers), so leakage is zero.  ``design='diff'``: the promise is
sgn(x - y) = 0 and x != y; see :func:`is_promise`.

Exactness in Clifford+T
-----------------------
Comparator, controlled swap and sign chain are classical reversible circuits:
exactly Clifford + P9 (``mode='p9'``).  The ancilla preparation |0> -> |->
is not: (|a b> - |b a>)/sqrt2 has amplitudes 1/sqrt2, and no element of
Z[1/3, zeta_9] has |x|^2 = 1/2 (2 is inert in Z[zeta_9]; same argument as B12 in
:mod:`qnu.flavor`).  So every unitary qutrit Clifford+T antisymmetriser needs
at least one approximately synthesised rotation; we count it as one arbitrary
angle per pair.

Gate levels (``mode``): ``'composite'`` (permutation gates, for fast sparse
simulation), ``'native'`` (SUM/SUM^dag + single-qutrit gates; near-term
metric), ``'p9'`` (Clifford + P9; fault-tolerant metric).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from . import qutrit_sim as qs
from .qutrit_sim import Circuit, SUM, SUM_DAG, X_PLUS, X_MINUS, X12
from . import arith_bcrs as bc
from . import grid

__all__ = [
    "MINUS_PREP", "PHASE_MINUS1", "RegSpec", "key_wires", "key_digits", "key_value",
    "key_matches_order", "C1_X12", "S1120", "c1_x12", "s1120", "register_comparator",
    "flavor_comparator", "controlled_swap", "diff_sign_chain", "SignStep", "sign_step",
    "is_promise", "diff_sign", "orient", "flavor_warmup", "order_sign_map",
    "uniform_mode_prep", "phase_oracle", "equality_flag", "CSYUniform", "csy_uniform_circuit",
]

_R2 = 1.0 / math.sqrt(2.0)
#: |0> -> (|0> - |1>)/sqrt2, |1> -> (|0> + |1>)/sqrt2, |2> fixed (real Givens on {0,1})
MINUS_PREP = np.array([[_R2, _R2, 0], [-_R2, _R2, 0], [0, 0, 1]], dtype=complex)
#: diag(1, -1, 1): the -1 phase used by the phase oracle (C9b)
PHASE_MINUS1 = np.diag([1.0, -1.0, 1.0]).astype(complex)

#: C_1(X12): |c, t> -> |c, -t> iff c = 1 (control first)
C1_X12 = bc.perm_gate(lambda c, t: (c, (-t) % 3 if c == 1 else t), 2)
#: two-way swap S_{11,20} on (v, s) (first wire v): the sign-chain cell
S1120 = bc.perm_gate(lambda v, s: {(1, 1): (2, 0), (2, 0): (1, 1)}.get((v, s), (v, s)), 2)
_S01 = qs.level_swap(0, 1)
_S02 = qs.level_swap(0, 2)


# ----------------------------------------------------------------------------
# register layout and key order
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class RegSpec:
    """One-neutrino register: flavor qutrit + d momentum components of n
    balanced trits each (layout of :func:`qnu.grid.register_levels`:
    [flavor, comp0 trits LSB first, comp1 trits LSB first, ...]).  n = 0 / d = 0
    is the flavor-only register (C9.0, C9a.1)."""
    n: int = 2
    d: int = 2

    def __post_init__(self):
        if (self.n == 0) != (self.d == 0):
            raise ValueError("n = 0 iff d = 0 (flavor-only register)")

    @property
    def nq(self) -> int:
        return 1 + self.d * self.n

    def levels(self, alpha: int, z: Sequence[int] = ()) -> list:
        z = tuple(z)
        if len(z) != self.d:
            raise ValueError(f"need {self.d} components")
        out = [int(alpha)]
        for c in z:
            out += grid.encode_levels(c, self.n)
        return out

    def decode(self, levels: Sequence[int]) -> tuple:
        lv = list(levels)
        z = tuple(grid.decode_levels(lv[1 + c * self.n: 1 + (c + 1) * self.n])
                  for c in range(self.d))
        return int(lv[0]), z


def key_wires(spec: RegSpec, key: str = "s") -> list:
    """Register-local wires, MOST significant first, of the comparison key.
    's': flavor, comp 0 (MS..LS), comp 1 (MS..LS), ...  (= s order on grid.modes)
    'csy': last comp (MS..LS), ..., comp 0 (MS..LS), flavor  (= CSY Fock order)."""
    comps = [[1 + c * spec.n + j for j in reversed(range(spec.n))] for c in range(spec.d)]
    if key == "s":
        return [0] + [w for cw in comps for w in cw]
    if key == "csy":
        return [w for cw in reversed(comps) for w in cw] + [0]
    raise ValueError("key must be 's' or 'csy'")


def _unsigned(level: int, is_flavor: bool) -> int:
    return int(level) if is_flavor else (int(level) + 1) % 3


def key_digits(levels: Sequence[int], spec: RegSpec, key: str = "s") -> tuple:
    """Unsigned digits (MS first) that the comparator compares."""
    return tuple(_unsigned(levels[w], w == 0) for w in key_wires(spec, key))


def key_value(levels: Sequence[int], spec: RegSpec, key: str = "s") -> int:
    v = 0
    for dg in key_digits(levels, spec, key):
        v = 3 * v + dg
    return v


def key_matches_order(mode_list: Sequence[tuple], n: int, key: str = "s") -> bool:
    """Does the comparator order on physical codes equal the codebase order
    (key 's': s = alpha*M + m; key 'csy': hamiltonians.csy_orbital_order)?"""
    from . import hamiltonians as HM
    spec = RegSpec(n, 2)
    M = len(mode_list)
    vals = [key_value(spec.levels(a, z), spec, key) for a in range(3) for z in mode_list]
    order = list(range(3 * M)) if key == "s" else HM.csy_orbital_order(mode_list)
    seq = [vals[s] for s in order]
    return all(x < y for x, y in zip(seq, seq[1:]))


# ----------------------------------------------------------------------------
# two-qutrit building blocks in three gate levels
# ----------------------------------------------------------------------------
def c1_x12(ctrl: int, tgt: int, k: int | None = None, *, mode: str = "native") -> Circuit:
    """C_1(X12): negate the target trit iff ctrl = 1.
    native: 3 SUM (:func:`qnu.arith_bcrs.controlled_u_native`);
    p9: (X^-1 x X^-1) C_0(S_{0,1}) (X x X) conjugation of BCRS's 15-P9 gate."""
    C = Circuit(k)
    if mode == "composite":
        return C.gate(C1_X12, [ctrl, tgt], label="C1X12")
    if mode == "native":
        return C.extend(bc.controlled_u_native(X12, ctrl, 1, tgt, k))
    if mode == "p9":
        C.gate(X_MINUS, [ctrl], label="X^-1").gate(X_MINUS, [tgt], label="X^-1")
        C.extend(bc.cs01_p9(ctrl, tgt, k))
        return C.gate(X_PLUS, [ctrl], label="X").gate(X_PLUS, [tgt], label="X")
    raise ValueError(mode)


def s1120(v: int, s: int, k: int | None = None, *, mode: str = "native") -> Circuit:
    """Two-way swap |1,1> <-> |2,0> on (v, s) = (S01 x X) S_{00,22} (S01 x X^-1)."""
    C = Circuit(k)
    if mode == "composite":
        return C.gate(S1120, [v, s], label="S1120")
    C.gate(_S01, [v], label="S01").gate(X_MINUS, [s], label="X^-1")
    if mode == "native":
        C.extend(bc.s0022_native(v, s, k))
    elif mode == "p9":
        C.extend(bc.s0022_p9(v, s, k))
    else:
        raise ValueError(mode)
    return C.gate(_S01, [v], label="S01").gate(X_PLUS, [s], label="X")


def _cx2(ctrl: int, tgt: int, k, mode: str) -> Circuit:
    """C_2(X): t += [ctrl == 2] (3 SUM / 3 P9)."""
    if mode == "composite":
        return Circuit(k).gate(bc.CX2, [ctrl, tgt], label="C2X")
    return bc.cx_p9(ctrl, tgt, k, value=2)


def _add(C: Circuit, src: int, tgt: int, sign: int):
    C.gate(SUM if sign > 0 else SUM_DAG, [src, tgt], label="SUM" if sign > 0 else "SUM^dag")


# ----------------------------------------------------------------------------
# comparator (C9a.1, C9a.2)
# ----------------------------------------------------------------------------
def register_comparator(w1: Sequence[int], w2: Sequence[int], flavor_mask: Sequence[bool],
                        carry: int, target: int, k: int | None = None, *,
                        mode: str = "native", sign: int = +1) -> Circuit:
    """target += sign * [A > B] (mod 3), A, B the unsigned numbers on wires
    ``w1``, ``w2`` listed MOST significant first; ``flavor_mask[i]`` marks an
    unsigned (flavor) digit, else a balanced trit.  ``carry`` is a |0> ancilla,
    returned to |0>.  BCRS comparison: 2L Carry + 1 SUM, L = len(w1)."""
    w1, w2 = list(w1)[::-1], list(w2)[::-1]          # LSB first
    fm = list(flavor_mask)[::-1]
    if not (len(w1) == len(w2) == len(fm)):
        raise ValueError("operand lengths differ")
    pre = Circuit(k)
    for a, b, isf in zip(w1, w2, fm):
        if not isf:
            pre.gate(X_PLUS, [a], label="X(u)")
            pre.gate(_S02 @ X_PLUS, [b], label="S02X(u')")   # 2 - (d + 1) = 1 - d
        else:
            pre.gate(_S02, [b], label="S02(u')")
    body = Circuit(k)
    for a, b in zip(w1, w2):
        body.extend(bc.bcrs_carry(carry, a, b, k, mode=mode))
    C = Circuit(k).extend(pre).extend(body)
    _add(C, carry, target, sign)
    return C.extend(body.inverse()).extend(pre.inverse())


def flavor_comparator(k: int = 4, *, mode: str = "native", sign: int = +1) -> Circuit:
    """C9a.1 on wires [alpha1, alpha2, carry, target]: target += [alpha1 > alpha2]."""
    return register_comparator([0], [1], [True], 2, 3, k, mode=mode, sign=sign)


# ----------------------------------------------------------------------------
# controlled swap (C9a.3) and the 'diff' sign chain
# ----------------------------------------------------------------------------
def _vmap(w1, w2, k) -> Circuit:
    C = Circuit(k)
    for x, y in zip(w1, w2):
        C.gate(SUM, [y, x], label="SUM").gate(SUM, [x, y], label="SUM")
    return C


def controlled_swap(w1: Sequence[int], w2: Sequence[int], ctrl: int, k: int | None = None,
                    *, mode: str = "native") -> Circuit:
    """Swap registers w1 <-> w2 iff ctrl = 1 (identity for ctrl = 0 or 2).
    V^dag C_1(X12) V per qutrit pair: 4 SUM + one C_1(X12) each."""
    V = _vmap(w1, w2, k)
    C = Circuit(k).extend(V)
    for y in w2:
        C.extend(c1_x12(ctrl, y, k, mode=mode))
    return C.extend(V.inverse())


def diff_sign_chain(v: Sequence[int], s: int, target: int, k: int | None = None, *,
                    mode: str = "native", sign: int = +1) -> Circuit:
    """target += sign * sgn(v), sgn(v) = [most significant nonzero balanced
    digit of v is -1]; ``v`` listed MOST significant first; ``s`` a |0>
    scratch qutrit (returned to |0>).  1 C_2(X) + (L-1) S_{11,20}, twice."""
    v = list(v)[::-1]
    body = Circuit(k).extend(_cx2(v[0], s, k, mode))
    for vi in v[1:]:
        body.extend(s1120(vi, s, k, mode=mode))
    C = Circuit(k).extend(body)
    _add(C, s, target, sign)
    return C.extend(body.inverse())


# ----------------------------------------------------------------------------
# the sign step (C9a.4)
# ----------------------------------------------------------------------------
@dataclass
class SignStep:
    """Circuit and wires of :func:`sign_step`: reg1 = 0..q-1, reg2 = q..2q-1,
    sign ancilla c = 2q, scratch (carry / chain) = 2q + 1; k = 2q + 2."""
    circuit: Circuit
    spec: RegSpec
    key: str
    design: str
    reg1: list
    reg2: list
    sign_anc: int
    scratch: int

    @property
    def k(self) -> int:
        return self.circuit.k


def sign_step(spec: RegSpec, *, key: str = "s", design: str = "lex", mode: str = "native",
              prep: bool = True) -> SignStep:
    """C9a.4.  |a>|b>|0>|0> -> (|a b> - |b a>)/sqrt2 |0>|0> under the promise of
    :func:`is_promise`.  ``prep=False`` omits the |0> -> |-> rotation (input the
    ancilla already in |->)."""
    q = spec.nq
    reg1, reg2 = list(range(q)), list(range(q, 2 * q))
    c, s = 2 * q, 2 * q + 1
    k = 2 * q + 2
    kw = key_wires(spec, key)
    C = Circuit(k)
    if prep:
        C.gate(MINUS_PREP, [c], label="|->")
    if design == "lex":
        C.extend(controlled_swap(reg1, reg2, c, k, mode=mode))
        C.extend(register_comparator([reg1[w] for w in kw], [reg2[w] for w in kw],
                                     [w == 0 for w in kw], s, c, k, mode=mode, sign=-1))
    elif design == "diff":
        V = _vmap(reg1, reg2, k)
        C.extend(V)
        for y in reg2:
            C.extend(c1_x12(c, y, k, mode=mode))
        C.extend(diff_sign_chain([reg2[w] for w in kw], s, c, k, mode=mode, sign=-1))
        C.extend(V.inverse())
    else:
        raise ValueError("design must be 'lex' or 'diff'")
    return SignStep(C, spec, key, design, reg1, reg2, c, s)


def _bal(level: int) -> int:
    return int(level) if int(level) < 2 else -1


def diff_sign(lv1: Sequence[int], lv2: Sequence[int], spec: RegSpec, key: str = "s") -> int:
    """sgn of v = lv1 - lv2 (digitwise mod 3, balanced reading, key order):
    0 if the MS nonzero digit is +1, 1 if it is -1, None if v = 0."""
    for w in key_wires(spec, key):
        dv = (int(lv1[w]) - int(lv2[w])) % 3
        if dv:
            return 0 if dv == 1 else 1
    return None


def is_promise(lv1, lv2, spec: RegSpec, *, key: str = "s", design: str = "lex") -> bool:
    """Input promise of :func:`sign_step` for |lv1>|lv2>."""
    if design == "lex":
        return key_value(lv1, spec, key) < key_value(lv2, spec, key)
    return diff_sign(lv1, lv2, spec, key) == 0


def orient(lv1, lv2, spec: RegSpec, *, key: str = "s", design: str = "lex") -> tuple:
    """Order an unordered pair of distinct codes so that it meets the promise."""
    return (lv1, lv2) if is_promise(lv1, lv2, spec, key=key, design=design) else (lv2, lv1)


def order_sign_map(mode_list: Sequence[tuple], n: int | None = None, *, key: str = "s") -> np.ndarray:
    """eps for design='diff' against antisym_isometry(order of ``key``): one
    entry per column (itertools.combinations over order positions), eps = +1 if
    the 'diff' orientation puts the order-smaller orbital first."""
    from . import hamiltonians as HM
    n = grid.n_trits_needed(mode_list) if n is None else n
    spec = RegSpec(n, 2)
    M = len(mode_list)
    o = list(range(3 * M)) if key == "s" else HM.csy_orbital_order(mode_list)
    lv = [spec.levels(s // M, mode_list[s % M]) for s in range(3 * M)]
    eps = []
    for i, j in itertools.combinations(range(3 * M), 2):
        eps.append(1 if diff_sign(lv[o[i]], lv[o[j]], spec, key) == 0 else -1)
    return np.array(eps)


# ----------------------------------------------------------------------------
# C9.0 flavor-only warm-up
# ----------------------------------------------------------------------------
def flavor_warmup(s: int) -> Circuit:
    """C9.0 on 2 qutrits from |0,0>: prepare |s> (x) |-_{12}> (X^s on qutrit 0;
    X^-1 then B12 on qutrit 1), then V^dag.  The output is SWAP-odd."""
    from .flavor import B12, relmap
    C = Circuit(2)
    if s % 3:
        C.gate(np.linalg.matrix_power(X_PLUS, s % 3), [0], label=f"X^{s}")
    C.gate(X_MINUS, [1], label="X^-1").gate(B12, [1], label="B12")
    return C.extend(relmap(0, 1, 2).inverse())


# ----------------------------------------------------------------------------
# C9b: CSY's uniform e-e superposition
# ----------------------------------------------------------------------------
def _real_completion(vec: np.ndarray) -> np.ndarray:
    """Real orthogonal 3x3 with first column ``vec`` (unit, real)."""
    A = np.column_stack([vec, np.eye(3)])
    Qm, _ = np.linalg.qr(A)
    Qm = Qm[:, :3]
    if Qm[:, 0] @ vec < 0:
        Qm[:, 0] *= -1
    return Qm.astype(complex)


def uniform_mode_prep(codes: Sequence[Sequence[int]], wires: Sequence[int],
                      k: int | None = None) -> Circuit:
    """|0..0> -> sum_codes |code> / sqrt(#codes) by a tree of value-controlled
    single-qutrit rotations (composite multi-controlled gates; the one-register
    state-preparation cost belongs to C5).  Wires are filled in the order given."""
    codes = [tuple(c) for c in codes]
    wires = list(wires)
    C = Circuit(k)
    for j, w in enumerate(wires):
        prefixes = sorted(set(c[:j] for c in codes))
        for p in prefixes:
            cnt = np.array([sum(1 for c in codes if c[:j] == p and c[j] == l) for l in range(3)],
                           dtype=float)
            vec = np.sqrt(cnt / cnt.sum())
            if np.isclose(vec[0], 1.0):
                continue
            U = _real_completion(vec)
            if j == 0:
                C.gate(U, [w], label="prep")
            else:
                C.controlled(U, wires[:j], list(p), [w], label="prep")
    return C


def phase_oracle(spec: RegSpec, w1, w2, anc: int, carry: int, k: int | None = None, *,
                 key: str = "s", mode: str = "native") -> Circuit:
    """(-1)^{[reg1 > reg2]} on |reg1>|reg2> (key order): comparator into a |0>
    ancilla, diag(1, -1, 1), comparator^-1."""
    kw = key_wires(spec, key)
    cmp_ = register_comparator([w1[w] for w in kw], [w2[w] for w in kw], [w == 0 for w in kw],
                               carry, anc, k, mode=mode, sign=+1)
    return Circuit(k).extend(cmp_).gate(PHASE_MINUS1, [anc], label="Z(-1)").extend(cmp_.inverse())


def equality_flag(w1, w2, flag: int, tree_anc: Sequence[int], k: int | None = None) -> Circuit:
    """flag += [reg1 == reg2]: digitwise w2 -= w1 (Clifford), zero-flag tree
    (:func:`qnu.flavor.zero_flag_tree`, exact Clifford+P9, len(w)-1 ancillas),
    C_0(X) into ``flag`` (3 P9), all uncomputed except the flag."""
    from .flavor import zero_flag_tree
    D = Circuit(k)
    for x, y in zip(w1, w2):
        D.gate(SUM_DAG, [x, y], label="SUM^dag")
    tree, ((fw, fv),) = zero_flag_tree(list(w2), [0] * len(w2), list(tree_anc), k, n_out=1)
    C = Circuit(k).extend(D).extend(tree)
    C.extend(bc.cx_p9(fw, flag, k, value=fv))
    return C.extend(tree.inverse()).extend(D.inverse())


@dataclass
class CSYUniform:
    """Circuit of :func:`csy_uniform_circuit` and its wires.  Postselect the
    ``flag`` wire on 0 (success probability 1 - 1/M)."""
    circuit: Circuit
    spec: RegSpec
    reg1: list
    reg2: list
    anc: int
    carry: int
    flag: int
    tree: list = field(default_factory=list)

    @property
    def k(self) -> int:
        return self.circuit.k


def csy_uniform_circuit(mode_list: Sequence[tuple], n: int | None = None, *, alpha: int = 0,
                        key: str = "csy", mode: str = "native") -> CSYUniform:
    """C9b: CSY's initial state, the uniform +1 superposition of all
    antisymmetric flavor-``alpha`` pair states (columns of antisym_isometry in
    the ``key`` order), as
      (uniform over modes) (x) (uniform over modes)  ->  phase oracle
      (-1)^{[reg1 > reg2]}  ->  measure [reg1 == reg2], keep 0.
    The kept state is sum_{a<b} (|ab> - |ba>) / sqrt(M(M-1)) exactly; the
    discarded branch is the symmetric diagonal sum_a |aa>."""
    n = grid.n_trits_needed(mode_list) if n is None else n
    spec = RegSpec(n, 2)
    q = spec.nq
    reg1, reg2 = list(range(q)), list(range(q, 2 * q))
    anc, carry, flag = 2 * q, 2 * q + 1, 2 * q + 2
    tree = list(range(2 * q + 3, 2 * q + 3 + q - 1))
    k = 2 * q + 3 + q - 1
    codes = [spec.levels(alpha, z) for z in mode_list]
    C = Circuit(k)
    C.extend(uniform_mode_prep(codes, reg1, k)).extend(uniform_mode_prep(codes, reg2, k))
    C.extend(phase_oracle(spec, reg1, reg2, anc, carry, k, key=key, mode=mode))
    C.extend(equality_flag(reg1, reg2, flag, tree, k))
    return CSYUniform(C, spec, reg1, reg2, anc, carry, flag, tree)


# ----------------------------------------------------------------------------
# resource counts (both metrics)
# ----------------------------------------------------------------------------
def _counts(native: Circuit, p9: Circuit) -> dict:
    from . import resources as R
    nt = R.nearterm_counts(native)
    ntp = R.nearterm_counts(native, peephole=True)
    ft = R.ft_counts(p9)
    return {"native": {**nt, "n2_peephole": ntp["n2"], "depth2_peephole": ntp["depth2"]},
            "ft": {**ft, "exact_except_prep": ft["n_zeta9"] == 0 and ft["n_approx"] == 0
                   and ft["n_other"] <= 1}}


def sign_step_costs(ns: Sequence[int], *, design: str = "lex", key: str = "s") -> list:
    """Two-metric census of the built sign step (2D registers, n trits per
    component; n = 0 is flavor only) and of its parts.  Ancillas: 2 (sign
    qutrit + carry/chain scratch).  The one |0> -> |-> rotation is the only
    non-Clifford+T gate (ft n_other = 1)."""
    out = []
    for n in ns:
        spec = RegSpec(n, 2 if n else 0)
        L = spec.nq
        row = {"n": n, "L": L, "qutrits": 2 * L + 2, "ancillas": 2}
        row.update(_counts(sign_step(spec, key=key, design=design, mode="native").circuit,
                           sign_step(spec, key=key, design=design, mode="p9").circuit))
        w1, w2 = list(range(L)), list(range(L, 2 * L))
        k = 2 * L + 2
        kw = key_wires(spec, key)
        if design == "lex":
            cmp_ = {m: register_comparator([w1[w] for w in kw], [w2[w] for w in kw],
                                           [w == 0 for w in kw], k - 1, k - 2, k, mode=m)
                    for m in ("native", "p9")}
            row["comparator"] = _counts(cmp_["native"], cmp_["p9"])
        else:
            ch = {m: diff_sign_chain([w2[w] for w in kw], k - 1, k - 2, k, mode=m)
                  for m in ("native", "p9")}
            row["comparator"] = _counts(ch["native"], ch["p9"])
        cs = {m: controlled_swap(w1, w2, k - 2, k, mode=m) for m in ("native", "p9")}
        row["cswap"] = _counts(cs["native"], cs["p9"])
        out.append(row)
    return out


__all__ += ["sign_step_costs"]


# ----------------------------------------------------------------------------
# C9d for N = 3: three compare-and-swap cells run backwards
# ----------------------------------------------------------------------------
#: |0> -> (|0> - |1> + |2>)/sqrt3 as HADAMARD then diag(1, -1, 1) (time order);
#: the second factor is :data:`PHASE_MINUS1` (zeta9 class: exact Clifford+T
#: with a borrowed ancilla, see C9b), the first is Clifford.
INSERT3_SIGNS = np.array([1.0, -1.0, 1.0]) / math.sqrt(3.0)


@dataclass
class Antisym3:
    """Circuit and wires of :func:`antisymmetrizer3`."""
    circuit: Circuit
    spec: RegSpec
    key: str
    regs: list
    sign_anc: int
    ins_anc: int
    scratch: int

    @property
    def k(self) -> int:
        return self.circuit.k


def _cswap_on_value(C: Circuit, w1, w2, ctrl: int, value: int, k, mode: str) -> None:
    """Swap registers w1 <-> w2 iff ctrl = value (value in {1, 2}): X^{-(value-1)}
    shifts value to 1 for :func:`controlled_swap` (Clifford level shifts)."""
    if value == 2:
        C.gate(X_MINUS, [ctrl], label="X^-1")
    C.extend(controlled_swap(w1, w2, ctrl, k, mode=mode))
    if value == 2:
        C.gate(X_PLUS, [ctrl], label="X")


def antisymmetrizer3(spec: RegSpec, *, key: str = "s", mode: str = "native",
                     regs=None, ancillas=None, k: int | None = None,
                     prep: bool = True) -> Antisym3:
    """N = 3 antisymmetrizer (C9d for N = 3).

    |a>|b>|c> with a < b < c in key order  ->
        (1/sqrt6) sum_pi sgn(pi) |pi(a, b, c)>,
    the column of :func:`qnu.evolution.antisym_isometry_N` (``key='s'``) with
    no sign map; the three ancillas return to |0>.

    Construction: the bubble sorting network CAS(1,2), CAS(2,3), CAS(1,2) run
    backwards on the sorted input (Berry et al., arXiv:1711.10460), with its
    comparator record prepared directly.  The records of the six orderings are
    (r1, r2, r3) in {(r1,0,0), (r1,1,0), (r1,1,1)}, and sgn = (-1)^{r1+r2+r3}, so
    the record state is a PRODUCT of
      * the sign qutrit c = (|0> - |1>)/sqrt2 (r1; :data:`MINUS_PREP`, the one
        synthesized rotation), and
      * the insertion qutrit e = (|0> - |1> + |2>)/sqrt3 (e = r2 + r3; prepared
        as HADAMARD then diag(1,-1,1), both exact Clifford+T).
    Time order (each controlled swap is immediately followed by the comparator
    that erases its record bit, since the two positions were sorted before it):
      1. swap(1,2) iff e = 2;  e -= [reg1 > reg2]   (e: 2 -> 1)
      2. swap(2,3) iff e = 1;  e -= [reg2 > reg3]   (e: 1 -> 0)
      3. swap(1,2) iff c = 1;  c -= [reg1 > reg2]   (the N = 2 sign step)
    Cost: 3 controlled swaps + 3 comparators = 81L + 3 SUM (native) for
    L = spec.nq qutrits per register; FT 225L P9 + 39-T-class diag(1,-1,1) +
    one rotation.

    Default wires: regs 0..3q-1, c = 3q, e = 3q+1, scratch = 3q+2 (k = 3q+3).
    ``regs`` (3 wire lists) / ``ancillas`` ((c, e, scratch)) / ``k`` place it
    in a larger register (all ancillas must be |0>).  ``prep=False`` omits the
    two ancilla preparations (input c, e already prepared)."""
    q = spec.nq
    if regs is None:
        regs = [list(range(r * q, (r + 1) * q)) for r in range(3)]
    regs = [list(w) for w in regs]
    if ancillas is None:
        ancillas = (3 * q, 3 * q + 1, 3 * q + 2)
    c, e, s = (int(x) for x in ancillas)
    if k is None:
        k = max(max(w) for w in regs + [[c, e, s]]) + 1
    kw = key_wires(spec, key)
    fm = [w == 0 for w in kw]
    r1, r2, r3 = ([reg[w] for w in kw] for reg in regs)
    C = Circuit(k)
    if prep:
        C.gate(MINUS_PREP, [c], label="|->")
        C.gate(qs.HADAMARD, [e], label="F")
        C.gate(PHASE_MINUS1, [e], label="diag(1,-1,1)")
    # 1. undo the last CAS(1,2): record e = 2
    _cswap_on_value(C, regs[0], regs[1], e, 2, k, mode)
    C.extend(register_comparator(r1, r2, fm, s, e, k, mode=mode, sign=-1))
    # 2. undo CAS(2,3): record e = 1
    _cswap_on_value(C, regs[1], regs[2], e, 1, k, mode)
    C.extend(register_comparator(r2, r3, fm, s, e, k, mode=mode, sign=-1))
    # 3. undo the first CAS(1,2): record c (the N = 2 sign step)
    _cswap_on_value(C, regs[0], regs[1], c, 1, k, mode)
    C.extend(register_comparator(r1, r2, fm, s, c, k, mode=mode, sign=-1))
    return Antisym3(C, spec, key, regs, c, e, s)


def antisym3_reference(orbitals: Sequence[int], n_sp: int) -> dict:
    """Sparse target {product index: amplitude} for sorted orbitals a < b < c:
    (1/sqrt6) sum_pi sgn(pi) |pi(a,b,c)> (index o1*n_sp^2 + o2*n_sp + o3)."""
    a = list(orbitals)
    if not (a[0] < a[1] < a[2]):
        raise ValueError("orbitals must be strictly increasing")
    out = {}
    for pm in itertools.permutations(range(3)):
        inv = sum(1 for x in range(3) for y in range(x + 1, 3) if pm[x] > pm[y])
        idx = (a[pm[0]] * n_sp + a[pm[1]]) * n_sp + a[pm[2]]
        out[idx] = (-1.0 if inv % 2 else 1.0) / math.sqrt(6.0)
    return out


def verify_antisym3(mode_list: Sequence[tuple], *, mode: str = "composite", key: str = "s",
                    triples=None, chunk: int = 512) -> dict:
    """Run sorted orbital triples (default: all C(3M, 3)) through
    :func:`antisymmetrizer3` with the sparse simulator and compare each output
    with :func:`antisym3_reference` exactly (no phase fit).  Returns max error,
    max norm^2 on dirty ancillas or unphysical codes, and the number checked."""
    from .stateprep import sim_sparse
    from . import hamiltonians as HM
    if key != "s":
        raise NotImplementedError("verification is for the codebase order key='s'")
    n = grid.n_trits_needed(mode_list)
    spec = RegSpec(n, 2)
    M = len(mode_list)
    n_sp = 3 * M
    q = spec.nq
    A3 = antisymmetrizer3(spec, key=key, mode=mode)
    lv = np.array([spec.levels(s // M, mode_list[s % M]) for s in range(n_sp)], dtype=np.int8)
    phys = {int(r): s for s, r in enumerate(grid.physical_indices(mode_list, n))}
    pw = 3 ** np.arange(q - 1, -1, -1)
    if triples is None:
        triples = list(itertools.combinations(range(n_sp), 3))
    triples = np.asarray(triples, dtype=np.int64).reshape(-1, 3)
    err = leak = 0.0
    for i0 in range(0, len(triples), chunk):
        tr = triples[i0:i0 + chunk]
        rows0 = np.zeros((len(tr), A3.k), dtype=np.int8)
        for r in range(3):
            rows0[:, A3.regs[r]] = lv[tr[:, r]]
        rows, amps, tags = sim_sparse(A3.circuit, rows0, np.ones(len(tr)), np.arange(len(tr)))
        dirty = np.any(rows[:, 3 * q:] != 0, axis=1)
        s_idx = [np.array([phys.get(int(x), -1) for x in rows[:, A3.regs[r]] @ pw]) for r in range(3)]
        bad = dirty | (s_idx[0] < 0) | (s_idx[1] < 0) | (s_idx[2] < 0)
        lk = np.zeros(len(tr))
        np.add.at(lk, tags[bad], np.abs(amps[bad]) ** 2)
        leak = max(leak, float(lk.max()))
        flat = (s_idx[0] * n_sp + s_idx[1]) * n_sp + s_idx[2]
        got = [dict() for _ in range(len(tr))]
        for f, a, t, b in zip(flat, amps, tags, bad):
            if not b:
                got[t][int(f)] = got[t].get(int(f), 0) + a
        for j, o in enumerate(tr):
            want = antisym3_reference(o, n_sp)
            keys = set(want) | set(got[j])
            err = max(err, max(abs(got[j].get(x, 0) - want.get(x, 0)) for x in keys))
    return {"max_err": err, "max_leak": leak, "n_triples": len(triples), "mode": mode,
            "qutrits": A3.k, "n_ops": len(A3.circuit.ops)}


__all__ += ["INSERT3_SIGNS", "Antisym3", "antisymmetrizer3", "antisym3_reference",
            "verify_antisym3"]


# ----------------------------------------------------------------------------
# C9d for general N: the insertion-sort network run backwards
# ----------------------------------------------------------------------------
def insertion_record_sizes(N: int) -> dict:
    """Record qutrits per insertion stage j = 2..N: ceil((j - 1) / 2) (each
    qutrit carries two units of the insertion depth r_j in {0..j-1})."""
    return {j: (j - 1 + 1) // 2 for j in range(2, N + 1)}


def insertion_record_vectors(j: int) -> list:
    """Signed amplitude vectors of the record qutrits t_1..t_m of stage j.
    The record state is (1/sqrt j) sum_{r=0}^{j-1} (-1)^r |enc(r)>, with the
    thermometer code t_k = clamp(r - 2(k-1), 0, 2).  t_1 is prepared from |0>
    with the first vector; t_k (k >= 2) is prepared iff t_{k-1} = 2, with the
    k-th vector (the conditional amplitudes; (-1)^{t_k} carries the sign)."""
    m = insertion_record_sizes(j)[j]
    out = []
    for kk in range(1, m + 1):
        rem = j - 2 * (kk - 1)                       # values left: 2, 3, ... (never 1)
        v = np.array([1.0, -1.0, math.sqrt(max(rem - 2, 0))]) / math.sqrt(rem)
        out.append(v)
    return out


def _record_gate(v: np.ndarray) -> list:
    """Single-qutrit gates (time order) mapping |0> -> v.  (1,-1,0)/sqrt2 is
    :data:`MINUS_PREP`; (1,-1,1)/sqrt3 is F then diag(1,-1,1) (exact
    Clifford+T up to the zeta9-class diag); otherwise one real rotation."""
    if abs(v[2]) < 1e-15:
        return [(MINUS_PREP, "|->")]
    if np.allclose(v, INSERT3_SIGNS):
        return [(qs.HADAMARD, "F"), (PHASE_MINUS1, "diag(1,-1,1)")]
    return [(_real_completion(v), "rec-prep")]


def record_prep(wires: Sequence[int], j: int, k: int | None = None, *,
                mode: str = "native") -> Circuit:
    """|0..0> -> (1/sqrt j) sum_r (-1)^r |enc(r)> on the stage-j record
    ``wires`` (t_1 first).  Controlled preparations are C_2(G) gates
    (:func:`qnu.arith_bcrs.controlled_u_native`, <= 3 SUM each; composite: one
    controlled op)."""
    vecs = insertion_record_vectors(j)
    wires = list(wires)
    if len(wires) != len(vecs):
        raise ValueError(f"stage {j} needs {len(vecs)} record qutrits")
    C = Circuit(k)
    for kk, (w, v) in enumerate(zip(wires, vecs)):
        gates = _record_gate(v)
        if kk == 0:
            for U, lab in gates:
                C.gate(U, [w], label=lab)
            continue
        G = np.eye(3, dtype=complex)
        for U, _ in gates:
            G = U @ G
        if mode == "composite":
            C.controlled(G, [wires[kk - 1]], [2], [w], label="C2(rec-prep)")
        else:
            C.extend(bc.controlled_u_native(G, wires[kk - 1], 2, w, k))
    return C


@dataclass
class AntisymN:
    """Circuit and wires of :func:`antisymmetrizer_n`.  ``record[j]``: the
    record qutrits of insertion stage j (t_1 first); ``scratch[j]``: the
    comparator carry used by stage j."""
    circuit: Circuit
    spec: RegSpec
    N: int
    key: str
    layout: str
    regs: list
    record: dict
    scratch: dict

    @property
    def k(self) -> int:
        return self.circuit.k

    @property
    def ancillas(self) -> list:
        a = {w for ws in self.record.values() for w in ws} | set(self.scratch.values())
        return sorted(a)


def antisym_n_ancillas(N: int, layout: str = "compact") -> int:
    """Ancilla count of :func:`antisymmetrizer_n`:
    compact ceil((N-1)/2) + 1; pipelined sum_j ceil((j-1)/2) + (N - 1)."""
    sz = insertion_record_sizes(N)
    if N < 2:
        return 0
    if layout == "compact":
        return max(sz.values()) + 1
    if layout == "pipelined":
        return sum(sz.values()) + (N - 1)
    raise ValueError("layout must be 'compact' or 'pipelined'")


def antisymmetrizer_n(spec: RegSpec, N: int, *, key: str = "s", mode: str = "native",
                      layout: str = "compact", regs=None, ancillas=None,
                      k: int | None = None) -> AntisymN:
    """General-N antisymmetrizer (C9d).

    |o_1>...|o_N> with o_1 < ... < o_N in key order  ->
        (1/sqrt N!) sum_pi sgn(pi) |o_pi(1) ... o_pi(N)>
    (the column of :func:`qnu.evolution.antisym_isometry_N` for ``key='s'``,
    and the image of the Fock state b+_{o_1}...b+_{o_N}|0> under
    :func:`qnu.nbody.first_quantized_isometry`), global phase included, all
    ancillas returned to |0>.

    Construction.  Insertion sort inserts element j into the sorted prefix
    1..j-1 with the compare-and-swap cells CAS(j-1,j), ..., CAS(1,2); its
    record is the insertion depth r_j in {0..j-1}, and (r_2, ..., r_N) is the
    Lehmer code of the permutation, sgn = (-1)^{sum r_j}.  Every permutation
    has exactly one record, so the record state is the PRODUCT over j of
    (1/sqrt j) sum_r (-1)^r |r> (Fisher-Yates; no seed or collision step as in
    Berry et al., arXiv:1711.10460).  The network is run backwards on the
    sorted input, stage j = N, N-1, ..., 2:
      * prepare the stage-j record (:func:`record_prep`) on ceil((j-1)/2)
        qutrits in the thermometer code t_k = clamp(r - 2(k-1), 0, 2);
      * for i = 1..j-1 (unit u = j - i, qutrit t = t_ceil(u/2), value
        v = 2 if u even else 1): swap(reg_i, reg_{i+1}) iff t = v, then
        t -= [reg_i > reg_{i+1}].  The moving element sits at position j - r;
        the swap fires exactly when it is at position i and the comparator
        returns 1 exactly then (all other prefix pairs are sorted), so each
        cell decrements r by one while walking the element to position j.
      * the stage-j record is then |0>; with ``layout='compact'`` it is reused
        by stage j-1.
    For N = 2 this is the sign step, for N = 3 it is :func:`antisymmetrizer3`
    (same gates, the two records share one qutrit).

    Cost: N(N-1)/2 cells of (controlled swap + comparator) = N(N-1)/2 (27L + 1)
    SUM, plus 3 SUM per controlled record preparation (sum_j
    (ceil((j-1)/2) - 1) of them; 1 at N = 4).  FT: 75L P9 per cell.

    Layouts: ``'compact'`` (default): ceil((N-1)/2) record qutrits + 1
    scratch, stages strictly sequential.  ``'pipelined'``: separate record and
    scratch per stage, all records prepared first, so stage j-1's cells can run
    as soon as stage j has moved past (the ASAP depth sees the overlap).
    Default wires: regs 0..Nq-1, then the ancillas (``ancillas`` overrides:
    a flat list, records for j = N..2 (t_1 first) then scratches)."""
    if N < 2:
        raise ValueError("N >= 2")
    q = spec.nq
    if regs is None:
        regs = [list(range(r * q, (r + 1) * q)) for r in range(N)]
    regs = [list(w) for w in regs]
    if len(regs) != N:
        raise ValueError("need N register wire lists")
    sz = insertion_record_sizes(N)
    na = antisym_n_ancillas(N, layout)
    if ancillas is None:
        base = max(max(w) for w in regs) + 1
        ancillas = list(range(base, base + na))
    ancillas = [int(a) for a in ancillas]
    if len(ancillas) != na:
        raise ValueError(f"need {na} ancillas")
    record, scratch = {}, {}
    if layout == "compact":
        mmax = na - 1
        for j in range(N, 1, -1):
            record[j] = ancillas[:sz[j]]
            scratch[j] = ancillas[mmax]
    else:
        pos = 0
        for j in range(N, 1, -1):
            record[j] = ancillas[pos:pos + sz[j]]
            pos += sz[j]
        for j in range(N, 1, -1):
            scratch[j] = ancillas[pos]
            pos += 1
    if k is None:
        k = max(max(max(w) for w in regs), max(ancillas)) + 1
    kw = key_wires(spec, key)
    fm = [w == 0 for w in kw]
    kregs = [[reg[w] for w in kw] for reg in regs]
    C = Circuit(k)
    if layout == "pipelined":
        for j in range(N, 1, -1):
            C.extend(record_prep(record[j], j, k, mode=mode))
    for j in range(N, 1, -1):
        if layout == "compact":
            C.extend(record_prep(record[j], j, k, mode=mode))
        for i in range(1, j):
            u = j - i
            t = record[j][(u + 1) // 2 - 1]
            v = 2 if u % 2 == 0 else 1
            _cswap_on_value(C, regs[i - 1], regs[i], t, v, k, mode)
            C.extend(register_comparator(kregs[i - 1], kregs[i], fm, scratch[j], t, k,
                                         mode=mode, sign=-1))
    return AntisymN(C, spec, N, key, layout, regs, record, scratch)


def antisym_n_reference(orbitals: Sequence[int], n_sp: int) -> dict:
    """Sparse target {product index: amplitude} for sorted orbitals
    o_1 < ... < o_N: (1/sqrt N!) sum_pi sgn(pi) |o_pi(1)...o_pi(N)>, index
    sum_t o_pi(t) n_sp^(N-1-t) (the row convention of
    :func:`qnu.nbody.first_quantized_isometry`)."""
    a = [int(x) for x in orbitals]
    N = len(a)
    if any(x >= y for x, y in zip(a, a[1:])):
        raise ValueError("orbitals must be strictly increasing")
    w = 1.0 / math.sqrt(math.factorial(N))
    out = {}
    for pm in itertools.permutations(range(N)):
        inv = sum(1 for x in range(N) for y in range(x + 1, N) if pm[x] > pm[y])
        idx = 0
        for t in pm:
            idx = idx * n_sp + a[t]
        out[idx] = -w if inv % 2 else w
    return out


def simulate_antisym_n(mode_list: Sequence[tuple], N: int, tuples, *, mode: str = "composite",
                       key: str = "s", layout: str = "compact", chunk: int = 1024,
                       circuit: AntisymN | None = None):
    """Run sorted orbital N-tuples (orbital s = alpha*M + m) through
    :func:`antisymmetrizer_n` with the sparse simulator.  Yields, per chunk,
    (tuples, flat product indices, amplitudes, tags, bad) where ``bad`` marks
    branches with a dirty ancilla or an unphysical register code."""
    from .stateprep import sim_sparse
    n = grid.n_trits_needed(mode_list)
    spec = RegSpec(n, 2)
    M = len(mode_list)
    n_sp = 3 * M
    q = spec.nq
    A = circuit or antisymmetrizer_n(spec, N, key=key, mode=mode, layout=layout)
    lv = np.array([spec.levels(s // M, mode_list[s % M]) for s in range(n_sp)], dtype=np.int8)
    phys = np.full(3 ** q, -1, dtype=np.int64)
    phys[np.asarray(grid.physical_indices(mode_list, n), dtype=np.int64)] = np.arange(n_sp)
    pw = 3 ** np.arange(q - 1, -1, -1)
    anc = A.ancillas
    tuples = np.asarray(tuples, dtype=np.int64).reshape(-1, N)
    for i0 in range(0, len(tuples), chunk):
        tr = tuples[i0:i0 + chunk]
        rows0 = np.zeros((len(tr), A.k), dtype=np.int8)
        for r in range(N):
            rows0[:, A.regs[r]] = lv[tr[:, r]]
        rows, amps, tags = sim_sparse(A.circuit, rows0, np.ones(len(tr)), np.arange(len(tr)))
        dirty = np.any(rows[:, anc] != 0, axis=1)
        s_idx = [phys[rows[:, A.regs[r]].astype(np.int64) @ pw] for r in range(N)]
        bad = dirty | np.any(np.array(s_idx) < 0, axis=0)
        flat = np.zeros(len(rows), dtype=np.int64)
        for r in range(N):
            flat = flat * n_sp + np.where(s_idx[r] < 0, 0, s_idx[r])
        yield tr, flat, amps, tags, bad


def verify_antisym_n(mode_list: Sequence[tuple], N: int, *, mode: str = "composite",
                     key: str = "s", layout: str = "compact", tuples=None,
                     chunk: int = 1024) -> dict:
    """Exact check (no phase fit) of :func:`antisymmetrizer_n` against
    :func:`antisym_n_reference` on sorted orbital N-tuples (default: all
    C(3M, N)).  Returns max error, max norm^2 with a dirty ancilla or an
    unphysical code, and the number checked."""
    if key != "s":
        raise NotImplementedError("verification is for the codebase order key='s'")
    n = grid.n_trits_needed(mode_list)
    spec = RegSpec(n, 2)
    n_sp = 3 * len(mode_list)
    A = antisymmetrizer_n(spec, N, key=key, mode=mode, layout=layout)
    if tuples is None:
        tuples = list(itertools.combinations(range(n_sp), N))
    tuples = np.asarray(tuples, dtype=np.int64).reshape(-1, N)
    err = leak = 0.0
    n_out = 0
    for tr, flat, amps, tags, bad in simulate_antisym_n(mode_list, N, tuples, chunk=chunk,
                                                         circuit=A):
        lk = np.zeros(len(tr))
        np.add.at(lk, tags[bad], np.abs(amps[bad]) ** 2)
        leak = max(leak, float(lk.max()))
        got = [dict() for _ in range(len(tr))]
        for f, a, t in zip(flat[~bad], amps[~bad], tags[~bad]):
            got[t][int(f)] = got[t].get(int(f), 0) + a
        for j, o in enumerate(tr):
            want = antisym_n_reference(o, n_sp)
            n_out += len(got[j])
            keys = set(want) | set(got[j])
            err = max(err, max(abs(got[j].get(x, 0) - want.get(x, 0)) for x in keys))
    return {"max_err": err, "max_leak": leak, "n_tuples": len(tuples), "N": N, "mode": mode,
            "layout": layout, "qutrits": A.k, "n_ops": len(A.circuit.ops),
            "mean_terms": n_out / max(len(tuples), 1)}


def antisym_n_sector_isometry(mode_list: Sequence[tuple], N: int, Z, *, mode: str = "composite",
                              layout: str = "compact", chunk: int = 1024):
    """Circuit image of a whole (N, Z) Fock sector of :func:`qnu.nbody.sector_basis`:
    returns (W, S, leak) with W the (3M)^N x dim sparse matrix whose column r is
    the circuit output on the sorted occupied orbitals S.occ[r] (clean-ancilla,
    physical branches), to compare with :func:`qnu.nbody.first_quantized_isometry`."""
    import scipy.sparse as sp
    from . import nbody as NB
    S = NB.sector_basis(mode_list, N, Z)
    n_sp = 3 * len(mode_list)
    rows_, cols_, vals_ = [], [], []
    leak = 0.0
    off = 0
    for tr, flat, amps, tags, bad in simulate_antisym_n(mode_list, N, S.occ.astype(np.int64),
                                                         mode=mode, layout=layout, chunk=chunk):
        lk = np.zeros(len(tr))
        np.add.at(lk, tags[bad], np.abs(amps[bad]) ** 2)
        leak = max(leak, float(lk.max()))
        rows_.append(flat[~bad]); cols_.append(tags[~bad] + off); vals_.append(amps[~bad])
        off += len(tr)
    W = sp.csr_matrix((np.concatenate(vals_), (np.concatenate(rows_), np.concatenate(cols_))),
                      shape=(n_sp ** N, S.dim))
    return W, S, leak


def antisym_n_formula(N: int, L: int) -> dict:
    """Closed-form counts of :func:`antisymmetrizer_n` (native SUM-type
    gates, FT P9 count of the cells); asserted against the built circuits in
    tests/test_antisym_n.py and analysis/c9d."""
    cells = N * (N - 1) // 2
    sz = insertion_record_sizes(N)
    n_cprep = sum(m - 1 for m in sz.values())
    return {"cells": cells, "controlled_preps": n_cprep,
            "sum": cells * (27 * L + 1) + 3 * n_cprep, "t_cells": 75 * L * cells,
            "ancillas_compact": antisym_n_ancillas(N, "compact"),
            "ancillas_pipelined": antisym_n_ancillas(N, "pipelined")}


__all__ += ["insertion_record_sizes", "insertion_record_vectors", "record_prep", "AntisymN",
            "antisym_n_ancillas", "antisymmetrizer_n", "antisym_n_reference",
            "simulate_antisym_n", "verify_antisym_n", "antisym_n_sector_isometry",
            "antisym_n_formula"]
