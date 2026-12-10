"""Bocharov-Cui-Roetteler-Svore (BCRS) ternary ripple adder, arXiv:1512.03824.

This module rebuilds the *unsigned* 1-ancilla ripple adder of BCRS (Sec. 3.1,
Figs. "the circuit Carry" and "Circuit for ripple-carry adder") as
:class:`qnu.qutrit_sim.Circuit` objects, in three gate levels, and wraps it for
the balanced-ternary registers of :mod:`qnu.arith` by a per-trit relabel.

Gate levels (``mode``)
----------------------
``'composite'``
    The BCRS building blocks as single permutation ops (S_{00,22}, C_0(S_{0,1})
    as 2-qutrit gates).  For classical basis-state propagation
    (:func:`qnu.arith.classical_apply`).
``'p9'``
    The exact Clifford + P9 constructions of BCRS Sec. 5 ("supermetaplectic
    basis", P9 = diag(zeta^-1, 1, zeta), zeta = e^{2 pi i/9}):

    * C_2(Z) = 3 P9 + 3 SUM + single-qutrit Cliffords (Fig. "A circuit for C_2(Z)");
      C_2(X) = (1 x H^dag) C_2(Z) (1 x H);
    * S_{01,10} = 5 C_2(X) + SWAP (Fig. "A circuit for S_{01,10}");
    * S_{00,22} = SUM^-1 (X^-1 x 1) S_{01,10} (X x 1) SUM;
    * C_0(S_{0,1}) = SUM_{2,1}^-1 (X x X) S_{00,22} (X^-1 x X^-1) SUM_{2,1}
      (BCRS print X and X^-1 the other way round; that version is wrong);
    * C_0(SUM) = five C'(X) + one SUM, C'(X) = (1 x X) C_0(X)^-1  (Sec. 5.1).

    Every two-qutrit gate is SUM, SUM^dag or SWAP, so these circuits can also be
    counted in the near-term metric.
``'native'``
    Low-SUM-count exact decompositions for the near-term metric (SUM/SUM^dag +
    arbitrary single-qutrit gates):

    * C_c(X): 3 SUM (the BCRS C_2(Z) circuit, = our multiplexed shift with one
      control);
    * C_c(U) for any single-qutrit U (used for C_0(S_{0,1})): 3 SUM, by
      diagonalising U = V D V^dag and synthesising the two-qutrit diagonal
      delta_{x,c} log D(t) on the lines t, t+x, t+2x
      (:func:`diagonal_2q`);
    * S_{00,22} = SUM_{a->b} . C_{b=0}(S_{0,2} on a) . SUM_{a->b}^dag: 5 SUM;
    * C_0(SUM): our multiplexed shift T_f with f(i, j) = j delta_{i,0}.

    Numerically (BFGS over all single-qutrit layers) C_2(X) and C_0(S_{0,1})
    cannot be done with 2 SUMs; see analysis/c1a/RESOURCES.md.

The Carry and the adder
-----------------------
:func:`bcrs_carry` acts on wires (c, a, b) holding (c_i, a_i, b_i), with c_i in
{0, 1}:  S_{00,22}(a, b); SUM(a -> b); SUM^dag(c -> b); C_{b=0}(S_{0,1} on c).
After it, wire c holds c_{i+1}.  BCRS end the Carry with SWAP(c, a) and
SWAP(a, b), which move c_{i+1} onto the b wire; these are pure relabelings, so
by default (``swaps=False``) they are elided and the carry stays on the
ancilla wire c_0 for the whole adder.  ``swaps=True`` emits them as drawn.

:func:`bcrs_ripple_adder` (unsigned, LSB first):
``|a>|b>|c0>|0>_z -> |a>|s>|c0>|s_n>_z`` with ``s = a + b + c0``.  With
``overflow=False`` it is the mod-3^n variant of BCRS Sec. 4.1 (no z wire).

Balanced registers (:func:`balanced_bcrs_adder`): a balanced digit d in
{-1, 0, 1} is stored as level d mod 3; X^{+1} on every trit maps it to level
d + 1, i.e. the n-trit register now holds the unsigned number
u = x + R_n, R_n = (3^n - 1)/2.  BCRS then returns (with carry-in c0)
``s = u1 + u2 + c0 = Z + 3^n - 1 + c0``, Z = z1 + z2, on the n+1 output
trits (b and the overflow trit z).  Default c0 = 0 (BCRS as published, no
extra gate): s = Z + 3^n - 1.  With c0 = 1 (X on the ancilla before, X^-1
after, plus one SUM(c0 -> b_0)): s = Z + 3^n, whose low n trits hold Z mod 3^n.
Converting s to the balanced (n+1)-trit encoding of Z needs a constant
addition mod 3^{n+1} and X^-1 on every output trit (``correct=True``; cost
reported separately).

Exact Clifford + P9 form of *our* adder
---------------------------------------
The single-qutrit phases of our native T_f gates (qnu.arith) are not exactly
Clifford+T (see qnu.resources).  :func:`shift2_cubic_p9` builds any
two-control shift of F_3-degree <= 3 from C'(X) gates instead (the half carry
costs 6 C'(X) = 18 P9), and :func:`ours_ripple_adder_exact_ft` applies it to
``ripple_adder(..., cell='half')``.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from . import qutrit_sim as qs
from .qutrit_sim import Circuit, SUM, SUM_DAG, SWAP, HADAMARD, X_PLUS, X_MINUS, X12
from . import arith as ar

__all__ = [
    "ZETA9", "P9", "T9", "Q_GATE", "S01", "S02", "perm_gate", "CX2", "C0_S01", "S0022",
    "S0110", "C0_SUM", "CPRIME_X", "c2z_p9", "cx_p9", "cprime_x_p9", "s0110_p9",
    "s0022_p9", "cs01_p9", "csum_p9", "swap_native", "diagonal_2q", "controlled_u_native",
    "cx_native", "cs01_native", "s0022_native", "csum_native", "bcrs_carry",
    "carry_function", "BCRSAdder", "bcrs_ripple_adder", "balanced_bcrs_adder",
    "unsigned_digits", "balanced_output_value", "half_carry_cprime_p9",
    "f3_poly2", "shift2_cubic_p9", "ours_ripple_adder_exact_ft",
]

ZETA9 = np.exp(2j * np.pi / 9)
OMEGA = np.exp(2j * np.pi / 3)
#: BCRS P9 = diag(zeta^-1, 1, zeta) (Sec. 5.2); equals X T9 X^dag
P9 = np.diag([ZETA9 ** -1, 1.0, ZETA9]).astype(complex)
#: Howard-Vala / Yeh-van de Wetering qutrit T = diag(1, zeta, zeta^8)
T9 = np.diag([1.0, ZETA9, ZETA9 ** 8]).astype(complex)
#: BCRS Q = diag(1, 1, omega) (Clifford)
Q_GATE = np.diag([1.0, 1.0, OMEGA]).astype(complex)
S01 = qs.level_swap(0, 1)
S02 = qs.level_swap(0, 2)


def perm_gate(fmap, m: int) -> np.ndarray:
    """Permutation matrix on m qutrits for the level map ``fmap(*levels) -> levels``
    (first listed qutrit most significant, as in :mod:`qnu.qutrit_sim`)."""
    d = 3 ** m
    P = np.zeros((d, d), dtype=complex)
    for lv in itertools.product(range(3), repeat=m):
        out = tuple(int(v) % 3 for v in fmap(*lv))
        i = j = 0
        for v in lv:
            i = 3 * i + v
        for v in out:
            j = 3 * j + v
        P[j, i] = 1.0
    return P


#: C_2(X): |i,j> -> |i, j + delta_{i,2}>   (BCRS Eq. (1), control first)
CX2 = perm_gate(lambda i, j: (i, j + (i == 2)), 2)
#: C_0(S_{0,1}): swap target levels 0,1 iff control = 0 (control first)
C0_S01 = perm_gate(lambda i, j: (i, {0: 1, 1: 0, 2: 2}[j] if i == 0 else j), 2)
#: two-way swap S_{00,22}
S0022 = perm_gate(lambda i, j: {(0, 0): (2, 2), (2, 2): (0, 0)}.get((i, j), (i, j)), 2)
#: two-way swap S_{01,10}
S0110 = perm_gate(lambda i, j: {(0, 1): (1, 0), (1, 0): (0, 1)}.get((i, j), (i, j)), 2)
#: C_0(SUM): |i,j,k> -> |i, j, k + j delta_{i,0}>
C0_SUM = perm_gate(lambda i, j, k: (i, j, k + j * (i == 0)), 3)
#: C'(X): |i,j> -> |i, j + i^2>
CPRIME_X = perm_gate(lambda i, j: (i, j + i * i), 2)


def _xpow(s: int) -> np.ndarray:
    return np.linalg.matrix_power(X_PLUS, int(s) % 3)


# ----------------------------------------------------------------------------
# exact Clifford + P9 constructions (BCRS Sec. 5)
# ----------------------------------------------------------------------------
def c2z_p9(ctrl: int, tgt: int, k: int | None = None) -> Circuit:
    """BCRS Fig. 'A circuit for C_2(Z)': |i,j> -> omega^{j delta_{i,2}} |i,j>.
    Q, S02 on the control; P9 on the target three times, separated by
    SUM(ctrl -> tgt) (the target walks t, t+i, t+2i, back to t); S02 on the
    control.  3 P9, 3 SUM."""
    C = Circuit(k)
    C.gate(Q_GATE, [ctrl], label="Q").gate(S02, [ctrl], label="S02")
    for _ in range(3):
        C.gate(P9, [tgt], label="P9")
        C.gate(SUM, [ctrl, tgt], label="SUM")
    C.gate(S02, [ctrl], label="S02")
    return C


def cx_p9(ctrl: int, tgt: int, k: int | None = None, *, value: int = 2,
          power: int = 1) -> Circuit:
    """C_value(X^power) = (1 x H^dag) C_2(Z^power) (1 x H) with the control shifted
    by X^{2-value}.  power = -1 is the inverse (3 P9^dag)."""
    if power not in (1, -1):
        raise ValueError("power must be +-1")
    sh = (2 - int(value)) % 3
    C = Circuit(k)
    if sh:
        C.gate(_xpow(sh), [ctrl], label=f"X^{sh}")
    C.gate(HADAMARD, [tgt], label="H")
    z = c2z_p9(ctrl, tgt, k)
    C.extend(z if power == 1 else z.inverse())
    C.gate(HADAMARD.conj().T, [tgt], label="H^dag")
    if sh:
        C.gate(_xpow(-sh), [ctrl], label=f"X^{-sh}")
    return C


def cprime_x_p9(ctrl: int, tgt: int, k: int | None = None, *, inverse: bool = False) -> Circuit:
    """C'(X): |i,j> -> |i, j + i^2> = (1 x X) C_0(X)^-1 (BCRS Sec. 5.1)."""
    C = Circuit(k)
    C.extend(cx_p9(ctrl, tgt, k, value=0, power=-1))
    C.gate(X_PLUS, [tgt], label="X")
    return C.inverse() if inverse else C


def s0110_p9(q0: int, q1: int, k: int | None = None) -> Circuit:
    """BCRS Fig. 'A circuit for S_{01,10}': C_2(X) alternating direction
    (q0 -> q1, q1 -> q0, ...) five times, then SWAP.  15 P9."""
    C = Circuit(k)
    for r in range(5):
        c, t = (q0, q1) if r % 2 == 0 else (q1, q0)
        C.extend(cx_p9(c, t, k))
    C.gate(SWAP, [q0, q1], label="SWAP")
    return C


def s0022_p9(a: int, b: int, k: int | None = None) -> Circuit:
    """S_{00,22} = SUM^-1 (X^-1 x 1) S_{01,10} (X x 1) SUM (BCRS Sec. 5.1),
    SUM = SUM(a -> b).  15 P9."""
    C = Circuit(k)
    C.gate(SUM, [a, b], label="SUM")
    C.gate(X_PLUS, [a], label="X")
    C.extend(s0110_p9(a, b, k))
    C.gate(X_MINUS, [a], label="X^-1")
    C.gate(SUM_DAG, [a, b], label="SUM^dag")
    return C


def cs01_p9(ctrl: int, tgt: int, k: int | None = None) -> Circuit:
    """C_0(S_{0,1}) from S_{00,22} (BCRS Sec. 5.1), SUM_{2,1} = SUM(tgt -> ctrl).  15 P9.

    BCRS print C_0(S_{0,1}) = SUM_{2,1}^-1 (X^-1 x X^-1) S_{00,22} (X x X) SUM_{2,1};
    as printed (matrix order) this is *not* C_0(S_{0,1}).  The identity holds
    with X and X^-1 exchanged:
    C_0(S_{0,1}) = SUM_{2,1}^-1 (X x X) S_{00,22} (X^-1 x X^-1) SUM_{2,1}
    (checked in tests/test_arith_bcrs.py)."""
    C = Circuit(k)
    C.gate(SUM, [tgt, ctrl], label="SUM")
    C.gate(X_MINUS, [ctrl], label="X^-1").gate(X_MINUS, [tgt], label="X^-1")
    C.extend(s0022_p9(ctrl, tgt, k))
    C.gate(X_PLUS, [ctrl], label="X").gate(X_PLUS, [tgt], label="X")
    C.gate(SUM_DAG, [tgt, ctrl], label="SUM^dag")
    return C


def csum_p9(c: int, j: int, t: int, k: int | None = None) -> Circuit:
    """C_0(SUM): |i,j,k> -> |i,j,k + j delta_{i,0}> (BCRS Sec. 5.1):
    C'(X)_{12}, C'(X)_{23}, C'(X)_{12}^-1, C'(X)_{13}^-1, C'(X)_{23}^-1, SUM_{23}.
    15 P9."""
    C = Circuit(k)
    C.extend(cprime_x_p9(c, j, k))
    C.extend(cprime_x_p9(j, t, k))
    C.extend(cprime_x_p9(c, j, k, inverse=True))
    C.extend(cprime_x_p9(c, t, k, inverse=True))
    C.extend(cprime_x_p9(j, t, k, inverse=True))
    C.gate(SUM, [j, t], label="SUM")
    return C


# ----------------------------------------------------------------------------
# near-term native decompositions (SUM / SUM^dag + single-qutrit)
# ----------------------------------------------------------------------------
def swap_native(a: int, b: int, k: int | None = None) -> Circuit:
    """SWAP = X12_a . SUM(a->b) . SUM^dag(b->a) . SUM(a->b): 3 SUM-type gates.
    (a, b) -> (a, a+b) -> (-b, a+b) -> (-b, a) -> (b, a)."""
    C = Circuit(k)
    C.gate(SUM, [a, b], label="SUM").gate(SUM_DAG, [b, a], label="SUM^dag")
    C.gate(SUM, [a, b], label="SUM").gate(X12, [a], label="X12")
    return C


def diagonal_2q(phi: np.ndarray, x: int, t: int, k: int | None = None,
                tol: float = 1e-12) -> Circuit:
    """Two-qutrit diagonal exp(i phi[x, t]) with SUM(x -> t) gates only.

    phi = alpha(x) + beta(t) + theta_1(t + x) + theta_2(t + 2x) (Fourier on
    Z_3^2).  Walk t -> t+x -> t+2x -> t: 3 SUMs if both lines are present,
    SUM . SUM^dag (2) if only one is, 0 if neither."""
    phi = np.asarray(phi, dtype=float).reshape(3, 3)
    ph = np.fft.fft2(phi) / 9.0
    w = np.exp(2j * np.pi / 3)
    y = np.arange(3)
    alpha = np.real(sum(ph[kk, 0] * w ** (kk * y) for kk in range(3)))
    beta = np.real(sum(ph[0, kk] * w ** (kk * y) for kk in (1, 2)))
    th = {}
    for l in (1, 2):
        v = np.zeros(3)
        for mult in (1, 2):
            v = v + np.real(ph[(mult * l) % 3, mult] * w ** (mult * y))
        if np.max(np.abs(v - v[0])) > tol:
            th[l] = v
    C = Circuit(k)
    C.gate(qs.phase(alpha), [x], label="Ph_x")
    C.gate(qs.phase(beta), [t], label="Ph_t")
    if set(th) == {1, 2}:
        C.gate(SUM, [x, t], label="SUM").gate(qs.phase(th[1]), [t], label="Ph1")
        C.gate(SUM, [x, t], label="SUM").gate(qs.phase(th[2]), [t], label="Ph2")
        C.gate(SUM, [x, t], label="SUM")
    elif th:
        (l, v), = th.items()
        g1, g2 = (SUM, SUM_DAG) if l == 1 else (SUM_DAG, SUM)
        C.gate(g1, [x, t], label="SUM").gate(qs.phase(v), [t], label=f"Ph{l}")
        C.gate(g2, [x, t], label="SUM")
    return C


def controlled_u_native(U: np.ndarray, ctrl: int, value: int, tgt: int,
                        k: int | None = None) -> Circuit:
    """C_value(U) for a single-qutrit unitary U: U = V diag(e^{i lam}) V^dag,
    then (1 x V) exp(i delta_{x,value} lam(t)) (1 x V^dag); <= 3 SUM."""
    U = np.asarray(U, dtype=complex)
    from scipy.linalg import schur
    Tm, V = schur(U, output="complex")  # U normal -> Tm diagonal, V unitary
    lam = np.diag(Tm)
    phi = np.zeros((3, 3))
    phi[int(value)] = np.angle(lam)
    C = Circuit(k)
    C.gate(V.conj().T, [tgt], label="V^dag")
    C.extend(diagonal_2q(phi, ctrl, tgt, k))
    C.gate(V, [tgt], label="V")
    return C


def cx_native(ctrl: int, tgt: int, k: int | None = None, *, value: int = 2,
              power: int = 1) -> Circuit:
    """C_value(X^power): 3 SUM (the BCRS C_2(Z) circuit is already native)."""
    return cx_p9(ctrl, tgt, k, value=value, power=power)


def cs01_native(ctrl: int, tgt: int, k: int | None = None, *, value: int = 0) -> Circuit:
    """C_value(S_{0,1}): 3 SUM via :func:`controlled_u_native`."""
    return controlled_u_native(S01, ctrl, value, tgt, k)


def s0022_native(a: int, b: int, k: int | None = None) -> Circuit:
    """S_{00,22} = SUM(a->b) . C_{b=0}(S_{0,2} on a) . SUM^dag(a->b): conjugating
    by (a, b) -> (a, b - a) maps {00, 22} to {00, 20}.  2 + 3 = 5 SUM."""
    C = Circuit(k)
    C.gate(SUM_DAG, [a, b], label="SUM^dag")
    C.extend(controlled_u_native(S02, b, 0, a, k))
    C.gate(SUM, [a, b], label="SUM")
    return C


def csum_native(c: int, j: int, t: int, k: int | None = None) -> Circuit:
    """C_0(SUM) as our multiplexed shift T_f, f(i, j) = j delta_{i,0}."""
    return ar.multiplexed_shift(lambda i, jj: jj * (i == 0), [c, j], t, k, label="C0SUM")


# ----------------------------------------------------------------------------
# Carry and the ripple adder
# ----------------------------------------------------------------------------
def carry_function(a: int, b: int, c: int) -> int:
    """Unsigned carry of a + b + c (a, b in {0,1,2}, c in {0,1})."""
    return int(a + b + c >= 3)


def bcrs_carry(wc: int, wa: int, wb: int, k: int | None = None, *, mode: str = "native",
               swaps: bool = False) -> Circuit:
    """BCRS Carry (Fig. 'the circuit Carry') on wires holding (c_i, a_i, b_i):
    S_{00,22}(a,b); SUM(a->b); SUM^dag(c->b); C_{b=0}(S_{0,1} on c)
    [; SWAP(c,a); SWAP(a,b) if swaps].
    Afterwards c_{i+1} is on wire wc (on wb if swaps)."""
    C = Circuit(k)
    if mode == "composite":
        C.gate(S0022, [wa, wb], label="S0022")
    elif mode == "p9":
        C.extend(s0022_p9(wa, wb, k))
    elif mode == "native":
        C.extend(s0022_native(wa, wb, k))
    else:
        raise ValueError("mode must be 'composite', 'p9' or 'native'")
    C.gate(SUM, [wa, wb], label="SUM")
    C.gate(SUM_DAG, [wc, wb], label="SUM^dag")
    if mode == "composite":
        C.gate(C0_S01, [wb, wc], label="C0S01")
    elif mode == "p9":
        C.extend(cs01_p9(wb, wc, k))
    else:
        C.extend(cs01_native(wb, wc, k))
    if swaps:
        if mode == "native":
            C.extend(swap_native(wc, wa, k)).extend(swap_native(wa, wb, k))
        else:
            C.gate(SWAP, [wc, wa], label="SWAP").gate(SWAP, [wa, wb], label="SWAP")
    return C


@dataclass
class BCRSAdder:
    """A BCRS ripple adder and its wire layout (LSB first).

    a: input wires (unchanged); b: sum wires; c0: the ancilla (carry-in);
    z: overflow wire (or None); out = b + [z] (the full result register)."""
    circuit: Circuit
    n: int
    a: list
    b: list
    c0: int
    z: int | None
    carry_in: int = 0
    anc: list = field(default_factory=list)

    @property
    def out(self) -> list:
        return self.b + ([self.z] if self.z is not None else [])

    @property
    def k(self) -> int:
        return self.circuit.k


def bcrs_ripple_adder(n: int, *, overflow: bool = True, mode: str = "native",
                      swaps: bool = False, carry_in: int = 0) -> BCRSAdder:
    """BCRS modified ripple-carry adder (Fig. 'Circuit for ripple-carry adder').

    Wires: a = 0..n-1, b = n..2n-1, c0 = 2n, z = 2n+1 (overflow=True only).
    |a>|b>|0>_{c0}|0>_z -> |a>|s mod 3^n>|0>|s_n>, s = a + b + carry_in
    (unsigned).  overflow=True: n Carry + n Carry^-1 + 2n SUM (+ SUMs for a
    carry-in); overflow=False (mod 3^n, BCRS Sec. 4.1): n-1 Carry + n-1
    Carry^-1 + 2n-1 SUM.  carry_in = 1 puts X / X^-1 around the circuit on c0
    (Clifford), so the ancilla still starts and ends in |0>."""
    n = int(n)
    if n < 1:
        raise ValueError("n >= 1")
    a = list(range(n))
    b = list(range(n, 2 * n))
    c0 = 2 * n
    z = 2 * n + 1 if overflow else None
    k = 2 * n + 1 + (1 if overflow else 0)
    C = Circuit(k)
    if carry_in:
        C.gate(X_PLUS, [c0], label="X(cin)")
    ncar = n if overflow else n - 1
    cw = [c0]              # cw[i]: wire holding c_i at the time cell i runs
    subs = []
    for i in range(ncar):
        sub = bcrs_carry(cw[i], a[i], b[i], k, mode=mode, swaps=swaps)
        C.extend(sub)
        subs.append(sub)
        cw.append(b[i] if swaps else cw[i])
    if overflow:
        C.gate(SUM, [cw[n], z], label="SUM")
    else:
        C.gate(SUM, [a[n - 1], b[n - 1]], label="SUM")
        if n - 1 > 0 or carry_in:
            C.gate(SUM, [cw[n - 1], b[n - 1]], label="SUM")
    for i in range(ncar - 1, -1, -1):
        C.extend(subs[i].inverse())
        C.gate(SUM, [a[i], b[i]], label="SUM")
        if i > 0 or carry_in:
            C.gate(SUM, [cw[i], b[i]], label="SUM")
    if carry_in:
        C.gate(X_MINUS, [c0], label="X^-1(cin)")
    return BCRSAdder(C, n, a, b, c0, z, int(bool(carry_in)), [c0])


def unsigned_digits(v: int, n: int) -> list:
    """Base-3 digits of 0 <= v < 3^n, LSB first."""
    return [(int(v) // 3 ** i) % 3 for i in range(n)]


def balanced_output_value(levels, *, n: int, carry_in: int = 0, overflow: bool = True) -> int:
    """Z decoded from the unsigned output digits of :func:`balanced_bcrs_adder`
    (without correction): s = sum levels_i 3^i, Z = s - (3^n - 1) - carry_in
    (overflow=True); for overflow=False, Z is that value wrapped into the
    balanced range of n trits."""
    s = sum(int(v) * 3 ** i for i, v in enumerate(levels))
    Zv = s - (3 ** n - 1) - int(carry_in)
    if not overflow:
        R = (3 ** n - 1) // 2
        Zv = (Zv + R) % 3 ** n - R
    return Zv


def balanced_bcrs_adder(n: int, *, overflow: bool = True, mode: str = "native",
                        swaps: bool = False, carry_in: int = 0,
                        correct: bool = False) -> BCRSAdder:
    """BCRS adder on balanced-ternary registers via the per-trit relabel.

    Input: z1 on ``a``, z2 on ``b`` (n trits each, level = digit mod 3),
    everything else |0>.  X^{+1} on every a and b trit makes them the unsigned
    offsets u_i = z_i + R_n; BCRS gives s = u1 + u2 + carry_in on ``out``
    (n+1 trits if overflow, else mod 3^n); X^{-1} restores z1 on ``a``.

    Output encoding (correct=False): unsigned s = Z + 3^n - 1 + carry_in
    (s = Z + 3^n - 1 for the default carry_in = 0; s = Z + 3^n, low n trits =
    Z mod 3^n, for carry_in = 1).
    correct=True appends a constant adder on ``out`` modulo 3^N, N = len(out),
    with constant K = R_N - (3^n - 1) - carry_in mod 3^N (K = R_n + 1 for
    overflow=True, carry_in = 0), built as a BCRS mod-3^N adder with a classical
    register of N extra ancillas (loaded and unloaded with X gates), then
    X^{-1} on every out trit: ``out`` then holds the balanced encoding of Z
    (wrapped into N trits).  The extra ancillas are returned to |0>.  A
    constant adder specialised to a classical addend would be cheaper; this
    generic one is an upper bound."""
    base = bcrs_ripple_adder(n, overflow=overflow, mode=mode, swaps=swaps, carry_in=carry_in)
    k0 = base.k
    out = base.out
    N = len(out)
    extra = list(range(k0, k0 + N)) if correct else []
    k = k0 + len(extra)
    C = Circuit(k)
    for w in base.a + base.b:
        C.gate(X_PLUS, [w], label="relabel X")
    C.extend(Circuit(k, list(base.circuit.ops)))
    for w in base.a:
        C.gate(X_MINUS, [w], label="relabel X^-1")
    if correct:
        # offset form of Z on N trits: Z + R_N = s - (3^n - 1) - cin + R_N
        const = ((3 ** N - 1) // 2 - (3 ** n - 1) - int(carry_in)) % 3 ** N
        digs = unsigned_digits(const, N)
        for w, d in zip(extra, digs):
            if d:
                C.gate(_xpow(d), [w], label=f"load X^{d}")
        cadd = bcrs_ripple_adder(N, overflow=False, mode=mode, swaps=swaps, carry_in=0)
        # remap cadd wires: a -> extra, b -> out, c0 -> base c0 (clean again here)
        wmap = {**{cadd.a[i]: extra[i] for i in range(N)},
                **{cadd.b[i]: out[i] for i in range(N)}, cadd.c0: base.c0}
        for op in cadd.circuit.ops:
            C.ops.append(qs.Op("gate", U=op.U, targets=tuple(wmap[q] for q in op.targets),
                               controls=tuple(wmap[q] for q in op.controls),
                               control_values=op.control_values, label=op.label))
        for w, d in zip(extra, digs):
            if d:
                C.gate(_xpow(-d), [w], label=f"unload X^{-d}")
        for w in out:
            C.gate(X_MINUS, [w], label="to balanced X^-1")
    return BCRSAdder(C, n, base.a, base.b, base.c0, base.z, base.carry_in,
                     [base.c0] + extra)


# ----------------------------------------------------------------------------
# an exact Clifford+P9 form of OUR fused half carry (for the FT comparison)
# ----------------------------------------------------------------------------
def _cprime_pow(u: int, v: int, k, power: int) -> Circuit:
    return cprime_x_p9(u, v, k, inverse=(power == -1))


def half_carry_cprime_p9(a: int, b: int, t: int, k: int | None = None) -> Circuit:
    """Our balanced half-carry shift T_c2 (|a,b,t> -> |a,b,t + c(a,b)>, see
    :func:`qnu.arith.half_carry`) exactly over Clifford + P9.

    As a polynomial over F_3 (levels), c(a, b) = -ab(a+b) = 2a^2 b + 2ab^2.
    Block(u, v, s, r): C'(X)^r(u->v), C'(X)^s(v->t), C'(X)^-r(u->v) adds
    s (v + r u^2)^2 = s (v^2 + 2r v u^2 + u^2) to t (u^4 = u^2 on F_3).
    Block(a, b, +1, +1) + Block(b, a, -1, -1) = 2a^2 b + 2ab^2: the quadratic
    junk cancels.  6 C'(X) = 18 P9, 18 SUM."""
    C = Circuit(k)
    for (u, v, s, r) in ((a, b, 1, 1), (b, a, -1, -1)):
        C.extend(_cprime_pow(u, v, k, r))
        C.extend(_cprime_pow(v, t, k, s))
        C.extend(_cprime_pow(u, v, k, -r))
    return C


def f3_poly2(f) -> dict:
    """Coefficients c[(i, j)] (i, j in 0..2) over F_3 with
    f(a, b) = sum c[(i,j)] a^i b^j mod 3 on all (a, b) in F_3^2."""
    # 1-variable interpolation: x^i basis on {0,1,2}; inverse of [[1,0,0],[1,1,1],[1,2,1]] mod 3
    Vinv = np.array([[1, 0, 0], [0, 2, 1], [2, 2, 2]])
    F = np.array([[int(f(a, b)) % 3 for b in range(3)] for a in range(3)])
    Cm = (Vinv @ F @ Vinv.T) % 3
    return {(i, j): int(Cm[i, j]) for i in range(3) for j in range(3) if Cm[i, j]}


def _square_shift(C: Circuit, ca: int, cb: int, a: int, b: int, t: int, k, power: int) -> None:
    """t += power * (ca a + cb b)^2 with one C'(X)^{+-1}; the linear form is
    prepared on wire a (or b) by SUM gates and undone (Clifford)."""
    ca, cb = ca % 3, cb % 3
    if ca == 0:
        C.extend(_cprime_pow(b, t, k, power))
        return
    # scale so that the coefficient of a is 1 (square is invariant under -1)
    if ca == 2:
        ca, cb = 1, (-cb) % 3
    if cb:
        C.gate(SUM if cb == 1 else SUM_DAG, [b, a], label="SUM")
    C.extend(_cprime_pow(a, t, k, power))
    if cb:
        C.gate(SUM_DAG if cb == 1 else SUM, [b, a], label="SUM")


def shift2_cubic_p9(f, a: int, b: int, t: int, k: int | None = None) -> Circuit:
    """Exact Clifford + P9 circuit for the two-control shift
    |a,b,t> -> |a,b,t + f(a,b)> when f has F_3-degree <= 3 (no a^2 b^2 term).

    Cubic part alpha a^2 b + beta a b^2 by the blocks of
    :func:`half_carry_cprime_p9` (3 C'(X) each; with both terms present the
    quadratic junk of the two blocks cancels); the remaining quadratic form is
    written as the fewest signed squares of linear forms (one C'(X)^{+-1}
    each); the linear part is SUM^{c} from the controls and the constant an
    X^{c}.  P9-count = 3 x (number of C'(X))."""
    c = f3_poly2(f)
    if c.get((2, 2), 0):
        raise ValueError("f has an a^2 b^2 term (degree 4)")
    alpha, beta = c.get((2, 1), 0), c.get((1, 2), 0)
    C = Circuit(k)
    quad = {"aa": c.get((2, 0), 0), "bb": c.get((0, 2), 0), "ab": c.get((1, 1), 0)}
    blocks = []
    if alpha and beta:
        s = 1
        blocks.append((a, b, s, (alpha * pow(2 * s, -1, 3)) % 3))   # 2 r s = alpha
        blocks.append((b, a, -s, (beta * pow(-2 * s, -1, 3)) % 3))  # junk cancels
    elif alpha:
        blocks.append((a, b, 1, (alpha * 2) % 3))
    elif beta:
        blocks.append((b, a, 1, (beta * 2) % 3))
    for (u, v, s, r) in blocks:
        r = 1 if r == 1 else -1
        C.extend(_cprime_pow(u, v, k, r))
        C.extend(_cprime_pow(v, t, k, s))
        C.extend(_cprime_pow(u, v, k, -r))
        quad["aa"] -= s
        quad["bb"] -= s
    q = (quad["aa"] % 3, quad["bb"] % 3, quad["ab"] % 3)
    # fewest signed squares sum_k p_k (x_k a + y_k b)^2 = q
    forms = [(1, 0), (0, 1), (1, 1), (1, 2)]
    best = None
    for nsq in range(0, 4):
        for combo in itertools.product(forms, repeat=nsq):
            for pw in itertools.product((1, 2), repeat=nsq):
                acc = [0, 0, 0]
                for (x, y), p in zip(combo, pw):
                    acc[0] += p * x * x
                    acc[1] += p * y * y
                    acc[2] += p * 2 * x * y
                if tuple(v % 3 for v in acc) == q:
                    best = list(zip(combo, pw))
                    break
            if best is not None:
                break
        if best is not None:
            break
    for (x, y), p in best:
        _square_shift(C, x, y, a, b, t, k, 1 if p == 1 else -1)
    la, lb, c0 = c.get((1, 0), 0), c.get((0, 1), 0), c.get((0, 0), 0)
    for w, cc in ((a, la), (b, lb)):
        if cc:
            C.gate(SUM if cc == 1 else SUM_DAG, [w, t], label="SUM")
    if c0:
        C.gate(_xpow(c0), [t], label=f"X^{c0}")
    return C


def ours_ripple_adder_exact_ft(n: int, n_a: int | None = None):
    """Our :func:`qnu.arith.ripple_adder` with ``cell='half'`` (all shifts have
    two controls) and every T_f replaced by :func:`shift2_cubic_p9`: an exact
    Clifford + P9 version of our balanced adder.  Same wires and semantics as
    ``ar.ripple_adder(n, n_a, cell='half')``."""
    orig = ar.multiplexed_shift

    def repl(f, controls, target, k=None, *, native=True, label="T_f"):
        if len(controls) != 2:
            raise ValueError("exact FT form implemented for two-control shifts only")
        return shift2_cubic_p9(f, controls[0], controls[1], target, k)

    ar.multiplexed_shift = repl
    try:
        return ar.ripple_adder(n, n_a, cell="half")
    finally:
        ar.multiplexed_shift = orig
