"""Q2c-NT: the near-term (CNOT-count) native qubit step of the full treatment.

The near-term qutrit step (analysis/nta, the l3cd (A) headline) is counted in SUM gates:
a N + b C(N, 2) per order-2 step, with an NT beam-searched W and pairwise pair layers.
This module builds the same step natively on qubits (field encoding of qubit_w2) and
counts CNOT gates.  Single-qubit gates are free in this metric on both sides.

Choices, each made on the CNOT count:
  * W: qubit_w2.build_W with every tree level scored by ``cost`` below (Mottonen
    multiplexor, 2^k CNOT, against the indicator form).
  * Multi-controlled gates in W (the controlled H of Y, the X of F): exact, with
    k - 2 relative-phase ANDs (3 CNOT, undone by their inverse, 3 CNOT) and one exact
    Toffoli (6 CNOT): 6 (k - 1) CNOT for k >= 2 controls, 1 for k = 1 (CH is CNOT
    between Ry(+-pi/4)).
  * Flags a_r = [m_r = 0]: an AND ladder of k - 1 relative-phase Toffolis (3 CNOT
    each) over the k = n - 1 m bits, every scratch kept alive until flags^dag undoes
    the ladder.  Between the two, the m bits and scratch are untouched and a_r is only
    a control of diagonal gates, so the relative phases cancel.  This needs k - 2
    scratch qubits per register.  Per register per point: 6 (k - 1) CNOT
    (2 for k = 1).
  * Pair layers, pairwise: the phase -ang a_i a_j phi_g(s_i, s_j) has Walsh terms on
    {a_i, a_j} x {0, s_i s_j}.  The four terms with s_i s_j share one parity chain on
    s_j (6 CNOT); the a_i a_j term of group 1 is a ZZ rotation (2 CNOT).  So 8 + 6 + 6
    = 20 CNOT per pair per point.
  * Pair layers, count: the counters of qubit_step (relative-phase ANDs, 3 CNOT, undone
    by their inverse here, 3 CNOT, no measurement), and the quadratic phase on the
    counters, which has Walsh terms of weight <= 2.
  * T^dag: Z and ZZ terms (qubit_w2.T_gates).  Kinetic diagonal: the cheaper of the
    Walsh ladders and the Gray-code form (2^k - 2 CNOT).

The simulated gate lists are those of qubit_step / qubit_w2 (AND as an exact Toffoli);
the relative-phase forms change only the count, by the commutation argument above.
"""
from __future__ import annotations

import math

import numpy as np

import qubit_step as QS
import qubit_w2 as QW2

TOL = 1e-10


def _mc(k: int) -> int:
    """CNOTs of an exact k-controlled X / H / Z with clean scratch."""
    if k <= 0:
        return 0
    if k == 1:
        return 1
    return 6 * (k - 1)


def cost(gates) -> int:
    """Near-term CNOT count of a qubit_step gate list."""
    c = 0
    for g in gates:
        k = g[0]
        if k == "cx":
            c += 1
        elif k in ("and", "unand"):
            c += 3
        elif k in ("mch", "mcx"):
            c += _mc(len(g[1]))
        elif k == "mcz0":
            c += _mc(len(g[1]) - 1)
        elif k == "pzz":
            kk = len(g[1])
            c += 2 + (6 * (kk - 1) if kk > 1 else 0)
        elif k in ("ry", "rz", "x", "u"):
            pass
        else:
            raise ValueError(k)
    return c


def flags_cost(n: int) -> int:
    """flags + flags^dag per register per point (k = n - 1 m bits)."""
    k = n - 1
    return 2 if k == 1 else 6 * (k - 1)


def build_W(tw) -> dict:
    return QW2.build_W(tw, score=cost)


# ----------------------------------------------------------------------------
# diagonals
# ----------------------------------------------------------------------------
def fwht(v):
    v = np.array(v, float)
    h = 1
    while h < len(v):
        v = v.reshape(-1, 2, h)
        v = np.stack([v[:, 0] + v[:, 1], v[:, 0] - v[:, 1]], axis=1).reshape(-1)
        h *= 2
    return v


def diag_ladder(qubits, ph):
    """exp(i ph[x]) by one CNOT ladder + Rz per nonzero Walsh term (no free entries)."""
    n = len(qubits)
    w = fwht(ph) / len(ph)
    gates = []
    wr = np.remainder(w + np.pi, 2 * np.pi) - np.pi
    for S in np.nonzero(np.abs(wr) >= TOL)[0]:
        S = int(S)
        if S == 0:
            continue
        bits = [qubits[i] for i in range(n) if (S >> i) & 1]
        lad = [("cx", bits[i], bits[i + 1]) for i in range(len(bits) - 1)]
        gates += lad + [("rz", bits[-1], -2.0 * w[S])] + lad[::-1]
    return gates


def diag_gray(qubits, ph):
    """exp(i ph[x]) up to a global phase: uniformly controlled Rz on the last qubit
    (Mottonen, Gray code) plus the diagonal on the rest.  2^k - 2 CNOT."""
    ph = np.asarray(ph, float)
    k = len(qubits)
    if k == 1:
        return [("rz", qubits[0], float(ph[1] - ph[0]))]
    h = len(ph) // 2
    th = ph[h:] - ph[:h]
    g, _ = QW2.mux_free(list(qubits[:-1]), qubits[-1], list(th), [], 0)
    g = [("rz",) + x[1:] if x[0] == "ry" else x for x in g]
    return g + diag_gray(qubits[:-1], (ph[h:] + ph[:h]) / 2)


def diag_best(qubits, ph, free=()):
    lad, ph2 = QS.diag_gates(qubits, ph, free)
    gr = diag_gray(qubits, ph2)
    return lad if cost(lad) <= cost(gr) else gr


# ----------------------------------------------------------------------------
# pair layers
# ----------------------------------------------------------------------------
def _pair_table(g, ang):
    ph = np.zeros(16)
    for x in range(16):
        ai, aj, si, sj = (x >> 0) & 1, (x >> 1) & 1, (x >> 2) & 1, (x >> 3) & 1
        ph[x] = -ang * QS.PHI[g][si, sj] * ai * aj
    return ph


CHAIN = (0b1100, 0b1101, 0b1111, 0b1110)        # parities held by s_j along the chain


def pair_gates(ai, aj, si, sj, ph):
    """exp(i ph[x]) on (a_i, a_j, s_i, s_j) (x = a_i + 2 a_j + 4 s_i + 8 s_j)."""
    w = fwht(ph) / 16
    qs_ = [ai, aj, si, sj]
    G = []
    if any(abs(w[S]) > TOL for S in CHAIN):
        seq = [("cx", si, sj), None, ("cx", ai, sj), None, ("cx", aj, sj), None,
               ("cx", ai, sj), None, ("cx", aj, sj), ("cx", si, sj)]
        it = iter(CHAIN)
        for x in seq:
            if x is None:
                S = next(it)
                if abs(w[S]) > TOL:
                    G.append(("rz", sj, -2.0 * w[S]))
            else:
                G.append(x)
    for S in range(1, 16):
        if S in CHAIN or abs(w[S]) < TOL:
            continue
        bits = [qs_[i] for i in range(4) if (S >> i) & 1]
        lad = [("cx", bits[i], bits[i + 1]) for i in range(len(bits) - 1)]
        G += lad + [("rz", bits[-1], -2.0 * w[S])] + lad[::-1]
    return G


def pair_pairwise(L, g, ang):
    ph = _pair_table(g, ang)
    G = []
    for i in range(L.N):
        for j in range(i + 1, L.N):
            G += pair_gates(L.flag[i], L.flag[j], L.mom[i][0], L.mom[j][0], ph)
    return G


def pair_count(L, g, ang):
    w = L.w
    x = np.arange(2 ** (2 * w))
    n0, n1 = (x % (2 ** w)).astype(float), (x >> w).astype(float)
    ph = -ang * (QS.PHI[g][0, 0] * n0 * (n0 - 1) / 2 + QS.PHI[g][1, 1] * n1 * (n1 - 1) / 2
                 + QS.PHI[g][0, 1] * n0 * n1)
    C = QS._counts(L)
    return C + diag_ladder(L.n0 + L.n1, ph) + QS.inverse(C)


def count_layers_cost(n, N, ang) -> int:
    """CNOT of the three count pair layers of one point (D1, D2, D3) for N registers."""
    w = max(1, N.bit_length())
    L = QS.Layout(n, N, w, count=True)
    return sum(cost(pair_count(L, g, ang)) for g in range(3))


def point_gates(tw, Wq, L, ang, pairs="pairwise"):
    """qubit_w2.point_gates with the near-term pair layers."""
    layer = pair_pairwise if pairs == "pairwise" else pair_count
    out = []
    for name, G in QW2.point_gates(tw, Wq, L, ang, "pairwise"):
        if name in ("D1", "D2", "D3"):
            G = layer(L, int(name[1]) - 1, ang)
        out.append((name, G))
    return out


def point_cost(tw, Wq, L, ang, pairs="pairwise") -> dict:
    """CNOT per piece of one point (flags by flags_cost)."""
    n = Wq["enc"]["n"]
    c = {}
    for name, G in point_gates(tw, Wq, L, ang, pairs):
        if name in ("flags", "flags^dag"):
            c[name] = L.N * flags_cost(n) // 2
        else:
            c[name] = cost(G)
    return c


def width(n, N, w=0, count=False) -> int:
    """Qubits: momentum + flag + kept-alive scratch per register, 2 flavor qubits per
    register, one W scratch block (n - 2), counters."""
    q = N * (n + 1 + max(n - 3, 0) + 2) + max(n - 2, 0)
    if count:
        q += 2 * w + 2 + max(w - 1, 0)
    return q
