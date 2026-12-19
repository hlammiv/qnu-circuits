"""L3e3: leading-order (dt^3) BCH error of one (B) pairwise Strang step, as nested
commutators of elementary register terms, reduced to <= 4 registers.

One Strang step with factor list X_0 = K (kinetic, all registers), X_1..X_L = the pair terms
in the step's order (qnu.pairwise.step_sequence, order 2) is

    S(dt) = exp(dt sum_j X_j + dt^3 E + O(dt^5)),
    E = sum_j (1/12) [B_j, [B_j, X_j]] - (1/24) [X_j, [X_j, B_j]],   B_j = sum_{l > j} X_l,

with X = -i h (tests/test_bch.py checks the formula numerically).  K = sum_r K_r splits into
one-register terms.  Every nested commutator [a, [b, c]] of elementary terms (K_r: register r;
P_ij: registers i, j) vanishes unless supp(b) meets supp(c) and supp(a) meets their union, so
it acts on at most 4 registers.

On the antisymmetric space P_A O P_A = P_A (pi O pi^-1) P_A for every register permutation pi,
so each commutator can be relabelled onto canonical registers 0..b-1 (b = min(N, 4)) and then
reduced to its orbit under S_b.  The result, :func:`e3_classes`, is {class: coefficient}; the
Fock-space kernel is then W_k = (1 / C(N, b)) sum_class coef * Q_b^dag [a, [b, c]] Q_b applied
as a b-body operator (kernel.py, sq4.py).
"""
from __future__ import annotations

import itertools
import math
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import pairwise as PW  # noqa: E402

CYCLE = "layers-cyclic"


def body(N: int) -> int:
    return min(N, 4)


def supp(t) -> frozenset:
    return frozenset(t[1:])


def elementary(factor, N):
    """Elementary terms of one Strang factor: 'K' -> [('K', r)], (i, j) -> [('P', i, j)]."""
    if factor == "K":
        return [("K", r) for r in range(N)]
    i, j = factor
    return [("P", min(i, j), max(i, j))]


def e3_triples(N: int, order) -> dict:
    """{(a, b, c): coef} with E = sum coef [a, [b, c]] over elementary terms (connected only)."""
    factors = ["K"] + [tuple(p) for p in order]
    out = defaultdict(float)

    def add(a, b, c, w):
        if not (supp(b) & supp(c)):
            return
        if not (supp(a) & (supp(b) | supp(c))):
            return
        if b == c:
            return
        out[(a, b, c)] += w

    for j, fx in enumerate(factors):
        later = [e for f in factors[j + 1:] for e in elementary(f, N)]
        if not later:
            continue
        xs = elementary(fx, N)
        for x in xs:                                    # (1/12)[B, [B, x]]
            for b2 in later:
                for b1 in later:
                    add(b1, b2, x, 1.0 / 12)
        for b in later:                                 # -(1/24)[X, [X, b]]
            for x1 in xs:
                for x2 in xs:
                    add(x1, x2, b, -1.0 / 24)
    return dict(out)


def _relabel(t, m):
    if t[0] == "K":
        return ("K", m[t[1]])
    i, j = m[t[1]], m[t[2]]
    return ("P", min(i, j), max(i, j))


def canonical(triple, nb: int):
    """Canonical representative of the S_nb orbit of a triple after mapping its support
    (sorted) onto registers 0..|supp|-1.  Uses P_ij = P_ji (exchange symmetric h2)."""
    s = sorted(set().union(*(supp(t) for t in triple)))
    assert len(s) <= nb
    m0 = {r: k for k, r in enumerate(s)}
    t0 = tuple(_relabel(t, m0) for t in triple)
    best = None
    for p in itertools.permutations(range(nb)):
        c = tuple(_relabel(t, p) for t in t0)
        if best is None or c < best:
            best = c
    return best


def e3_classes(N: int, order, tol: float = 1e-15) -> dict:
    """{canonical triple: coef} for one step (pair order `order`)."""
    nb = body(N)
    out = defaultdict(float)
    for t, w in e3_triples(N, order).items():
        out[canonical(t, nb)] += w
    return {k: v for k, v in out.items() if abs(v) > tol}


def step_classes(N: int, cycle=CYCLE) -> list:
    """[{class: coef}] for every step of the cycle."""
    return [e3_classes(N, o) for o in PW.pair_order_cycle(N, cycle)]


def all_classes(Ns=range(2, 11), cycle=CYCLE) -> list:
    """Sorted union of the classes needed for every N in Ns (per body count)."""
    s = set()
    for N in Ns:
        for d in step_classes(N, cycle):
            s.update(d)
    return sorted(s)


if __name__ == "__main__":
    for N in range(2, 11):
        sc = step_classes(N)
        print(N, "steps", len(sc), "classes/step", [len(d) for d in sc],
              "triples step0", len(e3_triples(N, PW.pair_order_cycle(N, CYCLE)[0])),
              "1/C(N,b)", 1 / math.comb(N, body(N)))
    for nb in (2, 3, 4):
        print("body", nb, "union classes", len(all_classes([N for N in range(2, 11) if body(N) == nb])))
