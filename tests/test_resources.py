"""Tests for qnu.resources: near-term and fault-tolerant counters, the
single-qutrit Clifford+T classifier (checked against brute-force enumeration
of Clifford+T words), and the Z/9 phase-polynomial feasibility test."""
import itertools
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qnu import arith as ar, arith_bcrs as B, qutrit_sim as qs, resources as R  # noqa: E402

Z9 = np.exp(2j * np.pi / 9)
W3 = np.exp(2j * np.pi / 3)


# ----------------------------------------------------------------------------- classifier
@pytest.mark.parametrize("U,kind,t", [
    (R.T9, "T", 1),
    (B.P9, "T", 1),
    (R.T9.conj(), "T", 1),
    (R.T9 @ R.T9, "T", 1),                       # T^2 = Z T^dag
    (np.diag([1, W3, W3 ** 2]), "clifford", 0),  # Z
    (np.diag([1, 1, W3]), "clifford", 0),        # S (mod phase)
    (np.diag([1, Z9, Z9]), "zeta9", None),        # our carry lines
    (np.diag([1, 1, Z9]), "zeta9", None),
    (np.diag([1, 1, -1]), "zeta9", None),         # metaplectic R (needs an ancilla)
    (np.diag([1, np.exp(2j * np.pi / 27), 1]), "approx", None),
    (np.diag([1, np.exp(0.123j), np.exp(1.0j)]), "approx", None),
])
def test_classify_diag_known(U, kind, t):
    r = R.classify_diag(U)
    assert r["kind"] == kind and r["t_count"] == t
    assert R.classify_diag(np.exp(0.7j) * np.asarray(U))["kind"] == kind  # global phase


def test_clifford_group_and_membership():
    assert len(R.clifford_group_1q()) == 216
    for U in (qs.HADAMARD, qs.X12, qs.X_PLUS, B.S02, B.Q_GATE, qs.HADAMARD.conj().T):
        assert R.is_clifford_1q(U)
    assert not R.is_clifford_1q(B.P9) and not R.is_clifford_1q(R.T9)
    assert R.classify_1q(qs.HADAMARD)["kind"] == "clifford"
    assert R.classify_1q(qs.HADAMARD @ R.T9)["kind"] == "other"


def test_classifier_matches_brute_force_words():
    """All 81 diagonals diag(1, zeta^x, zeta^y): the classifier's T-count (0, 1)
    equals the minimal T-count found by enumerating Clifford+T words, and the
    'zeta9' class is absent from all words of T-count <= 2 (consistent with the
    det / root-of-unity argument in the module docstring)."""
    W = R.clifford_t_words(2)
    assert [len(w) for w in W] == [216, 1728, 10368]  # 216 * 8 * 6^(k-1)
    keys = [set(w) for w in W]
    for x, y in itertools.product(range(9), repeat=2):
        D = np.diag([1, Z9 ** x, Z9 ** y])
        kk = R._key(D)
        found = next((t for t in range(3) if kk in keys[t]), None)
        r = R.classify_diag(D)
        if r["kind"] == "zeta9":
            assert found is None, (x, y)
        else:
            assert found == r["t_count"], (x, y)


# ----------------------------------------------------------------------------- near-term counter
def test_nearterm_counts_swap_and_peephole():
    C = qs.Circuit(3)
    C.gate(qs.SUM, [0, 1]).gate(qs.HADAMARD, [2]).gate(qs.SUM, [0, 1])  # -> SUM^dag
    C.gate(qs.SUM, [1, 2]).gate(qs.SUM_DAG, [1, 2])                     # -> cancels
    C.gate(qs.SWAP, [0, 2])
    c = R.nearterm_counts(C)
    assert c["n_sum"] == 4 and c["n_swap"] == 1 and c["n2"] == 7 and c["native"]
    P = R.peephole_sums(C)
    assert R.nearterm_counts(P)["n_sum"] == 1
    assert np.allclose(qs.circuit_unitary(P, 3), qs.circuit_unitary(C, 3))
    # a gate on a shared wire blocks the merge
    D = qs.Circuit(2).gate(qs.SUM, [0, 1]).gate(qs.HADAMARD, [1]).gate(qs.SUM, [0, 1])
    assert R.nearterm_counts(D, peephole=True)["n_sum"] == 2
    # non-native gates are flagged
    E = qs.Circuit(3).controlled(qs.X_PLUS, [0], [2], [1]).gate(B.CX2, [0, 1])
    E.controlled(qs.X_PLUS, [0, 1], [2, 2], [2])
    e = R.nearterm_counts(E)
    assert e["n2_other"] == 2 and e["n_multi"] == 1 and not e["native"]


def test_peephole_random_circuits_exact():
    rng = np.random.default_rng(2)
    for _ in range(20):
        C = qs.Circuit(3)
        for _ in range(25):
            r = rng.integers(4)
            pair = list(rng.choice(3, size=2, replace=False))
            if r == 0:
                C.gate(qs.SUM, pair)
            elif r == 1:
                C.gate(qs.SUM_DAG, pair)
            elif r == 2:
                C.gate(qs.SUM, [0, 1])
            else:
                C.gate(qs.random_unitary(3, rng), [int(rng.integers(3))])
        assert np.allclose(qs.circuit_unitary(R.peephole_sums(C), 3), qs.circuit_unitary(C, 3))


# ----------------------------------------------------------------------------- FT counter
def test_ft_counts_depth():
    C = qs.Circuit(2).gate(R.T9, [0]).gate(R.T9, [1])
    assert R.ft_counts(C) == {"t_count": 2, "t_depth": 1, "n_zeta9": 0, "n_approx": 0,
                              "n_other": 0, "exact": True}
    C.gate(qs.SUM, [0, 1]).gate(B.P9, [1])
    assert R.ft_counts(C)["t_depth"] == 2
    C.gate(B.CX2, [0, 1])
    assert R.ft_counts(C)["n_other"] == 1 and not R.ft_counts(C)["exact"]


def test_our_gates_ft_classification():
    """As built: CC-X lines are 2 pi/27 angles (approx), carry lines are
    zeta_9-valued but not T-type, the one-control C(X) shift is 3 T."""
    f = R.ft_counts(ar.cc_x(1, [0, 1], [2, 2], 2, 3))
    assert f["n_approx"] == 9 and f["t_count"] == 0
    assert R.ft_counts(ar.half_carry(0, 1, 2, 3))["n_zeta9"] == 6
    assert R.ft_counts(ar.multiplexed_shift(ar.bt_carry, [0, 1, 2], 3, 4))["n_zeta9"] == 8
    f = R.ft_counts(ar.multiplexed_shift(lambda a: int(a == 2), [0], 1, 2))
    assert f["exact"] and f["t_count"] == 3
    rows = R.line_report(ar.bt_carry, 2)
    assert len(rows) == 6 and all(r["kind"] == "zeta9" for r in rows)
    assert all(np.allclose(np.abs(r["theta_over_2pi"][1:]), 1 / 9) for r in rows)
    assert all(r["kind"] == "approx" for r in R.line_report(lambda a, b: int((a, b) == (1, 1)), 2))
    f = R.ft_counts(ar.ripple_adder(3, 2).circuit)
    assert f["n_zeta9"] == 20 and f["n_approx"] == 0 and f["t_count"] == 0


# ----------------------------------------------------------------------------- lift feasibility
def test_z9_solvable_basic():
    assert R.z9_solvable([[3, 0], [0, 1]], [6, 5])
    assert not R.z9_solvable([[3, 0], [0, 1]], [1, 5])
    assert not R.z9_solvable([[1], [1]], [1, 2])


@pytest.mark.parametrize("name,f,m,expect", [
    ("C2(X)", lambda a: int(a == 2), 1, (True, True, True)),
    ("Horner", lambda a, b: a * b, 2, (True, True, True)),
    ("CC-X", lambda a, b: int((a, b) == (2, 2)), 2, (False, False, False)),
    ("half carry", ar.bt_carry, 2, (False, True, True)),
    ("full carry", ar.bt_carry, 3, (False, True, True)),
])
def test_phase_lift_feasibility(name, f, m, expect):
    """Can any lift of the T_f diagonal be written with (T-type, any zeta_9,
    zeta_9 on target lines only) single-qutrit phases on linear forms?"""
    got = tuple(R.shift_phase_polynomial_exists(f, m, fam)
                for fam in ("T", "zeta9", "zeta9-target"))
    assert got == expect, name
