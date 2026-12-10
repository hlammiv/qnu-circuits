"""Tests for qnu.arith (notes tasks C1a.0-C1a.4, C1c).

Everything is an exact basis-permutation check.  Dense unitaries are formed
only up to 7 qutrits (3^7 = 2187 <= MAX_DENSE_DIM).  Larger adders are checked
basis state by basis state: exhaustively through the permutation-level
(``native=False``) circuit, and by statevector simulation of the native
circuit on a random sample of inputs.
"""
import itertools
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qnu import arith as ar, grid, qutrit_sim as qs  # noqa: E402


def dense(C, k):
    return qs.circuit_unitary(C, k)


def assert_perm(U):
    """U is a 0/1 permutation matrix (no phases)."""
    A = np.abs(U)
    assert np.allclose(A.sum(0), 1) and np.allclose(A.sum(1), 1)
    assert np.allclose(U[A > 0.5], 1.0)
    assert np.allclose(A[A < 0.5], 0.0)


def perm_matrix(fmap, k):
    """Permutation matrix of the basis map levels -> fmap(levels) on k qutrits."""
    dim = 3 ** k
    P = np.zeros((dim, dim))
    for i in range(dim):
        lv = grid.index_to_levels(i, k)
        P[grid.levels_to_index(fmap(lv)), i] = 1
    return P


def wrap(v, n):
    R = (3 ** n - 1) // 2
    return (v + R) % 3 ** n - R


# ----------------------------------------------------------------------------- carries
def test_bt_carry_truth_table():
    # half adder: +1 only on (+1,+1), -1 only on (-1,-1)
    for x, y in itertools.product(range(3), repeat=2):
        expect = {(1, 1): 1, (2, 2): -1}.get((x, y), 0)
        assert ar.bt_carry(x, y) == expect
    # full adder: digit identity a + b + c = s + 3 carry with s, carry balanced
    for x in itertools.product(range(3), repeat=3):
        t = sum(ar.bal(v) for v in x)
        c = ar.bt_carry(*x)
        s = t - 3 * c
        assert c in (-1, 0, 1) and s in (-1, 0, 1)
        assert ar.bal(sum(x) % 3) == s  # sum digit = SUMs of the levels


# ----------------------------------------------------------------------------- C1a.0
def test_one_trit_add_is_sum():
    U = dense(ar.one_trit_add(), 2)
    assert np.allclose(U, qs.SUM)
    for x, y in itertools.product(range(3), repeat=2):
        out = (x + y) % 3
        assert ar.bal(out) == wrap(ar.bal(x) + ar.bal(y), 1)


# ----------------------------------------------------------------------------- C1c
@pytest.mark.parametrize("power", [1, -1])
@pytest.mark.parametrize("vals", list(itertools.product(range(3), repeat=2)))
def test_ccx_native(power, vals):
    """27x27: native CC-X^{+-1} = the target permutation; 9 SUM-type gates, no ancilla."""
    C = ar.cc_x(power, [0, 1], vals, 2, 3)
    U = dense(C, 3)
    P = perm_matrix(lambda lv: [lv[0], lv[1], (lv[2] + power * (tuple(lv[:2]) == vals)) % 3], 3)
    assert np.allclose(U, P)
    gc = ar.gate_counts(C)
    assert gc["native"] and gc["n2"] == 9
    assert all(op.U.shape == (9, 9) and (np.allclose(op.U, qs.SUM) or np.allclose(op.U, qs.SUM_DAG))
               for op in C.ops if len(op.targets) == 2)


def test_ccx_wire_order_and_composite():
    """Controls/target on arbitrary wires of a larger register; the composite
    (native=False) version is the value-controlled X itself."""
    Cn = ar.cc_x(1, [3, 0], [2, 1], 2, 4)
    Cl = ar.cc_x(1, [3, 0], [2, 1], 2, 4, native=False)
    assert len(Cl.ops) == 1 and Cl.ops[0].controls == (3, 0)
    assert np.allclose(dense(Cn, 4), dense(Cl, 4))


@pytest.mark.parametrize("m", [1, 2, 3])
def test_multiplexed_shift_random_f(m):
    """Generic T_f for random f: Z_3^m -> Z_3 (m controls): native == logical."""
    rng = np.random.default_rng(m)
    table = rng.integers(0, 3, size=(3,) * m)
    f = lambda *x: int(table[x])  # noqa: E731
    k = m + 1
    Cn = ar.multiplexed_shift(f, list(range(m)), m, k)
    Cl = ar.multiplexed_shift(f, list(range(m)), m, k, native=False)
    U = dense(Cn, k)
    assert_perm(U)
    assert np.allclose(U, dense(Cl, k))
    assert ar.gate_counts(Cn)["native"]


def test_shift_supports_and_walks():
    """Line supports and walk lengths quoted in the module docstring."""
    assert len(ar.shift_support(lambda a, b: int((a, b) == (1, 1)), 2)) == 9
    assert len(ar.shift_support(ar.bt_carry, 2)) == 6
    assert len(ar.shift_support(ar.bt_carry, 3)) == 8
    assert len(ar.shift_walk(ar.shift_support(ar.bt_carry, 2), 2)) - 1 == 7
    assert len(ar.shift_walk(ar.shift_support(ar.bt_carry, 3), 3)) - 1 == 13
    for m in (1, 2, 3):  # Gray-cycle fallback: one +-1 step per move, closed, all points
        cyc = ar._gray_cycle(m)
        assert cyc[0] == cyc[-1] == (0,) * m and len(set(cyc)) == 3 ** m
        for p, q in zip(cyc, cyc[1:]):
            diff = [(qj - pj) % 3 for pj, qj in zip(p, q)]
            assert sorted(diff)[-1] in (1, 2) and diff.count(0) == m - 1


# ----------------------------------------------------------------------------- C1a.1
@pytest.mark.parametrize("native,fused", [(True, True), (True, False), (False, True), (False, False)])
def test_half_carry(native, fused):
    """|a,b,t> -> |a,b,t+c(a,b)>; fused native costs 7, the two CC-X cost 18."""
    C = ar.half_carry(0, 1, 2, 3, native=native, fused=fused)
    P = perm_matrix(lambda lv: [lv[0], lv[1], (lv[2] + ar.bt_carry(lv[0], lv[1])) % 3], 3)
    assert np.allclose(dense(C, 3), P)
    if native:
        assert ar.gate_counts(C)["n2"] == (7 if fused else 18)
    # explicit truth table on t = 0
    for x, y in itertools.product(range(3), repeat=2):
        out = ar.classical_apply(ar.half_carry(0, 1, 2, 3, native=False), np.array([[x, y, 0]]))[0]
        assert ar.bal(out[2]) == {(1, 1): 1, (2, 2): -1}.get((x, y), 0)


# ----------------------------------------------------------------------------- C1a.2
@pytest.mark.parametrize("native,fused", [(True, True), (True, False), (False, False)])
def test_adder_2trit(native, fused):
    """81x81 permutation |a>|b> -> |a>|a+b mod 9>, wires [a0,a1,b0,b1], no ancilla."""
    C = ar.adder_2trit(native=native, fused=fused)

    def fmap(lv):
        x, y = grid.decode_levels(lv[:2]), grid.decode_levels(lv[2:])
        return lv[:2] + grid.encode_levels(wrap(x + y, 2), 2)

    U = dense(C, 4)
    assert_perm(U)
    assert np.allclose(U, perm_matrix(fmap, 4))
    if native:
        assert ar.gate_counts(C)["n2"] == (9 if fused else 20)


# ----------------------------------------------------------------------------- C1a.3
@pytest.mark.parametrize("cell", ["fused", "half"])
@pytest.mark.parametrize("native", [True, False])
def test_full_adder_cell(cell, native):
    """(a, b, c_in, 0) -> (a, s, c_in, c_out) with a+b+c_in = s + 3 c_out."""
    C = ar.full_adder_cell(native=native, cell=cell)
    U = dense(C, 4)
    assert_perm(U)
    for x, y, c in itertools.product(range(3), repeat=3):
        col = U[:, grid.levels_to_index([x, y, c, 0])]
        out = grid.index_to_levels(int(np.argmax(np.abs(col))), 4)
        assert out[0] == x and out[2] == c
        assert ar.bal(x) + ar.bal(y) + ar.bal(c) == ar.bal(out[1]) + 3 * ar.bal(out[3])
    if native:
        assert ar.gate_counts(C)["n2"] == (15 if cell == "fused" else 16)


# ----------------------------------------------------------------------------- C1a.4
def adder_inputs(A):
    """All |z1>|z2>|0> inputs, levels from grid.encode_levels."""
    R1, R2 = grid.bt_range(A.n_a), grid.bt_range(A.n)
    rows, vals = [], []
    for x in range(-R1, R1 + 1):
        for y in range(-R2, R2 + 1):
            rows.append(grid.encode_levels(x, A.n_a) + grid.encode_levels(y, A.n) + [0] * len(A.anc))
            vals.append((x, y))
    return np.array(rows), vals


def check_adder_outputs(A, rows, vals, out, sub=False):
    for r_out, (x, y) in zip(out, vals):
        assert list(r_out[A.a]) == grid.encode_levels(x, A.n_a)
        expect = wrap(y - x if sub else y + x, A.n)
        assert list(r_out[A.b]) == grid.encode_levels(expect, A.n)
        assert not np.any(r_out[A.anc])


CASES = [(1, 1), (2, 1), (2, 2), (3, 2), (3, 3)]


@pytest.mark.parametrize("cell", ["fused", "half"])
@pytest.mark.parametrize("n,n_a", CASES)
def test_ripple_adder_dense(n, n_a, cell):
    """n <= 3 (<= 7 qutrits): the native unitary equals the logical one, is a
    permutation, adds in balanced ternary mod 3^n and returns the ancillas to 0."""
    A = ar.ripple_adder(n, n_a, cell=cell)
    L = ar.ripple_adder(n, n_a, cell=cell, native=False)
    assert A.k <= 7 and len(A.anc) == max(n - 2, 0)
    U = dense(A.circuit, A.k)
    assert_perm(U)
    assert np.allclose(U, dense(L.circuit, A.k))
    rows, vals = adder_inputs(A)
    out_idx = np.argmax(np.abs(U[:, [grid.levels_to_index(r) for r in rows]]), axis=0)
    out = np.array([grid.index_to_levels(int(i), A.k) for i in out_idx])
    check_adder_outputs(A, rows, vals, out)


@pytest.mark.parametrize("cell", ["fused", "half"])
@pytest.mark.parametrize("n,n_a", [(4, 4), (4, 3), (5, 5)])
def test_ripple_adder_classical_exhaustive(n, n_a, cell):
    """n = 4, 5: all |z1>|z2>|0> inputs through the permutation-level circuit."""
    L = ar.ripple_adder(n, n_a, cell=cell, native=False)
    assert ar.is_permutation_circuit(L.circuit)
    rows, vals = adder_inputs(L)
    check_adder_outputs(L, rows, vals, ar.classical_apply(L.circuit, rows))


def test_ripple_adder_native_n4_sampled():
    """n = 4 native (10 qutrits, no dense unitary): statevector runs of 40
    random inputs give exactly the expected basis state."""
    A = ar.ripple_adder(4)
    rows, vals = adder_inputs(A)
    pick = np.random.default_rng(4).choice(len(rows), size=40, replace=False)
    psi = ar.apply_to_basis_batch(A.circuit, A.k, rows[pick])
    for j, i in enumerate(pick):
        x, y = vals[i]
        expect = grid.encode_levels(x, 4) + grid.encode_levels(wrap(x + y, 4), 4) + [0, 0]
        e = np.zeros(3 ** A.k)
        e[grid.levels_to_index(expect)] = 1
        assert np.allclose(psi[j], e, atol=1e-10)


def test_ripple_adder_physics_sizing():
    """zmax = 3 grids: z1 on 2 trits, Z on 3 trits (z2 padded with |0>); exact,
    no wrap, for every pair of components in [-4, 4] (so all |z| <= 3)."""
    A = ar.ripple_adder(3, n_a=2)
    rows = []
    for x in range(-4, 5):
        for y in range(-4, 5):
            rows.append(grid.encode_levels(x, 2) + grid.encode_levels(y, 2) + [0] + [0])
    out = ar.apply_to_basis_batch(A.circuit, A.k, np.array(rows))
    for r, o in zip(rows, out):
        x, y = grid.decode_levels(r[:2]), grid.decode_levels(r[2:4])
        expect = r[:2] + grid.encode_levels(x + y, 3) + [0]
        assert abs(o[grid.levels_to_index(expect)]) == pytest.approx(1.0)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_adder_with_negation_is_subtraction(n):
    """X12^{(x)n} on z1, adder, X12^{(x)n} on z1 maps |z1>|z2> -> |z1>|z2 - z1>."""
    A = ar.ripple_adder(n)
    C = qs.Circuit(A.k)
    C.extend(ar.negation(A.a, A.k)).extend(A.circuit).extend(ar.negation(A.a, A.k))
    U = dense(C, A.k)
    assert_perm(U)
    rows, vals = adder_inputs(A)
    out_idx = np.argmax(np.abs(U[:, [grid.levels_to_index(r) for r in rows]]), axis=0)
    out = np.array([grid.index_to_levels(int(i), A.k) for i in out_idx])
    check_adder_outputs(A, rows, vals, out, sub=True)


def test_negation_matches_grid():
    for n in (1, 2, 3):
        U = dense(ar.negation(range(n), n), n)
        for v in range(-grid.bt_range(n), grid.bt_range(n) + 1):
            col = U[:, grid.levels_to_index(grid.encode_levels(v, n))]
            assert col[grid.levels_to_index(grid.encode_levels(-v, n))] == 1


# ----------------------------------------------------------------------------- counts
@pytest.mark.parametrize("cell", ["fused", "half"])
def test_gate_count_formula(cell):
    for n in range(1, 8):
        A = ar.ripple_adder(n, cell=cell)
        gc = ar.gate_counts(A.circuit)
        f = ar.adder_count_formula(n, cell=cell)
        assert gc["native"] and gc["n_multi"] == 0
        assert gc["n2"] == f["n2"] and len(A.anc) == f["ancillas"]
        gl = ar.gate_counts(ar.ripple_adder(n, cell=cell, native=False).circuit)
        assert not gl["native"] or n == 1
