"""Tests for qnu.arith_bcrs: the BCRS (arXiv:1512.03824) ripple adder, its gate
constructions, the balanced relabel wrapper, and the exact Clifford+P9 form of
our adder.

Dense unitaries only up to 7 qutrits (MAX_DENSE_DIM); larger circuits are
checked basis state by basis state (classical propagation of the
permutation-level 'composite' circuit, or statevector simulation of batches of
basis states).
"""
import itertools
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qnu import arith as ar, arith_bcrs as B, grid, qutrit_sim as qs, resources as R  # noqa: E402

cu = qs.circuit_unitary


def bdig(v, n):
    return B.unsigned_digits(v, n)


def uval(levels):
    return sum(int(v) * 3 ** i for i, v in enumerate(levels))


def assert_perm(U):
    A = np.abs(U)
    assert np.allclose(A.sum(0), 1) and np.allclose(A.sum(1), 1)
    assert np.allclose(U[A > 0.5], 1.0)


def n2(C, **kw):
    return R.nearterm_counts(C, **kw)["n2"]


# ----------------------------------------------------------------------------- gates
def test_p9_is_conjugated_T():
    assert np.allclose(B.P9, qs.X_PLUS @ B.T9 @ qs.X_PLUS.conj().T)


def test_c2z_p9_exact():
    U = cu(B.c2z_p9(0, 1, 2), 2)
    w = np.exp(2j * np.pi / 3)
    assert np.allclose(U, np.diag([w ** (j * (i == 2)) for i in range(3) for j in range(3)]))


@pytest.mark.parametrize("value", [0, 1, 2])
@pytest.mark.parametrize("power", [1, -1])
def test_cx_p9_exact_and_counts(value, power):
    C = B.cx_p9(0, 1, 2, value=value, power=power)
    W = B.perm_gate(lambda i, j: (i, j + power * (i == value)), 2)
    assert np.allclose(cu(C, 2), W)
    assert n2(C) == 3 and R.ft_counts(C)["t_count"] == 3 and R.ft_counts(C)["exact"]
    # reversed wire order inside a larger register
    C2 = B.cx_p9(2, 0, 3, value=value, power=power)
    C2l = qs.Circuit(3).controlled(np.linalg.matrix_power(qs.X_PLUS, power % 3), [2], [value], [0])
    assert np.allclose(cu(C2, 3), cu(C2l, 3))


@pytest.mark.parametrize("name,builder,target,k,t", [
    ("C'(X)", lambda: B.cprime_x_p9(0, 1, 2), B.CPRIME_X, 2, 3),
    ("S01,10", lambda: B.s0110_p9(0, 1, 2), B.S0110, 2, 15),
    ("S00,22", lambda: B.s0022_p9(0, 1, 2), B.S0022, 2, 15),
    ("C0(S01)", lambda: B.cs01_p9(0, 1, 2), B.C0_S01, 2, 15),
    ("C0(SUM)", lambda: B.csum_p9(0, 1, 2, 3), B.C0_SUM, 3, 15),
])
def test_bcrs_p9_constructions(name, builder, target, k, t):
    """BCRS Sec. 5 constructions over Clifford + P9: exact (no phase) and P9-count."""
    C = builder()
    assert np.allclose(cu(C, k), target), name
    f = R.ft_counts(C)
    assert f["exact"] and f["t_count"] == t


def test_bcrs_printed_c0s01_identity_has_x_inverted():
    """BCRS print C_0(S01) = SUM21^-1 (X^-1 x X^-1) S0022 (X x X) SUM21.  As a
    matrix product that is not C_0(S01); with X <-> X^-1 it is."""
    S21 = qs.SWAP @ qs.SUM @ qs.SWAP  # SUM with control = qutrit 2
    Xk = np.kron(qs.X_PLUS, qs.X_PLUS)
    printed = S21.conj().T @ Xk.conj().T @ B.S0022 @ Xk @ S21
    fixed = S21.conj().T @ Xk @ B.S0022 @ Xk.conj().T @ S21
    assert not np.allclose(printed, B.C0_S01)
    assert np.allclose(fixed, B.C0_S01)


@pytest.mark.parametrize("name,builder,target,k,cnt", [
    ("SWAP", lambda: B.swap_native(0, 1, 2), qs.SWAP, 2, 3),
    ("C0(S01)", lambda: B.cs01_native(0, 1, 2), B.C0_S01, 2, 3),
    ("S00,22", lambda: B.s0022_native(0, 1, 2), B.S0022, 2, 5),
    ("C0(SUM)", lambda: B.csum_native(0, 1, 2, 3), B.C0_SUM, 3, 7),
    ("C2(X)", lambda: B.cx_native(0, 1, 2), B.CX2, 2, 3),
])
def test_native_decompositions(name, builder, target, k, cnt):
    """Near-term decompositions: exact matrices, SUM-type entanglers only."""
    C = builder()
    assert np.allclose(cu(C, k), target), name
    c = R.nearterm_counts(C)
    assert c["native"] and c["n_swap"] == 0 and c["n2"] == cnt


def test_controlled_u_and_diagonal_2q_random():
    rng = np.random.default_rng(5)
    for trial in range(6):
        U = qs.random_unitary(3, rng)
        v = trial % 3
        C = B.controlled_u_native(U, 0, v, 1, 2)
        W = qs.Circuit(2).controlled(U, [0], [v], [1])
        assert np.allclose(cu(C, 2), cu(W, 2))
        assert n2(C) <= 3
        phi = rng.normal(size=(3, 3))
        D = B.diagonal_2q(phi, 1, 0, 2)  # control x = wire 1, target t = wire 0
        expect = np.diag([np.exp(1j * phi[x, t]) for t in range(3) for x in range(3)])
        assert np.allclose(cu(D, 2), expect)
        assert n2(D) == 3


# ----------------------------------------------------------------------------- Carry
@pytest.mark.parametrize("mode", ["composite", "p9", "native"])
@pytest.mark.parametrize("swaps", [False, True])
def test_carry_truth_table(mode, swaps):
    """c_{i+1} = [a + b + c >= 3] for c in {0, 1}; lands on wire c (or b with
    the BCRS SWAPs).  The whole 27x27 matrix is a permutation."""
    C = B.bcrs_carry(0, 1, 2, 3, mode=mode, swaps=swaps)
    U = cu(C, 3)
    assert_perm(U)
    perm = np.argmax(np.abs(U), axis=0)
    for c, a, b in itertools.product(range(2), range(3), range(3)):
        out = grid.index_to_levels(int(perm[grid.levels_to_index([c, a, b])]), 3)
        assert out[2 if swaps else 0] == B.carry_function(a, b, c)
    if mode != "composite":
        Cc = B.bcrs_carry(0, 1, 2, 3, mode="composite", swaps=swaps)
        assert np.allclose(U, cu(Cc, 3))


def test_carry_counts():
    assert n2(B.bcrs_carry(0, 1, 2, 3)) == 10
    assert n2(B.bcrs_carry(0, 1, 2, 3), peephole=True) == 9
    assert n2(B.bcrs_carry(0, 1, 2, 3, swaps=True), peephole=True) == 15
    f = R.ft_counts(B.bcrs_carry(0, 1, 2, 3, mode="p9"))
    assert f["exact"] and f["t_count"] == 30 and f["t_depth"] == 30


# ----------------------------------------------------------------------------- unsigned adder
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("overflow", [True, False])
def test_unsigned_adder_classical(n, overflow):
    """Composite circuit, all inputs: s = a + b + c_in (mod 3^n if no overflow),
    a unchanged, ancilla back to 0.  n = 5 is 3^10 inputs."""
    for cin in (0, 1):
        for swaps in ((False, True) if n <= 3 else (False,)):
            A = B.bcrs_ripple_adder(n, overflow=overflow, mode="composite", carry_in=cin,
                                    swaps=swaps)
            xs, ys = np.meshgrid(np.arange(3 ** n), np.arange(3 ** n), indexing="ij")
            xs, ys = xs.ravel(), ys.ravel()
            L = np.zeros((xs.size, A.k), dtype=np.int64)
            for i in range(n):
                L[:, A.a[i]] = (xs // 3 ** i) % 3
                L[:, A.b[i]] = (ys // 3 ** i) % 3
            out = ar.classical_apply(A.circuit, L)
            s = sum(out[:, w] * 3 ** i for i, w in enumerate(A.out))
            expect = xs + ys + cin if overflow else (xs + ys + cin) % 3 ** n
            assert np.array_equal(s, expect)
            assert np.array_equal(out[:, A.a], L[:, A.a])
            assert np.all(out[:, A.c0] == 0)


@pytest.mark.parametrize("mode", ["native", "p9"])
@pytest.mark.parametrize("n,overflow", [(1, True), (1, False), (2, True), (2, False), (3, False)])
def test_unsigned_adder_dense(mode, n, overflow):
    """Native / Clifford+P9 adders (<= 7 qutrits): dense unitary = composite."""
    A = B.bcrs_ripple_adder(n, overflow=overflow, mode=mode)
    Ac = B.bcrs_ripple_adder(n, overflow=overflow, mode="composite")
    U = cu(A.circuit, A.k)
    assert_perm(U)
    assert np.allclose(U, cu(Ac.circuit, Ac.k))


# ----------------------------------------------------------------------------- balanced wrapper
def _balanced_inputs(A, n, vals1, vals2):
    rows = []
    for z1, z2 in itertools.product(vals1, vals2):
        L = np.zeros(A.k, dtype=np.int64)
        L[A.a] = grid.encode_levels(z1, n)
        L[A.b] = grid.encode_levels(z2, n)
        rows.append(L)
    return np.array(rows)


def _check_balanced(A, n, L, out, *, overflow, cin, correct):
    R_ = (3 ** n - 1) // 2
    for L0, L1 in zip(L, out):
        z1 = grid.decode_levels(L0[A.a])
        z2 = grid.decode_levels(L0[A.b])
        Z = z1 + z2
        assert np.array_equal(L1[A.a], L0[A.a])  # z1 restored
        assert np.all(L1[A.anc] == 0)  # ancillas clean
        if correct:
            N = len(A.out)
            RN = (3 ** N - 1) // 2
            assert grid.decode_levels(L1[A.out]) == (Z + RN) % 3 ** N - RN
        else:
            s = uval(L1[A.out])
            if overflow:
                assert s == Z + 3 ** n - 1 + cin
            else:
                assert s == (Z + 3 ** n - 1 + cin) % 3 ** n
            assert B.balanced_output_value(L1[A.out], n=n, carry_in=cin,
                                           overflow=overflow) == (Z if overflow else
                                                                  (Z + R_) % 3 ** n - R_)


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("overflow", [True, False])
@pytest.mark.parametrize("cin", [0, 1])
def test_balanced_native_exact(n, overflow, cin):
    """Native circuit, every balanced input pair: exact basis permutation
    (statevector on basis states), Z + shift encoding, ancilla back to 0."""
    A = B.balanced_bcrs_adder(n, overflow=overflow, mode="native", carry_in=cin)
    R_ = (3 ** n - 1) // 2
    vals = range(-R_, R_ + 1)
    L = _balanced_inputs(A, n, vals, vals)
    psi = ar.apply_to_basis_batch(A.circuit, A.k, L)
    assert np.allclose(np.abs(psi).max(axis=1), 1.0)
    idx = np.argmax(np.abs(psi), axis=1)
    assert np.allclose(psi[np.arange(len(idx)), idx], 1.0)
    out = np.array([grid.index_to_levels(int(i), A.k) for i in idx])
    _check_balanced(A, n, L, out, overflow=overflow, cin=cin, correct=False)
    if A.k <= 7:
        assert_perm(cu(A.circuit, A.k))


@pytest.mark.parametrize("n", [4, 5])
def test_balanced_composite_large(n):
    A = B.balanced_bcrs_adder(n, mode="composite")
    R_ = (3 ** n - 1) // 2
    L = _balanced_inputs(A, n, range(-R_, R_ + 1), range(-R_, R_ + 1))
    out = ar.classical_apply(A.circuit, L)
    _check_balanced(A, n, L, out, overflow=True, cin=0, correct=False)


@pytest.mark.parametrize("mode", ["native", "p9"])
def test_physics_case(mode):
    """zmax = 3: z1, z2 in [-4, 4] on 2 trits; the BCRS overflow trit is the 3rd
    trit of Z (|Z| <= 8).  Output s = Z + 8 (unsigned, 3 trits); 6 qutrits,
    1 ancilla, as ripple_adder(3, n_a=2)."""
    A = B.balanced_bcrs_adder(2, mode=mode)
    assert A.k == 6 and len(A.anc) == 1 and len(A.out) == 3
    U = cu(A.circuit, A.k)
    assert_perm(U)
    perm = np.argmax(np.abs(U), axis=0)
    for z1, z2 in itertools.product(range(-4, 5), repeat=2):
        lv = [0] * 6
        for w, v in zip(A.a, grid.encode_levels(z1, 2)):
            lv[w] = v
        for w, v in zip(A.b, grid.encode_levels(z2, 2)):
            lv[w] = v
        o = grid.index_to_levels(int(perm[grid.levels_to_index(lv)]), 6)
        assert uval([o[w] for w in A.out]) == z1 + z2 + 8
        assert o[A.c0] == 0 and [o[w] for w in A.a] == grid.encode_levels(z1, 2)


@pytest.mark.parametrize("mode", ["composite", "native"])
def test_physics_case_corrected(mode):
    """correct=True: out holds the balanced 3-trit encoding of Z
    (grid.encode_levels(Z, 3)); 3 extra ancillas returned to 0."""
    A = B.balanced_bcrs_adder(2, mode=mode, correct=True)
    L = _balanced_inputs(A, 2, range(-4, 5), range(-4, 5))
    if mode == "composite":
        out = ar.classical_apply(A.circuit, L)
    else:
        psi = ar.apply_to_basis_batch(A.circuit, A.k, L)
        idx = np.argmax(np.abs(psi), axis=1)
        assert np.allclose(psi[np.arange(len(idx)), idx], 1.0)
        out = np.array([grid.index_to_levels(int(i), A.k) for i in idx])
    _check_balanced(A, 2, L, out, overflow=True, cin=0, correct=True)
    for L0, L1 in zip(L, out):
        Z = grid.decode_levels(L0[A.a]) + grid.decode_levels(L0[A.b])
        assert list(L1[A.out]) == grid.encode_levels(Z, 3)


# ----------------------------------------------------------------------------- counts
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
def test_bcrs_adder_count_formulas(n):
    """Closed forms quoted in analysis/c1a/RESOURCES.md."""
    nat = lambda ov, **kw: B.bcrs_ripple_adder(n, overflow=ov, mode="native", **kw).circuit  # noqa
    p9 = lambda ov: B.bcrs_ripple_adder(n, overflow=ov, mode="p9").circuit  # noqa
    # near-term, native, SWAPs elided
    assert n2(nat(False)) == 22 * n - 21
    assert n2(nat(False), peephole=True) == 19 * n - 18
    assert n2(nat(True)) == 22 * n
    assert n2(nat(True), peephole=True) == 19 * n
    # with the BCRS SWAPs (3 SUM each)
    assert n2(nat(False, swaps=True), peephole=True) == 31 * n - 30
    assert n2(nat(True, swaps=True), peephole=True) == 31 * n
    # p9 circuits counted natively
    assert n2(p9(False)) == 90 * n - 89 and n2(p9(True)) == 90 * n
    # fault tolerant
    fm, fo = R.ft_counts(p9(False)), R.ft_counts(p9(True))
    assert fm["exact"] and fo["exact"]
    assert fm["t_count"] == 60 * (n - 1) and fo["t_count"] == 60 * n
    if n >= 2:
        assert fm["t_depth"] == 45 * n - 30 and fo["t_depth"] == 45 * n + 15
        assert R.nearterm_counts(nat(False), peephole=True)["depth2"] == 14 * n - 9
    for ov in (False, True):
        assert B.bcrs_ripple_adder(n, overflow=ov).anc == [2 * n]


# ----------------------------------------------------------------------------- our adder, exact FT form
def test_half_carry_cprime_p9():
    C = B.half_carry_cprime_p9(0, 1, 2, 3)
    assert np.allclose(cu(C, 3), cu(ar.half_carry(0, 1, 2, 3, native=False), 3))
    f = R.ft_counts(C)
    assert f["exact"] and f["t_count"] == 18


def test_f3_poly2_and_shift2_cubic_random():
    rng = np.random.default_rng(11)
    assert B.f3_poly2(ar.bt_carry) == {(2, 1): 2, (1, 2): 2}
    for _ in range(25):
        cf = rng.integers(0, 3, size=(3, 3))
        cf[2, 2] = 0
        f = lambda a, b, cf=cf: int(sum(cf[i, j] * a ** i * b ** j  # noqa: E731
                                        for i in range(3) for j in range(3))) % 3
        assert B.f3_poly2(f) == {(i, j): int(cf[i, j]) for i in range(3) for j in range(3)
                                 if cf[i, j]}
        C = B.shift2_cubic_p9(f, 0, 1, 2, 3)
        assert np.allclose(cu(C, 3), cu(ar.multiplexed_shift(f, [0, 1], 2, 3, native=False), 3))
        assert R.ft_counts(C)["exact"]
    with pytest.raises(ValueError):
        B.shift2_cubic_p9(lambda a, b: a * a * b * b, 0, 1, 2, 3)


@pytest.mark.parametrize("n,n_a", [(1, 1), (2, 2), (3, 2), (3, 3)])
def test_ours_exact_ft_dense(n, n_a):
    A = B.ours_ripple_adder_exact_ft(n, n_a)
    Ac = ar.ripple_adder(n, n_a, native=False, cell="half")
    assert np.allclose(cu(A.circuit, A.k), cu(Ac.circuit, Ac.k))
    assert R.ft_counts(A.circuit)["exact"]
    assert ar.multiplexed_shift.__name__ == "multiplexed_shift"  # patch undone


def test_ours_exact_ft_n4_sample_and_counts():
    A = B.ours_ripple_adder_exact_ft(4)
    Ac = ar.ripple_adder(4, native=False, cell="half")
    rng = np.random.default_rng(3)
    L = np.zeros((30, A.k), dtype=np.int64)
    L[:, :8] = rng.integers(0, 3, size=(30, 8))
    psi = ar.apply_to_basis_batch(A.circuit, A.k, L)
    out = ar.classical_apply(Ac.circuit, L)
    for row, o in zip(psi, out):
        assert np.isclose(row[grid.levels_to_index(o)], 1.0)
    for n in range(3, 7):
        f = R.ft_counts(B.ours_ripple_adder_exact_ft(n).circuit)
        assert f["t_count"] == 72 * n - 144 and f["t_depth"] == 40 * n - 76
    f = R.ft_counts(B.ours_ripple_adder_exact_ft(3, 2).circuit)
    assert f["t_count"] == 72 and f["t_depth"] == 44
