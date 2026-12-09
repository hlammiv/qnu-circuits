"""Unit tests for qnu.qutrit_sim / qnu.embedding (the former scratch checks now live here and in
tests/test_embedding.py)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qnu import grid, DenseTooLargeError  # noqa: E402
from qnu import qutrit_sim as qs, embedding as emb  # noqa: E402


def test_gates_unitary():
    for U in [qs.X_PLUS, qs.X_MINUS, qs.Z_CLOCK, qs.HADAMARD, qs.SUM, qs.SWAP,
              qs.givens(0, 2, 0.3, 1.0), qs.exp_pi_sym(0.4)]:
        assert np.allclose(U.conj().T @ U, np.eye(U.shape[0]))


def test_sum_basis():
    for a in range(3):
        for b in range(3):
            out = qs.apply_gate(qs.basis_state([b, a]), qs.SUM, [1, 0])
            assert np.allclose(out, qs.basis_state([(a + b) % 3, a]))


def test_circuit_unitary_matches_statevector():
    rng = np.random.default_rng(0)
    C = qs.Circuit(4)
    C.gate(qs.random_unitary(9, rng), [3, 1]).controlled(qs.random_unitary(3, rng), [0, 2], [2, 1], [3])
    U = qs.circuit_unitary(C, 4)
    psi = qs.random_state(4, rng)
    assert np.allclose(U @ psi, C.apply(psi))
    assert np.allclose(qs.circuit_unitary(C.inverse(), 4) @ U, np.eye(81))
    with pytest.raises(DenseTooLargeError):
        qs.circuit_unitary(qs.Circuit(8), 8)


def test_negation_28_modes():
    ml = grid.modes(3, False)
    n = grid.n_trits_needed(ml)
    kq = grid.qutrits_per_neutrino(n)
    C = qs.Circuit(kq)
    for q in range(1, kq):
        C.gate(qs.X12, [q])
    V = emb.isometry_one(ml)
    assert np.allclose((V.conj().T @ V).toarray(), np.eye(V.shape[1]))
    assert emb.leakage(C, np.eye(V.shape[1]), V) == 0.0
    perm = grid.negation_permutation(n)
    psi = qs.random_state(kq, np.random.default_rng(1))
    assert np.allclose(C.apply(psi), qs.apply_permutation(psi, perm))


# ----------------------------------------------------------------------------- gate / circuit checks (formerly scratch checks)
from scipy.linalg import expm  # noqa: E402


def test_all_gates_unitary():
    gates = [qs.X_PLUS, qs.X_MINUS, qs.Z_CLOCK, qs.HADAMARD, qs.SUM, qs.SUM_DAG, qs.SWAP, qs.X12,
             qs.givens(0, 1, 0.7, 0.3), qs.givens(1, 2, 2.1, -1.2), qs.givens(0, 2, -0.4, 2.5),
             qs.phase([0.1, 0.2, -0.3]), qs.exp_pi_sym(0.913)]
    for U in gates:
        assert np.abs(U.conj().T @ U - np.eye(U.shape[0])).max() < 1e-12


def test_shift_clock_fourier_relations():
    e = np.eye(3)
    for j in range(3):
        assert np.allclose(qs.X_PLUS @ e[j], e[(j + 1) % 3])
        assert np.allclose(qs.X_MINUS @ e[j], e[(j - 1) % 3])
        assert np.allclose(qs.HADAMARD @ e[j], [qs.OMEGA ** (j * k) / np.sqrt(3) for k in range(3)])
    assert np.allclose(qs.Z_CLOCK @ qs.X_PLUS, qs.OMEGA * qs.X_PLUS @ qs.Z_CLOCK)
    FZF = qs.HADAMARD @ qs.Z_CLOCK @ qs.HADAMARD.conj().T
    assert np.allclose(FZF, qs.X_MINUS) or np.allclose(FZF, qs.X_PLUS)
    assert np.allclose(qs.X12, qs.level_swap(1, 2)) and np.allclose(qs.X12 @ e[1], e[2])
    with pytest.raises(ValueError):
        qs.level_swap(1, 1)


def test_sum_swap_both_target_orders():
    for a in range(3):
        for b in range(3):
            for q0, q1 in [(0, 1), (1, 0)]:
                lv = [0, 0]
                lv[q0], lv[q1] = a, b
                ex = [0, 0]
                ex[q0], ex[q1] = a, (a + b) % 3
                assert np.allclose(qs.apply_gate(qs.basis_state(lv), qs.SUM, [q0, q1]), qs.basis_state(ex))
            assert np.allclose(qs.apply_gate(qs.basis_state([a, b]), qs.SWAP, [0, 1]), qs.basis_state([b, a]))
            assert np.allclose(qs.SUM_DAG @ qs.SUM, np.eye(9))


def test_exp_pi_sym_and_givens():
    th = 0.913
    assert np.abs(qs.exp_pi_sym(th) - expm(-1j * th * qs.PI_SYM)).max() < 1e-12
    assert np.allclose(qs.PI_SYM, 0.5 * (np.eye(9) + qs.SWAP))
    R = qs.givens(0, 2, 1.1, 0.4)
    assert np.allclose(R @ np.eye(3)[0], [np.cos(0.55), 0, -1j * np.exp(0.4j) * np.sin(0.55)])
    gen = np.exp(-0.4j) * np.outer(np.eye(3)[0], np.eye(3)[2]) + np.exp(0.4j) * np.outer(np.eye(3)[2], np.eye(3)[0])
    assert np.allclose(R, expm(-0.55j * gen))
    assert np.allclose(qs.phase([0.1, 0.2, 0.3]), np.diag(np.exp(1j * np.array([0.1, 0.2, 0.3]))))


def test_register_order_matches_grid():
    rng = np.random.default_rng(1234)
    k = 5
    for _ in range(20):
        lv = list(rng.integers(0, 3, size=k))
        psi = qs.basis_state([0] * k)
        for q, l in enumerate(lv):
            for _ in range(l):
                psi = qs.apply_gate(psi, qs.X_PLUS, [q])
        assert int(np.argmax(abs(psi))) == grid.levels_to_index(lv)
    assert qs.num_qutrits(np.zeros(81)) == 4
    with pytest.raises(ValueError):
        qs.num_qutrits(np.zeros(10))


def test_random_circuits_dense_vs_statevector():
    rng = np.random.default_rng(1234)
    k = 4
    for _ in range(10):
        C = qs.Circuit(k)
        for _ in range(12):
            r = rng.integers(4)
            qq = rng.permutation(k)
            if r == 0:
                C.gate(qs.random_unitary(3, rng), [qq[0]])
            elif r == 1:
                C.gate(qs.random_unitary(9, rng), list(qq[:2]))
            elif r == 2:
                C.controlled(qs.random_unitary(3, rng), [qq[0]], [rng.integers(3)], [qq[1]])
            else:
                C.controlled(qs.random_unitary(9, rng), list(qq[:2]), list(rng.integers(3, size=2)), list(qq[2:4]))
        U = qs.circuit_unitary(C, k)
        assert np.abs(U.conj().T @ U - np.eye(81)).max() < 1e-12
        assert np.abs(qs.circuit_unitary(C.inverse(), k) @ U - np.eye(81)).max() < 1e-12
        for _ in range(3):
            psi = qs.random_state(k, rng)
            assert np.abs(U @ psi - C.apply(psi)).max() < 1e-12
            out_t = C(psi.reshape((3,) * k))
            assert out_t.shape == (3,) * k
            assert np.abs((U @ psi).reshape((3,) * k) - out_t).max() < 1e-12


def test_controlled_vs_projector_construction():
    rng = np.random.default_rng(7)
    U1 = qs.random_unitary(3, rng)
    Uc = qs.circuit_unitary(qs.Circuit(3).controlled(U1, [2], [1], [0]), 3)
    P1 = np.diag([0, 1, 0]).astype(complex)
    ref = np.kron(np.eye(9), np.eye(3) - P1) + np.kron(np.kron(U1, np.eye(3)), P1)
    assert np.abs(Uc - ref).max() < 1e-12
    psi = qs.random_state(3, rng)
    assert np.allclose(qs.apply_controlled(psi, U1, [2], [1], [0]), Uc @ psi)


def test_permutation_op_and_inverse():
    rng = np.random.default_rng(3)
    perm = rng.permutation(27)
    C = qs.Circuit(3).permutation(perm).gate(qs.X_PLUS, [1])
    psi = qs.random_state(3, rng)
    assert np.allclose(C.inverse()(C(psi)), psi)
    assert len(C) == 2
    out = qs.apply_permutation(psi, perm)
    assert np.allclose(out[perm], psi)


def test_circuit_unitary_k7_allowed():
    U = qs.circuit_unitary(qs.Circuit(7).gate(qs.X_PLUS, [6]), 7)
    assert U.shape == (2187, 2187)


def test_random_helpers_reproducible_by_default():
    """Review finding: default calls must be seeded (seed=0), like embedding.random_physical_states."""
    assert np.array_equal(qs.random_state(2), qs.random_state(2))
    assert np.array_equal(qs.random_unitary(4), qs.random_unitary(4))
    assert not np.allclose(qs.random_state(2), qs.random_state(2, seed=1))
    assert not np.allclose(qs.random_state(3, seed=None), qs.random_state(3, seed=None))
    assert np.array_equal(qs.random_state(2, np.random.default_rng(5)),
                          qs.random_state(2, seed=5))
    U = qs.random_unitary(5, seed=None)
    assert np.abs(U @ U.conj().T - np.eye(5)).max() < 1e-13
