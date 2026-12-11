"""C0a.1: doubly value-controlled single-qutrit gate (qnu.ccu)."""
import itertools

import numpy as np
import pytest

from qnu import arith as ar
from qnu import arith_bcrs as bc
from qnu import ccu as CC
from qnu import qutrit_sim as qs
from qnu import resources as R
from qnu.qutrit_sim import circuit_unitary

VALUES = list(itertools.product(range(3), repeat=2))


def _unitaries():
    rng = np.random.default_rng(7)
    Us = {"X": qs.X_PLUS, "X^-1": qs.X_MINUS, "X12": qs.X12, "F": qs.HADAMARD,
          "S01": qs.level_swap(0, 1), "diag": np.diag(np.exp(1j * np.array([0.3, 1.1, -0.2])))}
    for i in range(3):
        U = qs.random_unitary(3, rng)
        Us[f"U(3)#{i}"] = U
        Us[f"SU(3)#{i}"] = U / np.linalg.det(U) ** (1 / 3)
    return Us


UNITARIES = _unitaries()


@pytest.mark.parametrize("name", sorted(UNITARIES))
def test_27x27_all_control_values(name):
    """The native circuit equals the 27x27 target for all nine (v1, v2)."""
    U = UNITARIES[name]
    for v in VALUES:
        C = CC.ccu(U, [0, 1], 2, v, 3)
        T = CC.ccu_target(U, v)
        assert T.shape == (27, 27)
        assert np.abs(circuit_unitary(C, 3) - T).max() < 1e-12
        nt = R.nearterm_counts(C)
        assert nt["native"] and nt["n_swap"] == 0
        det1 = abs(np.linalg.det(U) - 1) < 1e-10
        assert nt["n2"] == (9 if det1 else 12)
        assert nt["depth2"] == nt["n2"]


def test_control_wires_any_order():
    U = UNITARIES["U(3)#0"]
    C = CC.ccu(U, [2, 0], 1, (2, 1), 3)      # controls on wires 2, 0; target 1
    Ufull = circuit_unitary(C, 3)
    for c2, t, c0 in itertools.product(range(3), repeat=3):
        out = Ufull @ qs.basis_state([c0, t, c2])
        want = np.zeros(27, dtype=complex)
        Ut = U if (c2, c0) == (2, 1) else np.eye(3)
        for tt in range(3):
            want[9 * c0 + 3 * tt + c2] = Ut[tt, t]
        assert np.allclose(out, want)


@pytest.mark.parametrize("power", [1, -1])
def test_C1c_is_the_special_case(power):
    """U = X^{+-1}: 9 SUM, the same count and the same unitary as qnu.arith.cc_x."""
    X = qs.X_PLUS if power == 1 else qs.X_MINUS
    for v in VALUES:
        C = CC.ccu(X, [0, 1], 2, v, 3)
        ref = ar.cc_x(power % 3, [0, 1], v, 2, 3)
        assert np.abs(circuit_unitary(C, 3) - circuit_unitary(ref, 3)).max() < 1e-12
        assert R.nearterm_counts(C)["n2"] == R.nearterm_counts(ref)["n2"] == 9
        # V = F: the only non-Clifford gates are the 9 line phases
        assert R.ft_counts(C)["n_other"] == 0


def test_nine_lines_always_present():
    """For non-scalar U all 9 lines of Z_3^2 are needed, so the closed walk
    has at least 9 steps; it has exactly 9."""
    for U in UNITARIES.values():
        V, lam = CC.eig_phases(U)
        assert np.allclose(V @ np.diag(np.exp(1j * lam)) @ V.conj().T, U)
        phi = np.zeros((3, 3, 3))
        phi[1, 1] = lam
        _, th = CC.line_phases(phi)
        assert len(th) == 9
        assert len(ar.shift_walk(list(th), 2)) - 1 == 9


def test_one_control_matches_controlled_u_native():
    for U in UNITARIES.values():
        for v in range(3):
            C = CC.ccu(U, [0], 1, [v], 2)
            assert np.abs(circuit_unitary(C, 2) - CC.ccu_target(U, [v])).max() < 1e-12
            ref = bc.controlled_u_native(U, 0, v, 1, 2)
            assert R.nearterm_counts(C)["n2"] <= R.nearterm_counts(ref)["n2"] == 3
