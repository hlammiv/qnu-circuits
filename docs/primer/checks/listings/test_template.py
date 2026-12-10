# tests/test_e1_relative_map.py
import numpy as np
from qnu.qutrit_sim import Circuit, circuit_unitary, SUM, SWAP, X12

def build_V():
    c = Circuit(2)
    # YOUR GATES, e.g. c.gate(SUM, [i, j])
    return c

def test_V_diagonalizes_swap():
    Vm = circuit_unitary(build_V(), 2)
    assert np.allclose(Vm @ SWAP @ Vm.conj().T,
                       np.kron(np.eye(3), X12), atol=1e-12)
