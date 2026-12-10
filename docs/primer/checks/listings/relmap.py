import numpy as np
from qnu.qutrit_sim import Circuit, circuit_unitary, SUM, SWAP, X12, basis_state
from qnu.grid import index_to_levels
V = Circuit(2).gate(SUM, [1, 0]).gate(SUM, [0, 1])  # SUM_{1->0}, then SUM_{0->1}
out = V.apply(basis_state([2, 1]))                  # |x=2, y=1>
print(index_to_levels(int(np.argmax(abs(out))), 2)) # -> [0, 1]
Vm = circuit_unitary(V, 2)
print(np.allclose(Vm @ SWAP @ Vm.conj().T, np.kron(np.eye(3), X12)))  # -> True
