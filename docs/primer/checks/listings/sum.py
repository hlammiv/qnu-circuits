import numpy as np
from qnu.qutrit_sim import SUM, HADAMARD as F, OMEGA, Circuit, circuit_unitary
CZ = np.diag([OMEGA**(a*b) for a in range(3) for b in range(3)])
c = Circuit(2).gate(F, [1]).gate(CZ, [0, 1]).gate(F.conj().T, [1])
print(np.allclose(circuit_unitary(c, 2), SUM))                 # -> True
print(np.allclose(np.linalg.matrix_power(SUM, 3), np.eye(9)))  # -> True
