import numpy as np
from qnu.qutrit_sim import Circuit, circuit_unitary, X_PLUS as X, HADAMARD as F

c = Circuit(1).gate(X, [0]).gate(F, [0])          # first X, then F
U = circuit_unitary(c, 1)
print(np.allclose(U, F @ X), np.allclose(U, X @ F))          # -> True False
top = Circuit(2).gate(X, [0])                      # X on the top wire (qutrit 0)
print(np.allclose(circuit_unitary(top, 2), np.kron(X, np.eye(3))))  # -> True
