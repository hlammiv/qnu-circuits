import numpy as np
from qnu.qutrit_sim import (X_PLUS as X, Z_CLOCK as Z, HADAMARD as F,
                            X12, OMEGA, givens, phase)
dag = lambda A: A.conj().T
print(np.allclose(Z @ X, OMEGA * X @ Z))                       # -> True
print(np.allclose(F @ X @ dag(F), Z), np.allclose(F @ F, X12))  # -> True True
R = givens(1, 2, np.pi)          # a "pi pulse" on levels 1,2 is NOT X12 ...
print(np.allclose(R, X12), np.allclose(R, phase([0, -np.pi/2, -np.pi/2]) @ X12))
# -> False True
