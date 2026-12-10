from scipy.linalg import expm
from qnu.qutrit_sim import PI_SYM
t = 0.37
target = expm(-1j * lam * t * np.kron(np.outer(fh, fh.conj()), PI_SYM))
print(np.allclose(circuit_unitary(c, 3), target, atol=1e-12))  # -> True
