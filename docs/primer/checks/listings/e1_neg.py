from qnu.grid import negation_permutation
P = np.zeros((27, 27))
P[negation_permutation(1), np.arange(27)] = 1      # |i> -> |perm[i]>
print(np.allclose(circuit_unitary(neg, 3), P, atol=1e-12))     # -> True
