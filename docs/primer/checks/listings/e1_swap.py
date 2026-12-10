n2 = sum(len(op.targets) + len(op.controls) == 2 for op in S.ops)
print(np.allclose(circuit_unitary(S, 2), SWAP, atol=1e-12), n2)  # -> True 3
