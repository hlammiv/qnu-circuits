from qnu.qutrit_sim import givens, phase, exp_pi_sym
th = 0.83
G = phase([-th, -th/2, -th/2]) @ givens(1, 2, th)
UF = Circuit(2).extend(V).gate(G, [1]).extend(V.inverse())
print(np.allclose(circuit_unitary(UF, 2), exp_pi_sym(th)))     # -> True
