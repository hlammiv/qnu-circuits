from qnu.qutrit_sim import exp_pi_sym
ok = [np.allclose(circuit_unitary(build_UF(th), 2), exp_pi_sym(th), atol=1e-12)
      for th in (0.0, 0.3, 1.7, -2.4, np.pi)]
print(all(ok))                                                 # -> True
