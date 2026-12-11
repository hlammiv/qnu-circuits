"""C7c.5: the genuinely three-body flavor operator (S3 3-cycle C) as a circuit.

  python3 analysis/c7c/circuit.py

Builds exp(-i theta (a (C + C^dag) + b i (C - C^dag))) on three flavor qutrits
plus one ancilla (qnu.heff2.three_body_flavor_circuit), checks it against expm on
the 27-dim register for random (a, b, theta), and counts gates.  Writes circuit.json.
"""
import json
import os
import sys

import numpy as np
from scipy.linalg import expm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import heff2 as HE, qutrit_sim as qs, resources as RS  # noqa: E402

rng = np.random.default_rng(7)
C3 = HE.CYCLE
errs, leaks = [], []
for _ in range(20):
    a, b, th = rng.normal(size=3)
    target = expm(-1j * th * (a * (C3 + C3.T) + b * 1j * (C3 - C3.T)))
    U = qs.circuit_unitary(HE.three_body_flavor_circuit(th * HE.cyclic_phases(a, b)), 4)
    U = U.reshape(27, 3, 27, 3)
    errs.append(float(np.abs(U[:, 0, :, 0] - target).max()))
    leaks.append(float(np.abs(U[:, 1:, :, 0]).max()))
C = HE.three_body_flavor_circuit([0.3, -1.1, 0.7])
out = dict(max_err=max(errs), max_ancilla_leak=max(leaks),
           full=RS.nearterm_counts(C, peephole=True),
           cswap=RS.nearterm_counts(HE.cswap_native(0, 1, 1, 2, 3), peephole=True),
           controlled_cycle=RS.nearterm_counts(HE.controlled_cycle_power(3, (0, 1, 2), 4),
                                               peephole=True),
           ft=RS.ft_counts(C))
print(json.dumps(out, indent=1, default=str))
json.dump(out, open(os.path.join(HERE, "circuit.json"), "w"), indent=1, default=str)
