"""C6 Trotter benchmark, N = 3 on 11 modes (product space 35937, statevectors):
collective-twirl product vs the pairwise product, order 1 and 2, error vs the
exact evolution and leak out of the antisymmetric space, at fixed total time.
Initial states: 4 random Slater determinants (antisymmetric basis states).
Writes trotter.csv.  A few minutes.

  bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout 7200 \\
      python3 analysis/c6/trotter.py > analysis/c6/trotter.out'
"""
import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, hamiltonians as HM, twirl as TW, evolution as EV, nbody as NB  # noqa: E402

m = grid.modes(3, True)
N, n_sp, T = 3, 33, 0.8
tw = TW.build_twirl(m)
Q = EV.antisym_isometry_N(n_sp, N)
rng = np.random.default_rng(1)
cols = np.sort(rng.choice(Q.shape[1], 4, replace=False))
psi = Q[:, cols].toarray()
rows = []
for mu in (0.05, 0.3):
    P = HM.Params(mu=mu)
    H = NB.first_quantized_H(m, P, N)
    ex = np.stack([EV.evolve(H, psi[:, i], T) for i in range(psi.shape[1])], axis=1)
    terms = EV.pairwise_terms_N(m, P, N)
    for order in (1, 2):
        for ns in (1, 2, 4, 8, 16):
            for scheme in ("pairwise", "collective"):
                t0 = time.time()
                if scheme == "collective":
                    out = EV.trotter_evolve_collective(m, P, N, psi, T, ns, order, twirl=tw)
                else:
                    out = np.stack([EV.trotter_evolve(terms, psi[:, i], T, ns, order)
                                    for i in range(psi.shape[1])], axis=1)
                err = np.linalg.norm(out - ex, axis=0)
                ain = EV.apply_antisymmetrizer(out, n_sp, N)
                leak = np.linalg.norm(out - ain, axis=0)
                errA = np.linalg.norm(ain - ex, axis=0)
                r = dict(mu=mu, order=order, n_steps=ns, dt=T / ns, scheme=scheme,
                         err=float(err.max()), err_in_A=float(errA.max()), leak=float(leak.max()),
                         leak2=float((leak ** 2).max()), seconds=round(time.time() - t0, 1))
                rows.append(r)
                print(r, flush=True)
with open(os.path.join(HERE, "trotter.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
