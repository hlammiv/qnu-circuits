"""C0a.1: doubly value-controlled single-qutrit U (qnu.ccu.ccu) from
single-qutrit gates and SUM.  Checks the native circuit against the 27x27
target for all nine control values and a set of U, and prints the gate counts.
Seconds; no lock needed.

  bash -c 'ulimit -v 3000000; timeout 300 python3 analysis/c0a/ccu.py > analysis/c0a/ccu.out'
"""
import itertools
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import arith as ar, ccu as CC, qutrit_sim as qs, resources as R  # noqa: E402
from qnu.qutrit_sim import circuit_unitary  # noqa: E402

rng = np.random.default_rng(2026)
Us = {"X^{+1}": qs.X_PLUS, "X^{-1}": qs.X_MINUS, "X12": qs.X12, "F": qs.HADAMARD,
      "diag(e^{i a})": np.diag(np.exp(1j * np.array([0.3, 1.1, -0.2])))}
for i in range(20):
    U = qs.random_unitary(3, rng)
    Us[f"Haar U(3) #{i}"] = U
    Us[f"Haar SU(3) #{i}"] = U / np.linalg.det(U) ** (1 / 3)

print("U | det | max err over 9 (v1,v2) | SUM | SUM depth | 1q gates | FT: T zeta9 approx other")
worst = 0.0
for name, U in Us.items():
    errs = []
    for v in itertools.product(range(3), repeat=2):
        C = CC.ccu(U, [0, 1], 2, v, 3)
        errs.append(np.abs(circuit_unitary(C, 3) - CC.ccu_target(U, v)).max())
    worst = max(worst, max(errs))
    nt, ft = R.nearterm_counts(C), R.ft_counts(C)
    if not name.startswith("Haar") or name.endswith("#0"):
        d = np.linalg.det(U)
        print(f"{name:16s} | {d.real:+.3f}{d.imag:+.3f}i | {max(errs):.1e} | {nt['n2']:2d} | "
              f"{nt['depth2']:2d} | {nt['n1']:2d} | {ft['t_count']} {ft['n_zeta9']} "
              f"{ft['n_approx']} {ft['n_other']}")
cnt = {}
for name, U in Us.items():
    det1 = abs(np.linalg.det(U) - 1) < 1e-10
    cnt.setdefault(det1, set()).add(R.nearterm_counts(CC.ccu(U, [0, 1], 2, (1, 1), 3))["n2"])
print(f"\nall {len(Us)} U x 9 control values: max |circuit - target| = {worst:.1e}")
print(f"SUM count: det U = 1 -> {sorted(cnt[True])}, det U != 1 -> {sorted(cnt[False])}")
for p in (1, -1):
    same = max(np.abs(circuit_unitary(CC.ccu(qs.X_PLUS if p == 1 else qs.X_MINUS, [0, 1], 2, v, 3), 3)
                      - circuit_unitary(ar.cc_x(p % 3, [0, 1], v, 2, 3), 3)).max()
               for v in itertools.product(range(3), repeat=2))
    print(f"C1c check, U = X^{p:+d}: max |ccu - arith.cc_x| = {same:.1e}, "
          f"cc_x SUM = {R.nearterm_counts(ar.cc_x(p % 3, [0, 1], (1, 1), 2, 3))['n2']}")
one = max(R.nearterm_counts(CC.ccu(U, [0], 1, [v], 2))["n2"] for U in Us.values() for v in range(3))
print(f"one control: max SUM over all U, v = {one}")
