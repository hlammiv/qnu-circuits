"""C3 cost tables (both metrics) for analysis/c3/RESULTS.md.

Counts only; every circuit counted here is checked exactly in
tests/test_flavor.py (same constructors, same arguments).  Run from the repo root:
    bash -c 'ulimit -v 3500000; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=. python3 analysis/c3/c3_counts.py'
Output: analysis/c3/c3_counts.out
"""
import itertools

import numpy as np

from qnu import flavor as fl
from qnu import resources as rs


def row(name, C, anc):
    nt, ft = rs.nearterm_counts(C), rs.ft_counts(C)
    rot = ft["n_approx"] + ft["n_zeta9"]
    return (f"| {name} | {nt['n2']} | {nt['depth2']} | {nt['n1']} | {anc} | "
            f"{ft['t_count']} | {ft['t_depth']} | {rot} | {ft['n_other']} |")


HDR = ("| circuit | SUM | SUM depth | 1q | anc | T | T-depth | arb. diag. rotations | "
       "other non-exact 1q |\n|---|---|---|---|---|---|---|---|---|")

print("## U_F and controlled versions (theta = 0.83)\n")
print(HDR)
th = 0.83
print(row("U_F (C3a)", fl.pair_flavor_gate(th), 0))
print(row("Turro Fig. 2 (operator reading, fixed X12)", fl.turro_gate(th / 4), 0))
for kc in (1, 2, 3, 4, 6):
    for method in ("direct", "phase_on_control", "anc_native", "anc_ft"):
        if method == "phase_on_control" and kc != 1:
            continue
        na = {"direct": 0, "phase_on_control": 0, "anc_native": max(kc - 2, 0),
              "anc_ft": kc}[method]
        k = kc + 2 + na
        C = fl.controlled_flavor_gate(th, list(range(kc)), [0] * kc, kc, kc + 1, k,
                                      method=method, ancillas=list(range(kc + 2, k)))
        print(row(f"controlled, k={kc}, {method}", C, na))

print("\n## Multiplexed over a label register (L qutrits), one reference control\n")
print(HDR.replace("| circuit |", "| L, m, method |"))
rng = np.random.default_rng(0)
for L in (1, 2):
    labs = list(itertools.product(range(3), repeat=L))
    for m in range(1, len(labs) + 1):
        vals = rng.uniform(0.2, 3.0, size=m)
        assign = [i % m for i in range(len(labs))]
        rng.shuffle(assign)
        thz = {z: vals[a] for z, a in zip(labs, assign)}
        for method in ("direct", "anc_ft"):
            kc = 1
            data = L + kc + 2
            na = 0 if method == "direct" else max(L - 1, 0) + 3
            k = data + na
            C = fl.multiplexed_flavor_gate(thz, list(range(L)), L + kc, L + kc + 1, k,
                                           controls=[L], values=[0], method=method,
                                           ancillas=list(range(data, k)))
            print(row(f"L={L}, m={m}, {method}", C, na))
