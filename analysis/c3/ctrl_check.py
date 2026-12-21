"""C3: the drawn controlled flavor gate (k = 4 controls, Fig. c3-ctrl of the
notes) against its exact target for several reference patterns v.

Builds qnu.flavor.controlled_flavor_gate(theta, controls, v, a, b,
method='anc_native' (the drawing: two zero-flag nodes and one three-qutrit
diagonal, 40 SUM, 2 ancillas) and 'anc_ft' (one more node into a single flag,
then one R_z), and compares the data-register matrix on all 3^6 inputs (ancillas
start in |0>) with controlled_flavor_target, global phase included.  The
ancilla leak (amplitude left with a dirty ancilla) is stored too.

Run from the repo root:  python3 analysis/c3/ctrl_check.py
Output: analysis/c3/ctrl_check.json (summary on stdout -> ctrl_check.out).
"""
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))

from qnu import flavor as fl          # noqa: E402
from qnu import resources as rs       # noqa: E402

KC = 4
THETAS = (0.83, 1.37, 2.4)
VALUES = [(0, 0, 0, 0), (1, 2, 0, 1), (2, 2, 2, 2), (0, 1, 2, 0), (1, 1, 0, 2)]


def data_matrix(C, k, data):
    inputs = list(itertools.product(range(3), repeat=len(data)))
    cols, leak = fl.restricted_columns(C, k, data, inputs)
    M = np.zeros((3 ** len(data), len(inputs)), dtype=complex)
    for j, c in enumerate(cols):
        for i, a in c.items():
            M[i, j] = a
    return M, float(leak)


def main():
    rows = []
    for method in ("anc_native", "anc_ft"):
        na = {"anc_native": KC - 2, "anc_ft": KC}[method]
        k = KC + 2 + na
        for th in THETAS:
            for v in VALUES:
                C = fl.controlled_flavor_gate(th, list(range(KC)), list(v), KC, KC + 1, k,
                                              method=method, ancillas=list(range(KC + 2, k)))
                M, leak = data_matrix(C, k, list(range(KC + 2)))
                err = float(np.abs(M - fl.controlled_flavor_target(th, KC, v)).max())
                nt, ft = rs.nearterm_counts(C), rs.ft_counts(C)
                rows.append(dict(method=method, theta=th, values=list(v), ancillas=na,
                                 max_abs_err=err, leak=leak, sum=nt["n2"], T=ft["t_count"],
                                 rotations=ft["n_approx"]))
    summ = {m: dict(max_abs_err=max(r["max_abs_err"] for r in rows if r["method"] == m),
                    max_leak=max(r["leak"] for r in rows if r["method"] == m),
                    sum=sorted({r["sum"] for r in rows if r["method"] == m}),
                    T=sorted({r["T"] for r in rows if r["method"] == m}),
                    n_cases=sum(r["method"] == m for r in rows))
            for m in ("anc_native", "anc_ft")}
    with open(os.path.join(HERE, "ctrl_check.json"), "w") as fh:
        json.dump(dict(k_controls=KC, thetas=THETAS, values=VALUES, rows=rows, summary=summ),
                  fh, indent=1)
    for m, s in summ.items():
        print(f"{m}: {s['n_cases']} cases (theta x v), max |M - target| {s['max_abs_err']:.2e}, "
              f"max leak {s['max_leak']:.1e}, SUM {s['sum']}, T {s['T']}")


if __name__ == "__main__":
    main()
