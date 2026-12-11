"""C7b on the 28-mode grid: class register vs C5 mux-layering (NT, mux W + fit
flavor), treatment (B) at dE_tol = 0 and 0.3, greedy labels (the label search
of c7b.py is too slow here).  Built and costed; 300 random physical columns
checked against exp(-i t H_nunu(dE_tol)) (blockwise expm).
Writes scale28.csv.  Run from the qnu-circuits root:
  bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout 7200 \
      python3 analysis/c7b/scale28.py'
"""
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qnu import classreg as CR  # noqa: E402
from qnu import evolution as EV  # noqa: E402
from qnu import grid  # noqa: E402
from qnu import pairterm as PTm  # noqa: E402
from qnu import stateprep as SP  # noqa: E402
import c7b  # noqa: E402

M28 = grid.modes(3, False)
T = 0.9


def main():
    rows = []
    cols = np.sort(np.random.default_rng(0).choice(9 * len(M28) ** 2, 300, replace=False))
    for dE in (0.0, 0.3):
        U = EV.U_pair(M28, c7b.P, T, dE_tol=dE)
        for vname in ("C5 mux-layered", "classreg"):
            t0 = time.time()
            kw = dict(design="mux", mode="nt", adder="ours", flavor="fit")
            if vname == "classreg":
                PT = CR.classreg_pair_term(M28, c7b.P, T, dE, lookup_on="z1z2", **kw)
                pieces = CR.piece_costs(PT.pieces)
                extra = dict(layers=1, label_trits=PT.info["r"],
                             cubes=sum(PT.info["lookup"]["cubes"]))
            else:
                PT = PTm.pair_term_circuit(M28, c7b.P, T, dE_tol=dE, **kw)
                pieces = {}
                for name, C in PT.pieces.items():
                    base = name.split("[")[0].replace("^dag", "")
                    c = SP.cost_summary(C)
                    acc = pieces.setdefault(base, {k: 0 for k in c7b.KEYS})
                    for k in c7b.KEYS:
                        acc[k] += c[k]
                extra = dict(layers=PT.info["n_groups"], label_trits=0, cubes=0)
            tb = time.time() - t0
            r = CR.verify_columns(PT.circuit, PT.layout, M28, U, cols=cols)
            assert r["max_err"] < 1e-9 and r["max_leak"] < 1e-12, (dE, vname, r)
            tot = SP.cost_summary(PT.circuit)
            row = dict(dE_tol=dE, variant=vname, **extra,
                       **{f"{p}_sum": pieces[p]["sum"] for p in ("adder", "lookup", "W", "flavor")
                          if p in pieces},
                       total_sum=tot["sum"], total_t=tot["t_count"],
                       n_1q_nonexact=tot["n_rot"] + tot["n_fixed"],
                       n_cols=r["n_cols"], max_err=f"{r['max_err']:.1e}",
                       max_leak=f"{r['max_leak']:.1e}", build_s=f"{tb:.0f}")
            rows.append(row)
            print(row, flush=True)
            c7b.write_csv("scale28.csv", rows)


if __name__ == "__main__":
    main()
