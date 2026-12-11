"""C9d: general-N antisymmetrizer (qnu.antisym.antisymmetrizer_n) on the
11-mode grid, exact checks and two-metric costs.  Writes antisym_n.json.

  * N = 4: all C(33, 4) = 40920 sorted quadruples at the composite, native and
    Clifford + P9 gate levels (compact layout) and composite (pipelined);
  * N = 2, 3: all tuples (composite, native);  N = 5, 6: random samples;
  * every (N = 4, Z) sector of qnu.nbody: circuit image = first_quantized_isometry;
  * costs for N = 2..6, n = 1, 2, 3 (L = 3, 5, 7), both layouts, vs the formula.

The p9 sweep takes ~10 min; run under the heavy-job lock:
  bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout 3600 \\
      python3 analysis/c9d/antisym_n.py > analysis/c9d/antisym_n.out'
"""
import itertools
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, antisym as A, nbody as NB, resources as R  # noqa: E402

m = grid.modes(3, True)
n_sp = 3 * len(m)
out = {"verify": [], "sectors": {}, "costs": []}


def run(N, mode, layout="compact", tuples=None, label="all"):
    t0 = time.time()
    r = A.verify_antisym_n(m, N, mode=mode, layout=layout, tuples=tuples)
    r = {kk: (float(v) if isinstance(v, (np.floating,)) else v) for kk, v in r.items()}
    r["set"] = label
    r["seconds"] = round(time.time() - t0, 1)
    out["verify"].append(r)
    print(f"[verify] N={N} {mode:9s} {layout:9s} {label:12s} n={r['n_tuples']:6d} "
          f"max_err={r['max_err']:.2e} leak={r['max_leak']:.1e} terms/col={r['mean_terms']:.0f} "
          f"k={r['qutrits']} ops={r['n_ops']} ({r['seconds']} s)", flush=True)


def sample(N, size, seed):
    rng = np.random.default_rng(seed)
    return sorted({tuple(sorted(rng.choice(n_sp, N, replace=False).tolist())) for _ in range(size)})


# ---- exact checks ----------------------------------------------------------
for N in (2, 3):
    for mode in ("composite", "native"):
        run(N, mode)
for layout in ("compact", "pipelined"):
    run(4, "composite", layout)
run(4, "native")
run(4, "p9")
run(5, "composite", tuples=sample(5, 3000, 5), label="sample")
run(5, "native", tuples=sample(5, 300, 15), label="sample")
run(6, "composite", tuples=sample(6, 300, 6), label="sample")

# ---- qnu.nbody sectors (N = 4): W == first_quantized_isometry ---------------
t0 = time.time()
sizes = NB.sector_sizes(m, 4)
worst = 0.0
leak = 0.0
for Z in sorted(sizes):
    W, S, lk = A.antisym_n_sector_isometry(m, 4, Z)
    F = NB.first_quantized_isometry(S)
    D = (W - F).tocoo()
    worst = max(worst, float(np.abs(D.data).max()) if D.nnz else 0.0)
    leak = max(leak, lk)
out["sectors"] = {"N": 4, "n_sectors": len(sizes), "n_states": int(sum(sizes.values())),
                  "max_abs(W - F)": worst, "max_leak": leak, "seconds": round(time.time() - t0, 1)}
print(f"[sectors] N=4: {len(sizes)} sectors, {sum(sizes.values())} states, "
      f"max|W - first_quantized_isometry| = {worst:.1e}, leak = {leak:.1e}", flush=True)

# ---- costs -----------------------------------------------------------------
print("\n[costs] N n L layout | SUM SUM_pp SUM_depth | T T_depth zeta9 approx other | "
      "anc | formula SUM T", flush=True)
for N in (2, 3, 4, 5, 6):
    for n in (1, 2, 3):
        spec = A.RegSpec(n, 2)
        L = spec.nq
        f = A.antisym_n_formula(N, L)
        for layout in ("compact", "pipelined"):
            An = A.antisymmetrizer_n(spec, N, mode="native", layout=layout)
            nt = R.nearterm_counts(An.circuit)
            ntp = R.nearterm_counts(An.circuit, peephole=True)
            ft = R.ft_counts(A.antisymmetrizer_n(spec, N, mode="p9", layout=layout).circuit)
            row = {"N": N, "n": n, "L": L, "layout": layout, "qutrits": An.k,
                   "ancillas": len(An.ancillas), "sum": nt["n_sum"], "sum_pp": ntp["n2"],
                   "depth2": nt["depth2"], "native": nt["native"], **ft, "formula": f}
            assert nt["native"] and nt["n_sum"] == f["sum"] and ft["t_count"] == f["t_cells"]
            out["costs"].append(row)
            print(f"  {N} {n} {L} {layout:9s} | {nt['n_sum']:5d} {ntp['n2']:5d} {nt['depth2']:5d} | "
                  f"{ft['t_count']:5d} {ft['t_depth']:5d} {ft['n_zeta9']} {ft['n_approx']:2d} "
                  f"{ft['n_other']:2d} | {len(An.ancillas):2d} | {f['sum']} {f['t_cells']}", flush=True)

with open(os.path.join(HERE, "antisym_n.json"), "w") as fh:
    json.dump(out, fh, indent=1, default=float)
