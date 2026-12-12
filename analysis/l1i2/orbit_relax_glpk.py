"""L1i2: independent check of orbit_relax.py with a second MILP solver (GLPK,
through Sage's MixedIntegerLinearProgram; the model is built once and only the
lower bounds change per orbit).

  sage -python analysis/l1i2/orbit_relax_glpk.py K r_start r_stop
"""
import json
import os
import sys
import time

import numpy as np
from sage.all import MixedIntegerLinearProgram
from sage.numerical.mip import MIPSolverException

import ilp_regions as IR

HERE = os.path.dirname(os.path.abspath(__file__))
K, r0, r1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
d = np.load(os.path.join(HERE, "classes.npz"))
reps, orb = d["reps"].astype(int), d["orb"]
first = np.array([np.flatnonzero(orb == o)[0] for o in range(orb.max() + 1)])
regs = IR.regions("reg4")
A, b, var = IR.build(regs, K)
A = A.tocsr()
p = MixedIntegerLinearProgram(solver="GLPK", maximization=False)
x = p.new_variable(integer=True, nonnegative=True)
n = A.shape[1]
for j in range(n):
    p.set_max(x[j], K)
for i in range(A.shape[0]):
    lo, hi = A.indptr[i], A.indptr[i + 1]
    p.add_constraint(p.sum(int(v) * x[int(j)] for j, v in zip(A.indices[lo:hi], A.data[lo:hi])) == int(b[i]))
p.set_objective(None)
log = os.path.join(HERE, f"orbit_relax_glpk_K{K}_{r0}_{r1}.jsonl")
prev = []
with open(log, "w") as f:
    for r in range(r0, min(r1, len(first))):
        t0 = time.time()
        for j in prev:
            p.set_min(x[j], 0)
        order = reps[first[r]]
        pos = {a: i for i, a in enumerate(order)}
        prev = [var[(R, tuple(sorted(R, key=lambda a: pos[a])))] for R in regs[:5]]
        for j in prev:
            p.set_min(x[j], 1)
        try:
            p.solve()
            st = "feasible"
        except MIPSolverException:
            st = "infeasible"
        rec = dict(r=r, status=st, time=round(time.time() - t0, 2))
        f.write(json.dumps(rec) + "\n"); f.flush()
        print(json.dumps(rec), flush=True)
