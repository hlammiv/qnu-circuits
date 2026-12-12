"""L1i2: region relaxation split by the S_5 orbit of one order.

Any K-cycle can be relabeled so that it contains the representative order of
orbit r (classes.npz), for some r in 0..4523.  For each r: the reg4 (or
reg4+L3) relaxation (ilp_regions.py) with n_R(w_r|R) >= 1 for every region R.
'INFEASIBLE' for every r proves there is no K-cycle; the surviving r are
passed to the exact test (ilp_orbits.py).

  python3 analysis/l1i2/orbit_relax.py K kind r_start r_stop
"""
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

import ilp_regions as IR

HERE = os.path.dirname(os.path.abspath(__file__))
K, kind, r0, r1 = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
d = np.load(os.path.join(HERE, "classes.npz"))
reps, orb = d["reps"].astype(int), d["orb"]
first = np.array([np.flatnonzero(orb == o)[0] for o in range(orb.max() + 1)])
regs = IR.regions(kind)
A, b, var = IR.build(regs, K)
log = os.path.join(HERE, f"orbit_relax_K{K}_{kind}_{r0}_{r1}.jsonl")
done = set()
if os.path.exists(log):
    done = {json.loads(l)["r"] for l in open(log)}
for r in range(r0, min(r1, len(first))):
    if r in done:
        continue
    t0 = time.time()
    order = reps[first[r]]
    pos = {a: i for i, a in enumerate(order)}
    lb = np.zeros(A.shape[1])
    for R in regs:                                      # every region sees order w_r once
        pi = tuple(sorted(R, key=lambda a: pos[a]))
        lb[var[(R, pi)]] = 1
    res = milp(np.zeros(A.shape[1]), constraints=LinearConstraint(A, b, b),
               integrality=np.ones(A.shape[1]), bounds=Bounds(lb, K), options=dict(time_limit=3600))
    rec = dict(r=r, status=int(res.status), time=round(time.time() - t0, 2))
    with open(log, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
