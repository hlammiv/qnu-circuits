"""L1i2: cycles made of relabelings of ONE pair order (any multiset of K
elements of S_5, not necessarily a subgroup).  For each of the 4524 S_5
orbits of visible classes the 120 relabelings are the columns; integer
multiplicities n_g >= 0 with sum n_g = K and sum n_g c(g . w) = 0 (exact
integer ILP, 120 variables, HiGHS).  K = 12 contains the A_4 solutions
(control).

  python3 analysis/l1i2/single_orbit.py K [K ...]
"""
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

HERE = os.path.dirname(os.path.abspath(__file__))
d = np.load(os.path.join(HERE, "classes.npz"))
C, act, orb = d["C"], d["act"], d["orb"]
first = np.array([np.flatnonzero(orb == o)[0] for o in range(orb.max() + 1)])
out = {}
for K in map(int, sys.argv[1:]):
    t0 = time.time()
    feas, undec = [], []
    for r, i in enumerate(first):
        cols = C[act[:, i]].T.astype(float)               # 119 x 120
        A = np.vstack([cols, np.ones((1, 120))])
        b = np.r_[np.zeros(cols.shape[0]), K]
        res = milp(np.zeros(120), constraints=LinearConstraint(A, b, b), integrality=np.ones(120),
                   bounds=Bounds(0, K), options=dict(time_limit=600))
        if res.status == 0:
            n = np.rint(res.x).astype(int)
            assert not (n @ C[act[:, i]]).any()
            feas.append(dict(r=r, perms=np.flatnonzero(n).tolist(), mult=n[n > 0].tolist()))
        elif res.status != 2:
            undec.append(r)
    out[K] = dict(n_orbits=len(first), n_feasible_orbits=len(feas), undecided=undec,
                  examples=feas[:5], time=round(time.time() - t0, 1))
    print(K, json.dumps({k: v for k, v in out[K].items() if k != "examples"}), flush=True)
json.dump(out, open(os.path.join(HERE, f"single_orbit_K{'_'.join(sys.argv[1:])}.json"), "w"), indent=1)
