"""L1i2: polyhedral exclusion of K-cycles, one S_5 orbit at a time, with
exact integer certificates.

WLOG (relabel the cycle) a K-cycle contains the representative class c_r of
its smallest orbit index r, and its other K - 1 classes lie in orbits >= r.
Then sum_{k=2}^{K} c_k = -c_r, so for every vector u

    -u.c_r <= (K - 1) max_{i: orbit(i) >= r} u.c_i.

An integer u violating this excludes orbit r.  u is found by a cutting-plane
LP (maximise t: -u.c_r - (K-1) z >= t, z >= u.c_i for the classes generated
so far, |u|_inf <= 1; the most violated classes are added each round), then
scaled to integers and checked exactly (int64) against ALL allowed classes.
Orbits without a certificate are written out as survivors.

  python3 analysis/l1i2/lp_cert.py K r_start r_stop
"""
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
K, r0, r1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
d = np.load(os.path.join(HERE, "classes.npz"))
C, orb = d["C"], d["orb"]
order = np.argsort(orb, kind="stable")
Cs = C[order]                                    # classes sorted by orbit
os_ = orb[order]
start = np.searchsorted(os_, np.arange(orb.max() + 2))
first = np.array([np.flatnonzero(orb == o)[0] for o in range(orb.max() + 1)])
Csf = Cs.astype(float)
D = C.shape[1]


def certify(r):
    cr = C[first[r]].astype(float)
    Ca = Csf[start[r]:]
    Cai = Cs[start[r]:]
    # initial active set: classes extreme along random directions
    rng = np.random.default_rng(r)
    act = set()
    for _ in range(8):
        v = rng.standard_normal(D)
        act.add(int(np.argmax(Ca @ v)))
    act.add(int(np.argmax(-(Ca @ cr))))
    act.add(int(np.argmax(Ca @ cr)))
    for it in range(400):
        A_idx = np.array(sorted(act))
        # variables: u (D), z, t ; maximise t
        nA = len(A_idx)
        A_ub = np.zeros((nA + 1, D + 2))
        A_ub[:nA, :D] = Ca[A_idx]; A_ub[:nA, D] = -1             # u.c_i - z <= 0
        A_ub[nA, :D] = cr; A_ub[nA, D] = K - 1; A_ub[nA, D + 1] = 1  # u.c_r + (K-1) z + t <= 0
        b_ub = np.zeros(nA + 1)
        cost = np.zeros(D + 2); cost[D + 1] = -1
        bounds = [(-1, 1)] * D + [(None, None), (None, 1e6)]
        res = linprog(cost, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        u, z, t = res.x[:D], res.x[D], res.x[D + 1]
        vals = Ca @ u
        zmax = vals.max()
        if t <= 1e-9:                                # LP says: no separating u (survivor)
            return None, it
        if zmax <= z + 1e-9:
            break
        new = np.argsort(-vals)[:30]
        act.update(int(i) for i in new if vals[i] > z + 1e-9)
    # exact check with integer u
    for scale in (1e4, 1e5, 1e6, 1e7):
        ui = np.rint(u * scale).astype(np.int64)
        lhs = int(ui @ C[first[r]]) + (K - 1) * int((Cai @ ui).max())
        if lhs < 0:
            return ui, it
    return None, it


log = os.path.join(HERE, f"lp_cert_K{K}_{r0}_{r1}.jsonl")
done = set()
if os.path.exists(log):
    done = {json.loads(l)["r"] for l in open(log)}
for r in range(r0, min(r1, len(first))):
    if r in done:
        continue
    t0 = time.time()
    u, it = certify(r)
    rec = dict(r=r, excluded=u is not None, iters=it, time=round(time.time() - t0, 2))
    if u is not None:
        rec["u"] = u.tolist()
    with open(log, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "u"}), flush=True)
