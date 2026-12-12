"""L1i2: cycles made of relabelings of ONE pair order and of its reverse.

Reversing a pair order acts linearly on the visible vectors (c(rev w) = T c(w),
checked to 2e-11 on random orders), and commutes with relabeling, so the
symmetry group of the problem is S_5 x Z_2.  For each S_5 orbit the 240 vectors
c(g . w), c(g . rev w) are the columns of an exact integer program (sum of
multiplicities K, vector sum 0).  Extends single_orbit.py.

  python3 analysis/l1i2/single_orbit_rev.py time_limit K [K ...] [--range r0 r1]
"""
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "l1i"))
import leakfeat as LF  # noqa: E402

fe = LF.Features(5)
Rint = np.load(os.path.join(HERE, "..", "l1i", "visible_N5.npz"))["Rint"].astype(np.int64)
phib12 = (12 * fe.phibar).round().astype(np.int64)
d = np.load(os.path.join(HERE, "classes.npz"))
C, act, orb, reps = d["C"], d["act"], d["orb"], d["reps"].astype(int)
first = np.array([np.flatnonzero(orb == o)[0] for o in range(orb.max() + 1)])
rng = np.random.default_rng(3)
hv = rng.integers(-2 ** 62, 2 ** 62, size=C.shape[1], dtype=np.int64)
with np.errstate(over="ignore"):
    h = (C * hv).sum(axis=1)
hidx = {int(x): i for i, x in enumerate(h.tolist())}


def cvec(order):
    pos = np.empty(10, int); pos[order] = np.arange(10)
    return Rint @ (12 * fe.phi_pos(pos).astype(np.int64) - phib12)


# reverse of each orbit representative -> its class
rev_cls = []
for i in first:
    c = cvec(reps[i][::-1])
    with np.errstate(over="ignore"):
        k = hidx[int((c * hv).sum())]
    assert (C[k] == c).all()
    rev_cls.append(k)
rev_cls = np.array(rev_cls)
same = int((orb[rev_cls] == np.arange(len(first))).sum())
print(f"{same} of {len(first)} orbits are mapped to themselves by reversal", flush=True)
out = {"orbits_fixed_by_reversal": same}
tl = float(sys.argv[1])
args = sys.argv[2:]
r0, r1 = 0, len(first)
if "--range" in args:
    i = args.index("--range"); r0, r1 = int(args[i + 1]), int(args[i + 2]); args = args[:i]
for K in map(int, args):
    t0 = time.time()
    feas, undec = [], []
    seen = set()
    for r, i in enumerate(first):
        if not r0 <= r < r1:
            continue
        key = tuple(sorted((r, int(orb[rev_cls[r]]))))
        if key in seen:
            continue
        seen.add(key)
        cols = np.vstack([C[act[:, i]], C[act[:, rev_cls[r]]]]).T.astype(float)   # 119 x 240
        A = np.vstack([cols, np.ones((1, 240))])
        b = np.r_[np.zeros(cols.shape[0]), K]
        res = milp(np.zeros(240), constraints=LinearConstraint(A, b, b), integrality=np.ones(240),
                   bounds=Bounds(0, K), options=dict(time_limit=tl))
        if res.status == 0:
            feas.append(r)
        elif res.status != 2:
            undec.append(r)
        with open(os.path.join(HERE, f"single_orbit_rev_K{K}_{r0}_{r1}.jsonl"), "a") as f:
            f.write(json.dumps(dict(r=r, status=int(res.status))) + "\n")
    out[K] = dict(n_pairs_of_orbits=len(seen), feasible=feas[:20], n_feasible=len(feas),
                  undecided=undec, time=round(time.time() - t0, 1))
    print(K, json.dumps(out[K]), flush=True)
json.dump(out, open(os.path.join(HERE, f"single_orbit_rev_K{'_'.join(args)}_{r0}_{r1}.json"), "w"), indent=1)
