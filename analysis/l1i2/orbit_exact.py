"""L1i2: exact test of the orbits that survive the relaxation (orbit_relax.py).

For each surviving orbit r: the exact region-form ILP (ilp_exact.py) with
order 1 fixed to the representative order of orbit r and K - 1 free orders.

  python3 analysis/l1i2/orbit_exact.py K relax_log.jsonl [time_limit_s]
"""
import json
import os
import sys
import time

import numpy as np

import ilp_exact as E

HERE = os.path.dirname(os.path.abspath(__file__))
K, relax = int(sys.argv[1]), sys.argv[2]
tl = float(sys.argv[3]) if len(sys.argv) > 3 else 36000
d = np.load(os.path.join(HERE, "classes.npz"))
reps, orb = d["reps"].astype(int), d["orb"]
first = np.array([np.flatnonzero(orb == o)[0] for o in range(orb.max() + 1)])
surv = sorted({json.loads(l)["r"] for l in open(relax) if json.loads(l)["status"] != 2})
log = os.path.join(HERE, f"orbit_exact_K{K}.jsonl")
done = set()
if os.path.exists(log):
    done = {json.loads(l)["r"] for l in open(log)}
print(f"{len(surv)} surviving orbits", flush=True)
for r in surv:
    if r in done:
        continue
    t0 = time.time()
    A, lo, hi, yv = E.build(K, fix=[int(a) for a in reps[first[r]]])
    res = E.solve(A, lo, hi, tl)
    rec = dict(r=r, status=int(res.status), time=round(time.time() - t0, 1))
    if res.status == 0:
        o = E.decode(res.x, yv, K); rec["orders"] = o; rec["residual"] = E.check(o)
    with open(log, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
