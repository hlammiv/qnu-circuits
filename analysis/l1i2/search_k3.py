"""L1i2 step 2: exhaustive K = 3 search.  A 3-step cycle cancels the dt^3 leak
iff c1 + c2 + c3 = 0 for three visible vectors (classes.npz).  By S_5
relabeling we may take c1 to be the first class of its orbit; c2 runs over all
classes and -(c1 + c2) is looked up (random linear hash mod 2^64, hits checked
exactly).

  python3 analysis/l1i2/search_k3.py > analysis/l1i2/search_k3.out
"""
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
d = np.load(os.path.join(HERE, "classes.npz"))
C, orb = d["C"], d["orb"]
M = len(C)
rng = np.random.default_rng(11)
hv = rng.integers(-2 ** 62, 2 ** 62, size=C.shape[1], dtype=np.int64)
with np.errstate(over="ignore"):
    h = (C * hv).sum(axis=1)
order = np.argsort(h)
hs = h[order]
reps = np.array([np.flatnonzero(orb == o)[0] for o in range(orb.max() + 1)])
t0 = time.time()
hits, cand = [], 0
for i in reps:
    with np.errstate(over="ignore"):
        tgt = -(h[i] + h)
    k = np.searchsorted(hs, tgt)
    k[k == M] = 0
    ok = hs[k] == tgt
    cand += int(ok.sum())
    for j in np.flatnonzero(ok):
        l = order[k[j]]
        if not (C[i] + C[j] + C[l]).any():
            hits.append(sorted((int(i), int(j), int(l))))
hits = sorted(set(map(tuple, hits)))
print(f"M = {M} classes, {len(reps)} orbit representatives; hash candidates {cand}; "
      f"exact K = 3 solutions (c1 an orbit rep): {len(hits)}  ({time.time() - t0:.0f} s)")
json.dump(dict(M=M, n_orbits=len(reps), hash_candidates=cand, solutions=hits),
          open(os.path.join(HERE, "search_k3.json"), "w"), indent=1)
