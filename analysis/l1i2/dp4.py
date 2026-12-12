"""L1i2: zero-sum test of K = 3, 6, 9 in the 4-dimensional isotypic component
of the visible vectors (labelled (2111) in the feature representation; it is
the (41) of the leaked state in the l1i labels).  Exact integer DP on sets of
reachable partial sums S_k = S_{k-1} + V, encoded as int64 keys; 0 in S_K
iff S_a meets -S_{K-a}.

  python3 analysis/l1i2/dp4.py > analysis/l1i2/dp4.out
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "l1i"))
import leakfeat as LF  # noqa: E402

d = np.load(os.path.join(HERE, "classes.npz"))
C, act, perms = d["C"], d["act"], d["perms"]
M = len(C)
Cf = C.astype(float)
rng = np.random.default_rng(0)
sub = rng.choice(M, 4000, replace=False)
pinv = np.linalg.pinv(Cf[sub])
ct = [LF.cycle_type(tuple(p)) for p in perms]
ch = LF.S5_CHI["(2111)"]
Pi = 0
for g in range(len(perms)):
    Pi = Pi + ch[LF.S5_CLASSES.index(ct[g])] * (pinv @ Cf[act[g, sub]]).T
Pi *= ch[0] / 120
r = int(round(np.trace(Pi)))
Y = Cf @ Pi.T
import scipy.linalg as sl  # noqa: E402
_, _, piv = sl.qr(Y[sub], pivoting=True, mode="economic")
piv = np.sort(piv[:r])
Yp = Y[:, piv]
L = next(L for L in range(1, 1000) if np.abs(Yp[sub] * L - np.rint(Yp[sub] * L)).max() < 1e-6)
P = np.rint(Yp * L).astype(np.int64)
assert np.abs(Yp * L - P).max() < 1e-6
V = np.unique(P, axis=0)
lo, hi = V.min(0), V.max(0)
print(f"dim {r}, scale {L}, {len(V)} distinct values, coordinate ranges {list(zip(lo.tolist(), hi.tolist()))}", flush=True)
KMAX = 5
B = 9 * (np.maximum(-lo, hi)) * 2 + 1          # box side for |sums| of up to 9 terms
off = (B - 1) // 2
mult = np.array([1, B[0], B[0] * B[1], B[0] * B[1] * B[2]], dtype=np.int64)
assert np.prod(B.astype(float)) < 9e18


def enc(X):
    return ((X + off) * mult).sum(-1)


Venc = enc(V)
dV = (V * mult).sum(-1)                         # shift in key space
S = {1: np.unique(Venc)}
t0 = time.time()
for k in range(2, KMAX + 1):
    prev = S[k - 1]
    parts = []
    step = max(1, int(2e7 // len(prev)))
    for i in range(0, len(dV), step):
        parts.append(np.unique((prev[None, :] + dV[i:i + step, None]).ravel()))
        if sum(map(len, parts)) > 3e8:
            parts = [np.unique(np.concatenate(parts))]
    S[k] = np.unique(np.concatenate(parts))
    print(f"|S_{k}| = {len(S[k])} ({time.time() - t0:.0f} s)", flush=True)
zero = enc(np.zeros(4, np.int64))


def neg(keys):                                  # key of -x
    return 2 * zero - keys


res = {}
for K, (a, b) in {3: (1, 2), 6: (3, 3), 9: (4, 5)}.items():
    res[K] = bool(np.intersect1d(S[a], neg(S[b])).size)
    print(f"K = {K}: zero sum reachable in the 4-dim component: {res[K]}", flush=True)
json.dump(dict(dim=r, scale=L, n_values=len(V), sizes={k: int(len(v)) for k, v in S.items()},
               zero_reachable=res), open(os.path.join(HERE, "dp4.json"), "w"), indent=1)
