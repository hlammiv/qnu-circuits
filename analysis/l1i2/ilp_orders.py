"""L1i2: exact integer program for a K-step cancelling cycle at N = 5.

Unknowns: K linear orders of the 10 register pairs, as binaries
y[k, a, b] = [pair a before pair b in order k] (a < b), with transitivity
0 <= y_ab + y_bc - y_ac <= 1, and z[k, f] = y_ab y_ac for each triple
feature f = (a; b, c) ([a first among a, b, c]; exact linearisation).  The
cycle cancels the dt^3 leak iff the 119 visible equations
Rint (12 sum_k phi(w_k) - 12 K phibar) = 0 hold (../l1i/lattice.py).

Symmetry breaking (valid WLOG): by S_5 relabeling, pair (0,1) is first in
order 1; the orders are sorted by the rank of pair (0,1), non-increasing.
Solver: HiGHS via scipy.optimize.milp.  Feasible solutions are checked
exactly against the features of the decoded orders.

  python3 analysis/l1i2/ilp_orders.py K [time_limit_s] [threads]
"""
import itertools
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "l1i"))
import leakfeat as LF  # noqa: E402

fe = LF.Features(5)
m = len(fe.pairs)
Rint = np.load(os.path.join(HERE, "..", "l1i", "visible_N5.npz"))["Rint"].astype(np.int64)
phib12 = (12 * fe.phibar).round().astype(np.int64)
PP = list(itertools.combinations(range(m), 2))          # 45 (a < b)


def build(K, fix=None):
    yv = {}
    for k in range(K):
        for a, b in PP:
            yv[(k, a, b)] = len(yv)
    zv = {}
    for k in range(K):
        for f in range(len(fe.tf)):
            zv[(k, f)] = len(yv) + len(zv)
    nv = len(yv) + len(zv)
    rows, cols, vals, lo, hi = [], [], [], [], []

    def add(ent, l, h):
        r = len(lo)
        for c, v in ent:
            rows.append(r); cols.append(c); vals.append(v)
        lo.append(l); hi.append(h)

    def before(k, a, b):        # [a before b] as (const, [(col, coef)])
        return (0, [(yv[(k, a, b)], 1)]) if a < b else (1, [(yv[(k, b, a)], -1)])
    for k in range(K):
        for a, b, c in itertools.combinations(range(m), 3):
            add([(yv[(k, a, b)], 1), (yv[(k, b, c)], 1), (yv[(k, a, c)], -1)], 0, 1)
        for f, (a, b, c) in enumerate(fe.tf):
            z = zv[(k, f)]
            for x in (b, c):
                c0, e = before(k, a, x)                 # z <= [a<x]
                add([(z, 1)] + [(cc, -v) for cc, v in e], -np.inf, c0)
            c1, e1 = before(k, a, b)
            c2, e2 = before(k, a, c)                     # z >= [a<b] + [a<c] - 1
            add([(z, 1)] + [(cc, -v) for cc, v in e1 + e2], c1 + c2 - 1, np.inf)
    # symmetry breaking
    if fix is None:
        for b in range(1, m):
            add([(yv[(0, 0, b)], 1)], 1, 1)              # pair index 0 = (0,1) first in order 1
    else:                                                # order 1 fixed (pair-index order)
        pos = {a: i for i, a in enumerate(fix)}
        for a, b in PP:
            v = 1 if pos[a] < pos[b] else 0
            add([(yv[(0, a, b)], 1)], v, v)
    for k in range(0 if fix is None else 1, K - 1):
        add([(yv[(k, 0, b)], 1) for b in range(1, m)] + [(yv[(k + 1, 0, b)], -1) for b in range(1, m)], 0, np.inf)
    # visible equations: sum_f Rint[i,f] 12 F_f = K Rint[i] . phib12
    for i in range(Rint.shape[0]):
        acc, const = {}, 0
        for f, (a, b) in enumerate(fe.pf):
            if Rint[i, f]:
                for k in range(K):
                    acc[yv[(k, a, b)]] = acc.get(yv[(k, a, b)], 0) + 12 * int(Rint[i, f])
        for t in range(len(fe.tf)):
            f = len(fe.pf) + t
            if Rint[i, f]:
                for k in range(K):
                    acc[zv[(k, t)]] = acc.get(zv[(k, t)], 0) + 12 * int(Rint[i, f])
        rhs = K * int(Rint[i] @ phib12) - const
        add(list(acc.items()), rhs, rhs)
    A = coo_matrix((vals, (rows, cols)), shape=(len(lo), nv)).tocsr()
    return A, np.array(lo, float), np.array(hi, float), yv


def decode(x, yv, K):
    orders = []
    for k in range(K):
        wins = np.zeros(m, int)              # number of pairs after a
        for a, b in PP:
            if x[yv[(k, a, b)]] > 0.5:
                wins[a] += 1
            else:
                wins[b] += 1
        orders.append([fe.pairs[a] for a in np.argsort(-wins)])
    return orders


if __name__ == "__main__":
    K = int(sys.argv[1])
    tl = float(sys.argv[2]) if len(sys.argv) > 2 else 36000
    thr = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    t0 = time.time()
    A, lo, hi, yv = build(K)
    print(f"K = {K}: {A.shape[1]} binaries, {A.shape[0]} rows", flush=True)
    res = milp(np.zeros(A.shape[1]), constraints=LinearConstraint(A, lo, hi),
               integrality=np.ones(A.shape[1]), bounds=Bounds(0, 1),
               options=dict(time_limit=tl, disp=True, presolve=True))
    out = dict(K=K, n_vars=A.shape[1], n_rows=A.shape[0], status=int(res.status),
               message=res.message, time=round(time.time() - t0, 1))
    if res.status == 0:
        orders = decode(res.x, yv, K)
        tot = sum(fe.phi(o) for o in orders)
        resid = Rint @ (12 * tot - 12 * K * fe.phibar)
        out["orders"] = orders
        out["exact_residual_max"] = float(np.abs(resid).max())
    print(json.dumps(out), flush=True)
    json.dump(out, open(os.path.join(HERE, f"ilp_orders_K{K}.json"), "w"), indent=1)
