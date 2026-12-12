"""L1i2: exact integer program for a K-step cancelling cycle, in region form.

Per order k: binaries y[k, a, b] = [pair a before pair b] (a < b, 45, with
transitivity) and v[k, U, pi] = [order k restricted to the 6 pairs inside the
four-register set U is pi] (5 x 720), linked by
sum_{pi: a before b} v[k, U, pi] = y[k, a, b] for a, b inside U.  The leak
features are linear in v (ilp_regions.py), so the 119 visible equations are
linear.  This is exact (every feasible point is K genuine pair orders), and its
aggregate sum_k v[k] is a solution of the region relaxation (ilp_regions.py).

Symmetry breaking: pair (0,1) first in order 1; orders sorted by the rank of
pair (0,1).  Optionally the aggregate counts are fixed (realisability of a
region-relaxation solution) and/or order 1 is fixed.

  python3 analysis/l1i2/ilp_exact.py K [time_limit_s]
"""
import itertools
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

import ilp_regions as IR

HERE = os.path.dirname(os.path.abspath(__file__))
fe, m, Rint, phib12 = IR.fe, IR.m, IR.Rint, IR.phib12
PP = list(itertools.combinations(range(m), 2))
REGS = IR.regions("reg4")
PERMS = {R: list(itertools.permutations(R)) for R in REGS}


def region_features():
    """visible coefficient of v[U, pi]: matrix (119, sum_U 720) (integers)."""
    cols = [(R, pi) for R in REGS for pi in PERMS[R]]
    cidx = {c: i for i, c in enumerate(cols)}
    F = np.zeros((fe.F, len(cols)), np.int64)

    def home(S):
        return next(R for R in REGS if set(S) <= set(R))
    for f, (a, b) in enumerate(fe.pf):
        R = home((a, b))
        for pi in PERMS[R]:
            if pi.index(a) < pi.index(b):
                F[f, cidx[(R, pi)]] = 1
    for t, (a, b, c) in enumerate(fe.tf):
        R = home((a, b, c))
        for pi in PERMS[R]:
            if pi.index(a) < pi.index(b) and pi.index(a) < pi.index(c):
                F[len(fe.pf) + t, cidx[(R, pi)]] = 1
    return cols, cidx, 12 * (Rint @ F)


def build(K, counts=None, fix=None, sym=True):
    cols, cidx, W = region_features()
    nvy, nvv = len(PP), len(cols)
    per = nvy + nvv
    yv = lambda k, a, b: k * per + PP.index((a, b))           # noqa: E731
    vv = lambda k, j: k * per + nvy + j                        # noqa: E731
    rows, cc, vals, lo, hi = [], [], [], [], []

    def add(ent, l, h):
        r = len(lo)
        for c, v in ent:
            rows.append(r); cc.append(c); vals.append(v)
        lo.append(l); hi.append(h)
    for k in range(K):
        for a, b, c in itertools.combinations(range(m), 3):
            add([(yv(k, a, b), 1), (yv(k, b, c), 1), (yv(k, a, c), -1)], 0, 1)
        for R in REGS:
            add([(vv(k, cidx[(R, pi)]), 1) for pi in PERMS[R]], 1, 1)
            for a, b in itertools.combinations(R, 2):
                add([(vv(k, cidx[(R, pi)]), 1) for pi in PERMS[R] if pi.index(a) < pi.index(b)]
                    + [(yv(k, a, b), -1)], 0, 0)
    if fix is not None:
        pos = {a: i for i, a in enumerate(fix)}
        for a, b in PP:
            v = 1 if pos[a] < pos[b] else 0
            add([(yv(0, a, b), 1)], v, v)
    elif sym:
        for b in range(1, m):
            add([(yv(0, 0, b), 1)], 1, 1)
    if sym:
        for k in range(0 if fix is None else 1, K - 1):
            add([(yv(k, 0, b), 1) for b in range(1, m)] + [(yv(k + 1, 0, b), -1) for b in range(1, m)], 0, np.inf)
    for i in range(W.shape[0]):
        rhs = K * int(Rint[i] @ phib12)
        nz = np.flatnonzero(W[i])
        add([(vv(k, j), int(W[i, j])) for k in range(K) for j in nz], rhs, rhs)
    if counts is not None:
        for j, n in enumerate(counts):
            add([(vv(k, j), 1) for k in range(K)], n, n)
    A = coo_matrix((vals, (rows, cc)), shape=(len(lo), K * per)).tocsr()
    return A, np.array(lo, float), np.array(hi, float), yv


def decode(x, yv, K):
    orders = []
    for k in range(K):
        wins = np.zeros(m, int)
        for a, b in PP:
            wins[a if x[yv(k, a, b)] > 0.5 else b] += 1
        orders.append([fe.pairs[a] for a in np.argsort(-wins)])
    return orders


def check(orders):
    K = len(orders)
    tot = sum(fe.phi(o) for o in orders)
    return float(np.abs(Rint @ (12 * tot - 12 * K * fe.phibar)).max())


def solve(A, lo, hi, tl, disp=False):
    return milp(np.zeros(A.shape[1]), constraints=LinearConstraint(A, lo, hi),
                integrality=np.ones(A.shape[1]), bounds=Bounds(0, 1),
                options=dict(time_limit=tl, disp=disp, presolve=True))


if __name__ == "__main__":
    K = int(sys.argv[1])
    tl = float(sys.argv[2]) if len(sys.argv) > 2 else 86400
    t0 = time.time()
    A, lo, hi, yv = build(K)
    print(f"K = {K}: {A.shape[1]} binaries, {A.shape[0]} rows", flush=True)
    res = solve(A, lo, hi, tl, disp=True)
    out = dict(K=K, n_vars=A.shape[1], n_rows=A.shape[0], status=int(res.status),
               message=res.message, time=round(time.time() - t0, 1))
    if res.status == 0:
        o = decode(res.x, yv, K)
        out["orders"] = o; out["exact_residual_max"] = check(o)
    print(json.dumps(out), flush=True)
    json.dump(out, open(os.path.join(HERE, f"ilp_exact_K{K}.json"), "w"), indent=1)

