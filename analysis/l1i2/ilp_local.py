"""L1i2: local-marginal integer relaxation of the cancelling-cycle condition.

A cycle w_1..w_K cancels the dt^3 leak iff R (sum_k phi(w_k) - K phibar) = 0
(../l1i/leakfeat.py, ../l1i/lattice.py).  Every feature depends only on the
relative order of at most 3 of the 10 pairs ([a before b]; [a first among a,
b, c]).  So sum_k phi(w_k) is a linear function of the counts

  n_T(pi) = #{k : w_k orders the pair set T as pi},   |T| = s,

for any s >= 3.  Relaxation (level s): integer n_T(pi) >= 0 for every s-subset
T of the 10 pairs and pi in Sym(T), sum_pi n_T(pi) = K, marginals on common
(s-1)-subsets agreeing, plus the 119 visible equations.  Real cycles satisfy
it, so infeasibility at level s proves that no K-step cycle exists.  Level s
uses C(10, s) s! variables (s = 3: 720, s = 4: 5040, s = 5: 30240).

  python3 analysis/l1i2/ilp_local.py s K [K ...]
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


def build(s, K):
    subsets = list(itertools.combinations(range(m), s))
    var = {}                                    # (T, pi) -> column
    for T in subsets:
        for pi in itertools.permutations(T):
            var[(T, pi)] = len(var)
    nv = len(var)
    rows, cols, vals, rhs = [], [], [], []
    r = 0

    def add(entries, b):
        nonlocal r
        for c, v in entries:
            rows.append(r); cols.append(c); vals.append(v)
        rhs.append(b); r += 1
    # normalisation
    for T in subsets:
        add([(var[(T, pi)], 1) for pi in itertools.permutations(T)], K)
    # marginal consistency: for each (s-1)-subset U and each pair of s-sets
    # T1, T2 containing it (chain T_first, T_j), marginals agree
    by_sub = {}
    for T in subsets:
        for U in itertools.combinations(T, s - 1):
            by_sub.setdefault(U, []).append(T)

    def marg(T, U, rho):                        # n_T restricted to order rho on U
        return [(var[(T, pi)], 1) for pi in itertools.permutations(T)
                if tuple(x for x in pi if x in U) == rho]
    for U, Ts in by_sub.items():
        for rho in itertools.permutations(U):
            e0 = marg(Ts[0], U, rho)
            for T in Ts[1:]:
                add(e0 + [(c, -v) for c, v in marg(T, U, rho)], 0)
    # features as linear forms in the counts (use any s-set containing the
    # feature's pairs)
    def container(S):
        S = set(S)
        rest = [x for x in range(m) if x not in S]
        return tuple(sorted(S | set(rest[:s - len(S)])))
    feat = []                                   # list of [(col, 1)]
    for a, b in fe.pf:
        T = container((a, b))
        feat.append([(var[(T, pi)], 1) for pi in itertools.permutations(T) if pi.index(a) < pi.index(b)])
    for a, b, c in fe.tf:
        T = container((a, b, c))
        feat.append([(var[(T, pi)], 1) for pi in itertools.permutations(T)
                     if pi.index(a) < pi.index(b) and pi.index(a) < pi.index(c)])
    for i in range(Rint.shape[0]):
        acc = {}
        for f, ent in enumerate(feat):
            if Rint[i, f]:
                for c, v in ent:
                    acc[c] = acc.get(c, 0) + 12 * Rint[i, f] * v
        add([(c, v) for c, v in acc.items() if v], int(K * (Rint[i] @ phib12)))
    A = coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
    return A, np.array(rhs, float), var


if __name__ == "__main__":
    s = int(sys.argv[1])
    out = {}
    for K in map(int, sys.argv[2:]):
        t0 = time.time()
        A, b, var = build(s, K)
        res = milp(np.zeros(A.shape[1]), constraints=LinearConstraint(A, b, b),
                   integrality=np.ones(A.shape[1]), bounds=Bounds(0, K),
                   options=dict(time_limit=20000, presolve=True))
        st = {0: "feasible", 2: "INFEASIBLE"}.get(res.status, f"status {res.status}: {res.message}")
        out[K] = dict(level=s, n_vars=A.shape[1], n_rows=A.shape[0], status=st, time=round(time.time() - t0, 1))
        print(f"level s = {s}, K = {K}: {A.shape[1]} vars, {A.shape[0]} rows -> {st} ({time.time() - t0:.1f} s)", flush=True)
    json.dump(out, open(os.path.join(HERE, f"ilp_local_s{s}.json"), "w"), indent=1)
