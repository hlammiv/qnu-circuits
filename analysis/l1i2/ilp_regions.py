"""L1i2: region relaxation of the cancelling-cycle integer program.

Every leak feature involves at most 4 registers ([a before b]: 3; [a first
among a, b, c] with a nonzero nested commutator: a ~ c and b meeting a u c,
so <= 4).  Hence sum_k phi(w_k) is a linear function of the counts

  n_R(pi) = #{k : w_k restricted to the pair set R is pi}

for any family of pair sets R ("regions") such that each feature lies inside
one region; the 5 four-register subsets (6 pairs each, 720 relative orders)
suffice.  Relaxation: integer n_R(pi) >= 0, sum_pi n_R(pi) = K, marginals on
R n R' equal, plus the 119 visible equations.  Real K-cycles satisfy it, so
infeasibility proves there is no K-cycle.  Regions given by 'reg4' (the 5
four-register sets) or 'reg4+1' (each four-register set plus one pair touching
the fifth register; 20 regions of 7 pairs, 5040 orders each), 'reg4+L3' /
'reg4+L4' (the 5 four-register sets plus every set of 3 / 4 pairs that spans
all 5 registers).

  python3 analysis/l1i2/ilp_regions.py reg4|reg4+1|reg4+L3|reg4+L4 K [K ...]
  python3 analysis/l1i2/ilp_regions.py --lp reg4 K   (write ilp_regions_reg4_K{K}.lp
      in CPLEX LP format for an independent check with glpsol)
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


def regions(kind):
    out = []
    for U in itertools.combinations(range(5), 4):
        base = [k for k, p in enumerate(fe.pairs) if set(p) <= set(U)]
        if kind == "reg4+1":
            for k, p in enumerate(fe.pairs):
                if not set(p) <= set(U):
                    out.append(tuple(sorted(base + [k])))
        else:
            out.append(tuple(base))
    if kind.startswith("reg4+L"):        # plus all s-subsets of pairs spanning 5 registers
        s = int(kind[-1])
        for S in itertools.combinations(range(m), s):
            if len(set().union(*[fe.pairs[a] for a in S])) == 5:
                out.append(S)
    return out


def build(regs, K):
    var = {}
    for R in regs:
        for pi in itertools.permutations(R):
            var[(R, pi)] = len(var)
    rows, cols, vals, rhs = [], [], [], []

    def add(ent, b):
        r = len(rhs)
        for c, v in ent:
            rows.append(r); cols.append(c); vals.append(v)
        rhs.append(b)
    for R in regs:
        add([(var[(R, pi)], 1) for pi in itertools.permutations(R)], K)

    def marg(R, I, rho):
        return [(var[(R, pi)], 1) for pi in itertools.permutations(R) if tuple(x for x in pi if x in I) == rho]
    for R1, R2 in itertools.combinations(regs, 2):
        I = tuple(sorted(set(R1) & set(R2)))
        if len(I) < 2:
            continue
        for rho in itertools.permutations(I):
            add(marg(R1, I, rho) + [(c, -v) for c, v in marg(R2, I, rho)], 0)

    def home(S):
        return next(R for R in regs if set(S) <= set(R))
    feat = []
    for a, b in fe.pf:
        R = home((a, b))
        feat.append([(var[(R, pi)], 1) for pi in itertools.permutations(R) if pi.index(a) < pi.index(b)])
    for a, b, c in fe.tf:
        R = home((a, b, c))
        feat.append([(var[(R, pi)], 1) for pi in itertools.permutations(R)
                     if pi.index(a) < pi.index(b) and pi.index(a) < pi.index(c)])
    for i in range(Rint.shape[0]):
        acc = {}
        for f, ent in enumerate(feat):
            if Rint[i, f]:
                for c, v in ent:
                    acc[c] = acc.get(c, 0) + 12 * int(Rint[i, f]) * v
        add([(c, v) for c, v in acc.items() if v], K * int(Rint[i] @ phib12))
    A = coo_matrix((vals, (rows, cols)), shape=(len(rhs), len(var))).tocsr()
    return A, np.array(rhs, float), var


def write_lp(A, b, K, path):
    A = A.tocsr()
    with open(path, "w") as f:
        f.write("Minimize\n obj: 0 x0\nSubject To\n")
        for i in range(A.shape[0]):
            lo, hi = A.indptr[i], A.indptr[i + 1]
            terms = " ".join(f"{'+' if v >= 0 else '-'} {abs(int(v))} x{j}" for j, v in zip(A.indices[lo:hi], A.data[lo:hi]))
            f.write(f" c{i}: {terms} = {int(b[i])}\n")
        f.write("Bounds\n")
        for j in range(A.shape[1]):
            f.write(f" 0 <= x{j} <= {K}\n")
        f.write("General\n")
        for j in range(A.shape[1]):
            f.write(f" x{j}\n")
        f.write("End\n")


if __name__ == "__main__":
    if sys.argv[1] == "--lp":
        kind, K = sys.argv[2], int(sys.argv[3])
        A, b, _ = build(regions(kind), K)
        write_lp(A, b, K, os.path.join(HERE, f"ilp_regions_{kind}_K{K}.lp"))
        sys.exit()
    kind = sys.argv[1]
    regs = regions(kind)
    out = {}
    for K in map(int, sys.argv[2:]):
        t0 = time.time()
        A, b, var = build(regs, K)
        res = milp(np.zeros(A.shape[1]), constraints=LinearConstraint(A, b, b),
                   integrality=np.ones(A.shape[1]), bounds=Bounds(0, K),
                   options=dict(time_limit=36000, presolve=True))
        st = {0: "feasible", 2: "INFEASIBLE"}.get(res.status, f"status {res.status}: {res.message}")
        out[K] = dict(regions=kind, n_vars=A.shape[1], n_rows=A.shape[0], status=st, time=round(time.time() - t0, 1))
        print(f"{kind}, K = {K}: {A.shape[1]} vars, {A.shape[0]} rows -> {st} ({time.time() - t0:.1f} s)", flush=True)
    json.dump(out, open(os.path.join(HERE, f"ilp_regions_{kind}_K{'_'.join(sys.argv[2:])}.json"), "w"), indent=1)
