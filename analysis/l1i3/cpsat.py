"""L1i3: is there a 9-step cancelling cycle at N = 5?  CP-SAT search.

Same condition and the same exact model as ../l1i2/ilp_orders.py: K pair
orders w_1..w_K of the 10 register pairs cancel the dt^3 leak iff the 119
visible equations Rint (12 sum_k phi(w_k) - 12 K phibar) = 0 hold
(../l1i/leakfeat.py, ../l1i/lattice.py).  Here the model goes to a CP-SAT
solver (OR-Tools), which proves infeasibility by clause learning rather than
by LP branch and bound.

One order = 45 tournament literals y[a, b] = [pair a before pair b] (a < b)
with transitivity clauses; triple features z = [a before b] and [a before c].

  form tour  as above (every linear order: ~6.7 orders per commutation class).
  form lex   plus the lexicographic normal form of the commutation class
             (Anisimov-Knuth: no factor b u a with a < b and a commuting with
             b and with every letter of u), so each class has exactly one
             order.  c(w) depends only on the class (l1i2, section 1), so this
             is WLOG and removes the within-class degeneracy.

Symmetry breaking (WLOG): order 1 is fixed (--fix r: the representative of
S_5 orbit r in ../l1i2/classes.npz) or, without --fix, pair 0 = (0,1) comes
first in order 1 (S_5 relabeling); orders 2..K are sorted by their 45 literals
read as a binary number (a cycle is a multiset).  Every solution is decoded
and checked exactly with the integer features.

  python3 analysis/l1i3/cpsat.py count [--form f]          number of orders the model admits (K = 1, no equations)
  python3 analysis/l1i3/cpsat.py solve K [--form lex|tour] [--fix r] [--time s] [--workers w] [--log]
  python3 analysis/l1i3/cpsat.py control nfix [--form f]   K = 12 control: a known A_4 cycle with nfix orders fixed
Needs ortools on PYTHONPATH; --fix needs ../l1i2/classes.npz (from ../l1i2/classes.py).
"""
import itertools
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
L1I = os.path.join(HERE, "..", "l1i")
L1I2 = os.path.join(HERE, "..", "l1i2")
sys.path.insert(0, L1I)
import leakfeat as LF  # noqa: E402

N = 5
fe = LF.Features(N)
m = len(fe.pairs)                                        # 10 pairs
Rint = np.load(os.path.join(L1I, "visible_N5.npz"))["Rint"].astype(np.int64)
phib12 = (12 * fe.phibar).round().astype(np.int64)
PP = list(itertools.combinations(range(m), 2))           # 45
ADJ = {a: set() for a in range(m)}                       # overlapping pairs (do not commute)
for _a, _b in fe.pf:
    ADJ[_a].add(_b); ADJ[_b].add(_a)


def exact_c(orders):
    """visible vectors of explicit orders (rows: pair-index sequences)"""
    pos = np.argsort(np.asarray(orders), axis=1)
    phi = np.rint(fe.phi_pos(pos)).astype(np.int64)
    return (12 * phi - phib12) @ Rint.T


def build(K, form, fix=None, equations=True):
    from ortools.sat.python import cp_model
    md = cp_model.CpModel()
    lits = []                                         # per order: the 45 tournament literals
    tot = [[] for _ in range(Rint.shape[0])]          # (coef, literal) terms of the summed visible vector
    const = np.zeros(Rint.shape[0], dtype=np.int64)
    for k in range(K):
        y = {(a, b): md.NewBoolVar(f"y{k}_{a}_{b}") for a, b in PP}
        for a, b, c in itertools.combinations(range(m), 3):
            md.AddBoolOr([y[a, b].Not(), y[b, c].Not(), y[a, c]])
            md.AddBoolOr([y[a, b], y[b, c], y[a, c].Not()])

        def bef(a, b):
            return y[a, b] if a < b else y[b, a].Not()

        def and2(l1, l2):
            z = md.NewBoolVar("")
            md.AddImplication(z, l1); md.AddImplication(z, l2)
            md.AddBoolOr([l1.Not(), l2.Not(), z])
            return z
        if form == "lex" and k >= (0 if fix is None else len(fix)):
            # if b is before a (a < b, disjoint pairs), some c overlapping a lies between them
            for a, b in PP:
                if b not in ADJ[a]:
                    md.AddBoolOr([bef(a, b)] + [and2(bef(b, c), bef(c, a)) for c in sorted(ADJ[a])])
        phis = [bef(a, b) for a, b in fe.pf] + [and2(bef(a, b), bef(a, c)) for a, b, c in fe.tf]
        W = 12 * Rint                                  # 12 Rint phi - Rint phib12
        for i in range(Rint.shape[0]):
            for f in np.flatnonzero(W[i]):
                tot[i].append((int(W[i, f]), phis[f]))
        const -= Rint @ phib12
        lits.append([y[p] for p in PP])
    if equations:
        for i in range(Rint.shape[0]):
            if not tot[i]:
                assert const[i] == 0
                continue
            g = 0
            for cf, _ in tot[i]:
                g = math.gcd(g, cf)
            assert const[i] % g == 0
            md.Add(sum((cf // g) * v for cf, v in tot[i]) == -int(const[i]) // g)
    nfix = 0 if fix is None else len(fix)
    for k, w in enumerate(fix or []):
        pos = np.argsort(np.asarray(w))
        for (a, b), v in zip(PP, lits[k]):
            md.Add(v == int(pos[a] < pos[b]))
    if nfix == 0 and K > 1:
        for b in range(1, m):
            md.Add(lits[0][PP.index((0, b))] == 1)       # pair 0 first in order 1
    for k in range(max(1, nfix), K - 1):
        n = len(lits[k])
        md.Add(sum((1 << (n - 1 - i)) * v for i, v in enumerate(lits[k])) <=
               sum((1 << (n - 1 - i)) * v for i, v in enumerate(lits[k + 1])))
    return md, lits


def decode(solver, lits):
    orders = []
    for L in lits:
        before = {p: bool(solver.Value(v)) for p, v in zip(PP, L)}
        o = sorted(range(m), key=lambda a: sum(before[(min(a, b), max(a, b))] == (b > a)
                                               for b in range(m) if b != a), reverse=True)
        assert all(before[(min(o[i], o[j]), max(o[i], o[j]))] == (o[i] < o[j])
                   for i in range(m) for j in range(i + 1, m))
        orders.append(o)
    return orders


def solve(K, form="lex", fix=None, tlim=600.0, workers=1, log=False):
    from ortools.sat.python import cp_model
    t0 = time.time()
    md, lits = build(K, form, fix)
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = tlim
    s.parameters.num_workers = workers
    s.parameters.log_search_progress = log
    st = s.Solve(md)
    rec = dict(K=K, form=form, nfix=0 if fix is None else len(fix), status=s.StatusName(st), time=round(time.time() - t0, 2),
               conflicts=int(s.NumConflicts()), branches=int(s.NumBranches()), workers=workers)
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        o = decode(s, lits)
        rec["orders"] = o
        rec["exact_residual"] = int(np.abs(exact_c(o).sum(axis=0)).max())
    return rec


def count(form):
    """number of orders admitted for one order (tour: 10! = 3628800; lex: one per class, 542880)"""
    from ortools.sat.python import cp_model
    md, lits = build(1, form, equations=False)
    s = cp_model.CpSolver()
    s.parameters.enumerate_all_solutions = True
    s.parameters.num_workers = 1

    class CB(cp_model.CpSolverSolutionCallback):
        def __init__(self):
            super().__init__(); self.n = 0

        def on_solution_callback(self):
            self.n += 1
    cb = CB()
    t0 = time.time()
    st = s.Solve(md, cb)
    return dict(form=form, status=s.StatusName(st), n=cb.n, time=round(time.time() - t0, 1))


def orbit_reps():
    d = np.load(os.path.join(L1I2, "classes.npz"))
    reps, orb = d["reps"].astype(int), d["orb"]
    first = np.array([np.flatnonzero(orb == o)[0] for o in range(orb.max() + 1)])
    return reps[first]


if __name__ == "__main__":
    a = sys.argv[1:]
    opt = {k[2:]: v for k, v in zip(a, a[1:]) if k.startswith("--")}
    form = opt.get("form", "lex")
    if a[0] == "count":
        print(json.dumps(count(form)), flush=True)
    elif a[0] == "solve":
        K = int(a[1])
        fix = [orbit_reps()[int(opt["fix"])].tolist()] if "fix" in opt else None
        print(json.dumps(solve(K, form, fix, float(opt.get("time", 600)), int(opt.get("workers", 1)),
                               log="--log" in a)), flush=True)
    elif a[0] == "control":
        # K = 12 positive control: the first single-orbit A_4-type solution of
        # ../l1i2/single_orbit_K3_6_9_12.json, as class representatives; fix the
        # first nfix orders and let the solver complete the cycle
        nfix = int(a[1])
        d = np.load(os.path.join(L1I2, "classes.npz"))
        reps, act, orb = d["reps"].astype(int), d["act"], d["orb"]
        ex = json.load(open(os.path.join(L1I2, "single_orbit_K3_6_9_12.json")))["12"]["examples"][0]
        i0 = int(np.flatnonzero(orb == ex["r"])[0])
        cyc = [reps[act[g, i0]].tolist() for g, n in zip(ex["perms"], ex["mult"]) for _ in range(n)]
        assert len(cyc) == 12 and not exact_c(cyc).sum(axis=0).any()
        rec = solve(12, form, cyc[:nfix], float(opt.get("time", 600)), int(opt.get("workers", 1)))
        print(json.dumps(dict(control=f"A4 cycle, {nfix} of 12 orders fixed", **rec)), flush=True)
