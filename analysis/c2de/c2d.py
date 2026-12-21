"""C2d: SUM walks for the kinetic diagonal D(t) that only span the phase
space of D, not all functions on the physical codes.

  python3 analysis/c2de/c2d.py [exhaust] [walk] [--kmax=4] [--iters=40000 --reps=6]

Run from the qnu-circuits root; writes analysis/c2de/c2d.json.

D(t) = exp(i phi), phi(i, z) = -t (|z| + m_i^2 / 2|z|) on the 3M physical
codes (i = mass index, z = 2n momentum trits).  For every t and Params phi
lies in the 4-dim space V4 = span{|z|, 1/|z|, [i=1]/|z|, [i=2]/|z|}; with
m2_shift = 0 fixed it lies in V3 = span{|z|, [i=1]/|z|, [i=2]/|z|}; with all
Params fixed (one production run) only V1 = span{phi(t=1)} is needed, since
every angle of a fixed line set is linear in t.

A {SUM, single-qutrit diagonal} circuit realises exp(i sum_f g_f(f.x)) for
the linear forms f its wires pass through; with the 2n+1 single-wire forms
always available, it realises V iff V lies in the span (on the physical rows)
of the single-wire indicators plus the indicators of its multi-trit forms.
Every SUM creates at most one new form on one wire and the circuit ends at
the identity, so a circuit with L SUMs visits at most L - 1 multi-trit forms.

Sections
  exhaust  every set of k <= kmax multi-trit forms (up to scale, 116 on
           W = 5): the smallest k whose span holds V (V1 for two parameter
           sets, V3, V4).  If no set of size k works, every circuit needs
           >= k + 2 SUM (bound, any gate order, any number of pivots).  For
           the sets of minimal size: cheapest closed walks (each form on a
           pivot where it has a nonzero coefficient, one closed Hamming tour
           per pivot, exact over all pivot assignments and tour orders).
  walk     simulated annealing over sets of closed single-pivot walks
           (delete / insert / mutate a point, reverse a segment), started
           from the C2 walk (qnu.kinetic.find_walk), feasibility = V inside
           the span of the single-wire and visited forms; the same annealer
           is qnu.kinetic.search_walk.  'ALL' = every function (the C2
           condition).

Exactness: structures are only searched here.  qnu.kinetic.search_walk (the
same annealer) is checked against exp(i phi) in tests/test_kinmerge.py, and
c2e.py boundary builds D from it (qnu.kinetic.walk_angles_free asserts that
the fit is exact on every physical code).
"""
import itertools
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from qnu import grid, hamiltonians as HM, kinetic as KN  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "") for a in sys.argv[1:]
            if a.startswith("--"))
SECTIONS = args or ["exhaust"]
OUT = os.path.join(HERE, "c2d.json")
P_PROD = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
P_DEF = HM.Params()
GRIDS = {"11": (3, True), "20": (4, True), "28": (3, False)}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def save(key, rec):
    cur = json.load(open(OUT)) if os.path.exists(OUT) else {}
    cur.setdefault(key, {}).update(rec)
    with open(OUT, "w") as fh:
        json.dump(cur, fh, indent=1, default=float)


def modes_of(g):
    return [tuple(z) for z in grid.modes(*GRIDS[g])]


def targets(modes):
    e = grid.kinetic_energies(modes)
    M = len(modes)
    one = np.ones(M)
    z = np.zeros(M)
    blk = lambda a, b, c: np.concatenate([a, b, c])
    V4 = np.stack([blk(e, e, e), blk(1 / e, 1 / e, 1 / e), blk(z, 1 / e, z), blk(z, z, 1 / e)], 1)
    V3 = np.stack([blk(e, e, e), blk(z, 1 / e, z), blk(z, z, 1 / e)], 1)
    out = {"V4": V4, "V3": V3}
    for nm, P in (("V1prod", P_PROD), ("V1def", P_DEF)):
        out[nm] = KN.kinetic_phases(modes, P, 1.0).reshape(-1)[:, None]
    return out


def forms(W):
    """Multi-trit linear forms up to scale (first nonzero coefficient 1)."""
    out = []
    for v in itertools.product(range(3), repeat=W):
        nz = [i for i, x in enumerate(v) if x]
        if len(nz) >= 2 and v[nz[0]] == 1:
            out.append(v)
    return out


def ind(vals):
    return (vals[:, None] == np.arange(3)[None, :]).astype(float)


def orth(A, tol=1e-9):
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    return U[:, s > tol * max(1.0, s[0] if len(s) else 1.0)]


class Space:
    def __init__(self, X):
        self.X = X
        R, W = X.shape
        self.W = W
        S = np.concatenate([ind(X[:, w]) for w in range(W)], 1)
        self.B = orth(S)
        self.P = np.eye(R) - self.B @ self.B.T
        self.F = forms(W)
        self.G = []
        for f in self.F:
            Fv = self.P @ ind((X @ np.array(f)) % 3)
            self.G.append(orth(Fv) if np.linalg.norm(Fv) > 1e-12 else np.zeros((R, 0)))

    def resid(self, V, idx):
        r = self.P @ V
        if not idx:
            return float(np.abs(r).max())
        A = orth(np.concatenate([self.G[i] for i in idx], 1))
        return float(np.abs(r - A @ (A.T @ r)).max())


def batched_ok(sp, V, combos, tol=1e-8):
    """bool per combo (array (B, k)) whether P V lies in the span."""
    r = sp.P @ V
    scale = max(1.0, np.abs(V).max())
    G2 = np.zeros((len(sp.G), sp.X.shape[0], 2))
    for i, g in enumerate(sp.G):
        G2[i, :, :g.shape[1]] = g
    A = G2[combos].transpose(0, 2, 1, 3).reshape(len(combos), sp.X.shape[0], -1)
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    keep = (s > 1e-9)[:, None, :]
    U = U * keep
    res = r[None] - U @ (U.transpose(0, 2, 1) @ r[None])
    return np.abs(res).max(axis=(1, 2)) < tol * scale


def tour_cost(points):
    """Exact closed Hamming tour from 0 through points (<= 7 points)."""
    pts = list(points)
    if not pts:
        return 0
    m = len(pts[0])
    zero = (0,) * m
    h = lambda a, b: sum(1 for x, y in zip(a, b) if x != y)
    best = None
    for perm in itertools.permutations(pts):
        c = h(zero, perm[0]) + sum(h(perm[i], perm[i + 1]) for i in range(len(perm) - 1)) \
            + h(perm[-1], zero)
        if best is None or c < best:
            best = c
    return best


def set_cost(fs, W, exact=True):
    """Cheapest sequential closed pivot walks visiting the forms fs: min over
    pivot assignments of sum of tour costs.  Returns (cost, assignment)."""
    opts_ = [[p for p in range(W) if f[p]] for f in fs]
    best = None
    for assign in itertools.product(*opts_):
        groups = {}
        for f, p in zip(fs, assign):
            inv = 1 if f[p] == 1 else 2
            g = tuple((inv * x) % 3 for x in f)
            groups.setdefault(p, []).append(tuple(x for j, x in enumerate(g) if j != p))
        c = 0
        for p, pts in groups.items():
            c += tour_cost(pts) if (exact and len(pts) <= 7) else greedy_tour(pts)
            if best is not None and c >= best[0]:
                break
        if best is None or c < best[0]:
            best = (c, {int(p): [list(x) for x in pts] for p, pts in groups.items()})
    return best


def greedy_tour(pts):
    m = len(pts[0])
    zero = (0,) * m
    h = lambda a, b: sum(1 for x, y in zip(a, b) if x != y)
    left, cur, c = set(pts), zero, 0
    while left:
        nxt = min(left, key=lambda q: (h(cur, q), q))
        c += h(cur, nxt)
        left.remove(nxt)
        cur = nxt
    return c + h(cur, zero)


def sec_exhaust():
    kmax = int(opts.get("kmax", "4"))
    for g in GRIDS:
        M = modes_of(g)
        n = grid.n_trits_needed(M)
        X = KN.physical_levels(M, n)
        sp = Space(X)
        TG = targets(M)
        nF = len(sp.F)
        log(g, "M", len(M), "W", sp.W, "forms", nF, "singles rank", sp.B.shape[1])
        rec = {"M": len(M), "W": sp.W, "n_forms": nF,
               "c2_walk_sum": KN.find_walk(M, n).n_sum,
               "all_function_bound": KN.walk_lower_bound(len(M), n)}
        for name, V in TG.items():
            if sp.resid(V, []) < 1e-8:
                rec[name] = {"k_min": 0, "sum_min": 0}
                continue
            found = None
            for k in range(1, kmax + 1):
                ok_sets = []
                it = itertools.combinations(range(nF), k)
                while True:
                    chunk = np.array(list(itertools.islice(it, 20000)), dtype=np.int64)
                    if len(chunk) == 0:
                        break
                    good = batched_ok(sp, V, chunk)
                    ok_sets += [tuple(int(x) for x in c) for c in chunk[good]]
                log(g, name, "k", k, "sets", len(ok_sets))
                if ok_sets:
                    found = (k, ok_sets)
                    break
            if found is None:
                rec[name] = {"k_min": f">{kmax}", "sum_lower_bound": kmax + 2}
                log(g, name, "none up to", kmax, "-> >=", kmax + 2, "SUM")
                continue
            k, sets = found
            costs = []
            for s in sets:
                fs = [sp.F[i] for i in s]
                c, asg = set_cost(fs, sp.W)
                costs.append((c, [list(f) for f in fs], asg))
            costs.sort(key=lambda x: x[0])
            rec[name] = {"k_min": k, "n_sets": len(sets), "sum_lower_bound": k + 2,
                         "sum_best_walk": costs[0][0], "best": costs[:5]}
            log(g, name, "k_min", k, "best walk SUM", costs[0][0], costs[0][1])
        save("exhaust", {g: rec})


# ============================================================================ walk search
def expand(pts, m):
    """Closed unit-step path 0 -> pts -> 0 (coordinates changed in index order)."""
    zero = (0,) * m
    path = [zero]
    for q in list(pts) + [zero]:
        cur = list(path[-1])
        for j in range(m):
            if cur[j] != q[j]:
                cur[j] = q[j]
                path.append(tuple(cur))
    return path


def lift(p, q, W):
    """Pivot-walk point q (length W-1) -> form on W wires, coefficient 1 on p."""
    f = list(q[:p]) + [1] + list(q[p:])
    return tuple(f)


class WalkState:
    def __init__(self, sp, V, tours):
        self.sp, self.V = sp, V
        self.tours = {int(p): [tuple(x) for x in t] for p, t in tours.items()}
        self.tol = 1e-8 * max(1.0, np.abs(V).max())
        self.r0 = sp.P @ V
        self.cols = {}

    def col(self, f):
        g = self.cols.get(f)
        if g is None:
            g = self.sp.P @ ind((self.sp.X @ np.array(f)) % 3)
            self.cols[f] = g
        return g

    def forms_of(self, tours):
        W = self.sp.W
        out = set()
        for p, pts in tours.items():
            for q in expand(pts, W - 1):
                if any(q):
                    out.add(lift(p, q, W))
        return out

    def cost(self, tours):
        return sum(len(expand(pts, self.sp.W - 1)) - 1 for pts in tours.values() if pts)

    def feasible(self, tours):
        fs = self.forms_of(tours)
        if not fs:
            return np.abs(self.r0).max() < self.tol
        A = np.concatenate([self.col(f) for f in sorted(fs)], 1)
        Q = orth(A)
        return np.abs(self.r0 - Q @ (Q.T @ self.r0)).max() < self.tol


def c2_tours(M, n):
    wk = KN.find_walk(M, n)
    out = {}
    for piv, path, lines in wk.walks:
        out[int(piv)] = [tuple(x for j, x in enumerate(q) if j != piv) for q in path[1:-1]]
    return out


def anneal(st, iters, rng, T0=1.0, T1=0.02, start=None):
    W = st.sp.W
    cur = {p: list(t) for p, t in (start or st.tours).items()}
    assert st.feasible(cur)
    c = st.cost(cur)
    best = (c, {p: list(t) for p, t in cur.items()})
    for it in range(iters):
        T = T0 * (T1 / T0) ** (it / max(1, iters - 1))
        new = {p: list(t) for p, t in cur.items()}
        piv = list(new)[rng.integers(len(new))] if new else int(rng.integers(W))
        if rng.random() < 0.15 and len(new) < W:      # open a new pivot
            piv = int(rng.integers(W))
            new.setdefault(piv, [])
        t = new[piv]
        mv = rng.random()
        if mv < 0.35 and t:                       # delete a point
            del t[rng.integers(len(t))]
        elif mv < 0.6:                            # insert a neighbour of a point
            base = t[rng.integers(len(t))] if t else (0,) * (W - 1)
            q = list(base)
            j = int(rng.integers(W - 1))
            q[j] = (q[j] + 1 + int(rng.integers(2))) % 3
            t.insert(int(rng.integers(len(t) + 1)), tuple(q))
        elif mv < 0.8 and t:                      # mutate a point
            i = int(rng.integers(len(t)))
            q = list(t[i])
            j = int(rng.integers(W - 1))
            q[j] = (q[j] + 1 + int(rng.integers(2))) % 3
            t[i] = tuple(q)
        elif len(t) > 2:                          # reverse a segment
            i, k = sorted(rng.choice(len(t), 2, replace=False))
            t[i:k + 1] = t[i:k + 1][::-1]
        new = {p: v for p, v in new.items() if v}
        cn = st.cost(new)
        if cn > c + 3 * T * 10:
            continue
        if not st.feasible(new):
            continue
        if cn <= c or rng.random() < math.exp(-(cn - c) / T):
            cur, c = new, cn
            if c < best[0]:
                best = (c, {p: list(v) for p, v in cur.items()})
    return best


def sec_walk():
    iters = int(opts.get("iters", "20000"))
    reps = int(opts.get("reps", "4"))
    rng = np.random.default_rng(int(opts.get("seed", "1")))
    gl = opts.get("grids", ",".join(GRIDS)).split(",")
    tl = opts.get("targets", "V4,V3,V1prod,V1def,ALL").split(",")
    for g in gl:
        M = modes_of(g)
        n = grid.n_trits_needed(M)
        X = KN.physical_levels(M, n)
        sp = Space(X)
        TG = targets(M)
        TG["ALL"] = np.eye(X.shape[0])
        t0 = c2_tours(M, n)
        rec = {}
        for name in tl:
            V = TG[name]
            st = WalkState(sp, V, t0)
            c0 = st.cost(t0)
            best = (c0, t0)
            for rep in range(reps):
                b = anneal(st, iters, rng, start=best[1] if rep % 2 else t0)
                if b[0] < best[0]:
                    best = b
                log(g, name, "rep", rep, "SUM", b[0], "best", best[0])
            rec[name] = {"c2_walk": c0, "sum": best[0],
                         "tours": {str(p): [list(q) for q in t] for p, t in best[1].items()},
                         "n_forms": len(st.forms_of(best[1])), "iters": iters, "reps": reps}
            save("walk", {g: rec})


if __name__ == "__main__":
    for s in SECTIONS:
        {"exhaust": sec_exhaust, "walk": sec_walk}[s]()
