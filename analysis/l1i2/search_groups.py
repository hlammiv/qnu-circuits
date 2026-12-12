"""L1i2: exhaustive search of the structured families left open in l1i:
J = 3 base orders, each relabeled by a subgroup H of order 2 or 3
(K = 6 for H = C2 (01) or C2 (01)(23); K = 9 for H = C3 (012)).

s_H(w) = sum_{h in H} c(h . w) (classes.npz).  A cycle cancels iff
s_H(w1) + s_H(w2) + s_H(w3) = 0.  s_H is constant on H-orbits; w1 is taken
canonical under the normaliser N(H) (relabeling by n in N(H) maps the family to
itself); w2 runs over all classes and -(s1 + s2) is looked up (linear hash mod
2^64, hits verified exactly).

  python3 analysis/l1i2/search_groups.py > analysis/l1i2/search_groups.out
"""
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
d = np.load(os.path.join(HERE, "classes.npz"))
C, act, perms = d["C"], d["act"], [tuple(p) for p in d["perms"]]
pidx = {p: i for i, p in enumerate(perms)}
M = len(C)
rng = np.random.default_rng(5)
hv = rng.integers(-2 ** 62, 2 ** 62, size=C.shape[1], dtype=np.int64)
with np.errstate(over="ignore"):
    h = (C * hv).sum(axis=1)


def compose(a, b):
    return tuple(a[i] for i in b)


def gen(gens):
    e = tuple(range(5)); G = {e}; fr = [e]
    while fr:
        nf = []
        for g in fr:
            for x in gens:
                y = compose(x, g)
                if y not in G:
                    G.add(y); nf.append(y)
        fr = nf
    return sorted(G)


def inv(p):
    q = [0] * 5
    for i, x in enumerate(p):
        q[x] = i
    return tuple(q)


FAM = {"C2 (01), J=3, K=6": [(1, 0, 2, 3, 4)],
       "C2 (01)(23), J=3, K=6": [(1, 0, 3, 2, 4)],
       "C3 (012), J=3, K=9": [(1, 2, 0, 3, 4)]}
out = {}
for name, gens in FAM.items():
    t0 = time.time()
    H = gen(gens)
    Hs = set(H)
    N = [g for g in perms if {compose(compose(g, x), inv(g)) for x in H} == Hs]
    with np.errstate(over="ignore"):
        sh = sum(h[act[pidx[x]]] for x in H)          # hash of s_H(w) for each class w
    # canonical w1: first class of each N(H)-orbit
    seen = np.zeros(M, bool); reps = []
    Ni = [pidx[g] for g in N]
    for i in range(M):
        if not seen[i]:
            reps.append(i); seen[act[Ni, i]] = True
    u, first = np.unique(sh, return_index=True)       # distinct s values
    hits, cand = [], 0
    for i in reps:
        with np.errstate(over="ignore"):
            tgt = -(sh[i] + u)
        k = np.searchsorted(u, tgt); k[k == len(u)] = 0
        ok = u[k] == tgt
        cand += int(ok.sum())
        for j in np.flatnonzero(ok):
            a, b, c = i, first[j], first[k[j]]
            S = sum(C[act[pidx[x], a]] + C[act[pidx[x], b]] + C[act[pidx[x], c]] for x in H)
            if not S.any():
                hits.append([int(a), int(b), int(c)])
    out[name] = dict(H_order=len(H), N_order=len(N), n_reps=len(reps), n_distinct_s=len(u),
                     hash_candidates=cand, solutions=hits[:20], n_solutions=len(hits))
    print(name, json.dumps(out[name]), f"({time.time() - t0:.0f} s)", flush=True)
json.dump(out, open(os.path.join(HERE, "search_groups.json"), "w"), indent=1)
