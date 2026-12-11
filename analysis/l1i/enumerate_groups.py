"""L1i: exhaustive search over "H-relabelings of J base orders" schedules, N = 5.

For a subgroup H of S_5 and base orders w_1..w_J the cycle {h . w_j} (K = J |H|
steps) cancels the dt^3 leak iff sum_j s_H(w_j) = 0, s_H(w) = sum_{h in H}
c(h . w), c(w) = R (phi(w) - phibar) in the exact (rational, model
independent) coordinates of the leak-visible order data (lattice.py writes R).
All 10! = 3628800 pair orders are enumerated; s_H is hashed by a random
linear map mod 2^64 (linear, so J = 2: h(w') = -h(w); J = 3: h1 + h2 + h3 = 0),
and every hit is verified exactly.  Reported per H: dim of the span of s_H,
number of distinct s_H values, and whether J = 1, 2, 3 solutions exist
(J = 3 only when the number of distinct values is small enough).

  python3 analysis/l1i/enumerate_groups.py ['G1;G2;...' tag] > analysis/l1i/enumerate_groups[_tag].out
"""
import itertools
import json
import math
import os
import sys
import time

import numpy as np

import leakfeat as LF

HERE = os.path.dirname(os.path.abspath(__file__))
N = 5
fe = LF.Features(N)
M = len(fe.pairs)
vis = np.load(os.path.join(HERE, f"visible_N{N}.npz"))
Rint = vis["Rint"]                                  # den * R, integer
phib12 = (12 * fe.phibar).round().astype(np.int64)

GROUPS = {
    "C2 (01)": [(1, 0, 2, 3, 4)],
    "C2 (01)(23)": [(1, 0, 3, 2, 4)],
    "C3": [(1, 2, 0, 3, 4)],
    "V4 <(01)(23)>": [(1, 0, 2, 3, 4), (0, 1, 3, 2, 4)],
    "V4 normal": [(1, 0, 3, 2, 4), (2, 3, 0, 1, 4)],
    "C4": [(1, 2, 3, 0, 4)],
    "C5": [(1, 2, 3, 4, 0)],
    "S3": [(1, 2, 0, 3, 4), (1, 0, 2, 3, 4)],
    "S3 twisted": [(1, 2, 0, 3, 4), (1, 0, 2, 4, 3)],
    "C6": [(1, 2, 0, 4, 3)],
    "D4": [(1, 2, 3, 0, 4), (2, 1, 0, 3, 4)],
    "D5": [(1, 2, 3, 4, 0), (0, 4, 3, 2, 1)],
    "A4": [(1, 2, 0, 3, 4), (1, 0, 3, 2, 4)],
    "S3xS2": [(1, 2, 0, 3, 4), (1, 0, 2, 3, 4), (0, 1, 2, 4, 3)],
    "F20": [(1, 2, 3, 4, 0), (0, 2, 4, 1, 3)],
    "S4": [(1, 2, 3, 0, 4), (1, 0, 2, 3, 4)],
}
rng = np.random.default_rng(1)
rvec = rng.integers(-2 ** 40, 2 ** 40, size=Rint.shape[0])
gvec = np.array([int(x) for x in (np.array(rvec, dtype=object) @ Rint.astype(object))], dtype=object)
g64 = np.array([((int(x) + 2 ** 63) % 2 ** 64) - 2 ** 63 for x in gvec], dtype=np.int64)
gconst = np.int64(((int(np.array(g64, dtype=object) @ phib12.astype(object)) + 2 ** 63) % 2 ** 64) - 2 ** 63)


def all_orders(chunk=50000):
    it = itertools.permutations(range(M))
    while True:
        blk = np.array(list(itertools.islice(it, chunk)), dtype=np.int8)
        if len(blk) == 0:
            return
        yield blk


def exact_c(pos):
    phi12 = 12 * fe.phi_pos(pos).astype(np.int64)
    return Rint @ (phi12 - phib12)


def s_exact(order, H):
    pos = np.empty(M, int); pos[np.asarray(order)] = np.arange(M)
    out = 0
    for h in H:
        ridx = fe.relabel_index(h)
        p2 = np.empty(M, int); p2[ridx] = pos
        out = out + exact_c(p2)
    return out


def scan(H):
    ridxs = [fe.relabel_index(h) for h in H]
    hs = np.empty(math.factorial(M), dtype=np.int64)
    k = 0
    with np.errstate(over="ignore"):
        for blk in all_orders():
            pos = np.argsort(blk, axis=1)              # pos[b, pair] = position
            acc = np.zeros(len(blk), dtype=np.int64)
            for ridx in ridxs:
                p2 = np.empty_like(pos); p2[:, ridx] = pos
                acc += (12 * fe.phi_pos(p2).astype(np.int64)) @ g64 - gconst
            hs[k:k + len(blk)] = acc
            k += len(blk)
    return hs


def order_at(idx):
    # idx-th permutation of range(M) in lexicographic order
    items, out = list(range(M)), []
    for i in range(M, 0, -1):
        f = math.factorial(i - 1)
        q, idx = divmod(idx, f)
        out.append(items.pop(q))
    return out


if __name__ == "__main__":
    sel = sys.argv[1].split(";") if len(sys.argv) > 1 else list(GROUPS)
    TAG = ("_" + sys.argv[2]) if len(sys.argv) > 2 else ""
    res = {}
    for name in sel:
        H = LF.gen_group(GROUPS[name], N)
        t0 = time.time()
        # dimension of span of s_H (sample)
        S = np.array([s_exact(list(rng.permutation(M)), H) for _ in range(400)], dtype=float)
        dim = int(np.linalg.matrix_rank(S))
        hs = scan(H)
        u, inv, cnt = np.unique(hs, return_inverse=True, return_counts=True)
        out = dict(order=len(H), dim=dim, n_distinct=int(len(u)))
        # J = 1
        j1 = np.where(u == 0)[0]
        out["J1"] = bool(len(j1)) and bool(np.all(s_exact(order_at(int(np.where(hs == 0)[0][0])), H) == 0))
        if out["J1"]:
            out["J1_count"] = int(cnt[j1[0]])
            out["J1_example"] = order_at(int(np.where(hs == 0)[0][0]))
        # J = 2
        neg = np.isin(-u, u)
        j2 = False
        for v in u[neg][:50]:
            a = order_at(int(np.where(hs == v)[0][0])); b = order_at(int(np.where(hs == -v)[0][0]))
            if np.all(s_exact(a, H) + s_exact(b, H) == 0):
                j2 = True; out["J2_example"] = [a, b]; break
        out["J2"] = j2
        out["J2_n_values"] = int(neg.sum())
        # J = 3
        if len(u) <= 40000:
            us = np.sort(u)
            found = None
            with np.errstate(over="ignore"):
                for i, v in enumerate(us):
                    need = -(v + us[i:])
                    pos = np.searchsorted(us, need)
                    pos[pos >= len(us)] = 0
                    hit = np.where(us[pos] == need)[0]
                    if len(hit):
                        v2, v3 = us[i + hit[0]], need[hit[0]]
                        ws = [order_at(int(np.where(hs == x)[0][0])) for x in (v, v2, v3)]
                        if np.all(sum(s_exact(w, H) for w in ws) == 0):
                            found = ws; break
            out["J3"] = found is not None
            if found:
                out["J3_example"] = found
        else:
            out["J3"] = None
        res[name] = out
        print(f"{name:14s} |H|={len(H):3d}: dim s_H = {dim:3d}, distinct = {len(u):8d};  J=1 {out['J1']}"
              f" ({out.get('J1_count', 0)} orders), J=2 {out['J2']}, J=3 {out['J3']}   [{time.time()-t0:.0f}s]", flush=True)
        json.dump(res, open(os.path.join(HERE, f"enumerate_groups{TAG}.json"), "w"), indent=1)
