"""L1i: simulated annealing over arbitrary K-step cycles of pair orders (no
group structure) for sum_k X(w_k) = 0 (leakfeat feature model, random
physical-class model, n = 6).  Prints r = |sum X| / (K |X(lex)|), best of 3 runs.

  python3 analysis/l1i/sa_mixtures.py N K1,K2,...   (sa_mixtures.out: N = 5 with
  K = 2..8 at 200k steps, K = 9..30 at 600k steps; N = 4 at 200k steps)
"""
import sys
import time

import numpy as np

import leakfeat as LF
import generic_leak as GL

N = int(sys.argv[1]) if len(sys.argv) > 1 else 5
Ks = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [2, 3, 4, 5, 6]
GL.rng = np.random.default_rng(111)
m = GL.Model(6, N, "physical")
Q = m.basisA(None)
fe = LF.Features(N)
L = LF.leak_columns(m, fe, Q)
W, r = LF.whiten(LF.gram(L))
M = len(fe.pairs)
x0 = np.linalg.norm(W.T @ (fe.phi(fe.pairs) - fe.phibar))
print("rank", r, "|X(lex)|", x0)


def psi_of(pos):
    return W.T @ (fe.phi_pos(pos) - fe.phibar)


def anneal(K, steps=600000, T0=0.3, seed=0):
    rg = np.random.default_rng(seed)
    pos = np.array([rg.permutation(M) for _ in range(K)])
    ps = np.array([psi_of(p) for p in pos])
    S = ps.sum(0)
    cost = np.linalg.norm(S) / (K * x0)
    best = (cost, pos.copy())
    for it in range(steps):
        T = T0 * (1 - it / steps) + 1e-6
        k = rg.integers(K)
        i, j = rg.choice(M, 2, replace=False)
        p = pos[k].copy()
        a, b = np.where(p == i)[0][0], np.where(p == j)[0][0]
        p[a], p[b] = p[b], p[a]
        pn = psi_of(p)
        Sn = S - ps[k] + pn
        cn = np.linalg.norm(Sn) / (K * x0)
        if cn < cost or rg.random() < np.exp((cost - cn) / T):
            pos[k], ps[k], S, cost = p, pn, Sn, cn
            if cost < best[0]:
                best = (cost, pos.copy())
    return best


for K in Ks:
    t0 = time.time()
    rs = [anneal(K, seed=s)[0] for s in range(3)]
    print(f"K={K}: best r = {min(rs):.4f}  (runs {['%.3f' % x for x in rs]}) {time.time()-t0:.0f}s", flush=True)
