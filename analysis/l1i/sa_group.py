"""L1i: SA over J base orders, each relabeled by every element of a subgroup H
of S_N (K = J |H| steps): minimise |sum_j sum_h X(h . w_j)| (N = 5).  First
found the exact A_4 solutions; superseded by the exhaustive
enumerate_groups.py (sa_group.out: run stopped after C4 J=1).

  python3 analysis/l1i/sa_group.py "C5,D5,..." 1,2,3
"""
import sys
import time

import numpy as np

import leakfeat as LF
import generic_leak as GL

N = 5
GL.rng = np.random.default_rng(111)
m = GL.Model(6, N, "physical")
Q = m.basisA(None)
fe = LF.Features(N)
L = LF.leak_columns(m, fe, Q)
W, r = LF.whiten(LF.gram(L))
M = len(fe.pairs)
x0 = np.linalg.norm(W.T @ (fe.phi(fe.pairs) - fe.phibar))

GROUPS = {
    "C2 (01)(23)": [(1, 0, 3, 2, 4)],
    "C3": [(1, 2, 0, 3, 4)],
    "C5": [(1, 2, 3, 4, 0)],
    "V4": [(1, 0, 3, 2, 4), (2, 3, 0, 1, 4)],
    "C4": [(1, 2, 3, 0, 4)],
    "S3xS2-ish C6": [(1, 2, 0, 4, 3)],
    "S3 (fix 34)": [(1, 0, 2, 3, 4), (1, 2, 0, 3, 4)],
    "D5": [(1, 2, 3, 4, 0), (0, 4, 3, 2, 1)],
    "D4": [(1, 2, 3, 0, 4), (0, 3, 2, 1, 4)],
    "A4": [(1, 2, 0, 3, 4), (1, 0, 3, 2, 4)],
    "F20": [(1, 2, 3, 4, 0), (0, 2, 4, 1, 3)],
    "S4": [(1, 2, 3, 0, 4), (1, 0, 2, 3, 4)],
}
sel = sys.argv[1].split(",") if len(sys.argv) > 1 else list(GROUPS)
Js = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1, 2, 3]


def psi_of(pos):
    return W.T @ (fe.phi_pos(pos) - fe.phibar)


def group_psi(pos, H):
    out = 0
    for h in H:
        ridx = fe.relabel_index(h)
        p2 = np.empty(M, int)
        p2[ridx] = pos
        out = out + psi_of(p2)
    return out


def anneal(H, J, steps=60000, T0=0.3, seed=0):
    rg = np.random.default_rng(seed)
    K = J * len(H)
    pos = np.array([rg.permutation(M) for _ in range(J)])
    ps = np.array([group_psi(p, H) for p in pos])
    S = ps.sum(0)
    cost = np.linalg.norm(S) / (K * x0)
    best = (cost, pos.copy())
    for it in range(steps):
        T = T0 * (1 - it / steps) + 1e-6
        k = rg.integers(J)
        a, b = rg.choice(M, 2, replace=False)
        p = pos[k].copy()
        p[a], p[b] = p[b], p[a]
        pn = group_psi(p, H)
        Sn = S - ps[k] + pn
        cn = np.linalg.norm(Sn) / (K * x0)
        if cn < cost or rg.random() < np.exp((cost - cn) / T):
            pos[k], ps[k], S, cost = p, pn, Sn, cn
            if cost < best[0]:
                best = (cost, pos.copy())
    return best


for name in sel:
    H = LF.gen_group(GROUPS[name], N)
    for J in Js:
        t0 = time.time()
        steps = max(20000, 200000 // len(H))
        rs = [anneal(H, J, steps=steps, seed=s) for s in range(2)]
        b = min(rs, key=lambda t: t[0])
        print(f"{name:14s} |H|={len(H):3d} J={J}: K={J*len(H):4d} best r = {b[0]:.4f} "
              f"(|sum X|/|X(lex)| = {b[0]*J*len(H):.3f})  {time.time()-t0:.0f}s", flush=True)
