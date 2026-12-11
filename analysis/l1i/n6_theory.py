"""L1i: N = 6 theory check (leakfeat feature model).

1. Visible rank of the dt^3 leak in the order data (two random physical-class
   models, n = 7; leak computed with the explicit basis of A).
2. For subgroups H of S_6: dim of the image of the H-relabeling average
   (what an H cycle leaves to be cancelled by the choice of base order).
3. Annealing over J base orders x H relabelings (K = J |H|) for exact
   cancellation, and over the layered orders of the round-robin
   1-factorization (layer permutations) for short cancelling sets.

  python3 analysis/l1i/n6_theory.py > analysis/l1i/n6_theory.out
"""
import itertools
import json
import os
import sys
import time

import numpy as np

import leakfeat as LF
import generic_leak as GL

HERE = os.path.dirname(os.path.abspath(__file__))
N = 6
fe = LF.Features(N)
M = len(fe.pairs)


def leak_columns_fast(m, Qin, B):
    P = [m.term(p) for p in fe.pairs]
    Bf = B.reshape(-1, B.shape[-1])
    cols = []

    def leak(W):
        Wf = W.reshape(-1, W.shape[-1])
        return (Wf - Bf @ (Bf.conj().T @ Wf)).ravel()
    Q = Qin
    for a, b in fe.pf:
        A_, B_ = P[a], P[b]
        W = (A_(A_(B_(Q))) - 2 * A_(B_(A_(Q))) + B_(A_(A_(Q)))
             - (B_(B_(A_(Q))) - 2 * B_(A_(B_(Q))) + A_(B_(B_(Q))))) / 8
        cols.append(leak(W))
    for a, b, c in fe.tf:
        A_, B_, C_ = P[a], P[b], P[c]

        def nest(X, Y, Z):
            return X(Y(Z(Q))) - X(Z(Y(Q))) - Y(Z(X(Q))) + Z(Y(X(Q)))
        cols.append(leak(-(nest(B_, C_, A_) + nest(C_, B_, A_)) / 12))
    return np.array(cols).T


def visible(seed, n, kA):
    GL.rng = np.random.default_rng(seed)
    m = GL.Model(n, N, "physical")
    B = m.basisA(None)
    L = leak_columns_fast(m, B[..., :kA], B)
    G = LF.gram(L)
    del L
    W, r = LF.whiten(G)
    return W, r, G


def rref_rows(W):
    A = W.T.copy()
    piv, r = [], 0
    for c in range(A.shape[1]):
        if r == A.shape[0]:
            break
        k = r + np.argmax(np.abs(A[r:, c]))
        if abs(A[k, c]) < 1e-8:
            continue
        A[[r, k]] = A[[k, r]]
        A[r] /= A[r, c]
        for i in range(A.shape[0]):
            if i != r:
                A[i] -= A[i, c] * A[r]
        piv.append(c)
        r += 1
    return A, piv


def psi_pos(pos, W):
    return (fe.phi_pos(pos) - fe.phibar) @ W


def relabel_pos(pos, h):
    ridx = fe.relabel_index(h)
    p2 = np.empty_like(pos)
    p2[..., ridx] = pos
    return p2


def c3(*cyc):
    p = list(range(N))
    for cy in cyc:
        for i in range(len(cy)):
            p[cy[i]] = cy[(i + 1) % len(cy)]
    return tuple(p)


GROUPS = {
    "C2 (01)(23)(45)": [c3((0, 1), (2, 3), (4, 5))],
    "C3 (012)(345)": [c3((0, 1, 2), (3, 4, 5))],
    "C5 (01234)": [c3((0, 1, 2, 3, 4))],
    "C6 (012345)": [c3((0, 1, 2, 3, 4, 5))],
    "S3 regular": [c3((0, 1, 2), (3, 4, 5)), c3((0, 3), (1, 5), (2, 4))],
    "V4 x C2 (01)(23),(02)(13),(45)": [c3((0, 1), (2, 3)), c3((0, 2), (1, 3)), c3((4, 5))],
    "C2^3 regular-ish": [c3((0, 1), (2, 3)), c3((0, 2), (1, 3)), c3((0, 1), (4, 5))],
    "C3xC3": [c3((0, 1, 2)), c3((3, 4, 5))],
    "D5 on 0..4": [c3((0, 1, 2, 3, 4)), c3((1, 4), (2, 3))],
    "D6 on hexagon": [c3((0, 1, 2, 3, 4, 5)), c3((1, 5), (2, 4))],
    "A4 on 0..3": [c3((0, 1, 2)), c3((0, 1), (2, 3))],
    "A4 transitive (tetrahedron edges)": None,
    "A4 x C2(45)": [c3((0, 1, 2)), c3((0, 1), (2, 3)), c3((4, 5))],
    "S4 on 0..3": [c3((0, 1, 2, 3)), c3((0, 1))],
    "F20 on 0..4": [c3((0, 1, 2, 3, 4)), c3((1, 2, 4, 3))],
    "A5 on 0..4": [c3((0, 1, 2)), c3((0, 1, 2, 3, 4))],
    "PSL(2,5) transitive": None,
}


def tetra_A4():
    # A4 acting on the 6 edges of a tetrahedron (vertices 0..3)
    E = list(itertools.combinations(range(4), 2))
    gens = []
    for g in ((1, 2, 0, 3), (1, 0, 3, 2)):
        gens.append(tuple(E.index(tuple(sorted((g[a], g[b])))) for a, b in E))
    return gens


def psl25():
    # PSL(2,5) on the projective line F5 u {inf} (6 points): x -> x + 1, x -> -1/x
    pts = [0, 1, 2, 3, 4, "inf"]

    def f1(x):
        return "inf" if x == "inf" else (x + 1) % 5

    def f2(x):
        if x == "inf":
            return 0
        if x == 0:
            return "inf"
        return (-pow(x, 3, 5)) % 5          # -1/x = -x^3 in F5
    return [tuple(pts.index(f(x)) for x in pts) for f in (f1, f2)]


GROUPS["A4 transitive (tetrahedron edges)"] = tetra_A4()
GROUPS["PSL(2,5) transitive"] = psl25()


def anneal(W, x0, H, J, steps, seed):
    rg = np.random.default_rng(seed)
    K = J * len(H)

    def gpsi(p):
        return sum(psi_pos(relabel_pos(p, h), W) for h in H)
    pos = np.array([rg.permutation(M) for _ in range(J)])
    ps = np.array([gpsi(p) for p in pos])
    S = ps.sum(0)
    cost = np.linalg.norm(S) / x0
    best = (cost, pos.copy())
    T0 = 0.3 * cost
    for it in range(steps):
        T = T0 * (1 - it / steps) + 1e-9
        k = rg.integers(J)
        a, b = rg.choice(M, 2, replace=False)
        p = pos[k].copy(); p[a], p[b] = p[b], p[a]
        pn = gpsi(p)
        Sn = S - ps[k] + pn
        cn = np.linalg.norm(Sn) / x0
        if cn < cost or rg.random() < np.exp((cost - cn) / T):
            pos[k], ps[k], S, cost = p, pn, Sn, cn
            if cost < best[0]:
                best = (cost, pos.copy())
                if cost < 1e-9:
                    break
    return best


if __name__ == "__main__":
    t0 = time.time()
    res = {}
    W1, r1, G1 = visible(601, 7, 2)
    W2, r2, G2 = visible(602, 7, 3)
    A1, p1 = rref_rows(W1)
    A2, p2 = rref_rows(W2)
    same = p1 == p2 and np.abs(A1 - A2).max() < 1e-8
    print(f"N=6: F = {fe.F} features; visible rank {r1} (model 1, kA=2), {r2} (model 2, kA=3);"
          f" same visible space: {same}  [{time.time()-t0:.0f}s]", flush=True)
    res.update(F=fe.F, rank=[r1, r2], same_space=bool(same))
    W = W1
    lexpos = np.arange(M)
    x0 = float(np.linalg.norm(psi_pos(lexpos, W)))
    # relabeling action on psi (lstsq) -> image dims of H averages
    rng = np.random.default_rng(0)
    pos = np.array([rng.permutation(M) for _ in range(3 * r1)])
    C = psi_pos(pos, W)
    res["groups"] = {}
    for name, gens in GROUPS.items():
        H = LF.gen_group(gens, N)
        Pm = 0
        for h in H:
            Cs = psi_pos(relabel_pos(pos, h), W)
            Pm = Pm + np.linalg.lstsq(C, Cs, rcond=None)[0]
        d = int(round(np.trace(Pm / len(H))))
        res["groups"][name] = dict(order=len(H), image_dim=d)
        print(f"   {name:36s} |H|={len(H):3d}: image dim {d:4d}", flush=True)
    # annealing for exact cancellation, smallest image dims first
    cand = sorted(res["groups"].items(), key=lambda kv: (kv[1]["order"]))
    for name, g in cand:
        if g["order"] > 60:
            continue
        H = LF.gen_group(GROUPS[name], N)
        for J in (1, 2):
            if J * len(H) > 60:
                continue
            steps = int(min(40000, 400000 / len(H)))
            t1 = time.time()
            bests = [anneal(W, x0, H, J, steps, s) for s in range(2)]
            b = min(bests, key=lambda t: t[0])
            K = J * len(H)
            exact = None
            if b[0] < 1e-8:
                # confirm on model 2
                S2 = sum(psi_pos(relabel_pos(p, h), W2) for p in b[1] for h in H)
                exact = float(np.linalg.norm(S2) / np.linalg.norm(psi_pos(lexpos, W2)))
            g.setdefault("anneal", {})[str(J)] = dict(K=K, best=float(b[0]), model2=exact,
                                                      base=[list(map(int, np.argsort(p))) for p in b[1]])
            print(f"   anneal {name:30s} J={J} K={K:3d}: |sum X|/|X(lex)| = {b[0]:.3e}"
                  + (f" (model 2: {exact:.1e})" if exact is not None else "") + f"  [{time.time()-t1:.0f}s]",
                  flush=True)
            json.dump(res, open(os.path.join(HERE, "n6_theory.json"), "w"), indent=1)
    # layered orders: permutations of the 5 layers of the round-robin factorization
    from qnu import pairwise as PW
    lay = PW.one_factorization(N)
    lorders = []
    for perm in itertools.permutations(range(5)):
        o = [p for k in perm for p in lay[k]]
        lorders.append(fe.order_index(o))
    lpos = np.argsort(np.array(lorders), axis=1)
    LX = psi_pos(lpos, W) / x0
    print(f"   layered orders: |X|/|X(lex)| = {np.linalg.norm(LX, axis=1).min():.3f}..{np.linalg.norm(LX, axis=1).max():.3f}")
    # best subsets of size K (greedy + exhaustive for K <= 3)
    best = {}
    for K in (1, 2, 3):
        bb = (1e9, None)
        for sub in itertools.combinations_with_replacement(range(120), K):
            v = np.linalg.norm(LX[list(sub)].sum(0)) / K
            if v < bb[0]:
                bb = (v, sub)
        best[K] = bb
        print(f"   layered, best multiset of K={K}: r = {bb[0]:.3f}", flush=True)
    rots = [list(range(k, 5)) + list(range(k)) for k in range(5)]
    idx = [list(itertools.permutations(range(5))).index(tuple(r)) for r in rots]
    print(f"   layers-cyclic (5 rotations): r = {np.linalg.norm(LX[idx].sum(0))/5:.3f}")
    res["layered"] = {str(K): dict(r=float(v[0]), subset=list(map(int, v[1]))) for K, v in best.items()}
    res["layered"]["cyclic_r"] = float(np.linalg.norm(LX[idx].sum(0)) / 5)
    json.dump(res, open(os.path.join(HERE, "n6_theory.json"), "w"), indent=1)
    print(f"done [{time.time()-t0:.0f}s]")
