"""L1i: pick the N = 5 schedule "a4": the 12 relabelings of one base order w by
A_4 = the even permutations fixing register 4.

enumerate_groups.py shows that sum_{h in A_4} X(h . w) = 0 holds exactly for
some pair orders w (and that no subgroup of order < 12 admits such w, J <= 2).
Here: all solutions w are listed (exact check), and the one with the smallest
cycle transient is chosen, measured on two random physical-class models
(n = 6, as in leakfeat):
  x(w)   = |X(w)| / |X(lex)|                (size of the per-step leak),
  T(w)   = max_j |sum_{k<=j} X(h_k . w)| / |X(lex)|  for the best ordering of
           the 12 relabelings found (V_4-coset orders + local search),
and the schedule is written to design_n5.json.

  python3 analysis/l1i/design_n5.py > analysis/l1i/design_n5.out
"""
import itertools
import json
import math
import os
import time

import numpy as np

import enumerate_groups as EG
import generic_leak as GL
import leakfeat as LF

HERE = os.path.dirname(os.path.abspath(__file__))
N, fe, M = 5, EG.fe, EG.M
A4 = LF.gen_group(EG.GROUPS["A4"], N)          # fixes register 4
V4 = [(0, 1, 2, 3, 4), (1, 0, 3, 2, 4), (2, 3, 0, 1, 4), (3, 2, 1, 0, 4)]
C3 = [(0, 1, 2, 3, 4), (1, 2, 0, 3, 4), (2, 0, 1, 3, 4)]


def model_W(seed):
    GL.rng = np.random.default_rng(seed)
    m = GL.Model(6, N, "physical")
    Q = m.basisA(None)
    W, r = LF.whiten(LF.gram(LF.leak_columns(m, fe, Q)))
    return W


def psi_orders(orders, W):
    orders = np.asarray(orders)
    pos = np.argsort(orders, axis=1)
    return (fe.phi_pos(pos) - fe.phibar) @ W


def relabel_order(order, h):
    return [fe.relabel_index(h)[p] for p in order]


def transient(Xs, seq):
    S = np.cumsum(Xs[list(seq)], axis=0)
    return float(np.linalg.norm(S, axis=1).max())


def best_sequence(Xs, rng, iters=3000):
    """ordering of the 12 relabelings minimising the max partial sum."""
    idx = {h: k for k, h in enumerate(A4)}
    cands = []
    for outer, inner in ((C3, V4), (V4, C3)):
        cands.append([idx[LF.compose(a, b)] for a in outer for b in inner])
        cands.append([idx[LF.compose(b, a)] for a in outer for b in inner])
    best = min(cands, key=lambda s: transient(Xs, s))
    bt = transient(Xs, best)
    cur, ct = list(best), bt
    for it in range(iters):
        i, j = rng.choice(12, 2, replace=False)
        s = list(cur); s[i], s[j] = s[j], s[i]
        t = transient(Xs, s)
        if t <= ct or rng.random() < np.exp((ct - t) / (0.02 * bt * (1 - it / iters) + 1e-12)):
            cur, ct = s, t
            if t < bt:
                best, bt = list(s), t
    return best, bt


def linear_hash_coef(H):
    """hash of s_H(w) = coef . (12 phi(w)) + const (wrapping int64), using that
    phi(h . w) is a signed permutation of phi(w) plus a constant."""
    coef = np.zeros(fe.F, dtype=np.int64)
    const = np.int64(0)
    npf = len(fe.pf)
    fidx = {("p",) + f: k for k, f in enumerate(fe.pf)}
    fidx.update({("t",) + f: npf + k for k, f in enumerate(fe.tf)})
    with np.errstate(over="ignore"):
        for h in H:
            ridx = fe.relabel_index(h)
            inv = np.empty(M, int); inv[ridx] = np.arange(M)
            for k, (a2, b2) in enumerate(fe.pf):
                a, b = inv[a2], inv[b2]
                g = EG.g64[k]
                if a < b:
                    coef[fidx[("p", a, b)]] += g
                else:                                  # [a before b] = 1 - [b before a]
                    coef[fidx[("p", b, a)]] -= g
                    const += np.int64(12) * g
            for k, (a2, b2, c2) in enumerate(fe.tf):
                a, b, c = inv[a2], inv[b2], inv[c2]
                coef[fidx[("t", a) + tuple(sorted((b, c)))]] += EG.g64[npf + k]
            const -= EG.gconst
    return coef, const


def scan_linear(H):
    coef, const = linear_hash_coef(H)
    hs = np.empty(math.factorial(M), dtype=np.int64)
    k = 0
    with np.errstate(over="ignore"):
        for blk in EG.all_orders():
            pos = np.argsort(blk, axis=1)
            hs[k:k + len(blk)] = (12 * fe.phi_pos(pos).astype(np.int64)) @ coef + const
            k += len(blk)
    return hs


if __name__ == "__main__":
    t0 = time.time()
    # check the linear hash against the direct one on random orders
    rng0 = np.random.default_rng(9)
    coef, const = linear_hash_coef(A4)
    with np.errstate(over="ignore"):
        for _ in range(200):
            w = rng0.permutation(M)
            pos = np.empty(M, int); pos[w] = np.arange(M)
            direct = np.int64(0)
            for h in A4:
                ridx = fe.relabel_index(h)
                p2 = np.empty(M, int); p2[ridx] = pos
                direct += (12 * fe.phi_pos(p2).astype(np.int64)) @ EG.g64 - EG.gconst
            assert direct == (12 * fe.phi_pos(pos).astype(np.int64)) @ coef + const
    hs = scan_linear(A4)
    zi = np.where(hs == 0)[0]
    sols = [EG.order_at(int(i)) for i in zi]
    ok = [bool(np.all(EG.s_exact(w, A4) == 0)) for w in sols]
    print(f"A4 base orders with exact cancellation: {len(sols)} of 10! (verified exactly: {sum(ok)}), "
          f"{time.time()-t0:.0f}s", flush=True)
    sols = [w for w, o in zip(sols, ok) if o]
    Ws = [model_W(301), model_W(302)]
    lex = list(range(M))
    x0 = [np.linalg.norm(psi_orders([lex], W)[0]) for W in Ws]
    X = [psi_orders(sols, W) for W in Ws]
    xrel = np.linalg.norm(X[0], axis=1) / x0[0]
    xrel2 = np.linalg.norm(X[1], axis=1) / x0[1]
    print(f"|X(w)|/|X(lex)| over solutions: min {xrel.min():.3f} median {np.median(xrel):.3f} max {xrel.max():.3f}"
          f"  (model 2: min {xrel2.min():.3f})")
    rng = np.random.default_rng(0)
    top = np.argsort(xrel)[:60]
    rows = []
    for k in top:
        w = sols[k]
        rel = [relabel_order(w, h) for h in A4]
        Xs = psi_orders(rel, Ws[0]) / x0[0]
        Xs2 = psi_orders(rel, Ws[1]) / x0[1]
        seq, T = best_sequence(Xs, rng)
        rows.append(dict(order=[int(p) for p in w], x=float(xrel[k]), x2=float(xrel2[k]), T=T,
                         T2=transient(Xs2, seq), seq=[int(s) for s in seq],
                         resid=float(np.linalg.norm(Xs.sum(0))), resid2=float(np.linalg.norm(Xs2.sum(0)))))
    rows.sort(key=lambda r: r["T"])
    for r in rows[:10]:
        print(f"  x {r['x']:.3f} (m2 {r['x2']:.3f})  transient {r['T']:.3f} (m2 {r['T2']:.3f})  "
              f"cycle sum {r['resid']:.1e}/{r['resid2']:.1e}  order {r['order']}")
    best = rows[0]
    w = best["order"]
    cycle = [[fe.pairs[p] for p in relabel_order(w, A4[s])] for s in best["seq"]]
    # reference: lex order transient over A_5 palindrome etc. is not needed here
    out = dict(n_solutions=len(sols), x_stats=dict(min=float(xrel.min()), median=float(np.median(xrel)),
                                                   max=float(xrel.max())),
               best=best, A4=[list(h) for h in A4], cycle=[[list(p) for p in o] for o in cycle],
               candidates=rows)
    json.dump(out, open(os.path.join(HERE, "design_n5.json"), "w"), indent=1)
    print("chosen base order (pair indices):", w, "\ncycle relabelings:", [A4[s] for s in best["seq"]])
