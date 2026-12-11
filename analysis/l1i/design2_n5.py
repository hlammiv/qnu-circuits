"""L1i: in-A error of the A_4 base-order candidates (N = 5, 11 modes, Z = (6, 0)).

Every one of the 720 base orders w with exact A_4 cancellation of the dt^3 leak
gives a valid "a4" cycle.  They differ in the in-A part of the dt^3 error:
P_A E3(s . w) P_A = P_A E3(w) P_A for every relabeling s (U_s = sgn(s) on A),
so the in-A error of the cycle is that of w alone, and it is constant on
S_5-relabeling and commuting-swap classes.  Here the classes are listed and,
for one representative each, e(w) = max_states ||P_A E3(w) psi_0|| is computed
on the physical model (treatments (A) and (B) at dE_tol = 0.3; the dynamics.py
m11 states), next to the lexicographic and layered orders.

  python3 analysis/l1i/design2_n5.py > analysis/l1i/design2_n5.out
"""
import itertools
import json
import os
import sys
import time

import numpy as np

import design_n5 as D
from sector_pw import SectorPW

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, hamiltonians as HM, nbody as NB, pairwise as PW  # noqa: E402

fe, M, N = D.fe, D.M, 5
pairs = fe.pairs


def trace_canonical(order):
    """lexicographically smallest order equivalent under swaps of adjacent
    commuting (disjoint) pairs."""
    order = list(order)
    out = []
    rem = order[:]
    while rem:
        best = None
        for k, p in enumerate(rem):
            # p can move to the front if it commutes with every earlier remaining pair
            if all(not (set(pairs[p]) & set(pairs[q])) for q in rem[:k]):
                if best is None or p < rem[best]:
                    best = k
        out.append(rem.pop(best))
    return tuple(out)


def class_key(order):
    return min(trace_canonical([fe.relabel_index(s)[p] for p in order])
               for s in itertools.permutations(range(N)))


def E3_apply(sp_, order, V):
    """E3(w) V for the Strang step K/2, P_w1/2, ..., P_wm, ..., K/2 (symmetric BCH)."""
    def K(W):
        return sum(sp_._apply_h("K", W, (r,)) for r in range(N))
    T = [K] + [(lambda W, p=p: sp_._apply_h("P", W, p)) for p in order]
    out = 0
    for i in range(len(T) - 1):
        def S(W, i=i):
            return sum(t(W) for t in T[i + 1:])
        A = T[i]
        SV, AV = S(V), A(V)
        AAS = A(A(SV)); ASA = A(S(AV)); SAA = S(A(AV))
        SSA = S(S(AV)); SAS = S(A(SV)); ASS = A(S(SV))
        out = out + (AAS - 2 * ASA + SAA) / 24 - (SSA - 2 * SAS + ASS) / 12
    return out


if __name__ == "__main__":
    t0 = time.time()
    hs = D.scan_linear(D.A4)
    sols = [D.EG.order_at(int(i)) for i in np.where(hs == 0)[0]]
    classes = {}
    for w in sols:
        classes.setdefault(class_key(w), []).append(w)
    print(f"{len(sols)} A_4 solutions in {len(classes)} classes (S_5 relabeling + commuting swaps)"
          f" [{time.time()-t0:.0f}s]", flush=True)
    chosen = tuple(fe.order_index(PW.N5_A4_BASE))
    reps = {k: v[0] for k, v in classes.items()}
    m = grid.modes(3, True)
    P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
    om = [(1, -2), (1, -1), (1, 1), (1, 2), (2, 0)]
    zi = {tuple(z): i for i, z in enumerate(m)}
    Mm = len(m)
    res = dict(n_solutions=len(sols), n_classes=len(classes), cases={})
    for case, dE in (("B0.3", 0.3), ("A", None)):
        sp_ = SectorPW(m, P, N, (6, 0), dE_tol=dE)
        H_S, S = NB.sector_H(m, P, N, (6, 0), dE_tol=dE)
        Q = sp_.set_isometry(S)
        v0 = np.zeros((S.dim, 2), complex)
        for k, fl in enumerate(([0] * 5, [0, 0, 0, 0, 1])):
            v0[S.index(sorted(f * Mm + zi[z] for z, f in zip(om, fl))), k] = 1
        psi0 = Q @ v0

        def e_of(order_idx):
            W = E3_apply(sp_, [pairs[p] for p in order_idx], psi0)
            inA = sp_.QH @ W
            return float(np.linalg.norm(inA, axis=0).max()), float(np.linalg.norm(sp_.leak(W)).max())
        rows = {}
        for name, o in (("lex", tuple(range(M))),
                        ("layered", tuple(fe.order_index(PW.pair_order_cycle(N, "layers-fixed")[0])))):
            rows[name] = e_of(o)
            print(f"[{case}] {name:8s}: |P_A E3 psi0| = {rows[name][0]:.3e}   |leak E3 psi0| = {rows[name][1]:.3e}",
                  flush=True)
        for k, w in reps.items():
            r = e_of(w)
            tag = "chosen" if class_key(chosen) == k else ""
            rows[str(list(w))] = r
            print(f"[{case}] class rep {list(w)} ({len(classes[k])} orders): |P_A E3 psi0| = {r[0]:.3e}"
                  f"   |leak E3 psi0| = {r[1]:.3e} {tag}  [{time.time()-t0:.0f}s]", flush=True)
        res["cases"][case] = rows
        json.dump(res, open(os.path.join(HERE, "design2_n5.json"), "w"), indent=1)
    res["chosen_class"] = str(list(reps[class_key(chosen)]))
    json.dump(res, open(os.path.join(HERE, "design2_n5.json"), "w"), indent=1)
