"""L1i: leak-generator bookkeeping of the named N = 5 schedules on two random
physical-class models (leakfeat; n = 6):
  x     = mean_k |X(w_k)| / |X(lex)|           (per-step leak generator),
  r     = |sum_k X(w_k)| / (K |X(lex)|)        (cycle residual; 0 = dt^3 cancelled),
  trans = max_j |sum_{k<=j} X(w_k)| / |X(lex)| (within-cycle transient),
plus the best residuals found by annealing (sa_mixtures.out, sa_group.out).

  python3 analysis/l1i/residuals.py > analysis/l1i/residuals.out
"""
import json
import os

import numpy as np

import design_n5 as D
from qnu import pairwise as PW

HERE = os.path.dirname(os.path.abspath(__file__))
Ws = [D.model_W(301), D.model_W(302)]
fe = D.fe
lex = list(range(D.M))
NAMES = ["none", "layers-fixed", "layers-cyclic", "layers", "a4", "a4-pal", "alt"]
res = {}
print(f"{'schedule':14s} {'K':>4s} {'x':>12s} {'r':>18s} {'trans':>12s}")
for name in NAMES:
    cyc = PW.pair_order_cycle(5, name)
    orders = [fe.order_index(o) for o in cyc]
    row = {}
    for i, W in enumerate(Ws):
        x0 = np.linalg.norm(D.psi_orders([lex], W)[0])
        X = D.psi_orders(orders, W) / x0
        S = np.cumsum(X, axis=0)
        row[f"m{i+1}"] = dict(x=float(np.linalg.norm(X, axis=1).mean()),
                              r=float(np.linalg.norm(S[-1]) / len(cyc)),
                              trans=float(np.linalg.norm(S, axis=1).max()))
    res[name] = dict(K=len(cyc), **row)
    a, b = row["m1"], row["m2"]
    print(f"{name:14s} {len(cyc):4d} {a['x']:5.2f}/{b['x']:5.2f} {a['r']:8.1e}/{b['r']:8.1e} "
          f"{a['trans']:5.2f}/{b['trans']:5.2f}")
json.dump(res, open(os.path.join(HERE, "residuals.json"), "w"), indent=1)
