"""L1i step 1: check the affine feature model of the dt^3 leak (leakfeat.py)
against the direct E3 of analysis/l1h/generic_leak.py, and find the rank of
the leak-visible order data (generic: two random models, two sizes n).

  python3 analysis/l1i/check_features.py > analysis/l1i/check_features.out
"""
import json
import os

import numpy as np

import leakfeat as LF
import generic_leak as GL

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(11)
res = {}
for N, n, kA in ((4, 5, None), (5, 6, None), (5, 7, 4)):
    GL.rng = np.random.default_rng(100 + n + N)
    m = GL.Model(n, N, "physical")
    Q = m.basisA(kA)
    fe = LF.Features(N)
    L = LF.leak_columns(m, fe, Q)
    out = dict(N=N, n=n, kA=Q.shape[-1], F=fe.F, n_pair_feat=len(fe.pf), n_triple_feat=len(fe.tf))
    devs = []
    for trial in range(3):
        perm = rng.permutation(len(fe.pairs))
        order = [fe.pairs[k] for k in perm]
        Xd = m.leak(order, Q).ravel()
        Xf = L @ (fe.phi(order) - fe.phibar)
        devs.append(float(np.linalg.norm(Xd - Xf) / np.linalg.norm(Xd)))
    out["feature_model_dev"] = max(devs)
    G = LF.gram(L)
    W, r = LF.whiten(G)
    out["rank"] = r
    # S_N isotypic content of the visible space (N = 5): leak of lex order by irreps
    if N == 5:
        X = (L @ (fe.phi(fe.pairs) - fe.phibar)).reshape(Q.shape)
        out["irreps_lex"] = LF.irrep_norms_S5(m, X)
    print(f"N={N} n={n} kA={out['kA']}: F={fe.F} ({len(fe.pf)} pair, {len(fe.tf)} triple features);"
          f" feature-model dev {out['feature_model_dev']:.1e}; rank of G = {r}"
          + (f"; irreps of X(lex): " + ", ".join(f"{k} {v:.3f}" for k, v in out['irreps_lex'].items())
             if 'irreps_lex' in out else ""), flush=True)
    res[f"N{N}_n{n}"] = out
json.dump(res, open(os.path.join(HERE, "check_features.json"), "w"), indent=1)
