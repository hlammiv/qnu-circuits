"""L1i: S_N isotypic content of the leak-visible order data (N = 4, 5), and the
dimension of the H-twisted-invariant part (what an H-relabeling average keeps)
for the subgroups H of S_5.  Uses the exact visible basis R from lattice.py.

  python3 analysis/l1i/irreps_visible.py > analysis/l1i/irreps_visible.out
"""
import itertools
import json
import os

import numpy as np

import leakfeat as LF

HERE = os.path.dirname(os.path.abspath(__file__))
CHI4 = {"(4)": {(1, 1, 1, 1): 1, (2, 1, 1): 1, (2, 2): 1, (3, 1): 1, (4,): 1},
        "(31)": {(1, 1, 1, 1): 3, (2, 1, 1): 1, (2, 2): -1, (3, 1): 0, (4,): -1},
        "(22)": {(1, 1, 1, 1): 2, (2, 1, 1): 0, (2, 2): 2, (3, 1): -1, (4,): 0},
        "(211)": {(1, 1, 1, 1): 3, (2, 1, 1): -1, (2, 2): -1, (3, 1): 0, (4,): 1},
        "(1111)": {(1, 1, 1, 1): 1, (2, 1, 1): -1, (2, 2): 1, (3, 1): 1, (4,): -1}}
CHI5 = {k: dict(zip(LF.S5_CLASSES, v)) for k, v in LF.S5_CHI.items()}
res = {}
for N, CHI in ((4, CHI4), (5, CHI5)):
    fe = LF.Features(N)
    R = np.load(os.path.join(HERE, f"visible_N{N}.npz"))["Rint"].astype(float)
    M = len(fe.pairs)
    rng = np.random.default_rng(0)
    pos = np.array([rng.permutation(M) for _ in range(3 * R.shape[0])])
    C = (fe.phi_pos(pos) - fe.phibar) @ R.T                     # (samples, r)
    perms = list(itertools.permutations(range(N)))
    T = {}
    for s in perms:
        ridx = fe.relabel_index(s)
        p2 = np.empty_like(pos); p2[:, ridx] = pos
        Cs = (fe.phi_pos(p2) - fe.phibar) @ R.T
        T[s] = np.linalg.lstsq(C, Cs, rcond=None)[0].T          # c(s.w) = T_s c(w)
    chi = {s: np.trace(T[s]) for s in perms}
    mult = {lab: sum(ch[LF.cycle_type(s)] * chi[s] for s in perms) / len(perms) for lab, ch in CHI.items()}
    out = dict(rank=R.shape[0], multiplicities={k: round(v, 6) for k, v in mult.items()})
    print(f"N={N}: visible rank {R.shape[0]}; S_{N} multiplicities (relabeling action incl. sign): "
          + ", ".join(f"{k} x{v:.0f}" for k, v in mult.items()))
    if N == 5:
        import enumerate_groups as EG
        out["twisted_invariant_dim"] = {}
        for name, gens in EG.GROUPS.items():
            H = LF.gen_group(gens, N)
            Pm = sum(T[h] for h in H) / len(H)
            d = int(round(np.trace(Pm)))
            perirr = {}
            for lab, ch in CHI.items():
                dl = ch[(1,) * 5]
                Pl = sum(ch[LF.cycle_type(s)] * T[s] for s in perms) * dl / 120
                perirr[lab] = int(round(np.trace(Pm @ Pl)))
            out["twisted_invariant_dim"][name] = dict(order=len(H), dim=d, per_irrep=perirr)
            print(f"   {name:14s} |H|={len(H):3d}: dim of the H-average image = {d:3d}  "
                  + ", ".join(f"{k} {v}" for k, v in perirr.items() if v))
    res[f"N{N}"] = out
json.dump(res, open(os.path.join(HERE, "irreps_visible.json"), "w"), indent=1)
