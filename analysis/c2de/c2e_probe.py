"""C2e probe: what does merging one kinetic diagonal D(alpha1, z1) into the
pair term's boundary phase Phi^dag(Z, z1) cost, compared with the two apart?

  python3 analysis/c2de/c2e_probe.py [--grids=z3-flux,...] [--dE=0.3]

Writes analysis/c2de/c2e_probe.json.  No circuit here is used in a step; the
merged step itself is built and verified by c2e.py.
"""
import itertools
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from qnu import grid, hamiltonians as HM, kinetic as KN, muxw as MW, stateprep as SP  # noqa: E402
from qnu import twirl as TW  # noqa: E402
from qnu.qutrit_sim import SUM, SUM_DAG  # noqa: E402
import c2e_common as CC  # noqa: E402

opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "") for a in sys.argv[1:]
            if a.startswith("--"))
OUT = os.path.join(HERE, "c2e_probe.json")
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def lines_of(phi, tol=1e-9):
    n = phi.ndim
    ph = np.fft.fftn(phi) / 3 ** n
    sc = max(1.0, float(np.abs(phi).max()))
    out = set()
    for kv in map(tuple, np.argwhere(np.abs(ph) > tol * sc)):
        if any(kv):
            out.add(KN_norm(kv))
    return out


def KN_norm(kv):
    piv = max(i for i, v in enumerate(kv) if v % 3)
    inv = 1 if kv[piv] % 3 == 1 else 2
    return tuple((inv * v) % 3 for v in kv)


def main():
    grids = opts.get("grids", "z3-flux,z4-flux,z3-full").split(",")
    dEs = [float(x) for x in opts.get("dE", "0.3").split(",")]
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for g in grids:
        M = CC.modes_of(g)
        n = grid.n_trits_needed(M)
        for dE in dEs:
            PT, var = CC.best_pair_term(g, dE, 0.1, mode="nt")
            L = PT.layout
            Zw, z1w = list(L.Z), list(L.z1)
            phd = CC.diag_fn(PT.pieces["Phi^dag"], Zw + z1w)
            phe = CC.diag_fn(PT.pieces["Phi"], Zw + z1w)
            Dc = KN.diag_walk(M, CC.P, 0.1, n)
            d = CC.diag_fn(Dc, list(range(2 * n + 1)))       # (alpha, z trits)
            base_phi = TW.census(PT.pieces["Phi^dag"])
            base_D = TW.census(Dc)
            lp = lines_of(phd)
            ld = lines_of(d)
            z1only = [q for q in lp if not any(q[:len(Zw)])]
            rec = {"variant": var, "nZ": len(Zw), "nz1": len(z1w),
                   "Phi_dag": {k: base_phi[k] for k in ("sum", "single", "general")},
                   "D_walk": {k: base_D[k] for k in ("sum", "single", "general")},
                   "Phi_lines": len(lp), "Phi_z1_only_lines": len(z1only), "D_lines": len(ld)}
            nZ, nz = len(Zw), len(z1w)
            groups = {"a": ["a"], "Z": [f"Z{i}" for i in range(nZ)], "z": [f"z{i}" for i in range(nz)]}
            best = None
            for order in itertools.permutations("aZz"):
                names = sum((groups[x] for x in order), [])
                # E[alpha, Z, z1] = phi(Z, z1) + d(alpha, z1)
                E = phd[None, ...] + d.reshape((3,) + (1,) * nZ + (3,) * nz)
                std = ["a"] + groups["Z"] + groups["z"]
                E = np.transpose(E, [std.index(x) for x in names])
                wmap = {"a": L.a1, **{f"Z{i}": Zw[i] for i in range(nZ)},
                        **{f"z{i}": z1w[i] for i in range(nz)}}
                C = SP.diagonal_walk(E, [wmap[x] for x in names], L.k, label="rot:Ph")
                c = TW.census(C)
                rec["E_" + "".join(order)] = {k: c[k] for k in ("sum", "single", "general")}
                if best is None or c["sum"] < best[1]["sum"]:
                    best = ("".join(order), c)
            Psep = TW.census(SP.diagonal_walk(phd, Zw + z1w, L.k))
            rec["Phi_dag_rewalk"] = {k: Psep[k] for k in ("sum", "single", "general")}
            rec["best_order"] = best[0]
            rec["merged_sum"] = best[1]["sum"]
            rec["separate_sum"] = base_phi["sum"] + base_D["sum"]
            rec["saving_sum"] = rec["separate_sum"] - rec["merged_sum"]
            log(g, dE, var, rec)
            res[f"{g}_{dE}"] = rec
            json.dump(res, open(OUT, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
