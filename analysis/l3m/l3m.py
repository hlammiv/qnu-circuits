"""L3m: census of the assembled (A) order-2 step on the 20- and 28-mode grids for more N.

Census only (no state vector).  Same circuit as analysis/c10f stepa (kg ordering, walk kinetic,
merge_1q census), at N other than 3.  The N = 3 rows must reproduce c10f.json stepa exactly.

    python3 -W ignore analysis/l3m/l3m.py GRID MODE N [N ...]     e.g.  z4-flux nt 3 4 5 6 8

GRID: z4-flux (20 modes) or z3-full (28 modes).  MODE: nt or ft.  Writes parts/GRID_MODE.json.
`python3 analysis/l3m/l3m.py merge` collects the parts into l3m.json.
"""
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis", "c10f"))
_argv, sys.argv = sys.argv, sys.argv[:1]          # c10f parses argv at import
import c10f as CF  # noqa: E402
sys.argv = _argv
from qnu import grid, twirl as TW, twirl_opt as TO, assembly as AY, kinetic as KN  # noqa: E402

PARTS = os.path.join(HERE, "parts")


def step(g, mode, N):
    M = grid.modes(*CF.GRIDS[g])
    tw = TW.build_twirl(M)
    n = grid.n_trits_needed(M)
    Wd, src = CF._W_for(tw, g, mode)
    L = TW.make_layout(N, n, max(Wd.n_anc, 2 * n - 1))
    bodies = AY.point_bodies(tw, CF.P, CF.DT, N, mode, 2, Wd, L, "kg")
    bodies = {k: TO.fuse_sums(v) for k, v in bodies.items()}
    C = AY._kin(tw, CF.P, CF.DT, L, "walk", KN.find_walk(tw.modes, n))
    for _ in range(tw.L - 1):
        C.extend(bodies["fwd"])
    C.extend(bodies["mid"])
    for _ in range(tw.L - 1):
        C.extend(bodies["bwd"])
    return dict(CF.cen(C), qutrits=L.k, L=tw.L, M=len(M), W_source=src)


def run(g, mode, Ns):
    os.makedirs(PARTS, exist_ok=True)
    path = os.path.join(PARTS, f"{g}_{mode}.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    ref = CF.load().get("stepa", {}).get(f"{g}/{mode}")
    for N in Ns:
        t0 = time.time()
        r = step(g, mode, N)
        r["s"] = round(time.time() - t0, 1)
        if N == 3 and ref is not None:
            for k in CF.KEYS:
                assert r[k] == ref[k], (g, mode, k, r[k], ref[k])
            r["matches_c10f"] = True
        out[str(N)] = r
        json.dump(out, open(path, "w"), indent=1, sort_keys=True)
        print(f"[l3m] {g} {mode} N={N}: sum {r['sum']} T {r['T']} units {r['units_ii']} "
              f"qutrits {r['qutrits']} ({r['s']} s)", flush=True)


def merge():
    res = {}
    for p in sorted(glob.glob(os.path.join(PARTS, "*.json"))):
        g, mode = os.path.basename(p)[:-5].rsplit("_", 1)
        res.setdefault(g, {})[mode] = json.load(open(p))
    json.dump(res, open(os.path.join(HERE, "l3m.json"), "w"), indent=1, sort_keys=True)
    print("wrote l3m.json:", {g: {m: sorted(v, key=int) for m, v in d.items()} for g, d in res.items()})


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge()
    else:
        run(sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3:]])
