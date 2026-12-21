"""Count-register pair-layer census (C6h, qnu.countpair) at N beyond analysis/c6h/parts/layer_census.json
(built there for N <= 256), so that l3cd's (A) 28 crossings and large-N ratios (N <= 400) stay on
built layers.  Count layers only: the pairwise layer is exactly C(N, 2) x its N = 2 census.  Same census
as analysis/c6h/c6h.py layer (its layer_census(), one-body flag phases excluded); N = 256 is rebuilt
and checked equal to the c6h table.  Within one counter width w (smallest with (3^w - 1)/2 >= N) the
count-layer census is linear in N (increment j touches count_width(j) trits); l3cd asserts this on
every width band of the combined table and interpolates inside a band only.

  nice -n 10 python3 -W ignore analysis/l3cd/count_layers.py      (server; minutes)

Writes count_layers.json (rows like c6h's layer_census.json, count_* keys only)."""
import importlib.util
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..")
NS = (256, 300, 364, 365, 380, 400)


def main():
    argv, sys.argv = sys.argv, [sys.argv[0]]
    spec = importlib.util.spec_from_file_location("c6h_mod", os.path.join(AN, "c6h", "c6h.py"))
    C6 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C6)
    sys.argv = argv
    ref = {r["N"]: r for r in json.load(open(os.path.join(AN, "c6h", "parts", "layer_census.json")))}
    out = []
    t0 = time.time()
    for N in NS:
        row = dict(N=N, w=C6.CP.count_width(N))
        for mode in ("nt", "ft"):
            for g in (0, 1):
                row[f"count_{mode}_g{g}"] = C6.layer_census(N, g, mode, "count")
        if N in ref:
            assert all(row[k] == ref[N][k] for k in row), N
            row["checked_against_c6h"] = True
        out.append(row)
        print(f"[{time.time() - t0:7.0f}s] N={N} w={row['w']}", {k: v["sum"] for k, v in row.items() if isinstance(v, dict)},
              flush=True)
        json.dump(out, open(os.path.join(HERE, "count_layers.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
