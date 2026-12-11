"""M1 / L1: gate inventory of the assembled N = 3 circuit on the 11-mode grid.

For mode 'nt' (native SUM gates) and 'ft' (Clifford + P9 where exact) and for
Trotter order 1 and 2: the census of every part (antisymmetrizer, frames,
kinetic layer, points, one step) and of the whole circuit for n = 1, 2, 3 steps
as built (single-qutrit merges across boundaries included), so the totals are
measured, and a + b n is checked against them.  Census = qnu.twirl.census after
qnu.twirl.merge_1q (the C5/C6 cost model: T, zeta9, single, general, nondiag,
units_ii = single + 2 general + 2 nondiag).  Writes costs.json, costs.csv.

  bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout 7200 \\
      python3 analysis/m1/costs.py > analysis/m1/costs.out'
"""
import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, hamiltonians as HM, twirl as TW, assembly as AY  # noqa: E402

m = grid.modes(3, True)
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
N, DT = 3, 0.1
KEYS = ["sum", "depth2", "T", "t_depth", "zeta9", "single", "general", "nondiag", "units_ii",
        "rot", "fix"]
tw = TW.build_twirl(m)
out = {"N": N, "dt": DT, "mu": P.mu, "dm21": P.dm21, "dm31": P.dm31, "L": tw.L, "runs": {}}
rows = []
with open(os.path.join(HERE, "..", "c6", "costs.json")) as fh:
    c6 = json.load(fh)
out["pair_nt"] = c6["pair_nt"]["11"]
out["pair_ft"] = {k[3:]: v for k, v in c6["pair_ft"].items() if k.startswith("11 ")}

for mode in ("nt", "ft"):
    Wd = TW.build_W(tw, mode)
    for order in (1, 2):
        t0 = time.time()
        asm = AY.build_assembly(m, P, N, DT, order=order, mode=mode, tw=tw, Wd=Wd, ordering="kg")
        parts = AY.census_parts(asm)
        tot = {n: AY.count_assembly(asm, n) for n in (1, 2, 3)}
        lin = {k: (tot[2][k] - tot[1][k], 2 * tot[1][k] - tot[2][k]) for k in KEYS}
        ok = {k: tot[3][k] == lin[k][1] + 3 * lin[k][0] for k in KEYS}
        r = {"qutrits": asm.k, "points_per_step": asm.info["points_per_step"],
             "parts": {p: {k: v[k] for k in KEYS} for p, v in parts.items()},
             "total": {n: {k: v[k] for k in KEYS + ["n_ops"]} for n, v in tot.items()},
             "per_step_from_totals": {k: lin[k][0] for k in KEYS},
             "offset_from_totals": {k: lin[k][1] for k in KEYS},
             "linear_check_n3": ok, "seconds": round(time.time() - t0, 1)}
        out["runs"][f"{mode} order{order}"] = r
        print(f"[{mode} order {order}] qutrits {asm.k}, points/step {asm.info['points_per_step']}, "
              f"{r['seconds']} s", flush=True)
        for p, v in r["parts"].items():
            print(f"   {p:12s} " + " ".join(f"{k}={v[k]}" for k in KEYS), flush=True)
        for n, v in r["total"].items():
            print(f"   total n={n}  " + " ".join(f"{k}={v[k]}" for k in KEYS + ["n_ops"]), flush=True)
        print(f"   per step (from totals) {r['per_step_from_totals']}", flush=True)
        print(f"   offset   (from totals) {r['offset_from_totals']}", flush=True)
        print(f"   a + b n reproduces n = 3: {all(ok.values())} {ok}", flush=True)
        for p, v in list(r["parts"].items()) + [(f"total n={n}", v) for n, v in r["total"].items()]:
            rows.append({"mode": mode, "order": order, "part": p, **{k: v[k] for k in KEYS}})
        with open(os.path.join(HERE, "costs.json"), "w") as fh:
            json.dump(out, fh, indent=1, default=str)
with open(os.path.join(HERE, "costs.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["mode", "order", "part"] + KEYS)
    w.writeheader()
    w.writerows(rows)
