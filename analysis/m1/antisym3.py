"""M1 / L1a: the N = 3 antisymmetrizer (qnu.antisym.antisymmetrizer3) on the
11-mode grid: every sorted orbital triple (C(33, 3) = 5456, all flavors) at
the composite, native and Clifford + P9 gate levels, against
(1/sqrt6) sum_pi sgn(pi) |pi(a,b,c)> exactly; and its two-metric costs.
Writes antisym3.json.  About 1-2 minutes.

  bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout 1800 \\
      python3 analysis/m1/antisym3.py > analysis/m1/antisym3.out'
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, antisym as AS, resources as R  # noqa: E402

m = grid.modes(3, True)
out = {"verify": {}, "costs": {}}
for mode in ("composite", "native", "p9"):
    t0 = time.time()
    r = AS.verify_antisym3(m, mode=mode)
    r["seconds"] = round(time.time() - t0, 1)
    out["verify"][mode] = r
    print(f"[verify] {mode}: {r}", flush=True)
spec = AS.RegSpec(2, 2)
nt = R.nearterm_counts(AS.antisymmetrizer3(spec, mode="native").circuit)
ft = R.ft_counts(AS.antisymmetrizer3(spec, mode="p9").circuit)
ntp = R.nearterm_counts(AS.antisymmetrizer3(spec, mode="p9").circuit)
out["costs"] = {"native": nt, "p9": ft, "p9_two_qutrit": ntp, "L": spec.nq}
print(f"[costs] native (NT): {nt}", flush=True)
print(f"[costs] Clifford+P9 (FT): {ft}; its two-qutrit gates: {ntp}", flush=True)
with open(os.path.join(HERE, "antisym3.json"), "w") as fh:
    json.dump(out, fh, indent=1, default=float)
