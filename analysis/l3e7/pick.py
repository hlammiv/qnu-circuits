"""Write tiered orbit-representative state lists from states/pred_<grid>_N<N>.jsonl.
  python3 analysis/l3e7/pick.py <grid> N <tr> <keys(comma)> <lo> <hi> <random r> <seed> <out_file>
Takes the orbit representatives ranked lo..hi-1 by each key (union), plus r random ones, minus
the orbits already in any surv record of treatment <tr> on (grid, N) (analysis/l3e6 + l3e7).
(A) is not symmetric under the grid point group (its collective factor order is not), so for
tr = A every image of each selected orbit is written, minus the states already run."""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l3e7 as L  # noqa: E402

g, N, tr, keys, lo, hi, r, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4].split(","), \
    int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8]), sys.argv[9]
P = [json.loads(line) for line in open(os.path.join(L.STATES, f"pred_{g}_N{N}.jsonl"))]
done = set()
for (t_, g_, N_, dt_), d in L.records().items():
    if (t_, g_, N_) == (tr, g, N):
        done |= set(d) if tr == "A" else {L.X.fmt(L.canon(g, L.X.parse(s))) for s in d}
for fn in sys.argv[10:]:                       # further lists already queued
    done |= {line.strip() for line in open(fn) if line.strip()}
skip = set() if tr == "A" else done
sel = []
for key in keys:
    for p in sorted(P, key=lambda p: -p[key])[lo:hi]:
        if p["state"] not in sel and p["state"] not in skip:
            sel.append(p["state"])
rest = [p["state"] for p in P if p["state"] not in sel and p["state"] not in skip]
random.Random(seed).shuffle(rest)
sel += rest[:r]
if tr == "A":
    sel = [L.X.fmt(im) for s in sel for im in sorted({tuple(sorted(op(z) for z in L.X.parse(s)))
                                                     for op in L.group(g)})]
    sel = [s for s in dict.fromkeys(sel) if s not in done]
open(out, "w").write("\n".join(sel) + "\n")
print(len(sel), "states ->", os.path.basename(out))
