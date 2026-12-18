"""Write a predictor-guided state list: top-k by each key (mirror pairs removed) + r random states.
  python3 analysis/l3e6/pick.py <grid> N k keys(comma) r seed out_file"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l3e6 as X  # noqa: E402

g, N, k, keys, r, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(","), \
    int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
sel = []
for key in keys:
    for zs in X.rank(g, N, key, k):
        if X.fmt(sorted(zs)) not in sel:
            sel.append(X.fmt(sorted(zs)))
allst = X.all_states(g, N)
random.Random(seed).shuffle(allst)
for zs in allst[:r]:
    if X.fmt(sorted(zs)) not in sel:
        sel.append(X.fmt(sorted(zs)))
open(out, "w").write("\n".join(sel) + "\n")
print(len(sel), "states ->", out)
