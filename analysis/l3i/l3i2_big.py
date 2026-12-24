"""L3i2 shared-W junctions on larger grids, sampled.

On 11 / 20 / 28 modes the L3i2 junction prices are flat along the sweep (the mean of
the first 8 junctions equals the sweep mean to 0.1%), so here only the first `nj`
junctions are searched, with l3i2.py's search (beam + seeded greedy, confined to the
physical codes):
  1. a light screen of the special pairs (`npairs` of them, evenly spaced, 1 junction,
     settings --sruns / --sbeams / --swidth);
  2. for the cheapest pair: W' (best of `wseeds` seeded greedy runs) and the first `nj`
     junctions at the full settings (--runs / --beams / --width / --expand).
Output parts/big_<grid>.json (per-junction census as in parts/sweep2_*.json).
Run from the qnu-circuits root, e.g.
  python3 analysis/l3i/l3i2_big.py --grid=35 --nj=8 --npairs=12 --runs=8 --beams=4 \
      --width=40 --expand=6 --wseeds=16 --procs=2
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:] if a.startswith("--")]
spec = importlib.util.spec_from_file_location("l3i2", os.path.join(HERE, "l3i2.py"))
M = importlib.util.module_from_spec(spec)
sys.modules["l3i2"] = M            # pool workers pickle l3i2._one by name
spec.loader.exec_module(M)
BIG = {"35": (5, True), "48": (4, False), "50": (6, True)}
M.L3.GRIDS.update(BIG)
opts = M.opts
log = M.log


def main():
    g = opts["grid"]
    nj = int(opts.get("nj", 8))
    npairs = int(opts.get("npairs", 12))
    procs = int(opts.get("procs", 2))
    full = {k: opts.get(k, v) for k, v in (("beams", "4"), ("width", "40"), ("expand", "6"))}
    runs, wseeds = int(opts.get("runs", 8)), int(opts.get("wseeds", 16))
    tw, n = M.grid_setup(g)
    M.CTX_set(tw=tw, n=n, s=None)
    pool = M._Pool(procs)
    S = M.Search(tw, n, pool)
    pairs = M.L3.special_pairs(tw, n)
    pick = sorted(set(np.linspace(0, len(pairs) - 1, min(npairs, len(pairs))).round().astype(int).tolist()))
    log(f"[big] grid {g}: M {tw.M}, L {tw.L}, trits/component {n}, {len(pairs)} special pairs, screening {pick}")
    opts.update(beams=opts.get("sbeams", "2"), width=opts.get("swidth", "16"), expand="4")
    screen = []
    t0 = time.time()
    for i in pick:
        a, b = pairs[i]
        try:
            Wd = M.L3.conf_W(tw, n, a, b)
            Phi = S.start(Wd)
            _, _, _, rows = S.sweep(Phi, int(opts.get("sruns", 2)), 1, 0, n_junctions=1, log_every=10 ** 6)
        except (RuntimeError, AssertionError, ValueError) as e:
            screen.append(dict(i=i, failed=str(e)))
            continue
        screen.append(dict(i=i, c1=a, c2=b, teq=float(rows[0]["teq"]), nondiag=rows[0]["nondiag"]))
        log(f"[big] screen {screen[-1]}")
    ok = [r for r in screen if "failed" not in r]
    best = min(ok, key=lambda r: r["teq"])
    log(f"[big] screen done in {time.time() - t0:.0f} s; pair {best['i']}")
    opts.update(full)
    t1 = time.time()
    a, b = pairs[best["i"]]
    Wteq, Wd, Wplan = S.best_W(a, b, wseeds)
    Phi = S.start(Wd)
    _, _, _, rows = S.sweep(Phi, runs, 1, 0, n_junctions=nj, log_every=1)
    pool.close()
    out = dict(grid=g, M=tw.M, L=tw.L, n=n, pair=best["i"], c1=a, c2=b, n_pairs=len(pairs), screen=screen,
               W_teq=Wteq, W_steps=len(Wd.steps), nj=nj, runs=runs, wseeds=wseeds, settings=full,
               mean_teq=float(np.mean([r["teq"] for r in rows])),
               mean_nondiag=float(np.mean([r["nondiag"] for r in rows])),
               mean_steps=float(np.mean([r["steps"] for r in rows])), rows=rows,
               s_screen=round(t1 - t0, 1), s_sweep=round(time.time() - t1, 1))
    M.put(f"big_{g}.json", out)
    log(f"[big] grid {g}: mean nondiag {out['mean_nondiag']:.2f}, steps {out['mean_steps']:.1f}, "
        f"teq {out['mean_teq']:.0f} per junction; {out['s_sweep']} s")


if __name__ == "__main__":
    main()
