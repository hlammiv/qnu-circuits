"""C5j search: flag-aware tree choice (per layer, every z1-trit order x fit)
and global z1 frames, for one (B) pair term on 11 modes.

  python3 analysis/c5j/search.py order  --dE 0.0 [--inactive free]
  python3 analysis/c5j/search.py frames --dE 0.0 [--inactive auto] [--fits best] [--frames list]

Run from the qnu-circuits root.  Writes search_<section>_<dE>_<inactive>[_<fits>].json
next to this file (the heavy part of C5j; c5j.py reads the chosen specs).

order   pair_term_mux2(..., flag='support', order='flag'): per layer, all 24
        orders x fits ('best', 'rank'), objective 2 SUM(T) + 2 flag SUM per
        side.  Records the whole candidate table and the chosen (order, fit).
frames  the same search inside every candidate frame (identity, every single
        transvection z1[i] += s z1[j], and the frames from the flag forms the
        searched layers use); records the pair-term NT SUM (after merge_1q).
"""
import itertools
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, hamiltonians as HM, muxw as MW  # noqa: E402
from qnu import twirl as TW  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "") for a in sys.argv[1:]
            if a.startswith("--"))
SECTION = args[0]
dE = float(opts.get("dE", "0.0"))
INACT = opts.get("inactive", "fixed")
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
M11 = grid.modes(3, True)
BASE = dict(sym="y", fit="best", flag="support")
FITS = opts.get("fits")
OUT = os.path.join(HERE, f"search_{SECTION}_{dE}_{INACT}" + (f"_{FITS}" if FITS else "") + ".json")
if FITS:   # restrict the fits tried per order (e.g. --fits=best for the frame scan)
    _fts = MW.flag_tree_search
    MW.flag_tree_search = lambda *a, **k: _fts(*a, fits=tuple(FITS.split(",")), **k)


def log(*a):
    print(*a, flush=True)


def nt_sum(PT):
    return TW.census(TW.merge_1q(PT.circuit))["sum"]


def run(frame):
    t0 = time.time()
    PT = MW.pair_term_mux2(M11, P, 0.37, dE_tol=dE, order="flag", inactive=INACT,
                           z1_frame=frame, **BASE)
    rec = {"frame": frame, "sum": nt_sum(PT), "s": time.time() - t0,
           "spec": [ti.extra["spec"] for ti in PT.info["tree"]],
           "flags": [f["flag"] for f in PT.info["flavor"]],
           "label_lines": [f["lines"] for f in PT.info["flavor"]],
           "search": [ti.extra.get("search") for ti in PT.info["tree"]]}
    return rec


if SECTION == "order":
    rec = run(None)
    json.dump(rec, open(OUT, "w"), indent=1, default=float)
    log("order", dE, INACT, rec["sum"], rec["spec"], [f["cost"] for f in rec["flags"]],
        f"{rec['s']:.0f}s")
elif SECTION == "frames":
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    cands = [[]]
    for i, j in itertools.permutations(range(4), 2):
        for s in (1, 2):
            cands.append([(i, j, s)])
    # the two-form frames the C5h layers use (z1[2] += +-z1[3], z1[0] -= +-z1[3])
    cands += [[(2, 3, 1), (0, 3, 2)], [(2, 3, 2), (0, 3, 1)]]
    extra = opts.get("frames")
    if extra:   # e.g. "2,3,1;0,3,2" (one frame)
        cands = [[tuple(int(x) for x in op.split(",")) for op in extra.split(";")]]
    main = OUT
    if "reverse" in opts:   # a second worker from the other end (own file)
        cands = cands[::-1]
        OUT = OUT.replace(".json", "_rev.json")
        res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for fr in cands:
        key = str(fr)
        if key in res:
            continue
        if "reverse" in opts and os.path.exists(main) and key in json.load(open(main)):
            break   # met the forward worker
        rec = run(fr)
        rec.pop("search")
        res[key] = rec
        json.dump(res, open(OUT, "w"), indent=1, default=float)
        log("frame", dE, INACT, key, rec["sum"], [f["cost"] for f in rec["flags"]],
            rec["label_lines"], f"{rec['s']:.0f}s")
