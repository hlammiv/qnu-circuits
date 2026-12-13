"""L3h: search the FT basis change W built from Clifford-axis steps.

For each special-code pair (c1, c2) and column order of the C6c FT search
(analysis/c6c/search_<grid>_ft.json, the best distinct pairs; on 20 modes the
analysis/c10f search result), greedy seeds and rot_weight values:
qnu.twirl_opt.build_W_opt(steps='axis', rot_weight=...) and the measured
per-register cost of one point (W^dag, flags, flags^dag, W, T^dag) with
frames='pg' and sink_diagonals (qnu.twirl_opt.register_cost).  Score: PG
T-equivalents T + 39 zeta9 + 477 (single + general + 5 nondiag), i.e. one
rotation at delta = 1e-10 (L3f).  Writes search_<grid>.json.

  python3 analysis/l3h/search.py 11 [part nparts]     (part: this worker's slice)
  python3 analysis/l3h/search.py merge 11
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)
from qnu import grid, twirl as TW, twirl_opt as TO  # noqa: E402

T_ROT = 477
GRIDS = {"11": (3, True), "20": (4, True)}
SEEDS = [None, 0, 1, 2, 3, 4, 5, 6, 7]
RWS = [0.0, 20.0]
KEYS = ("sum", "T", "zeta9", "single", "general", "nondiag")


def score(c):
    return c["T"] + 39 * c["zeta9"] + T_ROT * (c["single"] + c["general"] + 5 * c["nondiag"])


def candidates(g):
    if g == "11":
        top = json.load(open(os.path.join(HERE, "..", "c6c", "search_11_ft.json")))["top"]
        pairs = []
        for r in top:
            key = (tuple(r[1]), tuple(r[2]), tuple(r[5]))
            if key not in pairs:
                pairs.append(key)
            if len(pairs) == 6:
                break
    else:
        s = json.load(open(os.path.join(HERE, "..", "c10f", "c10f.json")))["wsearch"]["z4-flux/ft"]
        pairs = [(tuple(s["c1"]), tuple(s["c2"]), tuple(s["col_order"]))]
    return [(c1, c2, co, seed, rw) for c1, c2, co in pairs for seed in SEEDS for rw in RWS]


def run(g, part=0, nparts=1):
    tw = TW.build_twirl(grid.modes(*GRIDS[g]))
    out = []
    t0 = time.time()
    for i, (c1, c2, co, seed, rw) in enumerate(candidates(g)):
        if i % nparts != part:
            continue
        try:
            Wd = TO.build_W_opt(tw, "ft", c1=c1, c2=c2, col_order=list(co), seed=seed,
                                noise=0.0 if seed is None else 0.1, steps="axis", rot_weight=rw)
            c = TO.register_cost(tw, Wd, "ft", frames="pg", sink=True)
        except (RuntimeError, ValueError) as e:
            print("fail", c1, c2, co, seed, rw, e, flush=True)
            continue
        r = dict(c1=list(c1), c2=list(c2), col_order=list(co), seed=seed, rot_weight=rw,
                 score=score(c["point"]), point={k: int(c["point"][k]) for k in KEYS},
                 W={k: int(c["W"][k]) for k in KEYS}, n_steps=len(Wd.steps),
                 axis_rotations=Wd.info["axis_rotations"], flag_ctrls=Wd.info["flag_ctrls"])
        out.append(r)
        print(f"[{time.time() - t0:6.0f}s]", r["score"], c1, c2, co, seed, rw, r["point"], flush=True)
    json.dump(out, open(os.path.join(HERE, f"search_{g}_part{part}.json"), "w"), indent=1)


def merge(g):
    rows = []
    for f in sorted(os.listdir(HERE)):
        if f.startswith(f"search_{g}_part") and f.endswith(".json"):
            rows += json.load(open(os.path.join(HERE, f)))
    rows.sort(key=lambda r: (r["score"], r["point"]["sum"]))
    json.dump({"grid": g, "T_rot": T_ROT, "n_built": len(rows), "best": rows[0], "top": rows[:20]},
              open(os.path.join(HERE, f"search_{g}.json"), "w"), indent=1)
    for f in sorted(os.listdir(HERE)):
        if f.startswith(f"search_{g}_part"):
            os.remove(os.path.join(HERE, f))
    print("best", rows[0])


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge(sys.argv[2])
    else:
        run(sys.argv[1], *(int(a) for a in sys.argv[2:4]))
