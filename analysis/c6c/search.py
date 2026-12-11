"""C6c: search for a cheaper per-register basis change W (qnu.twirl_opt).

For one grid and one target (nt / ft), every pair of special codes (c1, c2)
(a physical code and the same code with one trit changed, plus the C6
default) x column order (c1 or c2 eliminated first) x greedy seeds (None =
deterministic, else random tie-breaking with noise 0.1 and 0.3) is built with :func:`qnu.twirl_opt.build_W_opt` (general reflection,
ladder-aware elimination, pruned flags) and scored by the per-register cost of
one twirl point (W^dag, flags, flags^dag, W, T^dag on one register, after the
exact SUM fusion and the single-qutrit merge): NT = SUM count, FT = T + 2 units_ii.
Writes search_<grid>_<mode>.json (best parameters and the 40 best rows).

  bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout 14400 \\
      python3 -W ignore analysis/c6c/search.py 11 nt 10'
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, twirl as TW, twirl_opt as TO  # noqa: E402

GRIDS = {"11": (3, True), "28": (3, False), "35": (5, True)}


def main(gname, mode, n_seeds):
    tw = TW.build_twirl(grid.modes(*GRIDS[gname]))
    t0 = time.time()
    seeds = [None] + list(range(n_seeds))
    noises = (0.1, 0.3)
    Wd, tab = TO.search_W(tw, mode, seeds=seeds, noise=noises, col_orders=((0, 1), (1, 0)))
    c = TO.register_cost(tw, Wd, mode)
    c0 = TO.register_cost(tw, TW.build_W(tw, mode), mode, fuse=False)
    best = tab[0]
    out = {"grid": gname, "mode": mode, "seeds": seeds, "noise": noises, "n_built": len(tab),
           "seconds": time.time() - t0,
           "best": {"score": best[0], "c1": list(best[1]), "c2": list(best[2]), "seed": best[3],
                    "noise": best[4], "col_order": list(best[5]),
                    "W_steps": len(Wd.steps), "flag_ctrls": Wd.info["flag_ctrls"],
                    "ctrl_hist": {str(k): v for k, v in Wd.info["ctrl_hist"].items()},
                    "n_anc": Wd.n_anc, "register_point": c["point"], "W": c["W"],
                    "flags": c["flags"]},
           "c6": {"register_point": c0["point"], "W": c0["W"], "flags": c0["flags"],
                  "reflect": c0.get("reflect")},
           "top": [[r[0], list(r[1]), list(r[2]), r[3], r[4], list(r[5])] for r in tab[:40]]}
    with open(os.path.join(HERE, f"search_{gname}_{mode}.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(gname, mode, "best", best, "point", c["point"]["sum"], c["point"]["T"],
          c["point"]["units_ii"], "| C6", c0["point"]["sum"], c0["point"]["T"],
          c0["point"]["units_ii"], f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 6)
