"""Q2c: toward qubit-native fault-tolerant estimates of the full (A) step.

Q2b translated the qutrit FT step to qubits gate by gate (an upper bound: ternary
adders, ternary flag trees and ternary MBU embedded in qubit pairs).  Q2c prices
the arithmetic parts with qubit-native constructions instead.  First step here:
an inventory of the qutrit FT step by component, so that each component class can
be given a qubit-native replacement.

Parts (run from the qnu-circuits root):
  python3 analysis/q2c/q2c.py inventory G N
      FT order-2 step (the Q2b builder, count-register pairs), executed MBU branch,
      census per point piece (W^dag, flags, D1, U frames, ..., W, T^dag) times the
      2L - 1 points of a step, plus the kinetic K(dt).
      Writes parts/inventory_<G>_N<N>.json.  Small: N = 2 takes seconds.
"""
import collections
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

from qnu import grid  # noqa: E402
from qnu import countpair as CP  # noqa: E402
from qnu import ftmbu as FM  # noqa: E402
from qnu import twirl as TW  # noqa: E402
from qnu import hamiltonians as HM  # noqa: E402

GRIDS = {"11": (3, True), "20": (4, True), "28": (3, False)}
P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
DT = 0.1
T0 = time.time()
os.makedirs(os.path.join(HERE, "parts"), exist_ok=True)


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def census_ft(C) -> dict:
    c = TW.census(FM.realize(C, 1))
    return {x: c[x] for x in ("sum", "T", "t_depth", "rot", "fix", "zeta9", "nondiag")}


part = sys.argv[1] if len(sys.argv) > 1 else "inventory"

if part == "inventory":
    # Per piece of one twirl point (pieces at dt/2, as in the forward half of the order-2
    # step), times the 2L - 1 points of a step, plus the kinetic K(dt).  The middle point
    # has D3(dt) for two D3(dt/2), which has the same gates, so this equals the step body
    # up to the merges at the joins.
    g, N = sys.argv[2], int(sys.argv[3])
    modes = [tuple(z) for z in grid.modes(*GRIDS[g])]
    tw = TW.build_twirl(modes)
    asm = CP.build_assembly(modes, P, N, DT, order=2, mode="ft", tw=tw, pairs="count")
    L, cw = asm.layout, asm.info["cw"]
    pieces, _, _ = CP.point_pieces(tw, P, DT / 2, N, "ft", Wd=asm.Wd, layout=L, cw=cw,
                                   pairs="count")
    npts = 2 * tw.L - 1
    per = {}
    for name, Pc in pieces:
        c = census_ft(Pc)
        per[name] = {"per_point": c, "per_step": {x: v * npts for x, v in c.items()}}
    per["K(dt)"] = {"per_step": census_ft(asm.kin_full)}
    tot = collections.Counter()
    for name, v in per.items():
        tot.update(v["per_step"])
        log(f"{name:14s}", v["per_step"])
    log("total (model)", dict(tot))
    with open(os.path.join(HERE, "parts", f"inventory_{g}_N{N}.json"), "w") as fh:
        json.dump({"grid": g, "N": N, "points_per_step": npts, "qutrits": L.k, "pieces": per,
                   "total_model": dict(tot)}, fh, indent=1)
