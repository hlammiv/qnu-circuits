"""Referee follow-up: FT census of the pair term by single-qutrit gate type.

Classes (every single-qutrit gate that is not Clifford and not T/P9):
  zeta9    : diagonal with entries in Z[zeta_9]; exact Clifford+T with <=2
             ancillas (Kalra et al.), so NOT an arbitrary-angle synthesis.
  single   : non-exact diagonal with two equal entries (one free relative phase).
  general  : non-exact diagonal with three distinct entries (two free phases).
  nondiag  : non-diagonal non-Clifford gate (fixed frames, B12, Givens splits).
Cost models for the synthesized gates, in units of one single-level phase:
  (i)  every non-exact gate = 1 (the model used before the referee pass);
  (ii) single = 1, general = 2, nondiag = 2 (a two-level rotation or a frame is
       Clifford-conjugate to at most two single-level phases); zeta9 excluded.
Break-even c* (T per unit) between two designs a, b: T_a + c U_a = T_b + c U_b.
Run: python analysis/c5/recount_by_type.py  (minutes; 35 modes Givens is slow)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from qnu import grid, hamiltonians as HM, pairterm as PTm, resources as R

P = HM.Params(mu=0.3)
T = 0.9
VAR = {"M/fit": dict(design="mux", mode="ft", adder="ours_ft", flavor="fit"),
       "G/C3": dict(design="givens", mode="ft", adder="ours_ft", flavor="c3_ft"),
       "G/interleaved": dict(design="givens", mode="ft", adder="ours_ft", flavor="c3_ft",
                             assembly="interleaved")}
GRIDS = {"11": grid.modes(3, True), "28": grid.modes(3, False), "35": grid.modes(5, True)}


def census(C):
    c = dict(T=0, zeta9=0, single=0, general=0, nondiag=0)
    for op in C.ops:
        if op.U is None or op.U.shape != (3, 3) or op.controls:
            continue
        r = R.classify_1q(op.U)
        if r["kind"] == "T":
            c["T"] += 1
        elif r["kind"] == "zeta9":
            c["zeta9"] += 1
        elif r["kind"] == "approx":
            d = np.diag(op.U)
            eq = any(abs(d[i] - d[j]) < 1e-9 for i, j in ((0, 1), (0, 2), (1, 2)))
            c["single" if eq else "general"] += 1
        elif r["kind"] == "other":
            c["nondiag"] += 1
    c["units_i"] = c["zeta9"] + c["single"] + c["general"] + c["nondiag"]
    c["units_ii"] = c["single"] + 2 * c["general"] + 2 * c["nondiag"]
    return c


rows = {}
for g, modes in GRIDS.items():
    for v, kw in VAR.items():
        PT = PTm.pair_term_circuit(modes, P, T, **kw)
        rows[f"{g} {v}"] = c = census(PT.circuit)
        print(g, v, c, flush=True)


def be(a, b, key):
    du = rows[a][key] - rows[b][key]
    dt = rows[b]["T"] - rows[a]["T"]
    return None if du <= 0 else dt / du


print("\nbreak-even c* (T per unit) above which the Givens design is cheaper than M/fit")
out = {"rows": rows, "break_even": {}}
for g in GRIDS:
    for v in ("G/C3", "G/interleaved"):
        e = {k: be(f"{g} M/fit", f"{g} {v}", k) for k in ("units_i", "units_ii")}
        out["break_even"][f"{g} {v}"] = e
        print(g, v, e)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "recount_by_type.json"), "w"), indent=1)
