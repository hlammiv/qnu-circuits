"""Q2b: the headline full (A) steps translated to qubits gate by gate (driver).

Reuses the Q1 translation (analysis/q1/q1.py: embedding |0>,|1>,|2> -> |00>,|01>,|10>, SUM in
13 CNOT / 12 T, fitted non-monomial single-qutrit gates) on the (A) order-2 step:

  NT  qnu.assembly.build_assembly(order=2, mode='nt', Wd=qnu.ntbeam.beam_W, fuse=True): the NTA beam W
      with pairwise phase layers (the paper's near-term headline).
  FT  qnu.countpair.build_assembly(order=2, mode='ft', pairs='count'): count-register pair layers with
      the C6c FT W.  The headline FT step also uses the shared W of analysis/l3i (junctions); that
      W is not built by a public builder, so its qubit change is NOT included here (see RESULTS).

Per step = census(2 steps) - census(1 step), prep excluded (the (A) step has no relabeling cycle).

Parts (run from the qnu-circuits root):
  python3 analysis/q2b/q2b.py gateset G N     # op kinds of both steps; must be SUM / 1q (+ MBU)
  python3 analysis/q2b/q2b.py step G N MODE   # translate one step (MODE nt or ft), write parts/
Fits of non-monomial gates are cached in analysis/q2b/q2b_fits.json (not Q1's file).
"""
import collections
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis", "q1"))

import q1  # noqa: E402  (main-guarded; only its functions are used)

q1.FITS = os.path.join(HERE, "q2b_fits.json")

from qnu import grid  # noqa: E402
from qnu import hamiltonians as HM  # noqa: E402
from qnu import assembly as AY  # noqa: E402
from qnu import countpair as CP  # noqa: E402
from qnu import ftmbu as FM  # noqa: E402
from qnu import ntbeam as NB  # noqa: E402
from qnu import twirl as TW  # noqa: E402
from qnu.qutrit_sim import SUM, SUM_DAG, Circuit  # noqa: E402

# The prep is excluded from every count here, and antisymmetrizers exist only for N = 2, 3.
# For N > 3 the builders get an empty prep so the step itself can still be priced.
_prep_circuit = AY.prep_circuit


def _prep_or_empty(spec, L, mode="nt", **kw):
    return _prep_circuit(spec, L, mode, **kw) if L.N <= 3 else Circuit(L.k)


AY.prep_circuit = _prep_or_empty

GRIDS = {"11": (3, True), "20": (4, True), "28": (3, False)}
P = q1.P                       # same parameters as Q1
DT = 0.1
T0 = time.time()
os.makedirs(os.path.join(HERE, "parts"), exist_ok=True)


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def build(g, N, mode):
    modes = [tuple(z) for z in grid.modes(*GRIDS[g])]
    tw = TW.build_twirl(modes)
    if mode == "nt":
        return AY.build_assembly(modes, P, N, DT, order=2, mode="nt", tw=tw, Wd=NB.beam_W(tw), fuse=True)
    return CP.build_assembly(modes, P, N, DT, order=2, mode="ft", tw=tw, pairs="count")


def steps(asm, n, mode):
    C = asm.circuit(n, with_prep=False)
    return FM.realize(C, 1) if mode == "ft" else C


def gateset(g, N):
    out = {}
    for mode in ("nt", "ft"):
        asm = build(g, N, mode)
        C = steps(asm, 1, mode)
        kinds = collections.Counter()
        bad = collections.Counter()
        for op in C.ops:
            w = len(op.controls) + len(op.targets)
            if op.kind != "gate":
                bad["perm-op"] += 1
            elif w == 1:
                kinds["1q:" + op.label.split(":")[0]] += 1
            elif w == 2 and not op.controls and (np.allclose(op.U, SUM) or np.allclose(op.U, SUM_DAG)):
                kinds["SUM"] += 1
            else:
                bad[f"{len(op.controls)}c{len(op.targets)}t:{op.label}"] += 1
        out[mode] = {"qutrits": asm.k, "kinds": dict(kinds), "unsupported": dict(bad),
                     "census_1step": TW.census(C)}
        log("gateset", g, N, mode, out[mode])
    json.dump(out, open(os.path.join(HERE, "parts", f"gateset_{g}_N{N}.json"), "w"), indent=1, default=str)


def step(g, N, mode):
    asm = build(g, N, mode)
    tr = q1.Translator(mode)
    cs = {}
    for n in (1, 2):
        C = steps(asm, n, mode)
        gs = tr.circuit(C)
        tr.save()
        cs[n] = q1.qcensus(gs)
        cs[n]["stats"] = dict(tr.stats)
        cs[n]["qutrit"] = {k: v for k, v in TW.census(C).items() if isinstance(v, (int, float))}
        tr.stats = collections.Counter()
        log("translated", g, N, mode, n, "steps:", {k: cs[n][k] for k in ("cnot", "T", "rot")})
    per = {k: cs[2][k] - cs[1][k] for k in cs[1] if k not in ("stats", "qutrit", "qubits_touched")}
    qper = {k: cs[2]["qutrit"][k] - cs[1]["qutrit"].get(k, 0) for k in cs[2]["qutrit"]}
    stats = {k: cs[2]["stats"].get(k, 0) - cs[1]["stats"].get(k, 0)
             for k in set(cs[2]["stats"]) | set(cs[1]["stats"])}
    rec = dict(grid=g, N=N, mode=mode, qutrits=asm.k, qubits=2 * asm.k, per_step=per, qutrit_per_step=qper,
               gate_types_per_step=stats, n_fits=len(tr.fits), s=round(time.time() - T0, 1))
    json.dump(rec, open(os.path.join(HERE, "parts", f"step_{g}_N{N}_{mode}.json"), "w"), indent=1, default=float)
    log("per step", rec)


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "gateset":
        gateset(sys.argv[2], int(sys.argv[3]))
    elif part == "step":
        step(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    else:
        raise SystemExit("parts: gateset G N | step G N MODE")
