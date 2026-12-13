"""L3h verification: the (A) step with Clifford + diagonal frames, gate by gate.

Variants: 'pg'   = C6c / C10f W, frames='pg', sink_diagonals;
          'axis' = W from Clifford-axis steps (best of search_<grid>.json),
                   frames='pg', sink_diagonals.
Sections (names on the command line; default W point2 small m1):
  W       W columns (gate level, sparse simulator), 11 and 20 modes:
          W|c1> = e^{i a1} chat, W|c2> = e^{i a2} shat, ancillas clean, and
          no non-diagonal rotation in the circuit;
  point2  one twirl point against the exact group exponentials (global phase
          included), 11 modes, N = 2, all 1089 inputs, leak 0;
  point3  same, N = 3, all 1331 momentum triples (random flavors); 1.6 h for
          pg, about 6x that for axis: 'point3 axis part=i/n' runs slice i of n;
  small   the assembled 4-mode N = 3 FT circuit (orders 1, 2; 3 steps) against
          the classical collective product, register leak, antisymmetry;
  m1      the assembled 11-mode N = 3 FT circuit (orders 2, 1; 2 steps; three
          initial states) against the classical collective product
          ('m1 pg' only: the axis W's ancillas push the register simulator
          past 13 GB).  Pass 'order2' to skip order 1, 'N2' for N = 2
          (16 qutrits) instead of N = 3.
Writes verify.json (or --out <name>.json).

  bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout 14400 \\
      python3 -W ignore analysis/l3h/verify.py'
"""
import itertools
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, hamiltonians as HM, twirl as TW, twirl_opt as TO  # noqa: E402
from qnu import assembly as AY, evolution as EV, stateprep as SP  # noqa: E402

P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
GRIDS = {"11": (3, True), "20": (4, True)}
M4 = [(1, -1), (1, 0), (1, 1), (2, 0)]
T0 = time.time()
args = sys.argv[1:]
OUT = os.path.join(HERE, "verify.json")
if "--out" in args:
    i = args.index("--out")
    OUT = os.path.join(HERE, os.path.basename(args[i + 1]))
    del args[i:i + 2]
res = json.load(open(OUT)) if os.path.exists(OUT) else {}


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def save():
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1, default=str)


def W_for(tw, g, variant):
    if g not in GRIDS:                       # small grids: build_W_opt defaults
        return TO.build_W_opt(tw, "ft", steps="axis") if variant == "axis" \
            else TO.preset_W(tw, "ft")
    if variant == "pg":
        if g == "11":
            return TO.preset_W(tw, "ft")
        s = json.load(open(os.path.join(HERE, "..", "c10f", "c10f.json")))["wsearch"]["z4-flux/ft"]
        return TO.build_W_opt(tw, "ft", c1=tuple(s["c1"]), c2=tuple(s["c2"]),
                              col_order=list(s["col_order"]), seed=s["seed"], noise=s["noise"])
    b = json.load(open(os.path.join(HERE, f"search_{g}.json")))["best"]
    return TO.build_W_opt(tw, "ft", c1=tuple(b["c1"]), c2=tuple(b["c2"]),
                          col_order=list(b["col_order"]), seed=b["seed"],
                          noise=0.0 if b["seed"] is None else 0.1, steps="axis",
                          rot_weight=b["rot_weight"])


def sec_W(variants):
    r = res.get("W", {})
    for g, spec in GRIDS.items():
        modes = grid.modes(*spec)
        tw = TW.build_twirl(modes)
        n = grid.n_trits_needed(modes)
        nq = 2 * n
        for v in variants:
            Wd = W_for(tw, g, v)
            k = nq + Wd.n_anc
            C = TW.W_circuit(Wd, list(range(nq)), list(range(nq, k)), k, "ft", frames="pg")
            rows = np.zeros((2, k), dtype=np.int8)
            rows[0, :nq], rows[1, :nq] = Wd.c1, Wd.c2
            rr, aa, tg = SP.sim_sparse(C, rows, np.ones(2), np.arange(2))
            lut = {SP.z1_code(z, n): i for i, z in enumerate(modes)}
            err, dirty = 0.0, 0.0
            for j, tv in enumerate((tw.chat, tw.shat)):
                got = np.zeros(len(modes), dtype=complex)
                for row, a in zip(rr[tg == j], aa[tg == j]):
                    if row[nq:].any() or tuple(row[:nq]) not in lut:
                        dirty += abs(a) ** 2
                        continue
                    got[lut[tuple(row[:nq])]] += a
                err = max(err, float(np.abs(got - np.exp(1j * Wd.alpha[j]) * tv).max()))
            nd = TW.census(TW.sink_diagonals(C))["nondiag"]
            r[f"{g} {v}"] = dict(max_err=err, leak=dirty, steps=len(Wd.steps), nondiag=nd,
                                 n_anc=Wd.n_anc, flag_ctrls=Wd.info["flag_ctrls"])
            log("W", g, v, r[f"{g} {v}"])
            res["W"] = r
            save()


def _point(N, variants, all_inputs, dt, chunk):
    """As qnu.twirl_opt.verify_point_opt (same inputs, seed 1), with smaller
    simulator chunks: the F gates of the pg words branch the sparse state."""
    r = res.get("point", {})
    tw = TW.build_twirl(grid.modes(*GRIDS["11"]))
    rng = np.random.default_rng(1)
    if all_inputs:
        inputs = np.array(list(itertools.product(range(3 * tw.M), repeat=N)))
    else:
        ms = np.array(list(itertools.product(range(tw.M), repeat=N)))
        inputs = rng.integers(0, 3, size=ms.shape) * tw.M + ms
    part = [a for a in args if a.startswith("part=")]
    tag = ""
    if part:                                  # part=i/n: this worker's slice
        i, n = (int(x) for x in part[0][5:].split("/"))
        inputs = np.array_split(inputs, n)[i]
        tag = f" part {i}/{n}"
    for v in variants:
        t = time.time()
        C, L, _ = TO.point_circuit_opt(tw, P, dt, N, "ft", Wd=W_for(tw, "11", v),
                                       frames="pg", sink=True)
        o = TW.verify_circuit(C, tw, L, inputs,
                              lambda e: TW.point_target_apply(tw, P, dt, N, e), chunk=chunk)
        o["k"] = L.k
        o["nondiag"] = TW.census(C)["nondiag"]
        o["seconds"] = round(time.time() - t, 1)
        r[f"11 N{N} {v}{tag}"] = o
        log("point", f"N={N}", v + tag, o)
        res["point"] = r
        save()


def sec_point2(variants):
    _point(2, variants, True, 2.1, 64)


def sec_point3(variants):
    _point(3, variants, False, 0.9, 8)


def _small(order, v, n_steps=3, dt=0.3):
    tw = TW.build_twirl(M4)
    asm = AY.build_assembly(M4, P, 3, dt, order=order, mode="ft", tw=tw,
                            Wd=W_for(tw, "4", v), fuse=True, frames="pg", sink=True)
    orbs = [(0, 1, 2), (0, 5, 10), (3, 4, 9)]
    out = AY.run_evolution(asm, n_steps, rows0=AY.sorted_rows(asm, orbs))
    psi0 = np.stack([AY.slater_state(o, 12) for o in orbs], 1)
    err = leak = asym = 0.0
    for j in range(1, n_steps + 1):
        ref = EV.trotter_evolve_collective(M4, P, 3, psi0, dt * j, j, order, twirl=tw)
        x = out["states"][j]
        err = max(err, float(np.abs(x - ref).max()))
        leak = max(leak, float(out["leak"][j].max()))
        asym = max(asym, float(np.abs(x - EV.apply_antisymmetrizer(x, 12, 3)).max()))
    return dict(max_err_vs_classical=err, register_leak=leak, antisym_dev=asym,
                nondiag=TW.census(asm.body())["nondiag"])


def sec_small(variants):
    r = res.get("small", {})
    for v in variants:
        for order in (1, 2):
            r[f"{v} order{order}"] = _small(order, v)
            log("small", v, order, r[f"{v} order{order}"])
            res["small"] = r
            save()


def sec_m1(variants):
    r = res.get("m1", {})
    m = grid.modes(3, True)
    tw = TW.build_twirl(m)
    gate = np.array([[1, -1, 0], [1, 1, 0], [0, 0, math.sqrt(2)]]) / math.sqrt(2)
    dt, n_steps = 0.2, 2
    N = 2 if "N2" in args else 3
    sets = ((([(1, 2), (2, 14)], None), ([(1, 2)], gate)) if N == 2 else
            (([(1, 2, 3), (2, 3, 14)], None), ([(1, 2, 3)], gate)))
    for v in variants:
        Wd = W_for(tw, "11", v)
        for order in ((2,) if "order2" in args else (2, 1)):
            t = time.time()
            err = leak = asym = 0.0
            for orbs, fg in sets:
                asm = AY.build_assembly(m, P, N, dt, order=order, mode="ft", tw=tw, Wd=Wd,
                                        fuse=True, flavor_gate=fg, frames="pg", sink=True)
                nd = TW.census(asm.body())["nondiag"]
                out = AY.run_evolution(asm, n_steps, rows0=AY.sorted_rows(asm, orbs))
                psi0 = np.stack([AY.slater_state(o, 33, fg, 11) for o in orbs], 1)
                for j in range(1, n_steps + 1):
                    ref = EV.trotter_evolve_collective(m, P, N, psi0, dt * j, j, order, twirl=tw)
                    x = out["states"][j]
                    err = max(err, float(np.abs(x - ref).max()))
                    leak = max(leak, float(out["leak"][j].max()))
                    asym = max(asym, float(np.abs(x - EV.apply_antisymmetrizer(x, 33, N)).max()))
            r[f"N{N} {v} order{order}"] = dict(max_err_vs_classical=err, register_leak=leak,
                                          antisym_dev=asym, n_steps=n_steps, dt=dt,
                                          qutrits=asm.k, nondiag=nd,
                                          seconds=round(time.time() - t, 1))
            log("m1", f"N={N}", v, order, r[f"N{N} {v} order{order}"])
            res["m1"] = r
            save()


if __name__ == "__main__":
    variants = [a for a in args if a in ("pg", "axis")] or ["pg", "axis"]
    secs = [a for a in args if a not in ("pg", "axis", "order2", "N2")
            and not a.startswith("part=")] or ["W", "point2", "small", "m1"]
    for s in secs:
        globals()[f"sec_{s}"](variants)
