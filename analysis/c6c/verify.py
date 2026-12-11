"""C6c verification: every circuit with the cheaper W, gate by gate.

Sections (pass names on the command line to run a subset):
  W      W columns (gate level, sparse simulator) for the preset W of the 11 /
         28 / 35-mode grids, NT and FT: W|c1> = e^{i a1} chat, W|c2> = e^{i a2}
         shat, ancillas clean;
  point  one twirl point (preset W, pruned flags, SUM fusion) against the exact
         group exponentials, global phase included, leak = weight on dirty
         ancillas / unphysical codes: 11 modes N = 2 all 1089 inputs and N = 3
         all 1331 momentum triples (random flavors); 28 / 35 modes N = 2 all
         momentum pairs (random flavors); NT and FT;
  small  the whole assembled circuit (antisymmetrizer, frames, kinetic, steps)
         on the 4-mode grid, N = 3, orders 1 and 2, NT and FT, 3 steps, against
         the classical collective product (kg);
  m1     the M1 circuit on 11 modes, N = 3 (24 qutrits) with the C6c W and
         fusion: order 2, 2 steps, and order 1, 2 steps, NT and FT, three
         initial states (two basis Slater determinants and one with rotated
         flavors), against the classical collective product; antisymmetry of
         the output and register leak.
Writes verify.json; stdout -> verify.out.  About 1 h.

  bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout 14400 \\
      python3 -W ignore analysis/c6c/verify.py > analysis/c6c/verify.out'
"""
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
GRIDS = {"11": (3, True), "28": (3, False), "35": (5, True)}
M4 = [(1, -1), (1, 0), (1, 1), (2, 0)]
OUT = os.path.join(HERE, "verify.json")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def save():
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1, default=str)


def sec_W():
    r = {}
    for g, spec in GRIDS.items():
        modes = grid.modes(*spec)
        tw = TW.build_twirl(modes)
        n = grid.n_trits_needed(modes)
        nq = 2 * n
        for mode in ("nt", "ft"):
            Wd = TO.preset_W(tw, mode)
            k = nq + Wd.n_anc
            C = TW.W_circuit(Wd, list(range(nq)), list(range(nq, k)), k, mode)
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
            r[f"{g} {mode}"] = dict(max_err=err, leak=dirty, steps=len(Wd.steps),
                                    flag_ctrls=Wd.info["flag_ctrls"])
            log("W", g, mode, r[f"{g} {mode}"])
    res["W"] = r
    save()


def sec_point():
    r = {}
    jobs = [("11", 2, dict(all_inputs=True), 2.1), ("11", 3, {}, 0.9),
            ("28", 2, {}, 0.9), ("35", 2, {}, 0.9)]
    for g, N, kw, dt in jobs:
        tw = TW.build_twirl(grid.modes(*GRIDS[g]))
        for mode in ("nt", "ft"):
            t = time.time()
            o = TO.verify_point_opt(tw, P, dt, N, mode, seed=1, **kw)
            o["seconds"] = round(time.time() - t, 1)
            r[f"{g} N{N} {mode}"] = o
            log("point", g, f"N={N}", mode, o)
            res["point"] = r
            save()


def _small(order, mode, n_steps=3, dt=0.3):
    tw = TW.build_twirl(M4)
    asm = AY.build_assembly(M4, P, 3, dt, order=order, mode=mode, tw=tw,
                            Wd=TO.preset_W(tw, mode), fuse=True)
    orbs = [(0, 1, 2), (0, 5, 10), (3, 4, 9)]
    out = AY.run_evolution(asm, n_steps, rows0=AY.sorted_rows(asm, orbs))
    psi0 = np.stack([AY.slater_state(o, 12) for o in orbs], 1)
    err = leak = asym = 0.0
    for j in range(1, n_steps + 1):
        ref = EV.trotter_evolve_collective(M4, P, 3, psi0, dt * j, j, order, twirl=tw)
        v = out["states"][j]
        err = max(err, float(np.abs(v - ref).max()))
        leak = max(leak, float(out["leak"][j].max()))
        asym = max(asym, float(np.abs(v - EV.apply_antisymmetrizer(v, 12, 3)).max()))
    return dict(max_err_vs_classical=err, register_leak=leak, antisym_dev=asym)


def sec_small():
    r = {}
    for mode in ("nt", "ft"):
        for order in (1, 2):
            r[f"{mode} order{order}"] = _small(order, mode)
            log("small", mode, order, r[f"{mode} order{order}"])
    res["small"] = r
    save()


def sec_m1():
    r = {}
    m = grid.modes(3, True)
    tw = TW.build_twirl(m)
    gate = np.array([[1, -1, 0], [1, 1, 0], [0, 0, math.sqrt(2)]]) / math.sqrt(2)
    dt, n_steps = 0.2, 2
    for mode in ("nt", "ft"):
        Wd = TO.preset_W(tw, mode)
        for order in (2, 1):
            t = time.time()
            err = leak = asym = 0.0
            for orbs, fg in (([(1, 2, 3), (2, 3, 14)], None), ([(1, 2, 3)], gate)):
                asm = AY.build_assembly(m, P, 3, dt, order=order, mode=mode, tw=tw, Wd=Wd,
                                        fuse=True, flavor_gate=fg)
                out = AY.run_evolution(asm, n_steps, rows0=AY.sorted_rows(asm, orbs))
                psi0 = np.stack([AY.slater_state(o, 33, fg, 11) for o in orbs], 1)
                for j in range(1, n_steps + 1):
                    ref = EV.trotter_evolve_collective(m, P, 3, psi0, dt * j, j, order, twirl=tw)
                    v = out["states"][j]
                    err = max(err, float(np.abs(v - ref).max()))
                    leak = max(leak, float(out["leak"][j].max()))
                    asym = max(asym, float(np.abs(v - EV.apply_antisymmetrizer(v, 33, 3)).max()))
            r[f"{mode} order{order}"] = dict(max_err_vs_classical=err, register_leak=leak,
                                             antisym_dev=asym, n_steps=n_steps, dt=dt,
                                             qutrits=asm.k, seconds=round(time.time() - t, 1))
            log("m1", mode, order, r[f"{mode} order{order}"])
            res["m1"] = r
            save()


if __name__ == "__main__":
    secs = sys.argv[1:] or ["W", "point", "small", "m1"]
    for s in secs:
        globals()[f"sec_{s}"]()
