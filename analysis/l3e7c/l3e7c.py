"""L3e7c: per-step census of treatment (A) (full Hamiltonian, collective
order-2 step) on the 28-mode full grid (z_max = 3), for the L3cd totals.

Same circuit as c10f 'stepa' z3-full and the l3 11-mode census: C6c preset W
(qnu.twirl_opt.preset_W), SUM fusion, kg ordering, walk kinetic, census after
merge_1q, dt = 0.1, twirl length L = 105 (209 points per order-2 step).

    python3 analysis/l3e7c/l3e7c.py census --N=2,3,4 --modes=nt,ft
    python3 analysis/l3e7c/l3e7c.py verify --N=2 --modes=nt
    python3 analysis/l3e7c/l3e7c.py fit

Run from the qnu-circuits root.  One json per job in parts/.
  census  step census (as analysis/c6c/costs.py step_census) at the given N;
  verify  the whole assembled circuit (antisymmetrizer, frames, kinetic,
          order-2 steps; qnu.assembly.build_assembly with the same W and
          fusion) simulated for 2 steps against the classical collective
          product (qnu.evolution.trotter_evolve_collective), and its
          per-step census (census_parts 'step') against the census section;
  fit     metric = a N + b C(N,2) + c on N <= 8, checked at the other N and
          against c10f stepa (N = 3); writes l3e7c.json.
"""
import importlib.util
import json
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
AN = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
PARTS = os.path.join(HERE, "parts")
OUT = os.path.join(HERE, "l3e7c.json")
GRID = (3, False)          # z_max = 3, full plane: 28 modes
KEYS = ["sum", "depth2", "T", "t_depth", "zeta9", "single", "general", "nondiag", "units_ii",
        "rot", "fix"]

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)


def log(*a):
    print(*a, flush=True)


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


def costs_mod():
    spec = importlib.util.spec_from_file_location("c6c_costs", os.path.join(AN, "c6c", "costs.py"))
    cc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cc)
    return cc


def put(name, obj):
    os.makedirs(PARTS, exist_ok=True)
    with open(os.path.join(PARTS, name), "w") as f:
        json.dump(obj, f, indent=1, default=float)


def census_section():
    from qnu import grid, twirl as TW, twirl_opt as TO
    cc = costs_mod()
    tw = TW.build_twirl(grid.modes(*GRID))
    assert tw.M == 28 and tw.L == 105, (tw.M, tw.L)
    for mode in opts.get("modes", "nt,ft").split(","):
        Wd = TO.preset_W(tw, mode)
        for N in map(int, opts.get("N", "2,3,4").split(",")):
            t0 = time.time()
            c, k = cc.step_census(tw, N, mode, 2, Wd, True)
            r = dict({k_: int(v) for k_, v in c.items()}, qutrits=int(k), s=round(time.time() - t0, 1),
                     rss_gb=round(rss_gb(), 2))
            put(f"census_{mode}_N{N}.json", r)
            log(f"[census] (A) 28 {mode} N={N}: {r}")


def verify_section():
    from qnu import grid, twirl as TW, twirl_opt as TO, hamiltonians as HM
    from qnu import assembly as AY, evolution as EV
    cc = costs_mod()
    P = cc.P
    M = grid.modes(*GRID)
    tw = TW.build_twirl(M)
    dt = 0.2
    for mode in opts.get("modes", "nt").split(","):
        Wd = TO.preset_W(tw, mode)
        for N in map(int, opts.get("N", "2").split(",")):
            t0 = time.time()
            asm = AY.build_assembly(M, P, N, dt, order=2, mode=mode, tw=tw, Wd=Wd, fuse=True)
            # per-step census of the assembled circuit (K(dt) + body) vs the census section (dt 0.1:
            # counts do not depend on dt unless an angle vanishes; compared at the same dt here)
            step = AY.census_parts(asm)["step"]
            asm01 = AY.build_assembly(M, P, N, cc.DT, order=2, mode=mode, tw=tw, Wd=Wd, fuse=True)
            step01 = {k: int(v) for k, v in AY.census_parts(asm01)["step"].items() if k in KEYS}
            del asm01
            ref_path = os.path.join(PARTS, f"census_{mode}_N{N}.json")
            ref = json.load(open(ref_path)) if os.path.exists(ref_path) else None
            census_match = None if ref is None else all(step01[k] == ref[k] for k in KEYS)
            # orbitals: sorted single-particle indices s = alpha M + m; e-flavor low-|z| modes
            # plus one mu-flavor orbital (all states antisymmetrized by the prep circuit)
            m = len(M)
            orbs = [tuple(range(N)), tuple(sorted([0, m + 5] + list(range(1, N - 1)))),
                    tuple(sorted([3, 2 * m + 7] + list(range(4, 4 + N - 2))))]
            res = AY.run_evolution(asm, 2, rows0=AY.sorted_rows(asm, orbs))
            psi0 = np.stack([AY.slater_state(o, 3 * m) for o in orbs], 1)
            errs, leaks = {}, {}
            for j in (1, 2):
                ref_j = EV.trotter_evolve_collective(M, P, N, psi0, dt * j, j, 2, twirl=tw)
                errs[j] = float(np.abs(res["states"][j] - ref_j).max())
                leaks[j] = float(np.max(res["leak"][j]))
            r = dict(mode=mode, N=N, dt=dt, orbitals=[list(o) for o in orbs], max_err=errs,
                     register_leak=leaks, prep_leak=float(np.max(res["prep_leak"])),
                     step_census_dt0p2={k: int(v) for k, v in step.items() if k in KEYS},
                     step_census_dt0p1=step01, census_section_match=census_match,
                     qutrits=int(asm.k), s=round(time.time() - t0, 1), rss_gb=round(rss_gb(), 2))
            put(f"verify_{mode}_N{N}.json", r)
            log(f"[verify] {r}")
            assert max(errs.values()) < 1e-10 and max(leaks.values()) < 1e-12, r


def C2(N):
    return N * (N - 1) // 2


def fit_section():
    cen = {}
    for f in sorted(os.listdir(PARTS)):
        if f.startswith("census_"):
            _, mode, Ns = f[:-5].split("_")
            cen.setdefault(mode, {})[int(Ns[1:])] = json.load(open(os.path.join(PARTS, f)))
    c10f = json.load(open(os.path.join(AN, "c10f", "c10f.json")))["stepa"]
    out = {"grid": "z3-full (28 modes)", "L": 105, "points_per_step": 209, "census": {}, "law": {},
           "depth2_law": {}, "checks": {}}
    for mode, rows in cen.items():
        out["census"][mode] = {str(N): r for N, r in sorted(rows.items())}
        fitN = [N for N in rows if N <= 8]
        law = {}
        for key in KEYS:
            X = np.array([[N, C2(N), 1.0] for N in fitN])
            y = np.array([rows[N][key] for N in fitN], float)
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            law[key] = dict(a=float(coef[0]), b=float(coef[1]), c=float(coef[2]),
                            max_resid=float(np.max(np.abs(X @ coef - y))), fit_N=sorted(fitN))
        out["law"][mode] = law
        # two-qutrit depth: linear in N for N >= 3 (registers in parallel)
        Nd = sorted(N for N in rows if 3 <= N <= 8)
        p1 = np.polyfit(Nd, [rows[N]["depth2"] for N in Nd], 1)
        out["depth2_law"][mode] = dict(slope=float(p1[0]), intercept=float(p1[1]), fit_N=Nd,
                                       max_resid=float(max(abs(np.polyval(p1, N) - rows[N]["depth2"])
                                                           for N in Nd)))
        chk = {}
        for N, r in rows.items():
            if N > 8:
                chk[f"N{N} law"] = {k: dict(measured=r[k], law=law[k]["a"] * N + law[k]["b"] * C2(N) + law[k]["c"])
                                    for k in KEYS}
                chk[f"N{N} depth2 law"] = dict(measured=r["depth2"], law=float(np.polyval(p1, N)))
        if 3 in rows:
            s = c10f[f"z3-full/{mode}"]
            chk["N3 vs c10f stepa"] = all(rows[3][k] == s[k] for k in KEYS if k in s)
        out["checks"][mode] = chk
    ver = {}
    for f in sorted(os.listdir(PARTS)):
        if f.startswith("verify_"):
            ver[f[7:-5]] = json.load(open(os.path.join(PARTS, f)))
    out["verify"] = ver
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    for mode in out["law"]:
        log(mode, {k: (round(v["a"], 3), round(v["b"], 3), round(v["c"], 3), v["max_resid"])
                   for k, v in out["law"][mode].items()})
        log(mode, "depth2", out["depth2_law"][mode])
        log(mode, "checks", out["checks"][mode])
    log("verify", {k: (v["max_err"], v["register_leak"], v["census_section_match"]) for k, v in ver.items()})


if __name__ == "__main__":
    for a in args:
        {"census": census_section, "verify": verify_section, "fit": fit_section}[a]()
