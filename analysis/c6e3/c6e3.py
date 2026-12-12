"""C6e3: robustness of the leak-free collective (A) step to per-register
synthesis errors (which can leak).  Model and simulator: model.py.

Setting (as analysis/m1, l2a): 11 modes, mu = 0.3, dm21 = 0.3, dm31 = 1.0,
t in [0, 6], ordering 'kg', C6c W (preset, NT), orders 1 and 2; states:
  N = 2: Slater determinant of orbitals 1, 3 with flavor (e+mu)/sqrt2 ("coh");
  N = 3: orbitals 1, 2, 3, flavor (e+mu)/sqrt2 (m1 state "coh").

Usage (from the qnu-circuits root):
  python3 analysis/c6e3/c6e3.py gate            gate-level cross-check -> parts/gate.json
  python3 analysis/c6e3/c6e3.py batch <group> [i n]
                                                runs of a job group (every n-th from i)
                                                -> parts/run_*.json
  python3 analysis/c6e3/c6e3.py pw              pairwise-product leak (A and B) -> parts/pw.json
  python3 analysis/c6e3/c6e3.py merge           parts/* -> c6e3.json
Groups: n2 (all N = 2 runs; static ~5 s, fresh ~3 min each), n3 (N = 3; ~40-60 min
each single-threaded, ~1 GB RSS: run on a larger machine).  parts/ is not
kept in the repo: c6e3.json holds every run.

Per run: leak ||(1 - P_A Pi_phys) psi|| after every step; at t = 1..6 the
phase-insensitive distance of the physical output to the exact state (err)
and to the error-free circuit (= classical collective product, dev).
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import model as MD  # noqa: E402
from qnu import assembly as AY, evolution as EV, nbody as NB, pairwise as PW  # noqa: E402

PARTS = os.path.join(HERE, "parts")
OUT = os.path.join(HERE, "c6e3.json")
TMAX = 6.0
ORB = {2: [1, 3], 3: [1, 2, 3]}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def psi0(N):
    return AY.slater_state(ORB[N], 3 * MD.M, MD.VGATE, MD.M)


def dist(v, w) -> float:
    """min_phi ||v - e^{i phi} w||."""
    z = np.vdot(w, v)
    ph = z / abs(z) if abs(z) > 0 else 1.0
    return float(np.linalg.norm(v - ph * w))


_EXACT = {}


def exact(N):
    """Exact states at t = 1..6 (first-quantized H, expm_multiply)."""
    if N not in _EXACT:
        H = NB.first_quantized_H(MD.MODES, MD.PARAMS, N)
        ts = [float(t) for t in range(1, int(TMAX) + 1)]
        V = EV.evolve_times(H, psi0(N), ts)
        _EXACT[N] = {t: V[i] for i, t in enumerate(ts)}
    return _EXACT[N]


def ideal(N, order, dt):
    """Error-free circuit = classical collective product (kg) at t = 1..6
    (n steps then n more = 2n steps, also for palindromic order 2)."""
    n_per = int(round(1 / dt))
    out, v = {}, psi0(N)
    for t in range(1, int(TMAX) + 1):
        v = EV.trotter_evolve_collective(MD.MODES, MD.PARAMS, N, v, 1.0, n_per, order)
        out[float(t)] = v
    return out


def key(c) -> str:
    return "run_N{N}_o{order}_dt{dt}_{model}_{sharing}_{comps}_e{eps:.0e}_s{seed}".format(**c)


def run_one(c):
    path = os.path.join(PARTS, key(c) + ".json")
    if os.path.exists(path):
        return
    N, order, dt = c["N"], c["order"], c["dt"]
    S = MD.Setup(N, dt, order)
    comps = tuple(c["comps"]) if c["comps"] != "all" else MD.COMPONENTS
    nz = MD.Noise(c["eps"], c["model"], c["sharing"], c["seed"], comps)
    sim = MD.RegSim(S, nz)
    n_steps = int(round(TMAX / dt))
    rec = {int(round(t / dt)): float(t) for t in range(1, int(TMAX) + 1)}
    t0 = time.time()
    out = sim.run(psi0(N), n_steps, record=set(rec))
    ex, idl = exact(N), ideal(N, order, dt)
    res = dict(c, leak=out["leak"], leak_unphys=out["leak_unphys"], times=list(rec.values()),
               err=[dist(out["states"][j], ex[t]) for j, t in rec.items()],
               dev=[dist(out["states"][j], idl[t]) for j, t in rec.items()],
               trotter=[dist(idl[t], ex[t]) for t in rec.values()],
               n_gates={k: v / (N * n_steps) for k, v in nz.n_perturbed.items()}
               if c["sharing"] == "fresh" else None,
               seconds=time.time() - t0)
    os.makedirs(PARTS, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(res, fh)
    log(key(c), "leak(6) %.3e err %.3e dev %.3e %.0fs" % (res["leak"][-1], res["err"][-1],
                                                           res["dev"][-1], res["seconds"]))


def jobs(group):
    J = []

    def add(**kw):
        c = dict(N=2, order=2, dt=0.2, model="angle", sharing="reg", comps="all", eps=1e-5,
                 seed=0)
        c.update(kw)
        J.append(c)
    if group == "n2":
        for order in (1, 2):
            for dt in (0.2, 0.1):
                for model in ("angle", "unitary"):
                    for sh in ("det", "reg", "fresh"):
                        for s in range(3):
                            add(order=order, dt=dt, model=model, sharing=sh, seed=s)
            for model in ("angle", "unitary"):
                for sh in ("det", "reg"):
                    for comp in MD.COMPONENTS:
                        for s in range(3):
                            add(order=order, model=model, sharing=sh, comps=comp, seed=s)
        for e in (1e-6, 1e-4, 1e-3, 1e-2):
            for sh in ("reg", "fresh"):
                add(eps=e, sharing=sh)
        return J
    if group == "n3":
        add(N=3)
        add(N=3, sharing="fresh")
        add(N=3, model="unitary")
        add(N=3, model="unitary", sharing="fresh")
        add(N=3, sharing="det")
        for comp in MD.COMPONENTS:
            add(N=3, comps=comp)
        add(N=3, order=1)
        add(N=3, order=1, sharing="fresh")
        add(N=3, eps=1e-4)
        add(N=3, dt=0.1)
        return J
    raise ValueError(group)


def sec_gate():
    """Gate-level (qnu.assembly.ProductSupportSim on the perturbed circuit) vs
    the register-product model, same perturbed gates."""
    res = []
    for N, steps in ((2, 3), (3, 1)):
        for order in (1, 2):
            S = MD.Setup(N, 0.2, order)
            for model, sh in (("angle", "reg"), ("unitary", "reg"), ("angle", "det")):
                if N == 3 and sh == "det":
                    continue
                eps = 1e-3
                sim = MD.RegSim(S, MD.Noise(eps, model, sh, 7))
                out = sim.run(psi0(N), steps, record={steps})
                asm = MD.perturbed_assembly(S, MD.Noise(eps, model, sh, 7))
                t0 = time.time()
                g = AY.run_evolution(asm, steps, psi0=psi0(N), record=[steps])
                w = g["states"][steps][:, 0]
                a = EV.apply_antisymmetrizer(w, 3 * MD.M, N)
                gl = math.sqrt(g["leak"][steps][0] + np.linalg.norm(w - a) ** 2)
                r = dict(N=N, order=order, model=model, sharing=sh, eps=eps, steps=steps,
                         diff=float(np.linalg.norm(out["states"][steps] - w)),
                         leak_model=out["leak"][-1], leak_gate=gl,
                         unphys_leak_gate=math.sqrt(g["leak"][steps][0]),
                         gate_seconds=time.time() - t0)
                log(r)
                res.append(r)
    with open(os.path.join(PARTS, "gate.json"), "w") as fh:
        json.dump(res, fh, indent=1)


def sec_pw():
    res = {}
    for N in (2, 3):
        v0 = psi0(N)
        for dE in (None, 0.3):
            pw = PW.PairwiseProduct(MD.MODES, MD.PARAMS, N, dE_tol=dE)
            for dt in (0.2, 0.1):
                n = int(round(TMAX / dt))
                lk = []
                pw.run(v0, TMAX, n, order=2, callback=lambda k, t, v: lk.append(
                    float(pw.leak(v)[0])))
                res[f"N{N}_{'A' if dE is None else 'B0.3'}_dt{dt}"] = lk
                log(N, dE, dt, "leak(6) %.3e" % lk[-1])
    with open(os.path.join(PARTS, "pw.json"), "w") as fh:
        json.dump(res, fh, indent=1)


def merge():
    out = {"runs": [], "setup": dict(grid="11 modes (zmax 3, flux)", mu=0.3, dm21=0.3,
                                     dm31=1.0, T=TMAX, ordering="kg", W="C6c preset NT",
                                     states={str(k): dict(orbitals=v, flavor="(e+mu)/sqrt2")
                                             for k, v in ORB.items()})}
    for f in sorted(os.listdir(PARTS)):
        d = json.load(open(os.path.join(PARTS, f)))
        if f.startswith("run_"):
            out["runs"].append(d)
        else:
            out[f[:-5]] = d
    with open(OUT, "w") as fh:
        json.dump(out, fh)
    print(len(out["runs"]), "runs")


if __name__ == "__main__":
    os.makedirs(PARTS, exist_ok=True)
    a = sys.argv[1:]
    if a[0] == "gate":
        sec_gate()
    elif a[0] == "batch":
        J = jobs(a[1])
        i, n = (int(a[2]), int(a[3])) if len(a) > 3 else (0, 1)
        for c in J[i::n]:
            run_one(c)
    elif a[0] == "pw":
        sec_pw()
    elif a[0] == "merge":
        merge()
