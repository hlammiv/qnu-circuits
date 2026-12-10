"""C6 verification: twirl length, reconstruction, W, one twirl point on 11
modes (N = 2: every physical input; N = 3: every momentum triple, random
flavors), and one full first-order step for N = 3 on 11 modes.
Writes verify.json (and prints verify.out).  About 30-60 min on a loaded
machine; pass section names (labels, recon, W, point, step) to run a subset.

  bash -c 'ulimit -v 3000000; OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 timeout 7200 \\
      python3 analysis/c6/verify.py > analysis/c6/verify.out'
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, hamiltonians as HM, twirl as TW, evolution as EV, stateprep as SP  # noqa: E402

P = HM.Params(mu=0.3)
GRIDS = {"11": grid.modes(3, True), "28": grid.modes(3, False), "35": grid.modes(5, True)}
SECTIONS = sys.argv[1:] or ["labels", "recon", "W", "point", "step"]
OUT = os.path.join(HERE, "verify.json")
res = json.load(open(OUT)) if os.path.exists(OUT) and sys.argv[1:] else {}


def log(*a):
    print(*a, flush=True)


def save():
    json.dump(res, open(OUT, "w"), indent=1, default=lambda o: o.tolist()
              if hasattr(o, "tolist") else str(o))


TWS = {g: TW.build_twirl(m) for g, m in GRIDS.items()}

if "labels" in SECTIONS:
    out = {}
    for g, m in GRIDS.items():
        t0 = time.time()
        idx, lat = TW.min_lattice_index(m)
        a3, L3 = TW.find_label(m, Ls=[3 ** j for j in range(3, 8)])
        tw = TWS[g]
        out[g] = dict(n_nonnull_Z=tw.n_labels, min_lattice_index=idx, lattices=lat,
                      L=tw.L, a=tw.a, L_power3=L3, a_power3=a3, det=tw.det)
        log(f"[labels] {g} modes: {tw.n_labels} non-null Z, min lattice index {idx} {lat}, "
            f"cyclic L={tw.L} a={tw.a.tolist()}, power-of-3 L={L3} a={a3.tolist()} "
            f"({time.time() - t0:.1f}s)")
    for seed in (0, 1, 2):
        a, L = TW.find_label(GRIDS["11"], 0.0, seed=seed, tries=20000)
        out.setdefault("11_B0", []).append(dict(seed=seed, L=L, a=a))
        log(f"[labels] 11 modes B(dE=0): seed {seed}: L={L} a={a.tolist()} "
            f"({TW.nonnull_labels(GRIDS['11'], 0.0)[1].shape[0]} non-null (Z, shell))")
    res["labels"] = out
    save()

if "recon" in SECTIONS:
    out = {}
    for g, tw in TWS.items():
        r = TW.check_reconstruction(tw, P)
        out[g] = r
        log(f"[recon] {g} A: {r}")
    tw = TW.build_twirl(GRIDS["11"], 0.0, seed=0, tries=20000)
    out["11_B0"] = dict(TW.check_reconstruction(tw, P), L=tw.L)
    log(f"[recon] 11 B0 (L={tw.L}): {out['11_B0']}")
    res["recon"] = out
    save()

if "W" in SECTIONS:
    out = {}
    for g, m in GRIDS.items():
        n = grid.n_trits_needed(m)
        for mode in ("nt", "ft"):
            Wd = TW.build_W(TWS[g], mode)
            nq = 2 * n
            k = nq + Wd.n_anc
            C = TW.W_circuit(Wd, list(range(nq)), list(range(nq, k)), k, mode)
            rows = np.zeros((2, k), dtype=np.int8)
            rows[0, :nq], rows[1, :nq] = Wd.c1, Wd.c2
            r, a, tg = SP.sim_sparse(C, rows, np.ones(2), np.arange(2))
            lut = {SP.z1_code(z, n): i for i, z in enumerate(m)}
            err = leak = 0.0
            for j, tv in enumerate((TWS[g].chat, TWS[g].shat)):
                got = np.zeros(len(m), dtype=complex)
                for rr, aa in zip(r[tg == j], a[tg == j]):
                    c = tuple(int(x) for x in rr[:nq])
                    if c in lut and not rr[nq:].any():
                        got[lut[c]] += aa
                    else:
                        leak += abs(aa) ** 2
                err = max(err, float(np.abs(got - np.exp(1j * Wd.alpha[j]) * tv).max()))
            cs = TW.census(C)
            out[f"{g} {mode}"] = dict(err=err, leak=leak, steps=len(Wd.steps), info=Wd.info,
                                      anc=Wd.n_anc, **cs)
            log(f"[W] {g} {mode}: err {err:.1e} leak {leak:.1e} steps {len(Wd.steps)} "
                f"{Wd.info} SUM {cs['sum']} T {cs['T']} nondiag {cs['nondiag']} "
                f"zeta9 {cs['zeta9']} anc {Wd.n_anc}")
    res["W"] = out
    save()

if "point" in SECTIONS:
    out = {}
    tw = TWS["11"]
    for N, kw, dt in ((2, dict(all_inputs=True), 2.1), (3, {}, 0.9)):
        for mode in ("nt", "ft"):
            t0 = time.time()
            r = TW.verify_point(tw, P, dt, N, mode, **kw)
            r["seconds"] = time.time() - t0
            out[f"N{N} {mode}"] = r
            log(f"[point] 11 modes N={N} {mode} dt={dt}: {r}")
            res["point"] = out
            save()

if "step" in SECTIONS:
    out = {}
    m = GRIDS["11"]
    tw = TWS["11"]
    N, dt, n_sp = 3, 0.4, 33
    Q = EV.antisym_isometry_N(n_sp, N)
    rng = np.random.default_rng(1)
    cols = np.sort(rng.choice(Q.shape[1], 4, replace=False))
    psi = Q[:, cols].toarray()
    U1 = np.kron(P.U, np.eye(len(m)))

    def conj(x, U):
        return EV._one_body(x.reshape((n_sp,) * N + (x.shape[1],)), U, N).reshape(x.shape)

    for mode in ("nt", "ft"):
        t0 = time.time()
        C, L, _ = TW.collective_step_circuit(tw, P, dt, N, mode, kinetic=True, mass_basis=True)
        o, leak = TW.simulate_states(C, tw, L, psi)
        pf = conj(psi, U1)
        ref = conj(EV.trotter_evolve_collective(m, P, N, pf, dt, 1, 1, twirl=tw), U1.conj().T)
        ex = EV.collective_leak_error(m, P, N, dt, 1, 1, psi=pf, twirl=tw)
        lk = np.linalg.norm(o - EV.apply_antisymmetrizer(o, n_sp, N), axis=0)
        r = dict(n_ops=len(C.ops), qutrits=L.k, inputs=cols, err_vs_classical=float(np.abs(o - ref).max()),
                 register_leak=float(leak.max()), antisym_leak=float(lk.max()),
                 classical_leak=ex["leak"], err_vs_exact=ex["err"], seconds=time.time() - t0)
        out[mode] = r
        log(f"[step] N=3 11 modes {mode} dt={dt} (mass basis, D_h frame, L={tw.L}): {r}")
        res["step"] = out
        save()
