"""L3e4: (A) with the total momentum Z projected every Trotter step (new runs).

The end-of-run measurement of Z needs no new run: it follows from the l3e6 / l3e7 records
(summary.py).  Projecting Z after every step (a mid-circuit Z measurement, post-selected on the
initial Z) changes the dynamics, so it is run here with the l3e6 (A) code path (lean Fock
collective, kg order, order 2, t = 6, mu = 0.3, dm21 = 0.3, dm31 = 1, all-e Slater states).

Per state:  v <- P_Z S(dt) v, n = 6 / dt times;  p_keep = ||v||^2 (all post-selections pass);
  K_step    = min_phi || e^{i phi} v / ||v|| - psi_exact || / dt^2
  K_noproj  = the l3e6 phase-fixed K of the same run without projection (check: equals l3e6)
  K_end     = end-only measurement (project once at t = 6, renormalise)

Usage (from the qnu-circuits root):
  python3 analysis/l3e4/l3e4.py zproj <grid> N dt <states> [part parts]
      <states>: "all", "file:<path>" or one "zx,zy;..." list; appends to
      parts/zproj_A_<grid>_N<N>_dt<dt>.jsonl, skipping states already there;
      NOREF=1 skips the unprojected reference run (K_noproj, K_end then null)
  python3 analysis/l3e4/l3e4.py haar A|B <grid> N dt zx,zy nsamp [seed]
      Haar-random superpositions of the all-e states of sector Z (check of summary.py's formula)
Single-threaded ((B) uses NUMBA_NUM_THREADS).
"""
import fcntl
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..")
spec = importlib.util.spec_from_file_location("l3e6", os.path.join(AN, "l3e6", "l3e6.py"))
X = importlib.util.module_from_spec(spec)
sys.modules["l3e6"] = X
spec.loader.exec_module(X)
PARTS = os.path.join(HERE, "parts")


def pf_err(f, vt):
    ov = np.vdot(vt, f)
    return math.sqrt(max(0.0, np.linalg.norm(f) ** 2 + 1 - 2 * abs(ov)))


def zproj(g, N, dt, states, part=0, parts=1, ref=True):
    modes = X.modes_of(g)
    zi = {z: i for i, z in enumerate(modes)}
    fn = os.path.join(PARTS, f"zproj_A_{g}_N{N}_dt{dt}.jsonl")
    os.makedirs(PARTS, exist_ok=True)
    done = set()
    if os.path.exists(fn):
        done = {json.loads(line)["state"] for line in open(fn)}
    todo = [zs for k, zs in enumerate(states) if k % parts == part and X.fmt(sorted(zs)) not in done]
    X.log(f"zproj grid {g} N={N} dt={dt}: {len(todo)} states (part {part}/{parts})")
    if not todo:
        return
    todo.sort(key=lambda zs: (sum(z[0] for z in zs), sum(z[1] for z in zs)))
    n = int(round(X.T / dt))
    F, tw = X.collective(g, N)
    cur = None
    for zs in todo:
        zs = sorted(zs)
        Z = (sum(z[0] for z in zs), sum(z[1] for z in zs))
        t0 = time.time()
        if cur is None or cur[0] != Z:
            S = X.NB.sector_basis(modes, N, Z)
            H, _ = X.NB.sector_H(modes, X.P, N, Z, dE_tol=None, sector=S, max_bytes=2**31)
            cur = (Z, S, H.tocsc(), F.FS.index_occ(S.occ))
        _, S, H, idx = cur
        v0 = S.basis_state(sorted(zi[z] for z in zs))
        vt = spla.expm_multiply(-1j * X.T * H, v0)
        x = np.zeros(F.FS.dim, complex)
        x[idx] = v0
        # no projection, one step per call (checks that per-step calls equal F.run(x, T, n));
        # skipped with ref=False (NOREF=1), the l3e6 / l3e7 record of the state has it
        K_noproj = K_end = outZ = None
        if ref:
            u = x.copy()
            for _ in range(n):
                u = F.run(u, dt, 1, 2)
            f = u[idx]
            outZ2 = max(0.0, np.linalg.norm(u) ** 2 - np.linalg.norm(f) ** 2)
            K_noproj = math.sqrt(pf_err(f, vt) ** 2 + outZ2) / dt ** 2
            K_end = pf_err(f / np.linalg.norm(f), vt) / dt ** 2
            outZ = math.sqrt(outZ2)
        # projection after every step
        w = x.copy()
        keep = []
        for _ in range(n):
            w = F.run(w, dt, 1, 2)
            y = np.zeros_like(w)
            y[idx] = w[idx]
            keep.append(float(np.linalg.norm(y) ** 2 / np.linalg.norm(w) ** 2))
            w = y
        p_keep = float(np.linalg.norm(w) ** 2)
        fs = w[idx] / math.sqrt(p_keep)
        rec = dict(state=X.fmt(zs), Z=list(Z), fock_dim=S.dim, dt=dt,
                   K_step=pf_err(fs, vt) / dt ** 2, p_keep=p_keep, min_step_keep=min(keep),
                   K_noproj=K_noproj, out_of_Z_noproj=outZ, K_end=K_end,
                   seconds=time.time() - t0)
        with open(fn, "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            fh.write(json.dumps(rec) + "\n")
        X.log(f"{X.fmt(zs)}: K_noproj {K_noproj} K_end {K_end} K_step {rec['K_step']:.4f} "
              f"p_keep {p_keep:.5f} ({rec['seconds']:.0f} s)")


def haar(tr, g, N, dt, Z, nsamp, seed=1):
    """Direct check of the Haar formula of summary.py: nsamp Haar-random superpositions of the
    all-e Slater states of sector Z, each run through the (A) or (B) Trotter evolution of l3e6;
    appends {pf, raw} per sample to parts/haar_<tr>_<grid>_N<N>_Z<zx>,<zy>_dt<dt>.jsonl."""
    modes = X.modes_of(g)
    zi = {z: i for i, z in enumerate(modes)}
    fn = os.path.join(PARTS, f"haar_{tr}_{g}_N{N}_Z{Z[0]},{Z[1]}_dt{dt}.jsonl")
    os.makedirs(PARTS, exist_ok=True)
    n = int(round(X.T / dt))
    S = X.NB.sector_basis(modes, N, Z)
    H, _ = X.NB.sector_H(modes, X.P, N, Z, dE_tol=X.DE if tr == "B" else None, sector=S, max_bytes=2**31)
    H = H.tocsc()
    sts = [zs for zs in X.all_states(g, N) if (sum(z[0] for z in zs), sum(z[1] for z in zs)) == tuple(Z)]
    B = [S.basis_state(sorted(zi[tuple(z)] for z in zs)) for zs in sts]
    if tr == "A":
        F, tw = X.collective(g, N)
        idx = F.FS.index_occ(S.occ)
    else:
        lp = X.L3E2.LeanPairwise(modes, X.P, N, tuple(Z), X.DE, dtype=np.complex128)
        lp.fock_setup(S)
        for (i, j) in lp.pw.pairs:
            lp.tasks(i, j)
    rng = np.random.default_rng(seed)
    X.log(f"haar {tr} {g} N={N} Z={Z}: d = {len(sts)} all-e states, Fock dim {S.dim}")
    for k in range(nsamp):
        t0 = time.time()
        a = rng.normal(size=len(sts)) + 1j * rng.normal(size=len(sts))
        a /= np.linalg.norm(a)
        v0 = sum(c * b for c, b in zip(a, B))
        vt = spla.expm_multiply(-1j * X.T * H, v0)
        if tr == "A":
            x = np.zeros(F.FS.dim, complex)
            x[idx] = v0
            v = F.run(x, X.T, n, 2)
            f = v[idx]
            extra2 = max(0.0, np.linalg.norm(v) ** 2 - np.linalg.norm(f) ** 2)
        else:
            x = lp.from_fock(v0)
            lp.run(x, X.T, n, cycle=X.CYCLE)
            f = lp.to_fock(x)
            extra2 = 0.0
        raw, pf, ph = X.errs(f, vt, extra2)
        rec = dict(sample=k, seed=seed, d=len(sts), K=raw / dt ** 2, K_phasefixed=pf / dt ** 2,
                   seconds=time.time() - t0)
        with open(fn, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        X.log(f"sample {k}: K {rec['K']:.4f} pf {rec['K_phasefixed']:.4f}")


def states_arg(g, N, s):
    if s == "all":
        return X.all_states(g, N)
    if s.startswith("file:"):
        return [X.parse(line.strip()) for line in open(s[5:]) if line.strip()]
    return [X.parse(s)]


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "zproj":
        g, N, dt = a[1], int(a[2]), float(a[3])
        part, parts = (int(a[5]), int(a[6])) if len(a) > 6 else (0, 1)
        zproj(g, N, dt, states_arg(g, N, a[4]), part, parts, ref=os.environ.get("NOREF") != "1")
    elif a[0] == "haar":
        tr, g, N, dt = a[1], a[2], int(a[3]), float(a[4])
        Z = tuple(int(x) for x in a[5].split(","))
        haar(tr, g, N, dt, Z, int(a[6]), int(a[7]) if len(a) > 7 else 1)
    else:
        raise SystemExit(__doc__)
