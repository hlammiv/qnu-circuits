"""L3e5: why the (B) Trotter constant of the second (y-symmetric) N = 7 state
jumps to K = 6.2, and what K L3 should use at N = 7.

Same setup as l3e / l3e2: 11 modes, mu = 0.3, dm21 = 0.3, dm31 = 1, t = 6,
order 2 (Strang), dE_tol = 0.3, K = err_A(6) / dt^2.  States are all-e Slater
determinants given by their mode list (flavor e: orbital = mode index).

Sections (from the qnu-circuits root):
  python3 analysis/l3e5/l3e5.py kv N <state>            Fock-space K-V Strang (V = sum of all pair terms
                                                        applied exactly): the kinetic-splitting part of the error
  python3 analysis/l3e5/l3e5.py prod N <state> dt [cycle] [every] [drop]
                                                        (B) product-space run (l3e2 LeanPairwise, complex128)
                                                        with err_A(t) every `every` steps; parts/prod_*.json
                                                        (+ the final Fock error vector in scratch/, not kept);
                                                        drop "zx,zy[,class];..." removes those pair-momentum blocks / classes
                                                        from H (product and exact; diagnostic)
  python3 analysis/l3e5/l3e5.py proxy N <state>         Fock-space class weights <||H_g psi(t)||^2>_t (see proxy())
<state>: "chain", "second", or a mode list such as "1,0;1,1;1,-1;2,0".
Threads: NUMBA_NUM_THREADS.
"""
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
sys.path.insert(0, os.path.join(AN, ".."))
from qnu import nbody as NB, weights as W, hamiltonians as HM, pairwise as PW  # noqa: E402


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(AN, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


L3E2 = _load("l3e2_mod", "l3e2/l3e2.py")
L3E = L3E2.L3E
P, T, M11, ZI = L3E.P, L3E.T, L3E.M11, L3E.ZI
DE = 0.3
PARTS = os.path.join(HERE, "parts")
SCR = os.path.join(HERE, "scratch")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def parse_state(N, s):
    if s == "chain":
        zs = L3E.CHAIN[:N]
    elif s == "second":
        zs = L3E.ALT[N]
    else:
        zs = [tuple(int(x) for x in p.split(",")) for p in s.split(";")]
    zs = sorted(tuple(z) for z in zs)
    assert len(zs) == N and len(set(zs)) == N
    Z = (sum(z[0] for z in zs), sum(z[1] for z in zs))
    return zs, Z, sorted(ZI[z] for z in zs)


def keep_blocks(drop):
    """Pair-momentum blocks kept when `drop` (list of Z, or (zx, zy, class index)) is removed (diagnostic only)."""
    if not drop:
        return None
    dz = {tuple(d) for d in drop if len(d) == 2}
    dc = {(tuple(d[:2]), d[2]) for d in drop if len(d) == 3}
    keep = []
    for b in W.z_blocks(M11):
        if b.Z in dz:
            continue
        ncls = len(W.energy_classes(b.energies, DE))
        if any(z == b.Z for z, _ in dc):
            keep += [(b.Z, ci) for ci in range(ncls) if (b.Z, ci) not in dc]
        else:
            keep.append(b.Z)
    return keep


class _DropH:
    """Context: PW.PairwiseProduct builds H_nunu without the dropped pair-momentum blocks."""
    def __init__(self, blocks):
        self.blocks = blocks

    def __enter__(self):
        self.orig = PW.HM.H_nunu
        if self.blocks is not None:
            PW.HM.H_nunu = lambda *a, **k: self.orig(*a, blocks=self.blocks, **k)

    def __exit__(self, *e):
        PW.HM.H_nunu = self.orig


def tag(zs):
    return "_".join(f"{a}{b:+d}" for a, b in zs)


def fock_ops(N, Z):
    S = NB.sector_basis(M11, N, Z)
    HK, _ = NB.sector_H(M11, P, N, Z, include_nunu=False, sector=S)
    HV, _ = NB.sector_H(M11, P, N, Z, include_kin=False, dE_tol=DE, sector=S, max_bytes=2**31)
    return S, HK.tocsc(), HV.tocsc()


def exact_curve(H, v0, n):
    """psi_exact(k T / n), k = 0..n."""
    return spla.expm_multiply(-1j * H, v0, start=0, stop=T, num=n + 1, endpoint=True)


# ------------------------------------------------------------------ K-V part
def kv(N, s, dt=0.2):
    zs, Z, orbs = parse_state(N, s)
    S, HK, HV = fock_ops(N, Z)
    H = HK + HV
    v0 = S.basis_state(orbs)
    n = int(round(T / dt))
    ex = exact_curve(H, v0, n)
    v = v0.astype(complex)
    errs = []
    for k in range(n):
        v = spla.expm_multiply(-0.5j * dt * HK, v)
        v = spla.expm_multiply(-1j * dt * HV, v)
        v = spla.expm_multiply(-0.5j * dt * HK, v)
        errs.append(float(np.linalg.norm(v - ex[k + 1])))
    out = dict(N=N, state=s, modes=zs, Z=Z, dt=dt, K_KV=errs[-1] / dt ** 2, curve=[e / dt ** 2 for e in errs])
    log(f"kv N={N} {s}: K_KV = {out['K_KV']:.4f}")
    return out


# ------------------------------------------------------------------ product-space run
def prod(N, s, dt, cycle=L3E2.CYCLE, every=1, drop=()):
    zs, Z, orbs = parse_state(N, s)
    blocks = keep_blocks(drop)
    dtag = ("_drop" + "_".join("".join(f"{c:+d}" for c in d) for d in drop)) if drop else ""
    name = f"prod_N{N}_{tag(zs)}_{cycle}_dt{dt}{dtag}"
    fn = os.path.join(PARTS, name + ".json")
    if os.path.exists(fn):
        log(f"skip {fn}")
        return
    S = NB.sector_basis(M11, N, Z)
    H, _ = NB.sector_H(M11, P, N, Z, dE_tol=DE, sector=S, max_bytes=2**31, blocks=blocks)
    v0 = S.basis_state(orbs)
    n = int(round(T / dt))
    t0 = time.time()
    ex = exact_curve(H.tocsc(), v0, n)
    vh = spla.expm_multiply(-0.63j * T * H.tocsc(), spla.expm_multiply(-0.37j * T * H.tocsc(), v0))
    split = float(np.linalg.norm(vh - ex[-1]))
    log(f"exact N={N} {s}: dim {S.dim}, split check {split:.1e}, {time.time()-t0:.0f} s")
    os.makedirs(PARTS, exist_ok=True)
    with _DropH(blocks):
        lp = L3E2.LeanPairwise(M11, P, N, Z, DE, dtype=np.complex128)
    lp.fock_setup(S)
    for (i, j) in lp.pw.pairs:
        lp.tasks(i, j)
    x = lp.from_fock(v0)
    curve = []
    t1 = time.time()
    prog = os.path.join(PARTS, name + ".progress")

    def cb(k, v):
        if k % every == 0 or k == n:
            f = lp.to_fock(v)
            n2 = L3E2.norm2(v)
            a_, b_ = L3E2._supp_sums(v, f, lp.occ, lp.perms, lp.signs, lp.lookup, lp.M, lp.F, lp.w)
            ov = np.vdot(ex[k], f)
            curve.append(dict(k=k, t=k * dt, errA=float(np.linalg.norm(f - ex[k])),
                              errA_phasefixed=float(np.linalg.norm(f * np.exp(-1j * np.angle(ov)) - ex[k])),
                              phase=float(np.angle(ov)), overlap_abs=float(abs(ov)),
                              leak=float(math.sqrt(max(0.0, n2 - a_ + b_)))))
            if k == n:
                os.makedirs(SCR, exist_ok=True)
                np.savez(os.path.join(SCR, name + ".npz"), f=f, fex=ex[-1], occ=S.occ)
        el = time.time() - t1
        with open(prog, "w") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} step {k}/{n}, {el:.0f} s, eta {(n-k)*el/k/3600:.2f} h\n")
    lp.run(x, T, n, cycle=cycle, cb=cb)
    out = dict(N=N, state=s, modes=zs, Z=list(Z), dt=dt, cycle=cycle, dropped_pair_blocks=[list(d) for d in drop],
               fock_dim=S.dim, state_dim=lp.dim,
               split_check=split, K=curve[-1]["errA"] / dt ** 2,
               K_phasefixed=curve[-1]["errA_phasefixed"] / dt ** 2, leak=curve[-1]["leak"], curve=curve,
               seconds=time.time() - t1, threads=L3E2.numba.get_num_threads(), maxrss_gb=L3E2.rss_gb())
    log(f"prod N={N} {s} {cycle} dt={dt}: K = {out['K']:.4f}, phase-fixed {out['K_phasefixed']:.4f}, leak {out['leak']:.2e}, {out['seconds']:.0f} s")
    os.makedirs(PARTS, exist_ok=True)
    with open(fn, "w") as fh:
        json.dump(out, fh, indent=1)
    if os.path.exists(prog):
        os.remove(prog)


# ------------------------------------------------------------------ (A) for comparison
def coll(N, s, dt):
    """(A) collective step (l3e LeanFockCollective) on the whole Fock space; err_A as l3e (incl. weight
    outside the Z sector) and with the best global phase removed."""
    zs, Z, orbs = parse_state(N, s)
    name = f"collA_N{N}_{tag(zs)}_dt{dt}"
    fn = os.path.join(PARTS, name + ".json")
    if os.path.exists(fn):
        log(f"skip {fn}")
        return
    S = NB.sector_basis(M11, N, Z)
    H, _ = NB.sector_H(M11, P, N, Z, dE_tol=None, sector=S, max_bytes=6 * 2**30)
    v0 = S.basis_state(orbs)
    vt = spla.expm_multiply(-1j * T * H.tocsc(), v0)
    del H
    F, tw = L3E.collective(N)
    idx = F.FS.index_occ(S.occ)
    x = np.zeros(F.FS.dim, complex)
    x[idx] = v0
    n = int(round(T / dt))
    t0 = time.time()
    v = F.run(x, T, n, 2)
    f = v[idx]
    out_Z = float(math.sqrt(max(0.0, np.linalg.norm(v) ** 2 - np.linalg.norm(f) ** 2)))
    ov = np.vdot(vt, f)
    errA = float(math.sqrt(np.linalg.norm(f - vt) ** 2 + out_Z ** 2))
    errpf = float(math.sqrt(np.linalg.norm(f * np.exp(-1j * np.angle(ov)) - vt) ** 2 + out_Z ** 2))
    out = dict(treatment="A", N=N, state=s, modes=zs, Z=list(Z), dt=dt, K=errA / dt ** 2, K_phasefixed=errpf / dt ** 2,
               out_of_Z=out_Z, phase=float(np.angle(ov)), seconds=time.time() - t0)
    log(f"(A) N={N} {s} dt={dt}: K = {out['K']:.4f}, phase-fixed {out['K_phasefixed']:.4f}, out of Z {out_Z:.2e}")
    os.makedirs(PARTS, exist_ok=True)
    with open(fn, "w") as fh:
        json.dump(out, fh, indent=1)


# ------------------------------------------------------------------ Fock-space class weights
STRONG = [((3, 1), 1), ((3, -1), 1)]          # lambda = 4.0, width 0.229: (1,-+1)(2,+-2) <-> (1,+-2)(2,-+1)


def class_groups():
    """Pair classes (Z, ci) grouped: 'strong31' (STRONG), 'big' (other classes with lambda >= 2 that
    change the mode pair), 'rest'."""
    g = {"strong31": [], "big": [], "rest": []}
    for b in W.z_blocks(M11):
        if b.null:
            continue
        for ci, c in enumerate(W.energy_classes(b.energies, DE)):
            lam = float(np.sum(np.abs(b.fvals[c]) ** 2))
            if lam <= 1e-12:
                continue
            nmp = len({tuple(sorted(b.pairs[i])) for i in c})
            key = "strong31" if (b.Z, ci) in STRONG else ("big" if lam >= 2 and nmp > 1 else "rest")
            g[key].append((b.Z, ci))
    return g


def proxy(N, s, n=30):
    """Time averages over t in [0, 6] of ||H_g psi(t)||^2 for the class groups g (exact Fock evolution)."""
    zs, Z, orbs = parse_state(N, s)
    S = NB.sector_basis(M11, N, Z)
    H, _ = NB.sector_H(M11, P, N, Z, dE_tol=DE, sector=S, max_bytes=2**31)
    ex = exact_curve(H.tocsc(), S.basis_state(orbs), n)
    out = dict(N=N, modes=zs, Z=list(Z), fock_dim=S.dim)
    for key, bl in class_groups().items():
        Hg, _ = NB.sector_H(M11, P, N, Z, include_kin=False, dE_tol=DE, blocks=bl, sector=S, max_bytes=2**31)
        x = Hg @ ex.T
        out[key] = float(np.mean(np.sum(np.abs(x) ** 2, axis=0)))
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    if a[0] == "kv":
        r = kv(int(a[1]), a[2])
        os.makedirs(PARTS, exist_ok=True)
        zs = parse_state(int(a[1]), a[2])[0]
        with open(os.path.join(PARTS, f"kv_N{a[1]}_{tag(zs)}.json"), "w") as fh:
            json.dump(r, fh, indent=1)
    elif a[0] == "prod":
        drop = [tuple(int(c) for c in z.split(",")) for z in a[6].split(";")] if len(a) > 6 else ()
        prod(int(a[1]), a[2], float(a[3]), a[4] if len(a) > 4 else L3E2.CYCLE, int(a[5]) if len(a) > 5 else 1, drop)
    elif a[0] == "proxy":
        print(json.dumps(proxy(int(a[1]), a[2])))
    elif a[0] == "coll":
        coll(int(a[1]), a[2], float(a[3]))
    else:
        raise SystemExit(__doc__)
