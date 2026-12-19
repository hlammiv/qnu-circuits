"""L3e3: leading-order (LO) BCH Trotter constant of (B) in the Fock sector, every state.

(B) = windowed H_eff (dE_tol = 0.3), pairwise Strang, layers-cyclic, t = 6, mu = 0.3,
dm21 = 0.3, dm31 = 1, 11-mode grid, all-e Slater determinants (as analysis/l3e6).

One Strang step is exp(dt X + dt^3 E_k + O(dt^5)).  On the antisymmetric space E_k becomes the
b-body Fock kernel W_k (b = min(N, 4); bch.py, kernel.py, sq4.py), and the first-order error of
the projected Trotter state is dt^2 phi with

    phi <- U(dt/2) [ U(dt/2) phi + dt W_k U(dt/2) psi ],   psi advanced exactly,

(phi carries the dt^3 / dt^2 = dt), so  K_raw = ||phi||,  K_pf = ||phi - <psi|phi> psi||
(<psi|phi> is imaginary at this order: W is anti-Hermitian).  For layers-cyclic every W_k is
the same operator, so the dt -> 0 limit is the midpoint rule of int_0^T U(T-t) W U(t) psi dt;
K_LO(dt) converges as dt^2 and `K_inf` is the Richardson value (4 K(dt/2) - K(dt)) / 3.

Usage (from qnu-circuits):
  python3 analysis/l3e3/l3e3.py unit                       kernel vs product space, N = 2..5
  python3 analysis/l3e3/l3e3.py surv N <states> [dt,dt..] [part parts] [--mass] [--batch B]
      states: all | orbits (one per mirror pair) | measured | file:<path> | "zx,zy;..."
      -> parts/lo_B_11_N<N>.jsonl (appended per state; resumable; split by part / parts)
  python3 analysis/l3e3/l3e3.py mass N <state>             mass-basis LO vs flavour LO
  python3 analysis/l3e3/l3e3.py bench N [ns] [dt]          time one LO run, largest all-e sector
  python3 analysis/l3e3/l3e3.py summary                    l3e3.json, l3e3.png / .pdf
Threads: NUMBA_NUM_THREADS (applier), OMP_NUM_THREADS (sparse H).
"""
from __future__ import annotations

import fcntl
import glob
import itertools
import json
import math
import os
import re
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(AN, ".."))
sys.path.insert(0, HERE)
from qnu import nbody as NB  # noqa: E402
import bch  # noqa: E402
import kernel as KR  # noqa: E402
import sq4  # noqa: E402

T = 6.0
DE = KR.DE
G = KR.GRID
PARTS = os.path.join(HERE, "parts")
DTS = (0.4, 0.2)
log = KR.log


def modes_of(g=G):
    return KR.modes_of(g)


def all_states(N, g=G):
    return [list(c) for c in itertools.combinations(modes_of(g), N)]


def parse(s):
    return [tuple(int(x) for x in p.split(",")) for p in s.split(";")]


def fmt(zs):
    return ";".join(f"{a},{b}" for a, b in zs)


def mirror(zs):
    return sorted((a, -b) for a, b in zs)


def orbits(states):
    """One state per mirror pair (b -> -b), the lexicographically smaller one."""
    seen, out = set(), []
    for zs in states:
        zs = sorted(map(tuple, zs))
        key = min(tuple(zs), tuple(mirror(zs)))
        if key not in seen:
            seen.add(key)
            out.append(list(key))
    return out


def Zof(zs):
    return (sum(z[0] for z in zs), sum(z[1] for z in zs))


# ------------------------------------------------------------------ measured (B) data
def measured(N=None):
    """{(N, state): {dt: (K, K_pf)}} for (B), 11 modes, layers-cyclic: analysis/l3e6 surv parts
    and the analysis/l3e5 prod runs (as analysis/l3e6/summary.py)."""
    out = {}
    for fn in glob.glob(os.path.join(AN, "l3e6", "parts", "surv_B_11_N*_dt*.jsonl")):
        n, dt = re.match(r"surv_B_11_N(\d+)_dt([\d.]+)\.jsonl", os.path.basename(fn)).groups()
        for line in open(fn):
            r = json.loads(line)
            out.setdefault((int(n), r["state"]), {})[float(dt)] = (r["K"], r["K_phasefixed"])
    for fn in glob.glob(os.path.join(AN, "l3e5", "parts", "prod_N*_layers-cyclic_dt*.json")):
        if "drop" in fn:
            continue
        r = json.load(open(fn))
        if r.get("dropped_pair_blocks"):
            continue
        st = fmt(sorted(map(tuple, r["modes"])))
        out.setdefault((r["N"], st), {}).setdefault(r["dt"], (r["K"], r["K_phasefixed"]))
    if N is not None:
        out = {k: v for k, v in out.items() if k[0] == N}
    return out


# ------------------------------------------------------------------ initial states
def flavor_state(S, zs, zi):
    return S.basis_state(sorted(zi[tuple(z)] for z in zs))


def mass_state(S, zs, zi, U):
    """prod_k (sum_i conj(U[e, i]) b+_{i, m_k}) |0>, k in ascending mode order (= the order of
    the all-e determinant b+_{e,m_1} ... b+_{e,m_N}|0>), in the mass basis (orbital i*M + m)."""
    M = len(zi)
    ms = sorted(zi[tuple(z)] for z in zs)
    c = np.conj(np.asarray(U)[0, :])
    psi = np.zeros(S.dim, dtype=complex)
    for fl in itertools.product(range(3), repeat=len(ms)):
        orb = [a * M + m for a, m in zip(fl, ms)]
        amp = np.prod([c[a] for a in fl])
        inv = sum(1 for i in range(len(orb)) for j in range(i + 1, len(orb)) if orb[i] > orb[j])
        psi[S.index(sorted(orb))] += (-1) ** inv * amp
    return psi


def mass_sectors(S, M):
    """Label of each determinant: (#mass-1, #mass-2, #mass-3) occupation."""
    fl = S.occ.astype(np.int64) // M
    return np.stack([(fl == a).sum(1) for a in range(3)], 1)


# ------------------------------------------------------------------ LO core
class Gen:
    """-i (H - hbar), hbar = tr H / dim, kept once per sector: a scipy CSR (for the 1-norm
    estimates) and a numba-parallel copy (for the Taylor steps)."""

    def __init__(self, H):
        n = H.shape[0]
        hbar = H.diagonal().real.sum() / n
        self.A = (-1j * (H - hbar * sp.identity(n, dtype=complex, format="csr"))).tocsr()
        self.mu = -1j * hbar
        self.par = sq4.CSRPar(self.A)
        from scipy.sparse.linalg import _expm_multiply as EM
        self.EM = EM
        self.norm1 = EM._exact_1_norm(self.A)


class Prop:
    """exp(-i tau H) on column blocks: scipy's expm_multiply algorithm (Al-Mohy & Higham) with
    the trace shift, 1-norm and Taylor degree / substep choice done once per (tau, #columns)."""

    def __init__(self, gen, tau):
        self.g, self.tau = gen, tau
        self.tol = 2.0 ** -53
        self._ms = {}

    def __call__(self, B):
        g = self.g
        n0 = 1 if B.ndim == 1 else B.shape[1]
        if n0 not in self._ms:
            ni = g.EM.LazyOperatorNormInfo(g.A, A_1_norm=g.norm1, ell=2, scale=self.tau)
            self._ms[n0] = g.EM._fragment_3_1(ni, n0, self.tol, ell=2)
        m, s_ = self._ms[n0]
        return g.EM._expm_multiply_simple_core(g.par, B, self.tau, g.mu, m, s_, self.tol)


class Group:
    """Everything for one (N, Z, tag): sector, H, step appliers."""

    def __init__(self, N, Z, tag="flav", g=G):
        t0 = time.time()
        self.N, self.Z, self.tag = N, Z, tag
        self.modes = modes_of(g)
        self.zi = {z: i for i, z in enumerate(self.modes)}
        self.P = KR.params(tag)
        self.S = NB.sector_basis(self.modes, N, Z)
        self.H, _ = NB.sector_H(self.modes, self.P, N, Z, dE_tol=DE, sector=self.S, max_bytes=2 ** 34)
        self.H = self.H.tocsr()
        self.Hnnz = self.H.nnz
        self.gen = Gen(self.H)
        self.H = None                    # only the shifted generator is kept
        Ws = KR.step_kernels(N, tag, g)
        uniq = {}
        self.app = []
        for W in Ws:
            if id(W) not in uniq:
                uniq[id(W)] = sq4.Applier(self.S, W, bch.body(N))
            self.app.append(uniq[id(W)])
        self.setup_s = time.time() - t0

    def psi0(self, zs):
        if self.tag == "mass":
            return mass_state(self.S, zs, self.zi, KR.params("flav").U)
        return flavor_state(self.S, zs, self.zi)

    def lo(self, Psi, dt, timing=None, max_cols=None):
        """phi (dim x ns) and psi(T) for the initial columns Psi.

        If every step has the same kernel (layers-cyclic), W is applied once to all midpoint
        states psi(t_k + dt/2) of all columns together (one gather, many right-hand sides), and
        phi = dt sum_k U(T - t_k - dt/2) W psi(t_k + dt/2) is accumulated by a Horner recursion.
        Otherwise the step recursion of the module docstring is used."""
        if len({id(a) for a in self.app}) == 1:
            return self._lo_batched(Psi, dt, timing, max_cols)
        return self._lo_steps(Psi, dt, timing)

    def _lo_batched(self, Psi, dt, timing=None, max_cols=None):
        n = int(round(T / dt))
        assert abs(n * dt - T) < 1e-9
        dim, ns = Psi.shape
        if max_cols is None:
            max_cols = max(1, int(2 ** 30 // (16 * dim)))      # ~1 GiB of midpoint states per chunk
        P2, P1 = Prop(self.gen, dt / 2), Prop(self.gen, dt)
        te = tw = 0.0
        t1 = time.time()
        Y = P2(Psi)
        mids = np.empty((dim, n, ns), dtype=complex)
        for k in range(n):
            if k:
                Y = P1(Y)
            mids[:, k, :] = Y
        psiT = P2(Y)
        te += time.time() - t1
        mids = mids.reshape(dim, n * ns)
        t1 = time.time()
        Wm = np.empty_like(mids)
        for c0 in range(0, n * ns, max_cols):
            Wm[:, c0:c0 + max_cols] = self.app[0](mids[:, c0:c0 + max_cols])
        tw += time.time() - t1
        del mids
        Wm = Wm.reshape(dim, n, ns)
        t1 = time.time()
        acc = Wm[:, 0, :].copy()
        for k in range(1, n):
            acc = P1(acc) + Wm[:, k, :]
        phi = dt * P2(acc)
        te += time.time() - t1
        if timing is not None:
            timing.update(expm_s=te, apply_s=tw, steps=n)
        return phi, psiT

    def _lo_steps(self, Psi, dt, timing=None):
        n = int(round(T / dt))
        assert abs(n * dt - T) < 1e-9
        ns = Psi.shape[1]
        Y = np.concatenate([np.zeros_like(Psi), Psi], axis=1)
        P2 = Prop(self.gen, dt / 2)
        tw = te = 0.0
        for k in range(n):
            t1 = time.time()
            Y = P2(Y)
            t2 = time.time()
            Y[:, :ns] += dt * self.app[k % len(self.app)](Y[:, ns:])
            t3 = time.time()
            Y = P2(Y)
            te += (t2 - t1) + (time.time() - t3)
            tw += t3 - t2
        if timing is not None:
            timing.update(expm_s=te, apply_s=tw, steps=n)
        return Y[:, :ns], Y[:, ns:]


def lo_numbers(phi, psi):
    ov = np.vdot(psi, phi)
    raw = float(np.linalg.norm(phi))
    pf = float(np.linalg.norm(phi - ov * psi))
    return raw, pf, ov


def surv(N, states, dts=DTS, part=0, parts=1, tag="flav", batch=8, g=G):
    os.makedirs(PARTS, exist_ok=True)
    fn = os.path.join(PARTS, f"lo_B_{g}_N{N}{'_mass' if tag == 'mass' else ''}.jsonl")
    done = set()
    if os.path.exists(fn):
        for line in open(fn):
            r = json.loads(line)
            done.add(r["state"])
    states = [sorted(map(tuple, zs)) for zs in states]
    states = [zs for zs in states if fmt(zs) not in done]
    groups = {}
    for zs in states:
        groups.setdefault(Zof(zs), []).append(zs)
    sizes = NB.sector_sizes(modes_of(g), N)
    order = sorted(groups, key=lambda Z: -sizes[Z] * len(groups[Z]))
    load = [0.0] * parts
    mine = []
    for Z in order:                       # greedy balance of (dim x #states) over parts
        p = int(np.argmin(load))
        load[p] += sizes[Z] * len(groups[Z])
        if p == part:
            mine.append(Z)
    log(f"surv LO N={N} tag={tag} dts={dts}: {sum(len(groups[Z]) for Z in mine)} states in "
        f"{len(mine)} sectors (part {part}/{parts}; {len(done)} done)")
    for Z in mine:
        grp = Group(N, Z, tag, g)
        log(f"  Z={Z} fock {grp.S.dim} H nnz {grp.Hnnz} setup {grp.setup_s:.0f} s")
        sts = groups[Z]
        lab = mass_sectors(grp.S, len(grp.modes)) if tag == "mass" else None
        for b0 in range(0, len(sts), batch):
            chunk = sts[b0:b0 + batch]
            Psi = np.stack([grp.psi0(zs) for zs in chunk], 1)
            res = {}
            for dt in dts:
                t0 = time.time()
                tm = {}
                phi, psiT = grp.lo(Psi, dt, tm)
                res[dt] = (phi, psiT, time.time() - t0, tm)
            for c, zs in enumerate(chunk):
                rec = dict(state=fmt(zs), modes=[list(z) for z in zs], Z=list(Z), N=N, fock_dim=grp.S.dim,
                           tag=tag, by_dt={})
                for dt in dts:
                    phi, psiT, sec, tm = res[dt]
                    raw, pf, ov = lo_numbers(phi[:, c], psiT[:, c])
                    rec["by_dt"][str(dt)] = dict(K=raw, K_phasefixed=pf, ov_re=float(ov.real),
                                                 ov_im=float(ov.imag), seconds=sec / len(chunk),
                                                 apply_s=tm["apply_s"] / len(chunk), expm_s=tm["expm_s"] / len(chunk))
                    if lab is not None:
                        sec_n = {}
                        for key in sorted(set(map(tuple, lab.tolist()))):
                            m = np.all(lab == key, axis=1)
                            sec_n[",".join(map(str, key))] = [float(np.linalg.norm(phi[m, c])),
                                                              float(np.linalg.norm(psiT[m, c]) ** 2)]
                        rec["by_dt"][str(dt)]["mass_sectors"] = sec_n
                if len(dts) >= 2:
                    d1, d2 = sorted(dts)[:2]
                    if abs(d2 - 2 * d1) < 1e-12:
                        for k in ("K", "K_phasefixed"):
                            rec[k + "_inf"] = (4 * rec["by_dt"][str(d1)][k] - rec["by_dt"][str(d2)][k]) / 3
                rec["K"] = rec["by_dt"][str(min(dts))]["K"]
                rec["K_phasefixed"] = rec["by_dt"][str(min(dts))]["K_phasefixed"]
                with open(fn, "a") as fh:
                    fcntl.flock(fh, fcntl.LOCK_EX)
                    fh.write(json.dumps(rec) + "\n")
                log(f"  LO N={N} {fmt(zs)}: K {rec.get('K_inf', rec['K']):.4f} pf "
                    f"{rec.get('K_phasefixed_inf', rec['K_phasefixed']):.4f}")


def states_arg(N, s):
    if s == "all":
        return all_states(N)
    if s == "orbits":
        return orbits(all_states(N))
    if s == "measured":
        return [parse(st) for (n, st) in measured(N)]
    if s.startswith("file:"):
        return [parse(line.strip()) for line in open(s[5:]) if line.strip()]
    return [parse(x) for x in s.split("/")]


# ------------------------------------------------------------------ checks
def unit():
    sys.path.insert(0, os.path.join(HERE, "tests"))
    import test_l3e3 as TT
    TT.test_bch_formula()
    log("BCH formula: ok")
    out = []
    for N, cap in ((2, 150_000), (3, 150_000), (4, 150_000), (5, 900_000)):
        r = TT.kernel_vs_product(N, cap=cap)
        log(f"kernel vs product N={N}: Z={r['Z']} fock {r['fock']} prod {r['prod']} rel err {r['rel_err']:.1e} "
            f"anti-Herm {r['antiherm']:.1e}")
        out.append(r)
    return out


def mass_check(N, zs, dt=0.1):
    """LO in the flavour basis vs the mass basis (U = 1, rotated initial state)."""
    Z = Zof(zs)
    out = {}
    for tag in ("flav", "mass"):
        grp = Group(N, Z, tag)
        psi = grp.psi0(zs)[:, None]
        phi, psiT = grp.lo(psi, dt)
        raw, pf, _ = lo_numbers(phi[:, 0], psiT[:, 0])
        out[tag] = (raw, pf)
        if tag == "mass":
            lab = mass_sectors(grp.S, len(grp.modes))
            keys = sorted(set(map(tuple, lab.tolist())))
            w0 = {k: float(np.linalg.norm(psi[np.all(lab == k, 1), 0]) ** 2) for k in keys}
            ph = {k: float(np.linalg.norm(phi[np.all(lab == k, 1), 0]) ** 2) for k in keys}
            # H and W conserve the mass-sector occupation: no weight moves between sectors
            leak = max(abs(float(np.linalg.norm(psiT[np.all(lab == k, 1), 0]) ** 2) - w0[k]) for k in keys)
            out["sectors"] = dict(n=len(keys), w0_sum=sum(w0.values()), phi2_sum=sum(ph.values()),
                                  phi2_total=raw ** 2, psi_weight_drift=leak)
    d = max(abs(out["flav"][0] - out["mass"][0]), abs(out["flav"][1] - out["mass"][1]))
    log(f"mass check N={N} {fmt(zs)} dt={dt}: flav {out['flav']} mass {out['mass']} |diff| {d:.1e}; "
        f"sectors {out['sectors']}")
    out["diff"] = d
    return out


def bench(N, ns=1, dt=0.2):
    """Time one LO evaluation (time-batched) of ns all-e states in the largest all-e sector."""
    sizes = NB.sector_sizes(modes_of(), N)
    sts = all_states(N)
    Z = max({Zof(zs) for zs in sts}, key=lambda z: sizes[z])
    chunk = [sorted(zs) for zs in sts if Zof(zs) == Z][:ns]
    t0 = time.time()
    grp = Group(N, Z)
    setup = time.time() - t0
    Psi = np.stack([grp.psi0(zs) for zs in chunk], 1)
    tm = {}
    t1 = time.time()
    phi, psiT = grp.lo(Psi, dt, tm)
    wall = time.time() - t1
    nthr = int(os.environ.get("NUMBA_NUM_THREADS", "0") or 0)
    r = dict(N=N, Z=list(Z), fock=grp.S.dim, ns=len(chunk), dt=dt, threads=nthr, setup_s=setup,
             lo_wall_s=wall, apply_s=tm["apply_s"], expm_s=tm["expm_s"], H_nnz=int(grp.Hnnz),
             kernel_nnz=int(grp.app[0].data.size), K=[lo_numbers(phi[:, c], psiT[:, c])[:2] for c in range(len(chunk))])
    log(f"bench N={N} Z={Z} fock {grp.S.dim} threads {nthr}: setup {setup:.0f} s, LO dt={dt} for {len(chunk)} "
        f"state(s) {wall:.0f} s (apply {tm['apply_s']:.0f} s on {tm['steps']*len(chunk)} vectors, expm {tm['expm_s']:.0f} s)")
    with open(os.path.join(PARTS, "bench.jsonl"), "a") as fh:
        fh.write(json.dumps(r) + "\n")
    return r


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    flags = [x for x in a if x.startswith("--")]
    a = [x for x in a if not x.startswith("--")]
    tag = "mass" if "--mass" in flags else "flav"
    batch = 8
    for f in flags:
        if f.startswith("--batch="):
            batch = int(f.split("=")[1])
    if a[0] == "unit":
        unit()
    elif a[0] == "surv":
        N = int(a[1])
        dts = tuple(float(x) for x in a[3].split(",")) if len(a) > 3 else DTS
        part, parts = (int(a[4]), int(a[5])) if len(a) > 5 else (0, 1)
        surv(N, states_arg(N, a[2]), dts, part, parts, tag, batch)
    elif a[0] == "mass":
        N = int(a[1])
        mass_check(N, parse(a[2]))
    elif a[0] == "bench":
        bench(int(a[1]), int(a[2]) if len(a) > 2 else 1, float(a[3]) if len(a) > 3 else 0.2)
    elif a[0] == "summary":
        import summary  # noqa: F401
    else:
        raise SystemExit(__doc__)
