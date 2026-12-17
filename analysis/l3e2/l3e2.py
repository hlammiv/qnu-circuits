"""L3e2: Trotter constant K = err_A(6) / dt^2 for treatment (B) at N = 7
(11 modes), the case analysis/l3e listed as infeasible.

Same setup as l3e: mu = 0.3, dm21 = 0.3, dm31 = 1, t = 6, order 2 (Strang),
cycle "layers-cyclic", dE_tol = 0.3, the l3e states (l3e.state(N, alt)),
err_A = ||P_A psi(6) - psi_exact(6)|| in the Fock sector, leak = ||(1 - P_A) psi(6)||.
Exact reference: nbody.sector_H + expm_multiply (as l3e.exact; cached in
scratch/, not kept).

Lean product-space kernel (LeanPairwise):
  * Layout.  A product-space basis state is (mode tuple, flavor tuple).  The
    mode tuples m_1..m_N with total momentum Z are enumerated once (nconf of
    them, ~4e5 at N = 7); the state is the array v[c, f], f = the base-3 flavor
    code (3^N = 2187 at N = 7, register 0 most significant), flattened.  The
    product-space momentum sector is exactly this set (dim = nconf 3^N).
  * Kinetic factor.  h1 is diagonal in the mode, so exp(-i tau h1) on register
    r is a 3 x 3 flavor matrix chosen by m_r: applied in place, all N
    registers in one pass over each row v[c, :] (they commute).
  * Pair factor.  H_nunu(dE_tol = 0.3) on two registers splits (exactly, by its
    nonzero pattern) into 429 connected blocks of size <= 8 of the 1089 pair
    states, each inside one pair momentum P.  For a pair (i, j) the mode
    tuples are grouped by (other modes, P): one group per "task", holding the
    g_P mode tuples whose (m_i, m_j) run over the mode pairs of P.  The factor
    is applied in place, task by task: for each block and each flavor of the
    other N - 2 registers, gather <= 8 amplitudes, multiply by the block of
    exp(-i tau h2), scatter.  Index arithmetic on the fly (numba, prange over
    tasks); the only stored maps are over mode tuples (nconf ints per pair).
  * Memory: one state vector (complex64 by default; complex128 optional), no
    other buffer of state size.  The factor blocks are kept in complex128 and
    the arithmetic is done in complex128; only the stored state is rounded.
  * P_A: f = Q^+ psi computed on the fly (for every Fock-sector determinant,
    sum over the N! register orders, numba), accumulated in complex128 / float64.
    leak^2 = ||psi||^2 - sum_supp |psi|^2 + sum_supp |psi - Q f|^2 (supp: product
    states with N distinct orbitals), all terms non-negative or float64 sums
    of the stored values.

Usage (from the qnu-circuits root):
  python3 analysis/l3e2/l3e2.py check [N ...]           lean vs l3e BlockSectorPairwise (default N = 4 5)
  python3 analysis/l3e2/l3e2.py run N dt[,dt...] [alt] [c128]
                                                    writes parts/B_N<N>[alt][_c128]_dt<dt>.json
  python3 analysis/l3e2/l3e2.py time N [alt] [nsteps]  setup + per-step timing, no output file
  python3 analysis/l3e2/l3e2.py exact N [alt]          only the exact reference
  python3 analysis/l3e2/l3e2.py merge                  parts -> l3e2.json, prints the table
Threads: NUMBA_NUM_THREADS (set OPENBLAS/OMP threads to 1-2).
"""
import glob
import importlib.util
import json
import math
import os
import resource
import sys
import time

import numpy as np
import scipy.sparse.csgraph as csg
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import numba
from numba import njit, prange

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(AN, ".."))
from qnu import nbody as NB, pairwise as PW  # noqa: E402


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(AN, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


L3E = _load("l3e_mod", "l3e/l3e.py")         # states, constants, fit, BlockSectorPairwise (check only)
P, T, M11 = L3E.P, L3E.T, L3E.M11
DE = 0.3
CYCLE = "layers-cyclic"
PARTS = os.path.join(HERE, "parts")
OUT = os.path.join(HERE, "l3e2.json")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


# ============================================================ numba kernels
@njit(parallel=True, cache=False)
def _pair_kernel(v, F, task_P, task_ptr, idx_flat, cP_ptr, c_ptr, ent_k, ent_l, U_ptr, Ufl,
                 off, restoff, smax):
    nt = task_P.shape[0]
    nr = restoff.shape[0]
    for t in prange(nt):
        p = task_P[t]
        base = task_ptr[t]
        x = np.empty(smax, np.complex128)
        ia = np.empty(smax, np.int64)
        for c in range(cP_ptr[p], cP_ptr[p + 1]):
            e0 = c_ptr[c]
            s = c_ptr[c + 1] - e0
            u0 = U_ptr[c]
            for a in range(s):
                ia[a] = np.int64(idx_flat[base + ent_k[e0 + a]]) * F + off[ent_l[e0 + a]]
            for q in range(nr):
                ro = restoff[q]
                for a in range(s):
                    x[a] = v[ia[a] + ro]
                for a in range(s):
                    acc = 0j
                    for b in range(s):
                        acc += Ufl[u0 + a * s + b] * x[b]
                    v[ia[a] + ro] = acc


@njit(parallel=True, cache=False)
def _kin_kernel(v, F, mdig, UK, strides):
    nconf, N = mdig.shape
    for c in prange(nconf):
        b0 = np.int64(c) * F
        for r in range(N):
            m = mdig[c, r]
            st = strides[r]
            u00, u01, u02 = UK[m, 0, 0], UK[m, 0, 1], UK[m, 0, 2]
            u10, u11, u12 = UK[m, 1, 0], UK[m, 1, 1], UK[m, 1, 2]
            u20, u21, u22 = UK[m, 2, 0], UK[m, 2, 1], UK[m, 2, 2]
            nhi = F // (3 * st)
            for hi in range(nhi):
                for lo in range(st):
                    i0 = b0 + hi * 3 * st + lo
                    x0 = np.complex128(v[i0])
                    x1 = np.complex128(v[i0 + st])
                    x2 = np.complex128(v[i0 + 2 * st])
                    v[i0] = u00 * x0 + u01 * x1 + u02 * x2
                    v[i0 + st] = u10 * x0 + u11 * x1 + u12 * x2
                    v[i0 + 2 * st] = u20 * x0 + u21 * x1 + u22 * x2


@njit(cache=False)
def _pidx(occ_s, pm, lookup, M, F):
    """Product-space index of the register order pm of determinant occ_s
    (register a holds orbital occ_s[pm[a]], as l3e fock_maps)."""
    N = pm.shape[0]
    mc = 0
    fc = 0
    for a in range(N):
        o = occ_s[pm[a]]
        mc = mc * M + o % M
        fc = fc * 3 + o // M
    return np.int64(lookup[mc]) * F + fc


@njit(parallel=True, cache=False)
def _to_fock(v, occ, perms, signs, lookup, M, F, w):
    S = occ.shape[0]
    f = np.zeros(S, np.complex128)
    for s in prange(S):
        acc = 0j
        for k in range(perms.shape[0]):
            acc += signs[k] * np.complex128(v[_pidx(occ[s], perms[k], lookup, M, F)])
        f[s] = acc * w
    return f


@njit(parallel=True, cache=False)
def _from_fock(v, f, occ, perms, signs, lookup, M, F, w):
    S = occ.shape[0]
    for s in prange(S):
        for k in range(perms.shape[0]):
            v[_pidx(occ[s], perms[k], lookup, M, F)] += signs[k] * w * f[s]


@njit(parallel=True, cache=False)
def _supp_sums(v, f, occ, perms, signs, lookup, M, F, w):
    """sum_supp |v|^2 and sum_supp |v - Q f|^2."""
    S = occ.shape[0]
    a = np.zeros(S)
    b = np.zeros(S)
    for s in prange(S):
        aa = 0.0
        bb = 0.0
        for k in range(perms.shape[0]):
            x = np.complex128(v[_pidx(occ[s], perms[k], lookup, M, F)])
            d = x - signs[k] * w * f[s]
            aa += x.real * x.real + x.imag * x.imag
            bb += d.real * d.real + d.imag * d.imag
        a[s] = aa
        b[s] = bb
    return a.sum(), b.sum()


@njit(parallel=True, cache=False)
def _norm2(v, nchunk):
    n = v.shape[0]
    part = np.zeros(nchunk)
    L = (n + nchunk - 1) // nchunk
    for k in prange(nchunk):
        acc = 0.0
        for i in range(k * L, min(n, (k + 1) * L)):
            x = v[i]
            acc += np.float64(x.real) ** 2 + np.float64(x.imag) ** 2
        part[k] = acc
    return part.sum()


def norm2(v):
    return float(_norm2(v, 4096))


# ============================================================ lean product
class LeanPairwise:
    def __init__(self, modes, params, N, Z, dE_tol, dtype=np.complex64):
        self.N, self.M = N, M = N, len(modes)
        self.n = n = 3 * M
        self.F = F = 3 ** N
        self.dtype = dtype
        self.pw = PW.PairwiseProduct(modes, params, N, dE_tol=dE_tol)
        mom = np.array(modes, dtype=np.int64)
        self.mom = mom
        # mode tuples with total momentum Z (base-M code, register 0 most significant)
        sx = np.zeros(1, np.int64)
        sy = np.zeros(1, np.int64)
        for a in range(N):
            sx = (sx[:, None] + mom[None, :, 0]).ravel()
            sy = (sy[:, None] + mom[None, :, 1]).ravel()
        self.codes = np.flatnonzero((sx == Z[0]) & (sy == Z[1])).astype(np.int64)
        del sx, sy
        self.nconf = len(self.codes)
        self.dim = self.nconf * F
        self.mdig = np.stack([(self.codes // M ** (N - 1 - a)) % M for a in range(N)], axis=1).astype(np.int8)
        self.lookup = np.full(M ** N, -1, dtype=np.int32)
        self.lookup[self.codes] = np.arange(self.nconf, dtype=np.int32)
        self.fstrides = np.array([3 ** (N - 1 - r) for r in range(N)], dtype=np.int64)
        # kinetic: 3 x 3 flavor block per mode
        h1 = self.pw.h1
        assert all(o % M == q % M for o, q in np.argwhere(h1 != 0)), "h1 not mode-diagonal"
        # pair term: connected blocks of the nonzero pattern
        h2 = self.pw.h2
        self.h2 = h2
        pat = sp.csr_matrix(h2 != 0)
        ncomp, lab = csg.connected_components(pat, directed=False)
        pc = np.arange(n * n)
        oi, oj = pc // n, pc % n
        Ppair = mom[oi % M] + mom[oj % M]
        for c in range(ncomp):
            assert len({tuple(x) for x in Ppair[lab == c]}) == 1
        # pair momenta and their mode-pair lists
        mp = np.arange(M * M)
        Pm = mom[mp // M] + mom[mp % M]
        Pkeys = sorted({tuple(x) for x in Pm})
        self.Pid = {k: i for i, k in enumerate(Pkeys)}
        self.nP = len(Pkeys)
        mp_P = np.array([self.Pid[tuple(x)] for x in Pm])
        self.mp_list = [np.flatnonzero(mp_P == p) for p in range(self.nP)]
        self.mp_P = mp_P
        kpos = np.zeros(M * M, np.int64)
        for p in range(self.nP):
            kpos[self.mp_list[p]] = np.arange(len(self.mp_list[p]))
        self.kpos = kpos
        # blocks grouped by P; entries (k = mode-pair index in P, l = fi*3+fj), pair code list
        comps_by_P = [[] for _ in range(self.nP)]
        for c in range(ncomp):
            codes = pc[lab == c]
            mpair = (oi[codes] % M) * M + (oj[codes] % M)
            comps_by_P[mp_P[mpair[0]]].append((codes, kpos[mpair], (oi[codes] // M) * 3 + oj[codes] // M))
        cP_ptr, c_ptr, ent_k, ent_l, U_ptr, self.blk_codes = [0], [0], [], [], [0], []
        for p in range(self.nP):
            for codes, k, l in comps_by_P[p]:
                ent_k += k.tolist()
                ent_l += l.tolist()
                c_ptr.append(c_ptr[-1] + len(codes))
                U_ptr.append(U_ptr[-1] + len(codes) ** 2)
                self.blk_codes.append(codes)
            cP_ptr.append(len(c_ptr) - 1)
        self.cP_ptr = np.array(cP_ptr, np.int64)
        self.c_ptr = np.array(c_ptr, np.int64)
        self.ent_k = np.array(ent_k, np.int64)
        self.ent_l = np.array(ent_l, np.int64)
        self.U_ptr = np.array(U_ptr[:-1], np.int64)
        self.smax = int(np.diff(self.c_ptr).max())
        self.ncomp = ncomp
        self._tasks = {}
        self._Ucache = {}

    # --- per-pair task lists (over mode tuples only)
    def tasks(self, i, j):
        key = (i, j)
        if key in self._tasks:
            return self._tasks[key]
        N, M = self.N, self.M
        mi = self.mdig[:, i].astype(np.int64)
        mj = self.mdig[:, j].astype(np.int64)
        mpair = mi * M + mj
        c0 = np.flatnonzero(self.kpos[mpair] == 0)
        pP = self.mp_P[mpair[c0]]
        o = np.argsort(pP, kind="stable")
        c0, pP = c0[o], pP[o]
        si, sj = M ** (N - 1 - i), M ** (N - 1 - j)
        rest = self.codes[c0] - mi[c0] * si - mj[c0] * sj
        idx_parts, task_ptr = [], np.zeros(len(c0), np.int64)
        pos = 0
        gsize = np.array([len(x) for x in self.mp_list])[pP]
        task_ptr[1:] = np.cumsum(gsize)[:-1]
        idx_flat = np.empty(int(gsize.sum()), np.int32)
        for p in np.unique(pP):
            sel = np.flatnonzero(pP == p)
            mps = self.mp_list[p]
            cc = rest[sel, None] + (mps[None, :] // M) * si + (mps[None, :] % M) * sj
            ii = self.lookup[cc]
            assert (ii >= 0).all()
            g = len(mps)
            # task t's entries at task_ptr[t] .. + g, ordered by k
            dst = task_ptr[sel][:, None] + np.arange(g)[None, :]
            idx_flat[dst.ravel()] = ii.ravel()
            pos += ii.size
        assert pos == self.nconf and np.array_equal(np.sort(idx_flat), np.arange(self.nconf))
        # flavor offsets
        fs = self.fstrides
        off = np.array([fi * fs[i] + fj * fs[j] for fi in range(3) for fj in range(3)], np.int64)
        others = [r for r in range(N) if r not in (i, j)]
        restoff = np.zeros(1, np.int64)
        for r in others:
            restoff = (restoff[:, None] + np.arange(3)[None, :] * fs[r]).ravel()
        out = (pP.astype(np.int64), task_ptr, idx_flat, off, restoff)
        self._tasks[key] = out
        return out

    def Ublocks(self, tau):
        key = round(tau, 14)
        if key not in self._Ucache:
            U = self.pw._U("P", tau)
            parts = []
            for codes in self.blk_codes:
                B = U[np.ix_(codes, codes)]
                parts.append(np.ascontiguousarray(B).ravel())
            self._Ucache[key] = np.concatenate(parts).astype(np.complex128)
        return self._Ucache[key]

    def UK(self, tau):
        U = self.pw._U("K", tau)
        M = self.M
        out = np.zeros((M, 3, 3), np.complex128)
        for m in range(M):
            o = np.arange(3) * M + m
            out[m] = U[np.ix_(o, o)]
        return out

    def apply_pair(self, v, i, j, tau):
        pP, task_ptr, idx_flat, off, restoff = self.tasks(i, j)
        # tasks are sorted by P (uneven work): dynamic scheduling, ~2.5x faster at 8 threads
        numba.set_parallel_chunksize(1)
        _pair_kernel(v, self.F, pP, task_ptr, idx_flat, self.cP_ptr, self.c_ptr, self.ent_k, self.ent_l,
                     self.U_ptr, self.Ublocks(tau), off, restoff, self.smax)
        numba.set_parallel_chunksize(0)

    def apply_kin(self, v, tau):
        _kin_kernel(v, self.F, self.mdig, self.UK(tau), self.fstrides)

    def step(self, v, seq, dt):
        for it in seq:
            if it[0] == "K":
                self.apply_kin(v, it[1] * dt)
            else:
                self.apply_pair(v, it[1][0], it[1][1], it[2] * dt)

    def run(self, v, t, n_steps, order=2, cycle=CYCLE, cb=None):
        dt = t / n_steps
        for k, seq in enumerate(self.pw.schedule(n_steps, order, False, cycle)):
            self.step(v, seq, dt)
            if cb is not None:
                cb(k + 1, v)
        return v

    # --- Fock sector
    def fock_setup(self, S):
        self.occ = np.ascontiguousarray(S.occ.astype(np.int64))
        self.perms = np.array(self.pw.perms, dtype=np.int64)
        self.signs = np.array(self.pw.signs, dtype=np.float64)
        self.w = 1 / math.sqrt(math.factorial(self.N))

    def from_fock(self, f):
        v = np.zeros(self.dim, dtype=self.dtype)
        _from_fock(v, np.asarray(f, np.complex128), self.occ, self.perms, self.signs, self.lookup, self.M,
                   self.F, self.w)
        return v

    def to_fock(self, v):
        return _to_fock(v, self.occ, self.perms, self.signs, self.lookup, self.M, self.F, self.w)

    def measure(self, v, f_exact):
        f = self.to_fock(v)
        n2 = norm2(v)
        a, b = _supp_sums(v, f, self.occ, self.perms, self.signs, self.lookup, self.M, self.F, self.w)
        leak2 = (n2 - a) + b
        return dict(errA_T=float(np.linalg.norm(f - f_exact)), leak_T=float(math.sqrt(max(0.0, leak2))),
                    norm_dev=float(abs(math.sqrt(n2) - 1)), leak_out_of_distinct=float(math.sqrt(max(0.0, n2 - a))))

    def product_codes(self):
        """Base-n product-space code (register 0 most significant) of every index (check only)."""
        N, M, n = self.N, self.M, self.n
        f = np.arange(self.F)
        fd = np.stack([(f // 3 ** (N - 1 - a)) % 3 for a in range(N)], axis=1)
        codes = np.zeros((self.nconf, self.F), np.int64)
        for a in range(N):
            codes = codes * n + (fd[None, :, a] * M + self.mdig[:, a, None].astype(np.int64))
        return codes.ravel()


# ============================================================ exact reference
def exact(N, alt=False):
    Z, orbs = L3E.state(N, alt)
    t0 = time.time()
    fn = os.path.join(HERE, "scratch", f"exact_N{N}{'alt' if alt else ''}_dE{DE}.npz")
    if os.path.exists(fn):
        d = np.load(fn)
        S = NB.sector_basis(M11, N, Z)
        assert S.dim == len(d["vt"])
        log(f"exact N={N}: loaded {os.path.basename(fn)}")
        return S, S.basis_state(orbs), d["vt"], json.loads(str(d["meta"]))
    H, S = NB.sector_H(M11, P, N, Z, dE_tol=DE, max_bytes=2**30)
    v0 = S.basis_state(orbs)
    A = -1j * H.tocsc()
    vt = spla.expm_multiply(T * A, v0)
    vh = spla.expm_multiply(0.63 * T * A, spla.expm_multiply(0.37 * T * A, v0))
    chk = float(np.linalg.norm(vt - vh))
    log(f"exact N={N} Z={Z}: dim {S.dim}, nnz {H.nnz}, split check {chk:.1e}, {time.time()-t0:.0f} s")
    ex = dict(Z=list(Z), dim=S.dim, nnz=int(H.nnz), split_check=chk, orbitals=orbs)
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    np.savez(fn, vt=vt, meta=json.dumps(ex))
    return S, v0, vt, ex


# ============================================================ sections
def check(Ns=(4, 5)):
    """Lean kernel vs l3e BlockSectorPairwise (complex128, exact block form,
    itself checked against c6e2 / qnu): full product-space vectors after 3
    steps of dt = 0.2, both dtypes; P_A / leak vs l3e's to_fock."""
    out = {}
    fn = os.path.join(PARTS, "check.json")
    if os.path.exists(fn):
        out = json.load(open(fn))
    for N in Ns:
        for alt in ([False, True] if N >= 5 else [False]):
            Z, orbs = L3E.state(N, alt)
            H_S, S = NB.sector_H(M11, P, N, Z, dE_tol=DE)
            f0 = S.basis_state(orbs)
            t0 = time.time()
            bs = L3E.BlockSectorPairwise(M11, P, N, Z, DE)
            maps = bs.fock_maps(S)
            x = bs.run(bs.from_fock(maps, f0), 0.6, 3, 2, cycle=CYCLE)
            fA = bs.to_fock(maps, x)
            leak_ref = math.sqrt(max(0.0, np.linalg.norm(x) ** 2 - np.linalg.norm(fA) ** 2))
            t_ref = time.time() - t0
            res = {}
            for dt_name, dtp in (("c128", np.complex128), ("c64", np.complex64)):
                t0 = time.time()
                lp = LeanPairwise(M11, P, N, Z, DE, dtype=dtp)
                lp.fock_setup(S)
                assert lp.dim == bs.dim
                pc = lp.product_codes()
                ib = bs.index(pc)
                y0 = lp.from_fock(f0)
                d0 = float(np.abs(y0.astype(complex) - bs.from_fock(maps, f0)[ib]).max())
                y = lp.run(y0, 0.6, 3, 2)
                d = float(np.abs(y.astype(complex) - x[ib]).max())
                m = lp.measure(y, fA)
                res[dt_name] = dict(init_maxdiff=d0, vec_maxdiff=d, PA_diff=m["errA_T"],
                                    leak=m["leak_T"], leak_ref=leak_ref, seconds=time.time() - t0)
                log(f"check N={N}{' alt' if alt else ''} {dt_name}: |lean - l3e| = {d:.1e} (init {d0:.1e}), "
                    f"|f - f_l3e| = {m['errA_T']:.1e}, leak {m['leak_T']:.6e} vs {leak_ref:.6e} "
                    f"[dim {lp.dim}, {time.time()-t0:.1f} s vs l3e {t_ref:.1f} s]")
            out[f"N{N}{'alt' if alt else ''}"] = res
            del bs, maps, x
    os.makedirs(PARTS, exist_ok=True)
    with open(fn, "w") as fh:
        json.dump(out, fh, indent=1)


def setup(N, alt, dtype):
    S, v0, vt, ex = exact(N, alt)
    t0 = time.time()
    lp = LeanPairwise(M11, P, N, tuple(ex["Z"]), DE, dtype=dtype)
    lp.fock_setup(S)
    for (i, j) in lp.pw.pairs:
        lp.tasks(i, j)
    log(f"[N={N}{' alt' if alt else ''}] setup {time.time()-t0:.0f} s, nconf {lp.nconf}, dim {lp.dim} "
        f"({lp.dim * np.dtype(dtype).itemsize / 2**30:.2f} GB state), blocks {lp.ncomp} (max {lp.smax}), "
        f"maxrss {rss_gb():.2f} GB")
    return lp, v0, vt, ex


def timing(N, alt=False, nsteps=1, dtype=np.complex64):
    lp, v0, vt, ex = setup(N, alt, dtype)
    t0 = time.time()
    x = lp.from_fock(v0)
    log(f"from_fock {time.time()-t0:.1f} s (incl. compile)")
    t0 = time.time()
    lp.run(x, 0.2 * nsteps, nsteps)                               # compile + steps
    log(f"{nsteps} step(s) (incl. compile): {time.time()-t0:.1f} s")
    t0 = time.time()
    lp.run(x, 0.2 * nsteps, nsteps)
    ts = (time.time() - t0) / nsteps
    t0 = time.time()
    m = lp.measure(x, vt)
    log(f"per step {ts:.1f} s; measure {time.time()-t0:.1f} s; maxrss {rss_gb():.2f} GB; "
        f"threads {numba.get_num_threads()}; {m}")


def run(N, dts, alt=False, dtype=np.complex64):
    os.makedirs(PARTS, exist_ok=True)
    lp, v0, vt, ex = setup(N, alt, dtype)
    tag = f"B_N{N}{'alt' if alt else ''}{'_c128' if dtype == np.complex128 else ''}"
    for dt in dts:
        fn = os.path.join(PARTS, f"{tag}_dt{dt}.json")
        if os.path.exists(fn):
            log(f"skip {fn} (exists)")
            continue
        ns = int(round(T / dt))
        t1 = time.time()
        x = lp.from_fock(v0)
        prog = os.path.join(PARTS, f"{tag}_dt{dt}.progress")

        def cb(k, v):
            el = time.time() - t1
            with open(prog, "w") as fh:
                fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} step {k}/{ns}, {el:.0f} s, "
                         f"{el / k:.1f} s/step, eta {(ns - k) * el / k / 3600:.2f} h\n")
        lp.run(x, T, ns, cb=cb)
        row = lp.measure(x, vt)
        row.update(n_steps=ns, K=row["errA_T"] / dt ** 2, seconds=time.time() - t1,
                   seconds_per_step=(time.time() - t1) / ns, threads=numba.get_num_threads(),
                   maxrss_gb=rss_gb())
        log(f"[N={N}{' alt' if alt else ''}] dt={dt} err_A {row['errA_T']:.6e} K {row['K']:.5f} "
            f"leak {row['leak_T']:.3e} norm_dev {row['norm_dev']:.1e} ({row['seconds']:.0f} s)")
        out = dict(treatment="B", N=N, dt=dt, dE_tol=DE, t=T, cycle=CYCLE, order=2, exact=ex,
                   state="alt" if alt else "chain", dtype=np.dtype(dtype).name, state_dim=lp.dim,
                   nconf=lp.nconf, representation="product-space momentum sector, (mode tuple, flavor) layout",
                   run=row)
        with open(fn, "w") as fh:
            json.dump(out, fh, indent=1)
        if os.path.exists(prog):
            os.remove(prog)
        del x


def merge():
    l3e = {}
    for fn in glob.glob(os.path.join(AN, "l3e", "parts", "B_N*_dt*.json")):
        d = json.load(open(fn))
        l3e[(d["N"], d.get("state", "chain"), d["dt"])] = d["run"]["errA_T"]
    b5 = json.load(open(os.path.join(AN, "c6e2", "c6e2.json")))["b5"]["runs"]["spw-layers-cyclic"]
    for dt_, r in b5.items():                        # N = 5 chain state, as l3e takes it
        l3e.setdefault((5, "chain", float(dt_)), r["errA_T"])
    rows, cmp = {}, []
    for fn in sorted(glob.glob(os.path.join(PARTS, "B_N*_dt*.json"))):
        d = json.load(open(fn))
        k = (d["N"], d["state"], d["dtype"])
        rows.setdefault(k, []).append(d)
        ref = l3e.get((d["N"], d["state"], d["dt"]))
        if ref is not None:
            cmp.append(dict(N=d["N"], state=d["state"], dt=d["dt"], dtype=d["dtype"], errA=d["run"]["errA_T"],
                            errA_l3e=ref, rel_diff=d["run"]["errA_T"] / ref - 1))
    fits = {}
    for (N, st, dtp), ds in sorted(rows.items()):
        ds = sorted(ds, key=lambda d: d["dt"])
        f = L3E.fit([d["dt"] for d in ds], [d["run"]["errA_T"] for d in ds])
        f.update(leak=[d["run"]["leak_T"] for d in ds], norm_dev=[d["run"]["norm_dev"] for d in ds],
                 seconds_per_step=[d["run"]["seconds_per_step"] for d in ds], Z=ds[0]["exact"]["Z"],
                 sector_dim=ds[0]["exact"]["dim"], state_dim=ds[0]["state_dim"])
        fits[f"N{N}_{st}_{dtp}"] = f
    # complex64 vs complex128 at equal (N, state, dt)
    c64c128 = []
    for (N, st, dtp), ds in rows.items():
        if dtp != "complex64" or (N, st, "complex128") not in rows:
            continue
        o = {d["dt"]: d for d in rows[(N, st, "complex128")]}
        for d in ds:
            if d["dt"] in o:
                c64c128.append(dict(N=N, state=st, dt=d["dt"], errA_c64=d["run"]["errA_T"],
                                    errA_c128=o[d["dt"]]["run"]["errA_T"],
                                    rel_diff=d["run"]["errA_T"] / o[d["dt"]]["run"]["errA_T"] - 1,
                                    leak_c64=d["run"]["leak_T"], leak_c128=o[d["dt"]]["run"]["leak_T"]))
    chk = os.path.join(PARTS, "check.json")
    res = dict(fits=fits, vs_l3e=sorted(cmp, key=lambda r: (r["N"], r["state"], r["dt"])),
               complex64_vs_complex128=sorted(c64c128, key=lambda r: (r["N"], r["state"], r["dt"])),
               check=json.load(open(chk)) if os.path.exists(chk) else None,
               conventions=dict(mu=0.3, dm21=0.3, dm31=1.0, t=T, order=2, cycle=CYCLE, dE_tol=DE,
                                K="err_A(6)/dt^2 at the smallest dt", states="l3e.state(N, alt)"))
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    for k, f in fits.items():
        print(f"{k}: K(dt) {[round(x, 5) for x in f['K_per_dt']]} dt {f['dt']} slope {f['loglog_slope']} "
              f"leak {[f'{x:.2e}' for x in f['leak']]} s/step {[round(x) for x in f['seconds_per_step']]}")
    for r in res["vs_l3e"]:
        print(f"vs l3e N={r['N']} {r['state']} dt={r['dt']} {r['dtype']}: {r['errA']:.8e} vs {r['errA_l3e']:.8e} "
              f"rel {r['rel_diff']:.1e}")
    for r in res["complex64_vs_complex128"]:
        print(f"c64 vs c128 N={r['N']} {r['state']} dt={r['dt']}: rel {r['rel_diff']:.1e}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    dtype = np.complex128 if "c128" in a else np.complex64
    alt = "alt" in a
    a = [x for x in a if x not in ("c128", "alt")]
    if a[0] == "check":
        check([int(x) for x in a[1:]] or (4, 5))
    elif a[0] == "run":
        run(int(a[1]), [float(x) for x in a[2].split(",")], alt, dtype)
    elif a[0] == "time":
        timing(int(a[1]), alt, int(a[2]) if len(a) > 2 else 1, dtype)
    elif a[0] == "exact":
        exact(int(a[1]), alt)
    elif a[0] == "merge":
        merge()
    else:
        raise SystemExit(__doc__)
