"""L3e: Trotter error constants K = err_A(6) / dt^2 at N = 6, 7, 8 (11 modes)
for (A) the collective leak-free step (kg) and (B) the windowed H_eff
(dE_tol = 0.3) with the pairwise layers-cyclic Strang product.

Same conventions as c6e2 / L2a / L3: mu = 0.3, dm21 = 0.3, dm31 = 1, t = 6,
order 2; one all-e Slater determinant per N, nested: N = 4 is the L2a / c6e2
state, N = 5 adds (2,0) (the c6e2 a5 / b5 state), then N = 6, 7, 8 add
(2,1), (2,-1), (1,2).  err_A = ||P_A psi(6) - psi_exact(6)|| against the exact
Fock-sector evolution (nbody.sector_H, expm_multiply).

Representations (exact, no truncation):
  (A) LeanFockCollective: analysis/c6e2/fock.py FockCollective (the collective
      step on all C(33, N) Slater determinants, Givens-rotation one-body
      transforms) with an int8 occupation table, int32 index maps, numpy
      enumeration and on-the-fly diagonal phases (memory O(dim) instead of
      O(dim x recipes)).  The _Collective factor list is built at N = 2 (its
      product-space phase tables are 33^N) and only its one-body data is used.
  (B) BlockSectorPairwise: the pairwise product on the product-space momentum
      sector (as c6e2 SectorPairwise), enumerated with pruning, and every
      factor applied in its exact block form: for registers S = (i, j) (pair)
      or (r,) (kinetic) the sector is sorted by (S momentum, rest, local), so
      the factor is one dense d_P x d_P block per S momentum P.  P_A is
      evaluated in the Fock sector: f = Q^+ psi, err_A = ||f - f_exact||,
      leak = sqrt(||psi||^2 - ||f||^2).

Usage (from the qnu-circuits root):
  python3 analysis/l3e/l3e.py check                 lean / block products vs c6e2 code (N = 3, 4)
  python3 analysis/l3e/l3e.py run A|B N dt[,dt...] [alt]
                                                    writes parts/<A|B>_N<N>[alt]_dt<dt>.json
                                                    (alt: the second, y-symmetric state, N = 5-8)
  python3 analysis/l3e/l3e.py exact A|B N           only the exact reference (cached in scratch/)
  python3 analysis/l3e/l3e.py merge                 parts + earlier N -> l3e.json, prints tables
"""
import glob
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
from qnu import grid, hamiltonians as HM, evolution as EV, nbody as NB, pairwise as PW  # noqa: E402
from qnu import twirl as TW  # noqa: E402


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(AN, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C6 = _load("c6e2_run", "c6e2/run.py")      # also puts analysis/c6e2 on sys.path
FK = _load("c6e2_fock", "c6e2/fock.py")

P = HM.Params(mu=0.3, dm21=0.3, dm31=1.0)
T = 6.0
M11 = grid.modes(3, True)
ZI = {tuple(z): i for i, z in enumerate(M11)}
CHAIN = [(1, -1), (1, 0), (1, 1), (3, 0), (2, 0), (2, 1), (2, -1), (1, 2)]
DE = {"A": None, "B": 0.3}
PARTS = os.path.join(HERE, "parts")
OUT = os.path.join(HERE, "l3e.json")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# second state per N (state-dependence check): y-symmetric sets
ALT = {5: [(1, -1), (1, 0), (1, 1), (2, -1), (2, 1)],
       6: [(1, -1), (1, 0), (1, 1), (3, 0), (2, -1), (2, 1)],
       7: [(1, -2), (1, -1), (1, 0), (1, 1), (1, 2), (2, 0), (3, 0)],
       8: [(1, -2), (1, -1), (1, 0), (1, 1), (1, 2), (2, -1), (2, 0), (2, 1)]}


def state(N, alt=False):
    zs = ALT[N] if alt else CHAIN[:N]
    Z = (sum(z[0] for z in zs), sum(z[1] for z in zs))
    return Z, sorted(ZI[z] for z in zs)          # flavor e: orbital = mode index


def exact(N, dE, alt=False):
    """Exact sector evolution; cached in scratch/ (not kept) so that parallel
    runs of one N share it."""
    Z, orbs = state(N, alt)
    t0 = time.time()
    fn = os.path.join(HERE, "scratch", f"exact_N{N}{'alt' if alt else ''}_dE{dE}.npz")
    if os.path.exists(fn):
        d = np.load(fn)
        S = NB.sector_basis(M11, N, Z)
        assert S.dim == len(d["vt"])
        ex = json.loads(str(d["meta"]))
        log(f"exact N={N} dE={dE}: loaded {fn.split(os.sep)[-1]}")
        return S, S.basis_state(orbs), d["vt"], ex
    H, S = NB.sector_H(M11, P, N, Z, dE_tol=dE, max_bytes=6 * 2**30)
    v0 = S.basis_state(orbs)
    A = -1j * H.tocsc()
    vt = spla.expm_multiply(T * A, v0)
    vh = spla.expm_multiply(0.63 * T * A, spla.expm_multiply(0.37 * T * A, v0))
    chk = float(np.linalg.norm(vt - vh))
    log(f"exact N={N} Z={Z} dE={dE}: dim {S.dim}, nnz {H.nnz}, split check {chk:.1e}, {time.time()-t0:.0f} s")
    ex = dict(Z=list(Z), dim=S.dim, nnz=int(H.nnz), split_check=chk, orbitals=orbs)
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    np.savez(fn, vt=vt, meta=json.dumps(ex))
    return S, v0, vt, ex


# ============================================================ (A) lean Fock collective
def combos(n, N):
    """All N-subsets of range(n), lexicographic, as an int8 (C(n,N), N) array."""
    c = np.arange(n - N + 1, dtype=np.int8)[:, None]
    for k in range(1, N):
        last = c[:, -1].astype(np.int64)
        hi = n - N + k                                  # largest allowed value at position k
        cnt = hi - last
        rep = np.repeat(np.arange(len(c)), cnt)
        off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        new = (last[rep] + 1 + off).astype(np.int8)
        c = np.concatenate([c[rep], new[:, None]], axis=1)
    return c


try:
    import numba

    @numba.njit(cache=False, nogil=True)
    def _rot_kernel(v, a, b, both, g00, g01, g10, g11, det):
        for k in range(a.shape[0]):
            i, j = a[k], b[k]
            x, y = v[i], v[j]
            v[i] = g00 * x + g01 * y
            v[j] = g10 * x + g11 * y
        for k in range(both.shape[0]):
            v[both[k]] *= det

    @numba.njit(cache=False, nogil=True)
    def _phase_kernel(v, a, both, d):
        for k in range(a.shape[0]):
            v[a[k]] *= d
        for k in range(both.shape[0]):
            v[both[k]] *= d
except ImportError:                                   # pragma: no cover
    _rot_kernel = None


class _Rots(list):
    """A recipe's rotation list [(p, G)] with its pre-extracted kernel arguments."""

    def __init__(self, R, args):
        super().__init__(R)
        self.args = args


class LeanFockSpace(FK.FockSpace):
    """Slater determinants sorted by occupation mask (so that the partner map
    a -> b of an adjacent rotation is monotone: streaming access), int8
    occupations, int32 index maps, numba rotation kernel.  The diagonal d of
    the Givens decomposition is absorbed into the first rotation that touches
    each orbital (exact: diag(d_p, d_p+1) applied before G on the (p, p+1)
    pair is G diag(d_p, d_p+1)); orbitals no rotation touches keep an explicit
    phase."""

    def __init__(self, n, N):
        self.n, self.N = n, N
        occ = combos(n, N)
        self.dim = len(occ)
        assert self.dim == math.comb(n, N)
        mask = np.zeros(self.dim, dtype=np.int64)
        for k in range(N):
            mask |= np.int64(1) << occ[:, k].astype(np.int64)
        o = np.argsort(mask)
        self.occ = occ[o]
        del occ
        self._sm = mask[o]
        del mask, o
        self.adj = []
        for p in range(n - 1):
            bp, bq = np.int64(1) << p, np.int64(1) << (p + 1)
            hp, hq = (self._sm & bp) != 0, (self._sm & bq) != 0
            a = np.flatnonzero(hp & ~hq)
            b = self.index(self._sm[a] ^ bp ^ bq)
            assert np.all(np.diff(b) > 0)
            self.adj.append((a.astype(np.int32), b.astype(np.int32), np.flatnonzero(hp & hq).astype(np.int32)))
            del hp, hq, a, b

    def index(self, masks):
        i = np.searchsorted(self._sm, masks)
        assert np.all(self._sm[np.minimum(i, self.dim - 1)] == masks)
        return i

    def index_occ(self, occ):
        occ = np.asarray(occ, dtype=np.int64)
        return self.index((np.int64(1) << occ).sum(axis=1))

    def prepare(self, A, kron_blocks=1):
        if kron_blocks > 1:
            m = A.shape[0]
            rots, d = FK.givens(A)
            R = [(f * m + p, G) for f in range(kron_blocks) for p, G in rots]
            d = np.tile(d, kron_blocks)
        else:
            R, d = FK.givens(A)
        assert np.allclose(np.abs(d), 1.0, atol=1e-10)
        R = [(p, G.conj().T) for p, G in R[::-1]]          # application order, after diag(d)
        done = np.zeros(self.n, bool)
        out = []
        for p, G in R:
            D = np.ones(2, complex)
            for k, q in enumerate((p, p + 1)):
                if not done[q]:
                    D[k] = d[q]
                    done[q] = True
            out.append((p, G * D[None, :]))
        left = [q for q in range(self.n) if not done[q] and abs(d[q] - 1) > 1e-15]
        return _Rots(out, self.rot_args(out)), [(q, d[q]) for q in left]

    def rot_args(self, R):
        """Kernel arguments of the rotations R = [(p, G)], extracted once per recipe
        (the same numpy scalars and determinant as apply_rot computes per call)."""
        out = []
        for p, G in R:
            a, b, both = self.adj[p]
            out.append((a, b, both, G[0, 0], G[0, 1], G[1, 0], G[1, 1], G[0, 0] * G[1, 1] - G[0, 1] * G[1, 0]))
        return out

    def apply(self, recipe, v):
        R, left = recipe
        for q, dq in left:                                  # orbitals no rotation touches
            if q < self.n - 1:                               # q occupied: (q, not q+1) or (q, q+1)
                a, _, both = self.adj[q]
            else:                                            # (q, not q-1) or (q-1, q)
                _, a, both = self.adj[q - 1]
            if _rot_kernel is None:
                v[a] *= dq
                v[both] *= dq
            else:
                _phase_kernel(v, a, both, dq)
        args = getattr(R, "args", None)
        if args is not None and _rot_kernel is not None and type(self).apply_rot is LeanFockSpace.apply_rot:
            for arg in args:                                 # bit-identical to apply_rot, no per-call extraction
                _rot_kernel(v, *arg)
            return v
        for p, G in R:
            self.apply_rot(v, p, G)
        return v

    def apply_rot(self, v, p, G):
        a, b, both = self.adj[p]
        if _rot_kernel is None:
            return super().apply_rot(v, p, G)
        _rot_kernel(v, a, b, both, G[0, 0], G[0, 1], G[1, 0], G[1, 1], G[0, 0] * G[1, 1] - G[0, 1] * G[1, 0])
        return v


class LeanFockCollective(FK.FockCollective):
    """FK.FockCollective with LeanFockSpace; C may be built at any N (only its
    groups, theta and kinetic are used), N is given here."""

    def __init__(self, C, order, N):
        self.C, self.N, self.n, self.M = C, N, C.n, C.M
        self.FS = LeanFockSpace(self.n, self.N)
        self.groups = [C.groups[i] for i in order]
        self.Q = [R[:self.M, :self.M] for g, R in self.groups]
        for (g, R), Q in zip(self.groups, self.Q):
            assert np.allclose(R, np.kron(np.eye(3), Q))
        lab = np.full(self.n, 2, dtype=np.int8)
        mm = np.arange(self.n) % self.M
        lab[mm < 2] = mm[mm < 2]
        L = lab[self.FS.occ]
        self.E = []
        for g in range(TW.N_GROUPS):
            ph = np.zeros((3, 3))
            ph[:2, :2] = TW.PHI[g]
            E = np.zeros(self.FS.dim)
            for i in range(self.N):
                for j in range(i + 1, self.N):
                    E += ph[L[:, i], L[:, j]]
            self.E.append(E)
        del L
        self._rc, self._ph = {}, {}


def collective(N):
    tw = TW.build_twirl(M11, None)
    C = EV._Collective(M11, P, 2, tw, dE_tol=None)      # factor list only (N-independent)
    return LeanFockCollective(C, C6.group_order("kg", tw.L), N), tw


# ============================================================ (B) block-sector pairwise
class BlockSectorPairwise:
    def __init__(self, modes, params, N, Z, dE_tol):
        self.N, self.M = N, len(modes)
        self.n = n = 3 * self.M
        self.pw = PW.PairwiseProduct(modes, params, N, dE_tol=dE_tol)
        mom = np.array([modes[o % self.M] for o in range(n)], dtype=np.int64)
        self.mom = mom
        # reachable sums of r registers (r = 0..N-1), as sets of tuples
        reach = [{(0, 0)}]
        for r in range(1, N):
            reach.append({(a + x, b + y) for (a, b) in reach[-1] for (x, y) in mom.tolist()})
        dig = np.zeros((1, 0), dtype=np.int8)
        sx = np.zeros(1, dtype=np.int64)
        sy = np.zeros(1, dtype=np.int64)
        for k in range(N):
            rem = N - k - 1
            rep = np.repeat(np.arange(len(dig)), n)
            o = np.tile(np.arange(n), len(dig))
            nx, ny = sx[rep] + mom[o, 0], sy[rep] + mom[o, 1]
            ok = self._member(Z[0] - nx, Z[1] - ny, reach[rem])
            dig = np.concatenate([dig[rep[ok]], o[ok, None].astype(np.int8)], axis=1)
            sx, sy = nx[ok], ny[ok]
            del rep, o, nx, ny, ok
        self.digits = dig
        self.dim = len(dig)
        self.codes = np.zeros(self.dim, dtype=np.int64)
        for a in range(N):
            self.codes = self.codes * n + dig[:, a]
        assert np.all(np.diff(self.codes) > 0)
        self._maps = {}
        self._U = {}

    @staticmethod
    def _member(x, y, S):
        S = np.array(sorted(S), dtype=np.int64)
        off = 1 << 20
        ks = np.sort(S[:, 0] * off + S[:, 1])
        q = x * off + y
        i = np.minimum(np.searchsorted(ks, q), len(ks) - 1)
        return ks[i] == q

    def index(self, codes):
        i = np.searchsorted(self.codes, codes)
        assert np.all(self.codes[np.minimum(i, self.dim - 1)] == codes), "left the sector"
        return i

    def _map(self, regs):
        """(perm, blocks): sector sorted by (S momentum, rest, local code)."""
        if regs in self._maps:
            return self._maps[regs]
        n, N = self.n, self.N
        rest = [r for r in range(N) if r not in regs]
        loc = np.zeros(self.dim, dtype=np.int64)
        for r in regs:
            loc = loc * n + self.digits[:, r]
        rk = np.zeros(self.dim, dtype=np.int64)
        for r in rest:
            rk = rk * n + self.digits[:, r]
        px = sum(self.mom[self.digits[:, r], 0] for r in regs)
        py = sum(self.mom[self.digits[:, r], 1] for r in regs)
        pk = (px + 64) * 256 + (py + 64)
        perm = np.lexsort((loc, rk, pk))
        pk_s, loc_s, rk_s = pk[perm], loc[perm], rk[perm]
        blocks = []
        cut = np.flatnonzero(np.diff(pk_s)) + 1
        starts = np.concatenate([[0], cut])
        ends = np.concatenate([cut, [self.dim]])
        for s, e in zip(starts.tolist(), ends.tolist()):
            lc = np.unique(loc_s[s:e])
            d = len(lc)
            nr = (e - s) // d
            assert nr * d == e - s
            assert np.array_equal(loc_s[s:e].reshape(nr, d), np.broadcast_to(lc, (nr, d)))
            assert np.all(rk_s[s:e:d][1:] > rk_s[s:e:d][:-1])
            blocks.append((s, nr, d, lc))
        idx_t = np.int32 if self.dim < 2**31 else np.int64
        out = (perm.astype(idx_t), blocks)
        self._maps[regs] = out
        return out

    def _blocks_U(self, which, tau, blocks):
        cache = self._U.setdefault((which, round(tau, 14)), {})
        out = []
        for s, nr, d, lc in blocks:
            k = lc.tobytes()
            if k not in cache:
                U = self.pw._U("K" if which == "K" else "P", tau)
                B = U[np.ix_(lc, lc)]
                # block form check: the columns lc of U live on the rows lc
                assert abs(np.linalg.norm(B, axis=0) - 1).max() < 1e-12
                cache[k] = np.ascontiguousarray(B.T)
            out.append(cache[k])
        return out

    def apply_op(self, which, regs, tau, v):
        perm, blocks = self._map(regs)
        UT = self._blocks_U(which, tau, blocks)
        x = v[perm]
        for (s, nr, d, lc), B in zip(blocks, UT):
            seg = x[s:s + nr * d].reshape(nr, d)
            x[s:s + nr * d] = (seg @ B).reshape(-1)
        v[perm] = x
        return v

    def run(self, v, t, n_steps, order=2, cycle="layers-cyclic"):
        v = np.array(v, dtype=complex)
        dt = t / n_steps
        for seq in self.pw.schedule(n_steps, order, False, cycle):
            for it in seq:
                if it[0] == "K":
                    for r in range(self.N):
                        v = self.apply_op("K", (r,), it[1] * dt, v)
                else:
                    v = self.apply_op("P", tuple(it[1]), it[2] * dt, v)
        return v

    # Fock-sector maps
    def fock_maps(self, S):
        occ = S.occ.astype(np.int64)
        maps = []
        for pm in self.pw.perms:
            codes = np.zeros(len(occ), dtype=np.int64)
            for t_ in pm:
                codes = codes * self.n + occ[:, t_]
            maps.append((self.index(codes), PW.perm_sign(pm)))
        return maps

    def from_fock(self, maps, f):
        out = np.zeros(self.dim, dtype=complex)
        w = 1 / math.sqrt(math.factorial(self.N))
        for idx, sg in maps:
            out[idx] += sg * w * f
        return out

    def to_fock(self, maps, v):
        w = 1 / math.sqrt(math.factorial(self.N))
        return w * sum(sg * v[idx] for idx, sg in maps)


# ============================================================ sections
def check():
    """Lean / block products against the c6e2 implementations (which were
    checked against qnu), N = 3 and 4, a few steps."""
    out = {}
    for N in (3, 4):
        Z, orbs = state(N)
        # (A)
        tw = TW.build_twirl(M11, None)
        CN = EV._Collective(M11, P, N, tw, dE_tol=None)
        order = C6.group_order("kg", tw.L)
        ref = FK.FockCollective(CN, order)
        lean, _ = collective(N)
        x = np.zeros(ref.FS.dim, complex)
        x[ref.FS.index_occ([orbs])] = 1
        y = np.zeros(lean.FS.dim, complex)
        y[lean.FS.index_occ([orbs])] = 1
        a = ref.run(x, 0.6, 2, 2)
        b = lean.run(y, 0.6, 2, 2)
        # same determinant ordering? map through occupations
        ib = lean.FS.index_occ(ref.FS.occ)
        dA = float(np.abs(a - b[ib]).max())
        log(f"check (A) N={N}: |lean - c6e2 FockCollective| = {dA:.1e}")
        # (B)
        sp_ref = FK.SectorPairwise(M11, P, N, Z, dE_tol=0.3)
        H_S, S = NB.sector_H(M11, P, N, Z, dE_tol=0.3)
        bs = BlockSectorPairwise(M11, P, N, Z, 0.3)
        assert np.array_equal(bs.codes, sp_ref.codes)
        maps = bs.fock_maps(S)
        f0 = S.basis_state(orbs)
        x0 = bs.from_fock(maps, f0)
        x0r = sp_ref.from_sector(S, f0)
        a = sp_ref.run(x0r, 0.6, 3, 2, cycle="layers-cyclic")
        b = bs.run(x0, 0.6, 3, 2, cycle="layers-cyclic")
        dB = float(np.abs(a - b).max())
        fA = bs.to_fock(maps, b)
        Ar = sp_ref.antisymmetrize(a)
        dPA = float(np.abs(bs.from_fock(maps, fA) - Ar).max())
        log(f"check (B) N={N}: |block - c6e2 SectorPairwise| = {dB:.1e}, P_A via Fock vs product {dPA:.1e}")
        out[f"N{N}"] = {"A_lean_vs_c6e2": dA, "B_block_vs_c6e2": dB, "B_PA_fock_vs_product": dPA}
    os.makedirs(PARTS, exist_ok=True)
    with open(os.path.join(PARTS, "check.json"), "w") as fh:
        json.dump(out, fh, indent=1)


def run(tr, N, dts, alt=False):
    os.makedirs(PARTS, exist_ok=True)
    dE = DE[tr]
    S, v0, vt, ex = exact(N, dE, alt)
    t0 = time.time()
    if tr == "A":
        F, tw = collective(N)
        idx = F.FS.index_occ(S.occ)
        x0 = np.zeros(F.FS.dim, complex)
        x0[idx] = v0
        meta = dict(L=tw.L, state_dim=F.FS.dim, representation="Fock C(33,N)")
    else:
        F = BlockSectorPairwise(M11, P, N, tuple(ex["Z"]), dE)
        maps = F.fock_maps(S)
        x0 = F.from_fock(maps, v0)
        meta = dict(state_dim=F.dim, representation="product-space momentum sector")
    log(f"[{tr} N={N}] setup {time.time()-t0:.0f} s, state dim {meta['state_dim']}")
    for dt in dts:
        ns = int(round(T / dt))
        t1 = time.time()
        if tr == "A":
            F._ph.clear()
            v = F.run(x0, T, ns, 2)
            f = v[idx]
            leak_out_Z = float(math.sqrt(max(0.0, np.linalg.norm(v) ** 2 - np.linalg.norm(f) ** 2)))
            v[idx] -= vt                           # err over the whole Fock space (as c6e2)
            errA = float(np.linalg.norm(v))
            v[idx] += vt
            row = dict(errA_T=errA, out_of_sector_T=leak_out_Z, leak_T=0.0)
        else:
            v = F.run(x0, T, ns, 2, cycle="layers-cyclic")
            f = F.to_fock(maps, v)
            errA = float(np.linalg.norm(f - vt))
            leak = float(math.sqrt(max(0.0, np.linalg.norm(v) ** 2 - np.linalg.norm(f) ** 2)))
            row = dict(errA_T=errA, leak_T=leak)
        row.update(n_steps=ns, K=errA / dt ** 2, norm_dev=float(abs(np.linalg.norm(v) - 1)),
                   seconds=time.time() - t1)
        log(f"[{tr} N={N}] dt={dt} err_A {errA:.4e} K {errA/dt**2:.4f} "
            f"({row['seconds']:.0f} s, {row['seconds']/ns:.1f} s/step)")
        out = dict(treatment=tr, N=N, dt=dt, dE_tol=dE, t=T, exact=ex, state="alt" if alt else "chain",
                   **meta, run=row)
        with open(os.path.join(PARTS, f"{tr}_N{N}{'alt' if alt else ''}_dt{dt}.json"), "w") as fh:
            json.dump(out, fh, indent=1)
        del v


def fit(dts, errs):
    """err = K dt^2 (through the origin, smallest dt) and the log-log slope."""
    dts, errs = np.array(dts), np.array(errs)
    o = np.argsort(dts)
    dts, errs = dts[o], errs[o]
    Kd = errs / dts ** 2
    slope = float(np.polyfit(np.log(dts), np.log(errs), 1)[0]) if len(dts) > 1 else None
    # err = K dt^2 + K4 dt^4 (two-parameter; exact for two points)
    X = np.stack([dts ** 2, dts ** 4], axis=1)
    c = np.linalg.lstsq(X, errs, rcond=None)[0] if len(dts) > 1 else [Kd[0], 0.0]
    return dict(dt=dts.tolist(), err=errs.tolist(), K_per_dt=Kd.tolist(), K=float(Kd[0]),
                K_spread=float(Kd.max() / Kd.min() - 1), loglog_slope=slope,
                K0_quartic_fit=float(c[0]), K4_quartic_fit=float(c[1]))


def merge():
    c6e2 = json.load(open(os.path.join(AN, "c6e2", "c6e2.json")))
    l2d = json.load(open(os.path.join(AN, "l2d", "l2d.json")))
    l2a = json.load(open(os.path.join(AN, "l2a", "l2a.json")))
    m1 = json.load(open(os.path.join(AN, "m1", "validate.json")))
    rows = {"A": {}, "B": {}}
    # earlier N, as L3c takes them
    fin = [f for f in m1["finals"] if f["scheme"] == "circuit" and f["order"] == 2 and f["dt"] == 0.05][0]
    rows["A"][3] = dict(source="m1/validate.json (max of 3 states)", **fit([0.05], [max(fin["err_A"])]))
    cl = l2a["summary"]["classical err_A(6)"]
    rows["A"][4] = dict(source="l2a/l2a.json (max of 3 states)",
                        **fit([float(d) for d in cl], [max(cl[d]) for d in cl]))
    r5 = c6e2["a5"]["runs"]["fcoll-kg"]
    rows["A"][5] = dict(source="c6e2/c6e2.json a5 fcoll-kg", **fit([float(d) for d in r5], [r5[d]["errA_T"] for d in r5]))
    tr = l2d["summary"]["trotter"]
    for N in (3, 4):
        r = tr[f"z3-flux_N{N}_0.3"]["layers-cyclic"]
        rows["B"][N] = dict(source="l2d/l2d.json summary.trotter", **fit(r["dt"], r["errA6"]))
    r5 = c6e2["b5"]["runs"]["spw-layers-cyclic"]
    rows["B"][5] = dict(source="c6e2/c6e2.json b5 spw-layers-cyclic",
                        **fit([float(d) for d in r5], [r5[d]["errA_T"] for d in r5]))
    new, newalt = {}, {}
    for fn in sorted(glob.glob(os.path.join(PARTS, "[AB]_N*_dt*.json"))):
        d = json.load(open(fn))
        (newalt if d.get("state") == "alt" else new).setdefault((d["treatment"], d["N"]), []).append(d)
    alt = {"A": {}, "B": {}}
    for (trt, N), ds in sorted(newalt.items()):
        ds = sorted(ds, key=lambda d: d["dt"])
        f = fit([d["dt"] for d in ds], [d["run"]["errA_T"] for d in ds])
        f.update(source="l3e (this task), second state", Z=ds[0]["exact"]["Z"], sector_dim=ds[0]["exact"]["dim"],
                 modes=ALT[N])
        alt[trt][N] = f
    meta = {}
    for (trt, N), ds in sorted(new.items()):
        ds = sorted(ds, key=lambda d: d["dt"])
        f = fit([d["dt"] for d in ds], [d["run"]["errA_T"] for d in ds])
        f["source"] = "l3e (this task)"
        f["leak"] = [d["run"]["leak_T"] for d in ds]
        f["seconds"] = [d["run"]["seconds"] for d in ds]
        f["state_dim"] = ds[0]["state_dim"]
        f["sector_dim"] = ds[0]["exact"]["dim"]
        f["Z"] = ds[0]["exact"]["Z"]
        if trt == "A":
            f["out_of_sector"] = [d["run"]["out_of_sector_T"] for d in ds]
        if (trt, N) in [(t_, n_) for t_ in rows for n_ in rows[t_]]:
            meta[f"{trt}{N} reproduces"] = dict(earlier=rows[trt][N], l3e=f)
        else:
            rows[trt][N] = f
    # growth fit of K vs N (power law over the N with K measured at dt <= 0.05 or the smallest dt)
    growth = {}
    for trt in rows:
        Ns = sorted(rows[trt])
        Ks = [rows[trt][N]["K"] for N in Ns]
        lin = np.polyfit(Ns, Ks, 1)
        pw = np.polyfit(np.log(Ns), np.log(Ks), 1)
        growth[trt] = dict(N=Ns, K=Ks, linear=dict(slope=float(lin[0]), intercept=float(lin[1])),
                           power=dict(exponent=float(pw[0]), prefactor=float(math.exp(pw[1]))))
    # K for L3: the max over the states run at each N (as L3 does at N = 3, 4,
    # max of 3 states); N <= 4 as before
    l3k = {}
    for trt in rows:
        l3k[trt] = {}
        for N in sorted(rows[trt]):
            cand = [(rows[trt][N], "chain")] + ([(alt[trt][N], "second")] if N in alt[trt] else [])
            r, which = max(cand, key=lambda c: c[0]["K"])
            l3k[trt][N] = dict(K=r["K"], dt=r["dt"][0], err=r["err"][0], state=which,
                               n_states=len(cand) if N >= 5 else None, source=r["source"])
    # the extrapolation L3 uses beyond the largest measured N: K = b N, least
    # squares on the L3 K at N >= 5 (where (B) has no leak-cancelling schedule,
    # L1h / L1i, and two states were run); the affine fit K = a + b N over all
    # N >= 3 is kept as a sensitivity check
    fits = {}
    for trt in rows:
        out = {}
        for name, n0, affine in (("prop", 5, False), ("affine", 3, True)):
            Ns = np.array([N for N in sorted(l3k[trt]) if N >= n0], float)
            Ks = np.array([l3k[trt][int(N)]["K"] for N in Ns])
            if affine:
                b_, a_ = np.polyfit(Ns, Ks, 1)
            else:
                a_, b_ = 0.0, float((Ks * Ns).sum() / (Ns * Ns).sum())
            rel = (a_ + b_ * Ns - Ks) / Ks
            out[name] = dict(form="K = a + b N" if affine else "K = b N", N=Ns.astype(int).tolist(),
                             a=float(a_), b=float(b_), rms_rel_resid=float(np.sqrt((rel ** 2).mean())),
                             max_rel_resid=float(np.abs(rel).max()), K16=float(a_ + 16 * b_), K32=float(a_ + 32 * b_))
        Np = np.array(sorted(l3k[trt]), float)
        pw = np.polyfit(np.log(Np), np.log([l3k[trt][int(N)]["K"] for N in Np]), 1)
        out["power_exponent_all_N"] = float(pw[0])
        out["N_max_measured"] = int(max(l3k[trt]))
        out.update(a=out["prop"]["a"], b=out["prop"]["b"], used="prop")
        fits[trt] = out
    chk = os.path.join(PARTS, "check.json")
    res = dict(rows={t_: {str(N): r for N, r in sorted(rows[t_].items())} for t_ in rows},
               reproduce=meta, growth=growth, fits=fits,
               K_for_l3={t_: {str(N): r for N, r in l3k[t_].items()} for t_ in l3k},
               second_state={t_: {str(N): r for N, r in sorted(alt[t_].items())} for t_ in alt},
               check=json.load(open(chk)) if os.path.exists(chk) else None,
               states={str(N): dict(zip(("Z", "orbitals"), state(N))) | {"modes": CHAIN[:N]} for N in range(4, 9)},
               conventions=dict(mu=0.3, dm21=0.3, dm31=1.0, t=T, order=2, A="collective kg, dE_tol None",
                                B="pairwise layers-cyclic, dE_tol 0.3", K="err_A(6)/dt^2 at the smallest dt"))
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    for trt in rows:
        print(f"== ({trt}) ==")
        for N, r in sorted(rows[trt].items()):
            print(f"  N={N} K={r['K']:.4f} dt={r['dt']} K(dt)={[round(k, 4) for k in r['K_per_dt']]} "
                  f"slope={r['loglog_slope']} spread={r['K_spread']:.3f}  [{r['source']}]")
        print("  growth", growth[trt])
        print("  K for L3:", {N: (round(r["K"], 4), r["state"]) for N, r in l3k[trt].items()})
        print("  K fits (L3 uses prop)", fits[trt])
    for trt in alt:
        for N, r in sorted(alt[trt].items()):
            print(f"  second state ({trt}) N={N} Z={r['Z']} K(dt)={[round(k, 4) for k in r['K_per_dt']]} dt={r['dt']}")
    for k, v in meta.items():
        print(k, "earlier K(dt)", [round(x, 4) for x in v["earlier"]["K_per_dt"]], v["earlier"]["dt"],
              "l3e", [round(x, 4) for x in v["l3e"]["K_per_dt"]], v["l3e"]["dt"])


if __name__ == "__main__":
    sec = sys.argv[1]
    if sec == "check":
        check()
    elif sec == "run":
        run(sys.argv[2], int(sys.argv[3]), [float(x) for x in sys.argv[4].split(",")],
            alt=len(sys.argv) > 5 and sys.argv[5] == "alt")
    elif sec == "exact":
        exact(int(sys.argv[3]), DE[sys.argv[2]])
    elif sec == "merge":
        merge()
    else:
        raise SystemExit(__doc__)
