"""Compact representations for the C6e2 runs at N = 5 (and checks at N <= 4).

FockCollective: the collective step of qnu.evolution._Collective, applied on the
  antisymmetric space itself (all C(n, N) Slater determinants of the n = 3M
  orbitals; 237 336 for N = 5 on 11 modes instead of n^N = 39.1M product
  amplitudes).  Every factor of the collective step is S_N invariant, so it acts
  on A as Gamma(U) for the one-body basis changes and as a diagonal for the
  group phases.  Gamma(U) is applied as a product of adjacent-orbital Givens
  rotations (U = G_1^+ ... G_m^+ D), each of which only mixes determinants that
  differ by moving one fermion between orbitals p and p+1 (sign +1).

SectorPairwise: the pairwise product (qnu.pairwise schedules) on the product
  space restricted to one total-momentum sector (all pair and kinetic factors
  conserve total momentum; the product-space sector is closed under S_N).  Each
  factor is a sparse matrix on the sector's product basis.

Both are checked against qnu (run.py check).
"""
import itertools
import math

import numpy as np
import scipy.sparse as sp

from qnu import evolution as EV, twirl as TW, pairwise as PW, hamiltonians as HM


# =========================================================== Fock (antisymmetric)
def givens(A):
    """A = G_1^+ G_2^+ ... G_m^+ diag(d).  Returns ([(p, G)], d), G 2x2 acting on
    rows (p, p+1); applying A = apply diag(d), then G_m^+, ..., G_1^+."""
    B = np.array(A, dtype=complex)
    n = B.shape[0]
    rots = []
    for j in range(n):
        for i in range(n - 1, j, -1):
            a, b = B[i - 1, j], B[i, j]
            if abs(b) < 1e-15:
                continue
            r = math.hypot(abs(a), abs(b))
            G = np.array([[np.conj(a), np.conj(b)], [-b, a]]) / r
            B[[i - 1, i], :] = G @ B[[i - 1, i], :]
            rots.append((i - 1, G))
    d = np.diag(B).copy()
    assert np.allclose(B, np.diag(d), atol=1e-10)
    return rots, d


class FockSpace:
    def __init__(self, n, N):
        self.n, self.N = n, N
        self.occ = np.array(list(itertools.combinations(range(n), N)), dtype=np.int64)
        self.dim = len(self.occ)
        self.mask = (np.int64(1) << self.occ).sum(axis=1)
        self._ord = np.argsort(self.mask)
        self._sm = self.mask[self._ord]
        self.adj = []                 # per p: (idx p-only, idx (p+1)-only partner, idx both)
        for p in range(n - 1):
            bp, bq = np.int64(1) << p, np.int64(1) << (p + 1)
            hp, hq = (self.mask & bp) != 0, (self.mask & bq) != 0
            a = np.flatnonzero(hp & ~hq)
            b = self.index(self.mask[a] ^ bp ^ bq)
            self.adj.append((a, b, np.flatnonzero(hp & hq)))

    def index(self, masks):
        i = np.searchsorted(self._sm, masks)
        assert np.all(self._sm[i] == masks)
        return self._ord[i]

    def index_occ(self, occ):
        return self.index((np.int64(1) << np.asarray(occ, dtype=np.int64)).sum(axis=1))

    def apply_rot(self, v, p, G):
        a, b, both = self.adj[p]
        va, vb = v[a], v[b]
        v[a] = G[0, 0] * va + G[0, 1] * vb
        v[b] = G[1, 0] * va + G[1, 1] * vb
        if len(both):
            v[both] *= G[0, 0] * G[1, 1] - G[0, 1] * G[1, 0]
        return v

    def prepare(self, A, kron_blocks=1):
        """Gamma(A) recipe.  kron_blocks = nf: A is the (M x M) block Q of
        kron(1_nf, Q) (decomposed once)."""
        if kron_blocks > 1:
            m = A.shape[0]
            assert m * kron_blocks == self.n
            rots, d = givens(A)
            R = [(f * m + p, G) for f in range(kron_blocks) for p, G in rots]
            d = np.tile(d, kron_blocks)
        else:
            R, d = givens(A)
        return [(p, G.conj().T) for p, G in R[::-1]], np.prod(d[self.occ], axis=1)

    def apply(self, recipe, v):
        R, ph = recipe
        v = v * ph
        for p, G in R:
            self.apply_rot(v, p, G)
        return v


class FockCollective:
    """The factors of an EV._Collective C (kinetic + groups in ``order``), on the
    antisymmetric space.  Same frame bookkeeping as _Collective.run."""

    def __init__(self, C, order):
        self.C, self.N, self.n, self.M = C, C.N, C.n, C.M
        self.FS = FockSpace(self.n, self.N)
        self.groups = [C.groups[i] for i in order]
        self.Q = [R[:self.M, :self.M] for g, R in self.groups]
        for (g, R), Q in zip(self.groups, self.Q):
            assert np.allclose(R, np.kron(np.eye(3), Q))
        lab = np.full(self.n, 2)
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
        # basis-change recipes: transitions i -> i' between consecutive groups
        self._rc = {}
        self._ph = {}

    def _recipe(self, key, A, kron):
        if key not in self._rc:
            self._rc[key] = self.FS.prepare(A, 3 if kron else 1)
        return self._rc[key]

    def phase(self, g, tau):
        key = (g, round(tau, 15))
        if key not in self._ph:
            self._ph[key] = np.exp(-1j * tau * self.C.theta * self.E[g])
        return self._ph[key]

    def run(self, v, t, n_steps, order=2):
        """v: Fock vector (dim,) or (dim, k)."""
        v = np.asarray(v, dtype=complex)
        if v.ndim == 2:
            return np.stack([self.run(v[:, i], t, n_steps, order) for i in range(v.shape[1])], axis=1)
        v = v.copy()
        C, FS = self.C, self.FS
        dt = t / n_steps
        seq = EV._step_sequence(len(self.groups) + 1, order)
        Fq = None
        for _ in range(n_steps):
            for term, frac in seq:
                tau = frac * dt
                if term == 0:
                    K = C._kin(tau)
                    key = ("K", round(tau, 15), Fq)
                    if Fq is not None:
                        K = K @ np.kron(np.eye(3), self.Q[Fq])
                    v = FS.apply(self._recipe(key, K, False), v)
                    Fq = None
                    continue
                i = term - 1
                A = self.Q[i].conj().T if Fq is None else self.Q[i].conj().T @ self.Q[Fq]
                v = FS.apply(self._recipe(("G", i, Fq), A, True), v)
                Fq = i
                v *= self.phase(self.groups[i][0], tau)
        if Fq is not None:
            v = FS.apply(self._recipe(("G", Fq, "end"), self.Q[Fq], True), v)
        return v


# ====================================================== product-space momentum sector
class SectorPairwise:
    """Pairwise product on the product-space momentum sector Z (codes = base-n
    digits o_1 ... o_N, o_1 most significant)."""

    def __init__(self, modes, params, N, Z, *, dE_tol=None):
        self.modes, self.N = [tuple(z) for z in modes], N
        self.M = len(modes)
        self.n = n = 3 * self.M
        mom = np.array([self.modes[o % self.M] for o in range(n)], dtype=np.int64)
        zx = np.zeros((n,) * N, dtype=np.int16)
        zy = np.zeros((n,) * N, dtype=np.int16)
        for ax in range(N):
            shp = [1] * N
            shp[ax] = n
            zx = zx + mom[:, 0].reshape(shp)
            zy = zy + mom[:, 1].reshape(shp)
        self.codes = np.flatnonzero((zx == Z[0]) & (zy == Z[1])).astype(np.int64)
        del zx, zy
        self.dim = len(self.codes)
        self.pw = PW.PairwiseProduct(modes, params, N, dE_tol=dE_tol)
        self.digits = np.stack([(self.codes // n ** (N - 1 - a)) % n for a in range(N)], axis=1)
        self.h2 = sp.csc_matrix(self.pw.h2)
        self._BE2 = EV.BlockEvolver(sp.csr_matrix(self.pw.h2), herm_tol=None)
        self._BE1 = EV.BlockEvolver(sp.csr_matrix(self.pw.h1), herm_tol=None)
        self._cache = {}

    def index(self, codes):
        i = np.searchsorted(self.codes, codes)
        assert np.all(self.codes[np.minimum(i, self.dim - 1)] == codes), "left the sector"
        return i

    def _lift(self, U, regs):
        """Sparse matrix of the k-register unitary U (n^k x n^k) on registers regs."""
        n, N = self.n, self.N
        U = sp.csc_matrix(U)
        U.eliminate_zeros()
        k = len(regs)
        c = np.zeros(self.dim, dtype=np.int64)
        base = self.codes.copy()
        for r in regs:
            c = c * n + self.digits[:, r]
            base -= self.digits[:, r] * n ** (N - 1 - r)
        cnt = np.diff(U.indptr)[c]
        src = np.repeat(np.arange(self.dim), cnt)
        start = np.repeat(U.indptr[c], cnt)
        off = np.arange(len(src)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        pos = start + off
        rows, vals = U.indices[pos], U.data[pos]
        tgt = base[src].copy()
        for a, r in enumerate(regs):
            tgt += ((rows // n ** (k - 1 - a)) % n) * n ** (N - 1 - r)
        return sp.csr_matrix((vals, (self.index(tgt), src)), shape=(self.dim, self.dim))

    def factor(self, which, regs, tau):
        key = (which, tuple(regs), round(tau, 14))
        if key not in self._cache:
            BE = self._BE1 if which == "K" else self._BE2
            self._cache[key] = self._lift(BE.U(tau), regs)
        return self._cache[key]

    def apply_seq(self, seq, dt, v):
        for it in seq:
            if it[0] == "K":
                for i in range(self.N):
                    v = self.factor("K", (i,), it[1] * dt) @ v
            else:
                v = self.factor("P", it[1], it[2] * dt) @ v
        return v

    def run(self, v, t, n_steps, order=2, cycle="none"):
        v = np.asarray(v, dtype=complex)
        dt = t / n_steps
        for seq in self.pw.schedule(n_steps, order, False, cycle):
            v = self.apply_seq(seq, dt, v)
        return v

    def perm_index(self, p):
        """Index map of the register permutation used by PairwiseProduct.permute."""
        n, N = self.n, self.N
        ax = list(np.argsort(p))
        codes = np.zeros(self.dim, dtype=np.int64)
        for a in range(N):
            codes = codes * n + self.digits[:, ax[a]]
        return self.index(codes)

    def antisymmetrize(self, v):
        if not hasattr(self, "_perms"):
            self._perms = [(self.perm_index(p), s) for p, s in zip(self.pw.perms, self.pw.signs)]
        out = np.zeros_like(v)
        for idx, s in self._perms:
            out += s * v[idx]
        return out / len(self._perms)

    def from_sector(self, S, vS):
        """Product-sector image of sector vectors vS (dim_S,) or (dim_S, k)
        (same convention as nbody.first_quantized_isometry)."""
        n, N = self.n, self.N
        vS = np.asarray(vS, dtype=complex)
        out = np.zeros((self.dim,) + vS.shape[1:], dtype=complex)
        w = 1 / math.sqrt(math.factorial(N))
        occ = S.occ.astype(np.int64)
        for pm, sg in zip(self.pw.perms, self.pw.signs):
            sg = PW.perm_sign(pm)
            codes = np.zeros(len(occ), dtype=np.int64)
            for t in pm:
                codes = codes * n + occ[:, t]
            out[self.index(codes)] += sg * w * vS
        return out

    def to_full(self, v):
        """Embed into the full (n^N,) product space (small N only)."""
        out = np.zeros((self.n ** self.N,) + v.shape[1:], dtype=complex)
        out[self.codes] = v
        return out
