"""L4f helpers: the flavor | momentum bipartition entropy of a Fock-sector state.

The first-quantized state of N identical fermions lives in (C^3 (x) C^M)^(x N);
the bipartition is flavor (C^3)^(x N) | momentum (C^M)^(x N).  The flavor
reduced density matrix rho_F (3^N x 3^N) commutes with the S_N action on the
flavor tensor factors, so by Schur-Weyl duality

    rho_F = (+)_lambda  rho_lambda (x) 1_{d_lambda} / d_lambda ,

with lambda a partition of N with <= 3 rows, rho_lambda on the U(3) irrep
S_lambda(C^3) (dim D_lambda) and d_lambda the S_N irrep (Specht) dimension.
Equivalently (antisymmetric space = (+)_lambda S_lambda(F) (x) S_lambda'(K)),

    S_FK = H({p_lambda}) + sum_lambda p_lambda log d_lambda + sum_lambda p_lambda S(rho_lambda/p_lambda).

The middle term is the "statistics" part (a fixed amount per irrep that every
state in that irrep carries; it is log multinomial(N; n_e, n_mu, n_tau) for a
Slater determinant on distinct modes); the last term is the genuine
flavor-momentum correlation inside each irrep.

Construction used here (no twirl over S_N at run time):
  * one Fock basis state contributes, for its sorted momentum tuple m, a
    column v_m of the first-quantized wavefunction Psi(., m) (all flavor
    tuples, including the permutations among particles in the same mode);
    rho_F = sum_m (1/|Stab_m|) sum_{pi in S_N} P_pi v_m v_m^dag P_pi^dag;
  * a real orthogonal Schur basis Bt of (C^3)^(x N) adapted to
    S_lambda (x) Specht_lambda (Young symmetrizer image of one tableau,
    transported by the permutations of the standard tableaux, orthonormalized
    in the Specht factor) turns the S_N sum into a partial trace:
    R_lambda[i, j] = N! sum_m (1/|Stab_m|) sum_p Y[(i,p), m] conj(Y[(j,p), m])
    with Y = Bt^T V; rho_F has eigenvalues eig(R_lambda) / d_lambda, each
    d_lambda times, and p_lambda = tr R_lambda.
Checked against qnu.nbody.first_quantized_isometry (brute force SVD) at small N.
"""
from __future__ import annotations

import itertools
import math
import os
import sys

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from qnu import nbody as NB  # noqa: E402

NF = NB.NF


# ----------------------------------------------------------------------------
# partitions, tableaux, dimensions
# ----------------------------------------------------------------------------
def partitions(N, max_rows=NF):
    out = []

    def rec(n, mx, cur):
        if n == 0:
            out.append(tuple(cur))
            return
        if len(cur) == max_rows:
            return
        for k in range(min(n, mx), 0, -1):
            rec(n - k, k, cur + [k])
    rec(N, N, [])
    return out


def standard_tableaux(lam):
    """All standard Young tableaux of shape lam (lists of rows of entries 0..N-1)."""
    N = sum(lam)
    out = []

    def rec(k, rows):
        if k == N:
            out.append([list(r) for r in rows])
            return
        for i in range(len(lam)):
            if len(rows[i]) < lam[i] and (i == 0 or len(rows[i - 1]) > len(rows[i])):
                rows[i].append(k)
                rec(k + 1, rows)
                rows[i].pop()
    rec(0, [[] for _ in lam])
    return out


def u3_dim(lam, n=NF):
    """dim S_lambda(C^n) (hook-content formula)."""
    num, den = 1, 1
    for i, r in enumerate(lam):
        for j in range(r):
            num *= n + j - i
            arm = r - j - 1
            leg = sum(1 for k in range(i + 1, len(lam)) if lam[k] > j)
            den *= arm + leg + 1
    return num // den


# ----------------------------------------------------------------------------
# Schur basis of (C^3)^(x N) (real orthogonal)
# ----------------------------------------------------------------------------
def _swap(X, N, i, j):
    """apply the transposition of tensor factors i, j to the columns of X
    (rows = flat index of (3,)*N, C order)."""
    k = X.shape[1]
    T = X.reshape((NF,) * N + (k,))
    ax = list(range(N + 1))
    ax[i], ax[j] = ax[j], ax[i]
    return np.ascontiguousarray(T.transpose(ax)).reshape(NF ** N, k)


def _sym(X, N, pos, sign):
    """(anti)symmetrizer sum_{pi in S(pos)} sgn^sign(pi) pi on tensor factors
    pos, via the coset factorization sum_{S_k} = sum_{S_{k-1}} (1 + sum_j (j k))."""
    for a in range(1, len(pos)):
        Y = X.copy()
        for b in range(a):
            Y += (-1.0 if sign else 1.0) * _swap(X, N, pos[b], pos[a])
        X = Y
    return X


def _perm_axes(X, N, perm):
    k = X.shape[1]
    T = X.reshape((NF,) * N + (k,))
    return np.ascontiguousarray(T.transpose(list(perm) + [N])).reshape(NF ** N, k)


class Schur:
    """Real orthogonal Bt (3^N x 3^N); columns grouped per lambda as (i, p) with
    i < D_lambda (U(3) factor) and p < d_lambda (Specht factor), p fastest."""

    def __init__(self, N, seed=0):
        self.N = N
        rng = np.random.default_rng(seed)
        dim = NF ** N
        cols, self.blocks = [], []
        off = 0
        for lam in partitions(N):
            D = u3_dim(lam)
            tabs = standard_tableaux(lam)
            d = len(tabs)
            T0 = tabs[0]
            # image of e_T = (row symmetrizer)(column antisymmetrizer)
            R = rng.normal(size=(dim, D + 8))
            ccols = [[T0[i][j] for i in range(len(lam)) if lam[i] > j] for j in range(lam[0])]
            for c in ccols:
                if len(c) > 1:
                    R = _sym(R, N, c, 1)
            for r in T0:
                if len(r) > 1:
                    R = _sym(R, N, r, 0)
            U, s, _ = np.linalg.svd(R, full_matrices=False)
            assert s[D - 1] > 1e-8 * s[0] and (len(s) <= D or s[D] < 1e-8 * s[0]), (lam, s[:D + 2])
            Q = U[:, :D]
            # transport to the other standard tableaux: sigma maps T0 -> T
            flat0 = [x for r in T0 for x in r]
            Bq = np.empty((dim, D, d))
            for jt, T in enumerate(tabs):
                flat = [x for r in T for x in r]
                sigma = np.empty(N, int)
                sigma[flat0] = flat            # sigma(T0 entry) = T entry
                # tensor factor sigma(k) of the image takes factor k of the source
                perm = np.argsort(sigma)       # new axis a <- old axis perm[a]
                Bq[:, :, jt] = _perm_axes(Q, N, perm)
            G = np.einsum("xj,xk->jk", Bq[:, 0, :], Bq[:, 0, :])
            w, Vg = np.linalg.eigh(G)
            assert w.min() > 1e-10, (lam, w.min())
            Gm = Vg @ np.diag(w ** -0.5) @ Vg.T
            Bt = np.einsum("xij,jp->xip", Bq, Gm)
            cols.append(Bt.reshape(dim, D * d))
            self.blocks.append(dict(lam=lam, D=D, d=d, off=off))
            off += D * d
        assert off == dim, (off, dim)
        self.B = np.concatenate(cols, axis=1)
        self.orth_err = float(np.abs(self.B.T @ self.B - np.eye(dim)).max())


# ----------------------------------------------------------------------------
# Fock sector -> first-quantized columns v_m
# ----------------------------------------------------------------------------
class FKMap:
    """Precomputed map from sector amplitudes c to the sparse matrix V
    (3^N flavor tuples x distinct sorted momentum tuples) of Psi(a, m_sorted),
    with weights 1/|Stab_m|."""

    def __init__(self, S):
        N = self.N = S.N
        M = len(S.modes)
        occ = S.occ.astype(np.int64)
        a, m = occ // M, occ % M
        key = m * NF + a
        order = np.argsort(key, axis=1)
        ms = np.take_along_axis(m, order, axis=1)
        as_ = np.take_along_axis(a, order, axis=1)
        # parity of 'order' (Fock order is ascending orbital index)
        inv = np.zeros(S.dim, dtype=np.int64)
        for i in range(N):
            for j in range(i + 1, N):
                inv += order[:, i] > order[:, j]
        sg0 = np.where(inv % 2, -1.0, 1.0)
        mkeys, col = np.unique(ms, axis=0, return_inverse=True)
        col = col.ravel()
        self.ncol = len(mkeys)
        stab = np.ones(self.ncol)
        for row in range(self.ncol):
            _, cnt = np.unique(mkeys[row], return_counts=True)
            stab[row] = np.prod([math.factorial(c) for c in cnt])
        self.w = 1.0 / stab
        # run structure of each sorted tuple -> permutations within runs
        runs = (ms[:, 1:] == ms[:, :-1])
        rkey = (runs * (1 << np.arange(N - 1))).sum(axis=1) if N > 1 else np.zeros(S.dim, int)
        pw = NF ** np.arange(N - 1, -1, -1)
        R, C, F, SRC = [], [], [], []
        nf = 1 / math.sqrt(math.factorial(N))
        for rk in np.unique(rkey):
            sel = np.flatnonzero(rkey == rk)
            # groups of equal momenta
            groups, cur = [], [0]
            for t in range(1, N):
                if (rk >> (t - 1)) & 1:
                    cur.append(t)
                else:
                    groups.append(cur)
                    cur = [t]
            groups.append(cur)
            perms = [()]
            for g in groups:
                perms = [p + q for p in perms for q in itertools.permutations(g)]
            for tau in perms:
                inv_t = sum(1 for i in range(N) for j in range(i + 1, N) if tau[i] > tau[j])
                st = -1.0 if inv_t % 2 else 1.0
                rows = as_[sel][:, list(tau)] @ pw
                R.append(rows); C.append(col[sel]); F.append(st * sg0[sel] * nf); SRC.append(sel)
        self.rows = np.concatenate(R)
        self.cols = np.concatenate(C)
        self.fac = np.concatenate(F)
        self.src = np.concatenate(SRC)
        self.nnz = len(self.rows)

    def VT(self, c):
        """V^T (ncol x 3^N), csr, already scaled by sqrt(1/|Stab|) per column."""
        vals = self.fac * c[self.src] * np.sqrt(self.w[self.cols])
        return sp.csr_matrix((vals, (self.cols, self.rows)), shape=(self.ncol, NF ** self.N))


def fk_entropy(fk, sch, c, chunk=4096):
    """Flavor | momentum entanglement entropy of the sector state c.
    Returns dict(S, H_lambda, S_stat, S_in, p) (nats)."""
    N = fk.N
    VT = fk.VT(c)
    Rs = [np.zeros((b["D"], b["D"]), complex) for b in sch.blocks]
    for s0 in range(0, fk.ncol, chunk):
        Vd = VT[s0:s0 + chunk].toarray()      # ncol is small (506 at N = 8): dense BLAS
        Y = (Vd.real @ sch.B) + 1j * (Vd.imag @ sch.B)   # (Bt^T V)^T rows
        for k, b in enumerate(sch.blocks):
            Z = Y[:, b["off"]:b["off"] + b["D"] * b["d"]].reshape(-1, b["D"], b["d"])
            Rs[k] += np.einsum("mip,mjp->ij", Z, Z.conj())
    fN = math.factorial(N)
    p, Sin, ev_all = [], [], []
    for k, b in enumerate(sch.blocks):
        R = 0.5 * (Rs[k] + Rs[k].conj().T) * fN
        ev = np.clip(np.linalg.eigvalsh(R), 0, None)
        pl = float(ev.sum())
        p.append(pl)
        e = ev[ev > 1e-15] / pl if pl > 1e-15 else np.array([])
        Sin.append(float(-np.sum(e * np.log(e))) if len(e) else 0.0)
        ev_all.append((ev, b["d"]))
    p = np.array(p)
    tot = p.sum()
    pn = p / tot
    ent = 0.0
    for ev, d in ev_all:
        x = ev[ev > 1e-16] / tot / d
        ent -= d * np.sum(x * np.log(x))
    pp = pn[pn > 1e-16]
    H = float(-np.sum(pp * np.log(pp)))
    Sst = float(np.sum(pn * np.log([b["d"] for b in sch.blocks])))
    Sin_ = float(np.sum(pn * np.array(Sin)))
    return dict(S=float(ent), H_lambda=H, S_stat=Sst, S_in=Sin_, p=pn.tolist(), norm=float(tot))


def fk_entropy_bruteforce(S, c):
    """Independent reference via qnu.nbody.first_quantized_isometry (small N)."""
    N, M = S.N, len(S.modes)
    W = NB.first_quantized_isometry(S)
    psi = (W @ c).reshape((NF, M) * N)
    ax = [2 * t for t in range(N)] + [2 * t + 1 for t in range(N)]
    A = psi.transpose(ax).reshape(NF ** N, M ** N)
    s = np.linalg.svd(A, compute_uv=False)
    p = s ** 2
    p = p[p > 1e-16]
    return float(-np.sum(p * np.log(p)))


def gamma_from_fq(S, c):
    """one-body gamma_{ij} = <b+_j b_i> from the first-quantized state (check of
    the sign convention against l4xlib.Obs.gamma)."""
    N, n = S.N, S.n_orb
    W = NB.first_quantized_isometry(S)
    psi = (W @ c).reshape(n, n ** (N - 1))
    return N * psi @ psi.conj().T
