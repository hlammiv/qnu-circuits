"""L4 helpers (no change to qnu/): forward-only pair terms, a Chebyshev
propagator, precomputed one-body / mode-bipartition observables on a Fock
sector, initial states and a distinguishable-neutrino forward spin model.

Hamiltonians (11-mode flux grid, one total-momentum sector, normal ordered):
  A    : H_kin + H_nunu (bare), nbody.sector_H(dE_tol=None)
  B0   : H_kin + H_nunu(dE_tol=0)   = CSY H^(K)
  B03  : H_kin + H_nunu(dE_tol=0.3)
  F    : H_kin + forward/exchange part of H_nunu: the pair terms
         A_{ij,kl} b+_i b+_j b_l b_k with {mode(i), mode(j)} = {mode(k), mode(l)}
         (CSY eq:Hfwd1: the sum over k, l of eq:Hfull1 restricted to k = i or
         l = i).  Built by filtering nbody.pair_terms while sector_H runs.
"""
from __future__ import annotations

import contextlib
import itertools
import math
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.special import jv

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import grid, hamiltonians as HM, nbody as NB, weights as WT  # noqa: E402

MODES = grid.modes(3, flux=True)
M = len(MODES)
ZI = {z: i for i, z in enumerate(MODES)}
NF = NB.NF
# nested chain of modes; every N >= 2 reaches |z| >= 2 (L2d "grid-blind" caveat)
CHAIN = [(1, 0), (2, 1), (1, -1), (3, 0), (2, -1), (1, 1), (2, 0), (1, 2)]
# mode bipartition for the entanglement entropy: the z_x = 1 column (low |z|) vs the rest
PART_A = [m for m, z in enumerate(MODES) if z[0] == 1]
DE = {"A": None, "B0": 0.0, "B03": 0.3, "F": None}


def params(mu):
    return HM.Params(mu=mu, dm21=0.3, dm31=1.0)


# ----------------------------------------------------------------------------
# forward-only pair terms
# ----------------------------------------------------------------------------
_orig_pair_terms = NB.pair_terms


def forward_pair_terms(modes, prm, *, dE_tol=None, blocks=None, tol=1e-14):
    I, J, K, L, A = _orig_pair_terms(modes, prm, dE_tol=dE_tol, blocks=blocks, tol=tol)
    Mm = len(modes)
    a, b = np.minimum(I % Mm, J % Mm), np.maximum(I % Mm, J % Mm)
    c, d = np.minimum(K % Mm, L % Mm), np.maximum(K % Mm, L % Mm)
    keep = (a == c) & (b == d)
    return I[keep], J[keep], K[keep], L[keep], A[keep]


@contextlib.contextmanager
def forward_only():
    NB.pair_terms = forward_pair_terms
    try:
        yield
    finally:
        NB.pair_terms = _orig_pair_terms


def build_H(which, N, Z, mu, max_bytes=4 * 2**30, sector=None):
    prm = params(mu)
    if which == "F":
        with forward_only():
            return NB.sector_H(MODES, prm, N, Z, max_bytes=max_bytes, sector=sector)
    return NB.sector_H(MODES, prm, N, Z, dE_tol=DE[which], max_bytes=max_bytes, sector=sector)


# ----------------------------------------------------------------------------
# states
# ----------------------------------------------------------------------------
def chain_state(N):
    zs = CHAIN[:N]
    return zs, (sum(z[0] for z in zs), sum(z[1] for z in zs))


def _sort_sign(seq):
    seq = list(seq)
    inv = sum(1 for i in range(len(seq)) for j in range(i + 1, len(seq)) if seq[i] > seq[j])
    return -1.0 if inv % 2 else 1.0


def initial_state(S, kind):
    """Slater determinants on CHAIN[:N] (in chain order): 'ee' all e, 'emu'
    alternating e, mu, 'coh' every orbital (e + mu)/sqrt2."""
    zs = CHAIN[:S.N]
    ms = [ZI[z] for z in zs]
    psi = np.zeros(S.dim, dtype=complex)
    if kind in ("ee", "emu"):
        fl = [0] * S.N if kind == "ee" else [k % 2 for k in range(S.N)]
        orb = [a * M + m for a, m in zip(fl, ms)]
        psi[S.index(orb)] = _sort_sign(orb)
    elif kind == "coh":
        for fl in itertools.product((0, 1), repeat=S.N):
            orb = [a * M + m for a, m in zip(fl, ms)]
            psi[S.index(orb)] += _sort_sign(orb) * 2 ** (-S.N / 2)
    else:
        raise ValueError(kind)
    return psi


# ----------------------------------------------------------------------------
# Chebyshev propagator exp(-i H dt) on a block of vectors
# ----------------------------------------------------------------------------
class Cheb:
    def __init__(self, H, dt, tol=1e-14):
        self.H = H.tocsr()
        n = H.shape[0]
        if n <= 2000:
            w = np.linalg.eigvalsh(H.toarray())
            lo, hi = w[0], w[-1]
        else:
            hi = spla.eigsh(H, k=1, which="LA", tol=1e-8, return_eigenvectors=False)[0]
            lo = spla.eigsh(H, k=1, which="SA", tol=1e-8, return_eigenvectors=False)[0]
        pad = 0.01 * (hi - lo) + 1e-3
        self.c, self.r = 0.5 * (hi + lo), 0.5 * (hi - lo) + pad
        self.dt = dt
        x = self.r * dt
        K = int(x + 20)
        while abs(jv(K, x)) > tol or K < x:
            K += 5
        k = np.arange(K + 1)
        a = jv(k, x) * (-1j) ** k * 2.0
        a[0] /= 2
        self.a = a * np.exp(-1j * self.c * dt)
        self.nmv = K

    def _Ht(self, v):
        return (self.H @ v - self.c * v) / self.r

    def step(self, v):
        t0, t1 = v, self._Ht(v)
        out = self.a[0] * t0 + self.a[1] * t1
        for k in range(2, len(self.a)):
            t0, t1 = t1, 2 * self._Ht(t1) - t0
            out += self.a[k] * t1
        return out


# ----------------------------------------------------------------------------
# observables (precomputed index maps; state independent)
# ----------------------------------------------------------------------------
SHELLS = sorted({round(math.hypot(*z), 9) for z in MODES})
SHELL_OF = np.array([SHELLS.index(round(math.hypot(*z), 9)) for z in MODES])
EKIN = np.array([math.hypot(*z) for z in MODES])


class Obs:
    """gamma_{ij} = <b+_j b_i> (as qnu.observables.one_body_rdm_fock, but with
    the index maps precomputed) and the mode-bipartition entanglement entropy
    for the mode set ``part`` (A) vs the rest."""

    def __init__(self, S, part=PART_A):
        self.S = S
        occ = S.occ.astype(np.int64)
        self.diag = []
        self.off = []
        for t in range(S.N):
            i = occ[:, t]
            self.diag.append(i)
            for a in range(NF):
                j = a * M + i % M
                ok = (j != i) & ~np.any(occ == j[:, None], axis=1)
                if not ok.any():
                    continue
                o, ii, jj = occ[ok], i[ok], j[ok]
                lo, hi = np.minimum(ii, jj), np.maximum(ii, jj)
                k = np.sum((o > lo[:, None]) & (o < hi[:, None]), axis=1)
                o2 = o.copy()
                o2[:, t] = jj
                idx = np.searchsorted(S.rank, S.ranks_of(o2))
                self.off.append((np.flatnonzero(ok), idx, np.where(k % 2, -1.0, 1.0), ii, jj))
        # mode bipartition: sign to reorder b+ (s order) -> (A orbitals, then B orbitals)
        inA = np.isin(occ % M, part)
        sgn = np.zeros(S.dim, dtype=np.int64)
        for t in range(S.N):
            # A orbital at position t: count B orbitals before it
            nb_before = np.sum(~inA[:, :t], axis=1)
            sgn += np.where(inA[:, t], nb_before, 0)
        self.bsign = np.where(sgn % 2, -1.0, 1.0)
        n_orb = NF * M
        w = (1 << np.arange(n_orb, dtype=np.int64))
        bits = w[occ]
        keyA = np.where(inA, bits, 0).sum(axis=1)
        keyB = np.where(~inA, bits, 0).sum(axis=1)
        ua, ra = np.unique(keyA, return_inverse=True)
        ub, rb = np.unique(keyB, return_inverse=True)
        # block label = A configuration's (n_A, Z_A); group states by A-config's block
        nA = inA.sum(axis=1)
        MZ = np.array(MODES, dtype=np.int64)
        ZA = (MZ[occ % M] * inA[:, :, None]).sum(axis=1)
        lab = nA * 10000 + (ZA[:, 0] + 50) * 100 + (ZA[:, 1] + 50)
        self.blocks = []
        for L in np.unique(lab):
            sel = np.flatnonzero(lab == L)
            ar, ai = np.unique(ra[sel], return_inverse=True)
            br, bi = np.unique(rb[sel], return_inverse=True)
            self.blocks.append((sel, ai, bi, len(ar), len(br)))

    def gamma(self, c):
        return gamma_bincount(NF * M, c, self.diag, self.off)

    def mode_entropy(self, c):
        c = c * self.bsign
        p_all = []
        for sel, ai, bi, na, nb in self.blocks:
            C = np.zeros((na, nb), dtype=complex)
            C[ai, bi] = c[sel]
            s = np.linalg.svd(C, compute_uv=False) if min(na, nb) > 1 else \
                np.array([np.linalg.norm(C)])
            p_all.append(s ** 2)
        p = np.concatenate(p_all)
        p = p[p > 1e-16]
        return float(-np.sum(p * np.log(p)))


def gamma_bincount(n, c, diag, off):
    """gamma (n x n) = sum of |c|^2 on (i, i) for every i in diag, then of
    conj(c[idx]) c[src] sg on (ii, jj) for every map in off, as the former
    sequence of np.add.at calls on a zero matrix: one np.bincount over all
    contributions in the same order (bincount, like add.at, adds sequentially in
    input order starting from 0; real and imaginary parts are added separately,
    as complex addition does), so bit-identical; 2-4x faster (11 modes, N = 4-7)."""
    w = np.abs(c) ** 2
    keys, re, im = [], [], []
    for i in diag:
        keys.append(i * n + i)
        re.append(w)
        im.append(np.zeros_like(w))
    for src, idx, sg, ii, jj in off:
        x = np.conj(c[idx]) * c[src] * sg
        keys.append(ii * n + jj)
        re.append(x.real)
        im.append(x.imag)
    if not keys:
        return np.zeros((n, n), dtype=complex)
    k = np.concatenate(keys)
    g = np.empty(n * n, dtype=complex)
    g.real = np.bincount(k, weights=np.concatenate(re), minlength=n * n)
    g.imag = np.bincount(k, weights=np.concatenate(im), minlength=n * n)
    return g.reshape(n, n)


def one_body(gamma):
    """S, S_K, flavor populations N_alpha, mode occupations N_m, shell
    occupations, <sum |z|>."""
    tr = float(np.real(np.trace(gamma)))
    rho = 0.5 * (gamma + gamma.conj().T) / tr
    ev = np.linalg.eigvalsh(rho)
    ev = ev[ev > 1e-15]
    S = float(-np.sum(ev * np.log(ev)))
    d = np.real(np.diag(gamma)).reshape(NF, M)
    Nm = d.sum(axis=0)
    pm = Nm / tr
    pm_ = pm[pm > 1e-15]
    SK = float(-np.sum(pm_ * np.log(pm_)))
    sh = np.bincount(SHELL_OF, weights=Nm, minlength=len(SHELLS))
    psh = sh / tr
    psh_ = psh[psh > 1e-15]
    Ssh = float(-np.sum(psh_ * np.log(psh_)))
    blk = rho.reshape(NF, M, NF, M)
    rF = np.einsum("ambm->ab", blk)
    eF = np.linalg.eigvalsh(0.5 * (rF + rF.conj().T))
    eF = eF[eF > 1e-15]
    SF = float(-np.sum(eF * np.log(eF)))
    return dict(S=S, S_K=SK, S_F=SF, N_alpha=d.sum(axis=1).tolist(), N_m=Nm.tolist(),
                shell=sh.tolist(), S_shell=Ssh, Ekin=float(Nm @ EKIN))


def infinite_T(S, obs=None):
    """One-body S of the maximally mixed state on the sector (rho1 diagonal)."""
    n = NF * M
    occ = S.occ.astype(np.int64)
    g = np.bincount(occ.ravel(), minlength=n).astype(float) / S.dim
    return one_body(np.diag(g).astype(complex))


# ----------------------------------------------------------------------------
# distinguishable forward spin model (one neutrino per mode, flavor qutrits)
# ----------------------------------------------------------------------------
def spin_H(dirs, energies, mu, prm):
    """H = sum_i h1(|z_i|) + sum_{i<j} 2 mu (1 - cos th_ij) (1 + P_ij) on (C^3)^N,
    dirs: unit 2-vectors, energies: |z_i|."""
    N = len(dirs)
    Mm = prm.mass_matrix()
    d = 3 ** N
    H = sp.csr_matrix((d, d), dtype=complex)
    eye3 = sp.identity(3, format="csr")
    for i, e in enumerate(energies):
        h = sp.csr_matrix(Mm / (2 * e) + e * np.eye(3))
        H = H + sp.kron(sp.kron(sp.identity(3 ** i), h), sp.identity(3 ** (N - i - 1)))
    idx = np.arange(d).reshape((3,) * N)
    for i in range(N):
        for j in range(i + 1, N):
            c = float(np.dot(dirs[i], dirs[j]))
            ax = list(range(N)); ax[i], ax[j] = ax[j], ax[i]
            P = sp.csr_matrix((np.ones(d), (np.arange(d), idx.transpose(ax).ravel())), shape=(d, d))
            H = H + 2 * mu * (1 - c) * (sp.identity(d) + P)
    return H.tocsr()


def spin_to_fock(S, ms):
    """Isometry (dim_sector x 3^N): spin state |a_1..a_N> on modes ms (in that
    order) -> antisymmetrised first-quantized |a_1 m_1, ..., a_N m_N> in the Fock
    sector basis."""
    N = len(ms)
    rows, cols, vals = [], [], []
    for k, fl in enumerate(itertools.product(range(3), repeat=N)):
        orb = [a * M + m for a, m in zip(fl, ms)]
        rows.append(S.index(orb)); cols.append(k); vals.append(_sort_sign(orb))
    return sp.csr_matrix((vals, (rows, cols)), shape=(S.dim, 3 ** N), dtype=complex)


def bipartite_entropy(psi, dims_a, dims_b):
    s = np.linalg.svd(psi.reshape(dims_a, dims_b), compute_uv=False)
    p = s ** 2
    p = p[p > 1e-16]
    return float(-np.sum(p * np.log(p)))
