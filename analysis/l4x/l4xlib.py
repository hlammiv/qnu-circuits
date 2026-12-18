"""L4x helpers: the l4 observables generalized to any flux grid and to several
mode bipartitions at once, Slater initial states (chain, e/mu/tau, random),
an energy-shell (microcanonical) reference state, and multi-angle forward spin
models.  Reuses analysis/l4/l4lib.py (forward-only pair terms, Chebyshev
propagator, spin_H); no change to qnu/.
"""
from __future__ import annotations

import itertools
import math
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis", "l4"))
import l4lib as L4  # noqa: E402
from qnu import grid, nbody as NB  # noqa: E402

NF = NB.NF
GRIDS = {"g11": (3, True), "g20": (4, True)}
CHAIN = L4.CHAIN
DE = L4.DE


def modes_of(g):
    return [tuple(int(x) for x in z) for z in grid.modes(*GRIDS[g])]


# ----------------------------------------------------------------------------
# mode cuts.  'x1' is the l4 cut (z_x = 1 column).  The others are balanced
# (5 | 6 on 11 modes, 10 | 10 on 20 modes) and chosen to split the chain
# modes as evenly as possible.
# ----------------------------------------------------------------------------
def cuts_of(g):
    M = modes_of(g)
    c = {"x1": [z for z in M if z[0] == 1]}
    if g == "g11":
        c["lower"] = [z for z in M if z[1] < 0] + [(3, 0)]
        c["checker"] = [z for z in M if (z[0] + z[1]) % 2 == 0]
        c["mixA"] = [(1, 0), (2, 1), (2, 0), (1, 2), (2, -2)]
        c["mixB"] = [(1, 0), (1, -1), (2, -1), (2, 0), (2, 2)]
    else:
        c["lower"] = [z for z in M if z[1] < 0 or (z[1] == 0 and z[0] % 2 == 1)]
        c["checker"] = [z for z in M if (z[0] + z[1]) % 2 == 0]
    return c


def chain_split(g, N):
    """number of CHAIN[:N] modes on the A side of each cut"""
    return {k: sum(z in v for z in CHAIN[:N]) for k, v in cuts_of(g).items()}


# ----------------------------------------------------------------------------
class Obs:
    """As l4lib.Obs (gamma with precomputed maps, fermionic mode-bipartition
    entropy), for any mode list and several cuts."""

    def __init__(self, S, cuts):
        self.S = S
        self.modes = [tuple(z) for z in S.modes]
        M = self.M = len(self.modes)
        occ = S.occ.astype(np.int64)
        self.diag, self.off = [], []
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
        zi = {z: m for m, z in enumerate(self.modes)}
        self.cuts = {}
        for name, part in cuts.items():
            self.cuts[name] = self._cut(occ, [zi[z] for z in part])

    def _cut(self, occ, part):
        M, S = self.M, self.S
        inA = np.isin(occ % M, part)
        sgn = np.zeros(S.dim, dtype=np.int64)
        for t in range(S.N):
            sgn += np.where(inA[:, t], np.sum(~inA[:, :t], axis=1), 0)
        bsign = np.where(sgn % 2, -1.0, 1.0)
        # occupation key per side (orbitals < 3M <= 63 bits)
        w = (1 << np.arange(NF * M, dtype=np.int64))
        bits = w[occ]
        keyA = np.where(inA, bits, 0).sum(axis=1)
        keyB = np.where(~inA, bits, 0).sum(axis=1)
        _, ra = np.unique(keyA, return_inverse=True)
        _, rb = np.unique(keyB, return_inverse=True)
        nA = inA.sum(axis=1)
        MZ = np.array(self.modes, dtype=np.int64)
        ZA = (MZ[occ % M] * inA[:, :, None]).sum(axis=1)
        lab = nA * 10000 + (ZA[:, 0] + 50) * 100 + (ZA[:, 1] + 50)
        blocks = []
        order = np.argsort(lab, kind="stable")
        labs, starts = np.unique(lab[order], return_index=True)
        ends = list(starts[1:]) + [len(order)]
        for s0, s1 in zip(starts, ends):
            sel = order[s0:s1]
            ar, ai = np.unique(ra[sel], return_inverse=True)
            br, bi = np.unique(rb[sel], return_inverse=True)
            blocks.append((sel, ai, bi, len(ar), len(br)))
        return bsign, blocks

    def gamma(self, c):
        n = NF * self.M
        g = np.zeros((n, n), dtype=complex)
        w = np.abs(c) ** 2
        for i in self.diag:
            np.add.at(g, (i, i), w)
        for src, idx, sg, ii, jj in self.off:
            np.add.at(g, (ii, jj), np.conj(c[idx]) * c[src] * sg)
        return g

    def mode_entropy(self, c, cut="x1"):
        bsign, blocks = self.cuts[cut]
        c = c * bsign
        p_all = []
        for sel, ai, bi, na, nb in blocks:
            if min(na, nb) == 1:
                p_all.append(np.array([np.vdot(c[sel], c[sel]).real]))
                continue
            C = np.zeros((na, nb), dtype=complex)
            C[ai, bi] = c[sel]
            p_all.append(np.linalg.svd(C, compute_uv=False) ** 2)
        p = np.concatenate(p_all)
        p = p[p > 1e-16]
        return float(-np.sum(p * np.log(p)))

    def all_cuts(self, c):
        return {k: self.mode_entropy(c, k) for k in self.cuts}


def one_body(gamma, modes):
    """S, S_K, S_F, S - S_K, flavor populations, <sum|z|>"""
    M = len(modes)
    tr = float(np.real(np.trace(gamma)))
    rho = 0.5 * (gamma + gamma.conj().T) / tr

    def vn(ev):
        ev = ev[ev > 1e-15]
        return float(-np.sum(ev * np.log(ev)))

    S = vn(np.linalg.eigvalsh(rho))
    d = np.real(np.diag(gamma)).reshape(NF, M)
    Nm = d.sum(axis=0)
    SK = vn(Nm / tr)
    blk = rho.reshape(NF, M, NF, M)
    rF = np.einsum("ambm->ab", blk)
    SF = vn(np.linalg.eigvalsh(0.5 * (rF + rF.conj().T)))
    ek = np.array([math.hypot(*z) for z in modes])
    return dict(S=S, S_K=SK, S_F=SF, N_alpha=d.sum(axis=1).tolist(), Ekin=float(Nm @ ek))


# ----------------------------------------------------------------------------
# states
# ----------------------------------------------------------------------------
def slater(S, orbitals):
    """Fock amplitudes det(phi_k(o_l)) of the Slater determinant of the rows of
    ``orbitals`` (N x 3M); same convention as l4lib.initial_state / l2d."""
    occ = S.occ.astype(np.int64)
    A = np.asarray(orbitals)[:, occ]
    v = np.linalg.det(np.transpose(A, (1, 0, 2)))
    return v / np.linalg.norm(v)


def orbitals(modes, zs, flvecs):
    zi = {z: i for i, z in enumerate(modes)}
    M = len(modes)
    phi = np.zeros((len(zs), NF * M), complex)
    for k, (z, f) in enumerate(zip(zs, flvecs)):
        phi[k, np.arange(NF) * M + zi[z]] = f
    return phi


E3 = np.eye(3, dtype=complex)


def chain_flavors(kind, N):
    if kind == "ee":
        return [E3[0]] * N
    if kind == "emu":
        return [E3[k % 2] for k in range(N)]
    if kind == "emt":
        return [E3[k % 3] for k in range(N)]
    if kind == "coh":
        return [np.array([1, 1, 0], complex) / math.sqrt(2)] * N
    raise ValueError(kind)


def random_slater_specs(modes, N, n_states, seed, n_sectors=3):
    """Random Slater determinants (CSY-like): N distinct modes, at least one
    with |z| >= 2, Haar-random flavor vector per orbital.  Returns a list of
    (Z, [(zs, flvecs), ...]) with the states split over n_sectors sectors (the
    sectors of the first n_sectors distinct random mode sets)."""
    rng = np.random.default_rng(seed)
    big = [z for z in modes if math.hypot(*z) >= 2 - 1e-9]
    out = {}
    tries = 0
    while sum(len(v) for v in out.values()) < n_states and tries < 100000:
        tries += 1
        idx = rng.choice(len(modes), size=N, replace=False)
        zs = [modes[i] for i in sorted(idx)]
        if not any(z in big for z in zs):
            continue
        Z = tuple(int(x) for x in np.sum(zs, axis=0))
        if Z not in out and len(out) >= n_sectors:
            continue
        if Z in out and len(out[Z]) >= math.ceil(n_states / n_sectors):
            continue
        if Z in out and tries < 20000 and any(zs == z0 for z0, _ in out[Z]):
            continue                      # prefer distinct mode sets
        fl = []
        for _ in range(N):
            v = rng.normal(size=3) + 1j * rng.normal(size=3)
            fl.append(v / np.linalg.norm(v))
        out.setdefault(Z, []).append((zs, fl))
    return list(out.items())


def fwd_isometry(S, modes, zs):
    """3^N columns: one neutrino per mode of zs, any flavors (forward-reachable
    space of a Slater state on distinct modes zs)."""
    zi = {z: i for i, z in enumerate(modes)}
    M = len(modes)
    ms = [zi[z] for z in zs]
    N = len(ms)
    rows, cols, vals = [], [], []
    for k, fl in enumerate(itertools.product(range(3), repeat=N)):
        orb = [a * M + m for a, m in zip(fl, ms)]
        rows.append(S.index(orb)); cols.append(k); vals.append(L4._sort_sign(orb))
    return sp.csr_matrix((vals, (rows, cols)), shape=(S.dim, 3 ** N), dtype=complex)


# ----------------------------------------------------------------------------
# energy-shell reference: Gaussian-filtered random state
# ----------------------------------------------------------------------------
def spectrum_bounds(H):
    n = H.shape[0]
    if n <= 3000:
        w = np.linalg.eigvalsh(H.toarray())
        return w[0], w[-1]
    hi = spla.eigsh(H, k=1, which="LA", tol=1e-6, return_eigenvectors=False)[0]
    lo = spla.eigsh(H, k=1, which="SA", tol=1e-6, return_eigenvectors=False)[0]
    return lo, hi


def gauss_filter(H, V, E0, sigma, bounds):
    """exp(-(H - E0)^2 / (4 sigma^2)) V (columns): the filtered state has energy
    density ~ exp(-(E - E0)^2 / (2 sigma^2)) times the density of states.
    Chebyshev expansion on the padded spectral interval."""
    lo, hi = bounds
    pad = 0.01 * (hi - lo) + 1e-3
    c, r = 0.5 * (hi + lo), 0.5 * (hi - lo) + pad
    f = lambda x: np.exp(-((r * x + c) - E0) ** 2 / (4 * sigma ** 2))  # noqa: E731
    deg = int(min(20000, max(50, 8 * r / sigma)))
    coef = np.polynomial.chebyshev.chebinterpolate(f, deg)
    Ht = lambda v: (H @ v - c * v) / r  # noqa: E731
    t0, t1 = V, Ht(V)
    out = coef[0] * t0 + coef[1] * t1
    for k in range(2, len(coef)):
        t0, t1 = t1, 2 * Ht(t1) - t0
        out += coef[k] * t1
    return out / np.linalg.norm(out, axis=0), deg


# ----------------------------------------------------------------------------
# multi-angle forward spin models (distinguishable neutrinos, flavor qutrits)
# ----------------------------------------------------------------------------
def spin_H_fast(dirs, energies, mu, prm):
    """l4lib.spin_H, assembled once in COO (faster for N ~ 10)."""
    N = len(dirs)
    Mm = prm.mass_matrix()
    d = 3 ** N
    idx = np.arange(d).reshape((3,) * N)
    digits = np.array(np.unravel_index(np.arange(d), (3,) * N))  # (N, d)
    rows, cols, vals = [], [], []
    diag = np.zeros(d, complex)
    for i, e in enumerate(energies):
        h = Mm / (2 * e) + e * np.eye(3)
        for a in range(3):
            for b in range(3):
                if abs(h[a, b]) < 1e-15:
                    continue
                if a == b:
                    diag += np.where(digits[i] == a, h[a, a], 0)
                    continue
                src = np.flatnonzero(digits[i] == b)
                rows.append(src + (a - b) * 3 ** (N - 1 - i)); cols.append(src)
                vals.append(np.full(len(src), h[a, b]))
    for i in range(N):
        for j in range(i + 1, N):
            g = 2 * mu * (1 - float(np.dot(dirs[i], dirs[j])))
            if abs(g) < 1e-15:
                continue
            diag += g
            ax = list(range(N)); ax[i], ax[j] = ax[j], ax[i]
            rows.append(np.arange(d)); cols.append(idx.transpose(ax).ravel()); vals.append(np.full(d, g))
    rows.append(np.arange(d)); cols.append(np.arange(d)); vals.append(diag)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(d, d)).tocsr()


def make_chebs(H, dts, bounds=None, tol=1e-14):
    """l4lib.Cheb propagators for several step sizes, sharing one spectral-bound
    computation (l4lib.Cheb recomputes it per instance)."""
    from scipy.special import jv
    lo, hi = spectrum_bounds(H) if bounds is None else bounds
    out = {}
    for dt in dts:
        ch = L4.Cheb.__new__(L4.Cheb)
        ch.H = H.tocsr()
        pad = 0.01 * (hi - lo) + 1e-3
        ch.c, ch.r = 0.5 * (hi + lo), 0.5 * (hi - lo) + pad
        ch.dt = dt
        x = ch.r * dt
        K = int(x + 20)
        while abs(jv(K, x)) > tol or K < x:
            K += 5
        k = np.arange(K + 1)
        a = jv(k, x) * (-1j) ** k * 2.0
        a[0] /= 2
        ch.a = a * np.exp(-1j * ch.c * dt)
        ch.nmv = K
        out[dt] = ch
    return out, (lo, hi)
