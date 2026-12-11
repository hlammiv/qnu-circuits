"""Pairwise (leaky) first-quantized product formula with the register-relabeling
twirl (notes L1f; option 3 of the (B) decision C6f).

The N-neutrino state is a tensor of shape (n,)*N (n = 3 M single-particle
states).  One step applies the kinetic term to every register and the pair
term h_ij to every register pair (i, j) as exact two-register unitaries.  For
N >= 3 this product leaks out of the antisymmetric space at the Trotter-error
order (notes, Fermi-statistics section).  Two zero-gate mitigations:

* Strang (order 2), and
* the relabeling twirl: step k uses the pair order relabeled by sigma_k, with
  sigma_k running through the palindromic cycle G + reversed(G), G = A_N
  (even permutations; for N = 3 the cyclic group C3).  Relabeling only
  changes which register pair each gate addresses, so it costs no gates when
  every register pair can be addressed.

Neither makes the step leak-free; the leak is measured, not assumed
(analysis/l1f).

Usage::

    pw = PairwiseProduct(modes, params, N, dE_tol=0.3)
    v = pw.run(psi, t, n_steps, order=2, twirl=True)
    pw.leak(v)
"""
from __future__ import annotations

import itertools
from typing import Callable, Sequence

import numpy as np

from . import hamiltonians as HM

NF = HM.NF


def perm_sign(p: Sequence[int]) -> int:
    s = 1
    p = list(p)
    for a in range(len(p)):
        for b in range(a + 1, len(p)):
            if p[a] > p[b]:
                s = -s
    return s


def alternating_group(N: int) -> list[tuple]:
    """Even permutations of range(N), identity first, sorted."""
    return sorted(p for p in itertools.permutations(range(N)) if perm_sign(p) == 1)


def relabel_cycle(N: int) -> list[tuple]:
    """Palindromic relabeling cycle G + reversed(G), G = A_N (C3 for N = 3)."""
    if N == 3:
        G = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
    else:
        G = alternating_group(N)
    return G + G[::-1]


def step_sequence(pairs: Sequence[tuple], order: int, kinetic: bool = True) -> list:
    """One step as [('K', frac) | ('P', (i, j), frac)], applied left to right."""
    if order == 1:
        return ([("K", 1.0)] if kinetic else []) + [("P", p, 1.0) for p in pairs]
    if order == 2:
        s = [("K", 0.5)] if kinetic else []
        s += [("P", p, 0.5) for p in pairs[:-1]] + [("P", pairs[-1], 1.0)]
        s += [("P", p, 0.5) for p in pairs[:-1][::-1]]
        s += [("K", 0.5)] if kinetic else []
        return s
    raise ValueError("order must be 1 or 2")


def relabel(seq: list, sigma: Sequence[int]) -> list:
    return [it if it[0] == "K" else ("P", (sigma[it[1][0]], sigma[it[1][1]]), it[2]) for it in seq]


class PairwiseProduct:
    """Pairwise product on (n,)*N tensors; h_ij = H_nunu(dE_tol) on registers (i, j).

    dE_tol=None: treatment (A) (bare interaction); dE_tol >= 0: (B), first order."""

    def __init__(self, modes: Sequence, params: HM.Params, N: int, *, dE_tol=None,
                 kinetic: bool = True):
        if N < 2:
            raise ValueError("N >= 2")
        self.modes, self.params, self.N = list(modes), params, N
        self.n = n = NF * len(modes)
        self.kinetic = kinetic
        h1 = HM.h_kin_1(modes, params).toarray() if kinetic else np.zeros((n, n), complex)
        self.h1 = h1
        self.h2 = HM.H_nunu(modes, params, dE_tol=dE_tol).toarray()
        self.e1, self.v1 = np.linalg.eigh(h1)
        self.e2, self.v2 = np.linalg.eigh(self.h2)
        self.pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
        self.perms = list(itertools.permutations(range(N)))
        self.signs = [perm_sign(p) for p in self.perms]
        self._cache: dict = {}

    # -- exact factors ------------------------------------------------------
    def _U(self, which: str, tau: float) -> np.ndarray:
        key = (which, round(tau, 14))
        if key not in self._cache:
            e, v = (self.e1, self.v1) if which == "K" else (self.e2, self.v2)
            self._cache[key] = (v * np.exp(-1j * tau * e)) @ v.conj().T
        return self._cache[key]

    # -- tensor operations (v: (n,)*N or (n,)*N + (k,)) ---------------------
    def _app2(self, A, v, i, j):
        v = np.moveaxis(v, (i, j), (0, 1))
        sh = v.shape
        w = (A @ v.reshape(self.n * self.n, -1)).reshape(sh)
        return np.moveaxis(w, (0, 1), (i, j))

    def _app1(self, A, v, i):
        v = np.moveaxis(v, i, 0)
        sh = v.shape
        w = (A @ v.reshape(self.n, -1)).reshape(sh)
        return np.moveaxis(w, 0, i)

    def to_tensor(self, psi: np.ndarray) -> np.ndarray:
        psi = np.asarray(psi, dtype=complex)
        return psi.reshape((self.n,) * self.N + psi.shape[1:])

    def to_vector(self, v: np.ndarray) -> np.ndarray:
        return v.reshape((self.n ** self.N,) + v.shape[self.N:])

    def apply_H(self, v: np.ndarray) -> np.ndarray:
        out = np.zeros_like(v)
        for i in range(self.N):
            out += self._app1(self.h1, v, i)
        for (i, j) in self.pairs:
            out += self._app2(self.h2, v, i, j)
        return out

    def permute(self, v, p):
        ax = list(np.argsort(p)) + list(range(self.N, v.ndim))
        return np.transpose(v, ax)

    def antisymmetrize(self, v):
        out = np.zeros_like(v)
        for p, s in zip(self.perms, self.signs):
            out += s * self.permute(v, p)
        return out / len(self.perms)

    def leak(self, v) -> np.ndarray:
        """||(1 - P_A) v|| (per column if v has a trailing axis)."""
        d = (v - self.antisymmetrize(v)).reshape(self.n ** self.N, -1)
        return np.linalg.norm(d, axis=0)

    # -- product formula ------------------------------------------------------
    def apply_seq(self, seq, dt, v):
        for it in seq:
            if it[0] == "K":
                U = self._U("K", it[1] * dt)
                for i in range(self.N):
                    v = self._app1(U, v, i)
            else:
                (i, j), w = it[1], it[2]
                v = self._app2(self._U("P", w * dt), v, i, j)
        return v

    def schedule(self, n_steps: int, order: int, twirl: bool):
        base = step_sequence(self.pairs, order, self.kinetic)
        cyc = relabel_cycle(self.N)
        for k in range(n_steps):
            yield relabel(base, cyc[k % len(cyc)]) if twirl else base

    def run(self, psi, t: float, n_steps: int, order: int = 2, twirl: bool = True,
            callback: Callable | None = None, tensor: bool = False):
        """Evolve psi (vector(s) of length n**N, or a tensor if tensor=True) to t.
        callback(k, t_k, v) is called after every step with the tensor."""
        v = psi if tensor else self.to_tensor(psi)
        dt = t / n_steps
        for k, seq in enumerate(self.schedule(n_steps, order, twirl)):
            v = self.apply_seq(seq, dt, v)
            if callback is not None:
                callback(k + 1, (k + 1) * dt, v)
        return v if tensor else self.to_vector(v)
