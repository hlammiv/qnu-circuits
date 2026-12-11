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

Other schedules (analysis/l1h) via ``cycle=`` in :meth:`PairwiseProduct.run`:
:func:`pair_order_cycle` lists them.  The recommended one for N = 4 is
``cycle="layers"``: each step orders the pairs as the N - 1 perfect matchings
("layers") of a 1-factorization of K_N, and the layer order is rotated from
step to step (palindromic cycle of length 2(N - 1); for N = 3 it is the C3
twirl).  At N = 4 the layered step's leading leak lies only in the (2,2)
irrep, which the layer rotation averages to zero, so a 6-step cycle cancels
the dt^3 leak exactly (the A_4 cycle needs 24 steps).

For N = 5 the layer trick fails (A_5 is simple; analysis/l1i).  There
``cycle="a4"`` relabels one special pair order (:data:`N5_A4_BASE`) by the 12
even permutations fixing register 4 (A_4): the A_4 average of the leak
generator keeps only a 6-dimensional part of it (S_5 isotypic content), and
this base order (one of 720 of the 10! orders with that property, chosen for
the smallest within-cycle transient) has that part equal to zero, so a 12-step cycle cancels the dt^3 leak exactly (the
A_5 cycle needs 60; ``"a4-pal"`` is its 24-step palindrome).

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


def one_factorization(N: int) -> list[list[tuple]]:
    """Round-robin (circle-method) 1-factorization of K_N: N - 1 perfect
    matchings for even N (N matchings with one register idle for odd N).
    Pairs inside a matching act on disjoint registers, so they commute."""
    if N < 2:
        raise ValueError("N >= 2")
    m = N if N % 2 == 0 else N + 1           # add a dummy register for odd N
    fixed, ring = m - 1, list(range(m - 1))
    rounds = []
    for r in range(m - 1):
        rot = ring[r:] + ring[:r]
        rnd = [(rot[0], fixed)] + [(rot[k], rot[-k]) for k in range(1, (m - 1) // 2 + 1)]
        rnd = [tuple(sorted(p)) for p in rnd if max(p) < N]
        rounds.append(sorted(rnd))
    return sorted(rounds)


# analysis/l1i: N = 5 base order whose A_4-relabeling average of the dt^3 leak
# generator vanishes, and the order of the 12 relabelings (smallest transient).
N5_A4_BASE = [(0, 2), (0, 3), (2, 4), (1, 4), (1, 2), (0, 1), (0, 4), (2, 3), (3, 4), (1, 3)]
N5_A4_SEQ = [(0, 1, 2, 3, 4), (3, 0, 2, 1, 4), (1, 3, 2, 0, 4), (2, 1, 3, 0, 4),
             (1, 0, 3, 2, 4), (0, 2, 3, 1, 4), (2, 0, 1, 3, 4), (3, 2, 1, 0, 4),
             (0, 3, 1, 2, 4), (3, 1, 0, 2, 4), (1, 2, 0, 3, 4), (2, 3, 0, 1, 4)]


# analysis/l1i: N = 6 base order whose average over the 60 relabelings by
# PSL(2,5) (acting transitively on the 6 registers as on the projective line
# over F_5) cancels the dt^3 leak; generators x -> x + 1 and x -> -1/x.
N6_PSL25_BASE = [(4, 5), (3, 4), (0, 4), (1, 3), (0, 1), (1, 4), (1, 2), (2, 3), (2, 4), (2, 5),
                 (1, 5), (0, 5), (0, 2), (3, 5), (0, 3)]
N6_PSL25_GENS = [(1, 2, 3, 4, 0, 5), (5, 4, 2, 3, 1, 0)]


def generated_group(gens: Sequence[Sequence[int]]) -> list[tuple]:
    """All products of the generator permutations (sorted; identity first)."""
    n = len(gens[0])
    G = {tuple(range(n))}
    frontier = list(G)
    while frontier:
        new = []
        for g in frontier:
            for h in gens:
                x = tuple(h[i] for i in g)
                if x not in G:
                    G.add(x)
                    new.append(x)
        frontier = new
    return sorted(G)


def pair_order_cycle(N: int, cycle="alt") -> list[list[tuple]]:
    """Cycle of per-step pair orders (each a list of register pairs) for the
    relabeling schedules of analysis/l1h.

    cycle:
      "alt"            G + reversed(G) relabelings of the lexicographic pair order,
                       G = A_N (C3 for N = 3): the default twirl (relabel_cycle).
      "layers"         layered order (1-factorization, :func:`one_factorization`),
                       layer order rotated by r = 0..R-1, then reversed (2R steps).
      "layers-cyclic"  the same rotations without the palindrome (R steps).
      "layers-fixed"   the layered order in every step (1 step; no averaging).
      "none"           the lexicographic order in every step (= twirl=False).
      "a4"             N = 5 only: N5_A4_BASE relabeled by the 12 elements of
                       A_4 (even permutations fixing register 4) in the order
                       N5_A4_SEQ (12 steps; cancels the dt^3 leak, analysis/l1i).
      "a4-pal"         the same followed by its reverse (24 steps).
      "psl25"          N = 6 only: N6_PSL25_BASE relabeled by the 60 elements of
                       PSL(2,5) (60 steps; cancels the dt^3 leak, analysis/l1i;
                       too long to help at practical steps, see there).
      list of permutations (tuples of range(N)): relabelings of the
                       lexicographic order, used in the given sequence.
      list of pair orders (lists of N(N-1)/2 pairs): used as given."""
    pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]

    def rel(sig):
        return [(sig[i], sig[j]) for (i, j) in pairs]
    if isinstance(cycle, str):
        if cycle == "alt":
            return [rel(s) for s in relabel_cycle(N)]
        if cycle == "none":
            return [pairs]
        if cycle in ("a4", "a4-pal"):
            if N != 5:
                raise ValueError(f"cycle {cycle!r} is defined for N = 5 only")
            rots = [[(s[i], s[j]) for (i, j) in N5_A4_BASE] for s in N5_A4_SEQ]
            return rots if cycle == "a4" else rots + rots[::-1]
        if cycle == "psl25":
            if N != 6:
                raise ValueError(f"cycle {cycle!r} is defined for N = 6 only")
            return [[(s[i], s[j]) for (i, j) in N6_PSL25_BASE] for s in generated_group(N6_PSL25_GENS)]
        if cycle.startswith("layers"):
            lay = one_factorization(N)
            R = len(lay)
            rots = [[p for L in lay[r:] + lay[:r] for p in L] for r in range(R)]
            if cycle == "layers":
                return rots + rots[::-1]
            if cycle == "layers-cyclic":
                return rots
            if cycle == "layers-fixed":
                return rots[:1]
        raise ValueError(f"unknown cycle {cycle!r}")
    cycle = list(cycle)
    if not cycle:
        raise ValueError("empty cycle")
    if all(len(c) == N and sorted(c) == list(range(N)) and not isinstance(c[0], tuple) for c in cycle):
        return [rel(tuple(s)) for s in cycle]
    out = []
    for c in cycle:
        c = [tuple(p) for p in c]
        if sorted(tuple(sorted(p)) for p in c) != pairs:
            raise ValueError("each pair order must contain every register pair once")
        out.append(c)
    return out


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

    def schedule(self, n_steps: int, order: int, twirl: bool, cycle=None):
        """Per-step factor sequences.  cycle=None: the default (relabel_cycle if
        twirl, else the fixed lexicographic order); otherwise the pair orders of
        :func:`pair_order_cycle` (``twirl`` is then ignored)."""
        if cycle is not None:
            seqs = [step_sequence(o, order, self.kinetic) for o in pair_order_cycle(self.N, cycle)]
            for k in range(n_steps):
                yield seqs[k % len(seqs)]
            return
        base = step_sequence(self.pairs, order, self.kinetic)
        cyc = relabel_cycle(self.N)
        for k in range(n_steps):
            yield relabel(base, cyc[k % len(cyc)]) if twirl else base

    def run(self, psi, t: float, n_steps: int, order: int = 2, twirl: bool = True,
            callback: Callable | None = None, tensor: bool = False, cycle=None):
        """Evolve psi (vector(s) of length n**N, or a tensor if tensor=True) to t.
        callback(k, t_k, v) is called after every step with the tensor.
        cycle: see :meth:`schedule` / :func:`pair_order_cycle` (None = default)."""
        v = psi if tensor else self.to_tensor(psi)
        dt = t / n_steps
        for k, seq in enumerate(self.schedule(n_steps, order, twirl, cycle)):
            v = self.apply_seq(seq, dt, v)
            if callback is not None:
                callback(k + 1, (k + 1) * dt, v)
        return v if tensor else self.to_vector(v)
