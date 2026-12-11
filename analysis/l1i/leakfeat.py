"""L1i: the dt^3 leak generator of a pairwise Strang step as an affine function
of the pair order (shared by theory.py and search.py).

For the palindromic Strang step with pair order w (kinetic halves outside),
symmetric BCH gives log S_w = -i dt (H + dt^2 E3(w) + O(dt^4)) with

  E3(w) = const + sum_{a <_w b, a ~ b} D(a, b)
                - (1/12) sum_{a, {b, c}: a before b and c} T(a; b, c),
  D(a, b)    = [P_a,[P_a,P_b]]/24 - [P_b,[P_b,P_a]]/12,
  T(a; b, c) = [P_b,[P_c,P_a]] + [P_c,[P_b,P_a]],

(a ~ b: the pairs share a register; the kinetic term enters only the
order-independent, permutation-symmetric const, which does not leak).  So

  X(w) = (1 - P_A) E3(w) P_A = sum_f L_f (phi_f(w) - phibar_f)

with order features phi_f(w) in {0, 1}:
  pair    features f = (a, b), a < b, a ~ b:   [a before b],     L_f = leak((AAB - BBA)/8),
  triple  features f = (a; b, c), b < c:      [a before b and c], L_f = leak(-T/12),
and phibar = 1/2 (pair), 1/3 (triple) = the uniform average over all pair
orders, where X averages to zero (the average is S_N-relabeling invariant up
to sign, so it lies in A; X lies in 1 - P_A).  Checked against the direct E3
of analysis/l1h/generic_leak.py.

The residual of a cycle w_1..w_K is |sum_k X(w_k)|^2 = d^T G d,
d = sum_k (phi(w_k) - phibar), G = Re(L^H L).  G is model dependent; its
null space (the order data the leak cannot see) is generic.
"""
import itertools
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "l1h"))
from qnu import pairwise as PW  # noqa: E402


def pairs_of(N):
    return [(i, j) for i in range(N) for j in range(i + 1, N)]


def overlap(p, q):
    return p != q and len(set(p) & set(q)) == 1


class Features:
    """Combinatorial order features for N registers (pair index = lexicographic)."""

    def __init__(self, N):
        self.N = N
        self.pairs = P = pairs_of(N)
        self.pidx = {p: k for k, p in enumerate(P)}
        m = len(P)
        self.pf = [(a, b) for a in range(m) for b in range(a + 1, m) if overlap(P[a], P[b])]
        tf = []
        for a in range(m):
            for b in range(m):
                for c in range(b + 1, m):
                    if a in (b, c):
                        continue
                    A, B, C = P[a], P[b], P[c]
                    u_ac = set(A) | set(C)
                    u_ab = set(A) | set(B)
                    nz = (overlap(C, A) and len(set(B) & u_ac) > 0) or \
                         (overlap(B, A) and len(set(C) & u_ab) > 0)
                    if nz:
                        tf.append((a, b, c))
        self.tf = tf
        self.pa = np.array([f[0] for f in self.pf]); self.pb = np.array([f[1] for f in self.pf])
        self.ta = np.array([f[0] for f in tf]); self.tb = np.array([f[1] for f in tf])
        self.tc = np.array([f[2] for f in tf])
        self.F = len(self.pf) + len(tf)
        self.phibar = np.r_[np.full(len(self.pf), 0.5), np.full(len(tf), 1 / 3)]

    def order_index(self, order):
        """order: list of pairs (any orientation) -> list of pair indices."""
        return [self.pidx[tuple(sorted(p))] for p in order]

    def phi_pos(self, pos):
        """pos[..., m]: position of each pair in the order (batched)."""
        pos = np.asarray(pos)
        p = (pos[..., self.pa] < pos[..., self.pb]).astype(float)
        t = ((pos[..., self.ta] < pos[..., self.tb]) & (pos[..., self.ta] < pos[..., self.tc])).astype(float)
        return np.concatenate([p, t], axis=-1)

    def phi(self, order):
        idx = self.order_index(order)
        pos = np.empty(len(idx), int)
        pos[idx] = np.arange(len(idx))
        return self.phi_pos(pos)

    def relabel_index(self, s):
        """pair-index permutation induced by the register relabeling s."""
        return np.array([self.pidx[tuple(sorted((s[i], s[j])))] for (i, j) in self.pairs])


def leak_columns(m, fe, Q):
    """L_f (flattened) for model m (generic_leak.Model) on the A-basis Q."""
    P = [m.term(p) for p in fe.pairs]
    cols = []

    def leak(W):
        return (W - m.antisym(W)).ravel()
    for a, b in fe.pf:
        A, B = P[a], P[b]
        W = (A(A(B(Q))) - 2 * A(B(A(Q))) + B(A(A(Q))) - (B(B(A(Q))) - 2 * B(A(B(Q))) + A(B(B(Q))))) / 8
        cols.append(leak(W))
    for a, b, c in fe.tf:
        A, B, C = P[a], P[b], P[c]

        def nest(X, Y, Z):          # [X,[Y,Z]] Q
            return X(Y(Z(Q))) - X(Z(Y(Q))) - Y(Z(X(Q))) + Z(Y(X(Q)))
        cols.append(leak(-(nest(B, C, A) + nest(C, B, A)) / 12))
    return np.array(cols).T


def gram(L):
    return np.real(L.conj().T @ L)


def whiten(G, rtol=1e-10):
    """psi = W^T (phi - phibar) with |sum psi|^2 = residual^2; returns W, rank."""
    e, V = np.linalg.eigh(G)
    keep = e > rtol * e.max()
    return V[:, keep] * np.sqrt(e[keep]), int(keep.sum())


S5_CLASSES = [(1, 1, 1, 1, 1), (2, 1, 1, 1), (2, 2, 1), (3, 1, 1), (3, 2), (4, 1), (5,)]
S5_CHI = {"(5)": [1, 1, 1, 1, 1, 1, 1], "(41)": [4, 2, 0, 1, -1, 0, -1],
          "(32)": [5, 1, 1, -1, 1, -1, 0], "(311)": [6, 0, -2, 0, 0, 0, 1],
          "(221)": [5, -1, 1, -1, -1, 1, 0], "(2111)": [4, -2, 0, 1, 1, 0, -1],
          "(11111)": [1, -1, 1, 1, -1, -1, 1]}


def cycle_type(p):
    seen, ct = set(), []
    for s in range(len(p)):
        if s in seen:
            continue
        L, x = 0, s
        while x not in seen:
            seen.add(x); x = p[x]; L += 1
        ct.append(L)
    return tuple(sorted(ct, reverse=True))


def irrep_norms_S5(m, X):
    """|P_lambda X| / |X| for the S5 isotypic projectors (register permutations)."""
    nx = np.linalg.norm(X)
    out = {}
    for lab, ch in S5_CHI.items():
        d = ch[0]
        Y = sum(ch[S5_CLASSES.index(cycle_type(p))] * m.permute(X, p) for p in m.perms) * d / 120
        out[lab] = float(np.linalg.norm(Y) / nx)
    return out


def compose(a, b):                      # (a o b)(i) = a[b[i]]
    return tuple(a[i] for i in b)


def gen_group(gens, N):
    e = tuple(range(N))
    G, frontier = {e}, [e]
    while frontier:
        new = []
        for g in frontier:
            for h in gens:
                x = compose(h, g)
                if x not in G:
                    G.add(x); new.append(x)
        frontier = new
    return sorted(G)
