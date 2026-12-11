"""L1h theory check: the leading (dt^3) leak generator of one Strang step of the
pairwise product, for random permutation-symmetric models (random one-body
h1, random swap-symmetric two-body h2) with n single-particle states.

For a pair order w (the order of the N(N-1)/2 pair factors inside the
palindromic Strang step), log S_w(dt) = -i dt (H + dt^2 E3(w) + O(dt^4)).
The leak generator is X(w) = (1 - P_A) E3(w) P_A.  E3 comes from the
symmetric BCH formula, checked against a matrix log.  Model classes:

  generic : h2 any swap-symmetric Hermitian matrix;
  physical: h2 = P_a h2 P_a supported on swap-ANTIsymmetric pair states, as
            qnu.hamiltonians.H_nunu is (checked below on the 11-mode grid).
            Then P_S h_ij = 0 for the fully symmetric projector P_S, so the
            leak never reaches the trivial irrep (to all orders in dt).

Reported: the S_N irreps the leak reaches (N = 3, 4), the relabeling law
X(s.w) = sgn(s) s X(w), and r(G) = |sum_{w in G} X(w)| / (|G| |X(base)|) for
candidate sets G of pair orders (relabelings, layer rotations), N = 3, 4, 5;
for N = 4 also the spread of |X| over all 720 pair orders.

  python3 analysis/l1h/generic_leak.py > analysis/l1h/generic_leak.out
"""
import itertools
import json
import os
import sys

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from qnu import pairwise as PW, hamiltonians as HM, grid  # noqa: E402

rng = np.random.default_rng(7)


def herm(k):
    a = rng.normal(size=(k, k)) + 1j * rng.normal(size=(k, k))
    return (a + a.conj().T) / 2


def swap(n):
    S = np.zeros((n * n, n * n))
    i = np.arange(n * n).reshape(n, n)
    S[i.ravel(), i.T.ravel()] = 1
    return S


class Model:
    def __init__(self, n, N, cls):
        self.n, self.N = n, N
        self.h1 = herm(n)
        X, S = herm(n * n), swap(n)
        h2 = (X + S @ X @ S) / 2
        if cls == "physical":
            Pa = (np.eye(n * n) - S) / 2
            h2 = Pa @ h2 @ Pa
        self.h2 = h2
        self.pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
        self.perms = list(itertools.permutations(range(N)))

    # tensor ops on V of shape (n,)*N + (k,)
    def app(self, A, V, sites):
        k = len(sites)
        V = np.moveaxis(V, sites, list(range(k)))
        sh = V.shape
        W = (A @ V.reshape(self.n ** k, -1)).reshape(sh)
        return np.moveaxis(W, list(range(k)), sites)

    def K(self, V):
        return sum(self.app(self.h1, V, [i]) for i in range(self.N))

    def term(self, t):
        if t == "K":
            return self.K
        return lambda V: self.app(self.h2, V, list(t))

    def permute(self, V, p):
        return np.transpose(V, list(np.argsort(p)) + list(range(self.N, V.ndim)))

    def antisym(self, V):
        return sum(PW.perm_sign(p) * self.permute(V, p) for p in self.perms) / len(self.perms)

    def basisA(self, k=None):
        """Orthonormal basis of A (k random antisymmetric vectors if A is large)."""
        dimA = 1
        for a in range(self.N):
            dimA = dimA * (self.n - a) // (a + 1)
        k = dimA if k is None else min(k, dimA)
        V = rng.normal(size=(self.n,) * self.N + (k,)) + 0j
        V = self.antisym(V).reshape(self.n ** self.N, k)
        Q, _ = np.linalg.qr(V)
        return Q.reshape((self.n,) * self.N + (k,))

    def E3(self, op, V):
        """E3(op) V via log(e^{X/2} e^Y e^{X/2}) = X + Y - [X,[X,Y]]/24 + [Y,[Y,X]]/12 (nested)."""
        T = [self.term("K")] + [self.term(p) for p in op]
        out = 0
        for i in range(len(T) - 1):
            def S(W, i=i):
                return sum(t(W) for t in T[i + 1:])
            A = T[i]
            # [A,[A,S]] = AAS - 2ASA + SAA ; [S,[S,A]] = SSA - 2SAS + ASS
            AAS = A(A(S(V)))
            ASA = A(S(A(V)))
            SAA = S(A(A(V)))
            SSA = S(S(A(V)))
            SAS = S(A(S(V)))
            ASS = A(S(S(V)))
            out = out + (AAS - 2 * ASA + SAA) / 24 - (SSA - 2 * SAS + ASS) / 12
        return out

    def leak(self, op, Q):
        W = self.E3(op, Q)
        return W - self.antisym(W)

    def dense_check(self, op):
        """|E3 - E3 from matrix logs| / |E3| on the full space (small n**N only)."""
        dim = self.n ** self.N
        I = np.eye(dim).reshape((self.n,) * self.N + (dim,)) + 0j

        def mat(f):
            return f(I).reshape(dim, dim)
        Ts = [mat(self.term("K"))] + [mat(self.term(p)) for p in op]
        H = sum(Ts)

        def U(dt):
            def ex(A, tau):
                w, v = np.linalg.eigh(A)
                return (v * np.exp(-1j * tau * w)) @ v.conj().T
            seq = [(0, .5)] + [(k, .5) for k in range(1, len(Ts) - 1)] + [(len(Ts) - 1, 1.)] + \
                  [(k, .5) for k in range(len(Ts) - 2, 0, -1)] + [(0, .5)]
            out = np.eye(dim)
            for k, f in seq:
                out = ex(Ts[k], f * dt) @ out
            return out

        def heff(d):
            w, v = np.linalg.eig(U(d))
            return (1j * (v * np.log(w)) @ np.linalg.inv(v) / d - H) / d ** 2
        num = (4 * heff(0.01) - heff(0.02)) / 3
        e3 = mat(lambda V: self.E3(op, V))
        return float(np.linalg.norm(e3 - num) / np.linalg.norm(e3))


def cycle_type(p):
    seen, ct = set(), []
    for s in range(len(p)):
        if s in seen:
            continue
        L, x = 0, s
        while x not in seen:
            seen.add(x)
            x = p[x]
            L += 1
        ct.append(L)
    return tuple(sorted(ct, reverse=True))


CHI = {3: {"triv": {(1, 1, 1): 1, (2, 1): 1, (3,): 1},
           "(21)": {(1, 1, 1): 2, (2, 1): 0, (3,): -1}},
       4: {"triv": {(1, 1, 1, 1): 1, (2, 1, 1): 1, (2, 2): 1, (3, 1): 1, (4,): 1},
           "(31)": {(1, 1, 1, 1): 3, (2, 1, 1): 1, (2, 2): -1, (3, 1): 0, (4,): -1},
           "(211)": {(1, 1, 1, 1): 3, (2, 1, 1): -1, (2, 2): -1, (3, 1): 0, (4,): 1},
           "(22)": {(1, 1, 1, 1): 2, (2, 1, 1): 0, (2, 2): 2, (3, 1): -1, (4,): 0}}}


def irreps(m, X):
    if m.N not in CHI:
        return {}
    nx = np.linalg.norm(X)
    out = {}
    for lab, ch in CHI[m.N].items():
        d = ch[(1,) * m.N]
        Y = sum(ch[cycle_type(p)] * m.permute(X, p) for p in m.perms) * d / len(m.perms)
        out[lab] = float(np.linalg.norm(Y) / nx)
    return out


def relabeled(pairs, s):
    return [tuple(sorted((s[i], s[j]))) for (i, j) in pairs]


V4 = [(0, 1, 2, 3), (1, 0, 3, 2), (2, 3, 0, 1), (3, 2, 1, 0)]
D4 = [(0, 1, 2, 3), (1, 2, 3, 0), (2, 3, 0, 1), (3, 0, 1, 2),
      (0, 3, 2, 1), (1, 0, 3, 2), (2, 1, 0, 3), (3, 2, 1, 0)]


def candidate_sets(N, pairs):
    rel = {}
    if N == 3:
        rel = {"C3": [(0, 1, 2), (1, 2, 0), (2, 0, 1)], "S3": list(itertools.permutations(range(3))),
               "{e,(01)}": [(0, 1, 2), (1, 0, 2)]}
    if N == 4:
        rel = {"V4": V4, "C4": D4[:4], "C3 (fix 3)": [(0, 1, 2, 3), (1, 2, 0, 3), (2, 0, 1, 3)],
               "S3 (fix 3)": [p + (3,) for p in itertools.permutations(range(3))], "D4": D4}
    if N >= 4:
        rel[f"A{N}"] = PW.alternating_group(N)
    sets = {k: [relabeled(pairs, s) for s in G] for k, G in rel.items()}
    lay = PW.pair_order_cycle(N, "layers-cyclic")
    sets["layers rotation"] = lay
    sets["layers fixed (1 order)"] = lay[:1]
    return sets


def analyse(N, n, cls, kA=None, all_orders=False):
    m = Model(n, N, cls)
    Q = m.basisA(kA)
    Xb = m.leak(m.pairs, Q)
    nb = np.linalg.norm(Xb)
    out = dict(n=n, N=N, cls=cls, dimA_used=Q.shape[-1], X_norm=float(nb))
    if n ** N <= 700:
        out["bch_check"] = m.dense_check(m.pairs)
    out["irreps_base"] = irreps(m, Xb)
    s = m.perms[-1]
    law = np.linalg.norm(m.leak(relabeled(m.pairs, s), Q) - PW.perm_sign(s) * m.permute(Xb, s)) / nb
    out["law_dev"] = float(law)
    print(f"\n== N={N}, n={n}, {cls}: |X(base)| {nb:.3f}; BCH check {out.get('bch_check', float('nan')):.1e};"
          f" law dev {law:.1e}")
    if out["irreps_base"]:
        print("   irreps of X(base): " + ", ".join(f"{k} {v:.3f}" for k, v in out["irreps_base"].items()))
    out["sets"] = {}
    for name, G in candidate_sets(N, m.pairs).items():
        Xs = [m.leak(o, Q) for o in G]
        S = sum(Xs)
        r = float(np.linalg.norm(S) / (len(G) * nb))
        ir = irreps(m, Xs[0])
        out["sets"][name] = dict(size=len(G), r=r, X0_rel=float(np.linalg.norm(Xs[0]) / nb),
                                 irreps_avg={k: v * np.linalg.norm(S) / (len(G) * nb) for k, v in irreps(m, S).items()}
                                 if np.linalg.norm(S) > 1e-12 * nb else {},
                                 irreps_first=ir)
        print(f"   {name:24s} |G|={len(G):3d}: r = {r:.3f}   |X(first)|/|X(base)| = {np.linalg.norm(Xs[0])/nb:.3f}"
              + ("   irreps of X(first): " + ", ".join(f"{k} {v:.2f}" for k, v in ir.items()) if ir else ""))
    if all_orders:
        norms = np.array([np.linalg.norm(m.leak([m.pairs[k] for k in o], Q))
                          for o in itertools.permutations(range(len(m.pairs)))]) / nb
        out["all_orders_X_rel"] = dict(min=float(norms.min()), max=float(norms.max()),
                                       median=float(np.median(norms)))
        print(f"   all {len(norms)} pair orders: |X|/|X(base)| min {norms.min():.3f} median "
              f"{np.median(norms):.3f} max {norms.max():.3f}")
    return out


if __name__ == "__main__":
    res = {}
    # the physical pair term annihilates swap-symmetric pair states
    mm = grid.modes(3, True)
    S = swap(3 * len(mm))
    Ps = (np.eye(S.shape[0]) + S) / 2
    chk = {str(dE): float(np.linalg.norm(HM.H_nunu(mm, HM.Params(mu=0.3, dm21=0.3, dm31=1.0),
                                                   dE_tol=dE).toarray() @ Ps)) for dE in (None, 0.0, 0.3, 1.0)}
    print("11 modes: |H_nunu P_sym| for dE_tol = None, 0, 0.3, 1:", chk)
    res["H_nunu_Psym"] = chk
    for cls in ("generic", "physical"):
        for N, n in ((3, 5), (4, 5)):
            res[f"{cls}_N{N}"] = analyse(N, n, cls, all_orders=(N == 4 and cls == "physical"))
    res["physical_N5"] = analyse(5, 6, "physical", kA=6)
    json.dump(res, open(os.path.join(HERE, "generic_leak.json"), "w"), indent=1)
