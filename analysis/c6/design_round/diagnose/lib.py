import os
"""Leak harness: first-quantized N-neutrino product space as an (n,)*N tensor.
Pair factors exp(-i tau h_ij) applied by tensor contraction; exact evolution by
Taylor series.  Uses qnu (read-only) for h1, H_nunu."""
import sys, math, itertools
import numpy as np, scipy.sparse as sp, scipy.linalg as sl
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..'))
from qnu import grid, hamiltonians as HM, weights as W

def perm_sign(p):
    s = 1; p = list(p)
    for a in range(len(p)):
        for b in range(a+1, len(p)):
            if p[a] > p[b]: s = -s
    return s

class Model:
    def __init__(self, modes, params, N, dE_tol=None, kin=True, Zsel=None):
        self.modes, self.P, self.N = modes, params, N
        self.M = len(modes); self.n = n = 3*self.M
        self.h1 = HM.h_kin_1(modes, params).toarray() if kin else np.zeros((n, n), complex)
        self.H2s = HM.H_nunu(modes, params, dE_tol=dE_tol, blocks=Zsel).tocsr()
        H2 = self.H2s.toarray()
        self.H2 = H2
        self.E2, self.V2 = np.linalg.eigh(H2)
        self.e1, self.v1 = np.linalg.eigh(self.h1)
        self.pairs = [(i, j) for i in range(N) for j in range(i+1, N)]
        self.perms = list(itertools.permutations(range(N)))
        self.sgn = [perm_sign(p) for p in self.perms]
        self._c2, self._c1 = {}, {}
    def U2(self, tau):
        k = round(tau, 14)
        if k not in self._c2:
            self._c2[k] = (self.V2 * np.exp(-1j*tau*self.E2)) @ self.V2.conj().T
            if len(self._c2) > 40: self._c2.pop(next(iter(self._c2)))
        return self._c2[k]
    def U1(self, tau):
        k = round(tau, 14)
        if k not in self._c1:
            self._c1[k] = (self.v1 * np.exp(-1j*tau*self.e1)) @ self.v1.conj().T
        return self._c1[k]
    # ---- tensor ops (v has shape (n,)*N or (n,)*N + (k,)) ----
    def app2(self, A, v, i, j):
        N, n = self.N, self.n
        extra = v.ndim - N
        v = np.moveaxis(v, (i, j), (0, 1))
        sh = v.shape
        w = (A @ v.reshape(n*n, -1)).reshape(sh)
        return np.moveaxis(w, (0, 1), (i, j))
    def app1(self, A, v, i):
        v = np.moveaxis(v, i, 0); sh = v.shape
        w = (A @ v.reshape(self.n, -1)).reshape(sh)
        return np.moveaxis(w, 0, i)
    def appK(self, tau, v):
        U = self.U1(tau)
        for i in range(self.N): v = self.app1(U, v, i)
        return v
    def H(self, v):
        out = np.zeros_like(v)
        for i in range(self.N): out += self.app1(self.h1, v, i)
        for (i, j) in self.pairs: out += self.app2(self.H2s, v, i, j)
        return out
    def hpair(self, v, i, j, H2=None):
        return self.app2(self.H2s if H2 is None else H2, v, i, j)
    def permute(self, v, p):
        # (sigma v)(s_1..s_N) : particle a moves to slot p[a]
        ax = list(np.argsort(p)) + list(range(self.N, v.ndim))
        return np.transpose(v, ax)
    def antisym(self, v):
        out = np.zeros_like(v)
        for p, s in zip(self.perms, self.sgn):
            out += s * self.permute(v, p)
        return out / len(self.perms)
    def exact(self, v, t, tol=1e-13):
        # Taylor with substeps; ||H|| bound
        nrm = np.abs(self.h1).sum(1).max()*self.N + abs(self.E2).max()*len(self.pairs)
        ns = max(1, int(math.ceil(abs(t)*nrm/0.5)))
        dt = t/ns
        for _ in range(ns):
            term = v.copy(); acc = v.copy()
            for k in range(1, 60):
                term = self.H(term)*(-1j*dt/k)
                acc += term
                if np.linalg.norm(term) < tol*1e-2: break
            v = acc
        return v
    # ---- schemes: list of ('K', w) or ('P', (i,j), w) applied left-to-right in time ----
    def run(self, seq, dt, v, sigma=None):
        for item in seq:
            if item[0] == 'K':
                v = self.appK(item[1]*dt, v)
            else:
                (i, j), w = item[1], item[2]
                if sigma is not None: i, j = sigma[i], sigma[j]
                v = self.app2(self.U2(w*dt), v, i, j)
        return v

def seq_first(pairs, kin=True, order=None):
    ps = pairs if order is None else [pairs[k] for k in order]
    return ([('K', 1.0)] if kin else []) + [('P', p, 1.0) for p in ps]

def seq_strang(pairs, kin=True, order=None):
    ps = pairs if order is None else [pairs[k] for k in order]
    s = ([('K', 0.5)] if kin else [])
    s += [('P', p, 0.5) for p in ps[:-1]] + [('P', ps[-1], 1.0)] + [('P', p, 0.5) for p in ps[:-1][::-1]]
    s += ([('K', 0.5)] if kin else [])
    return s

def scale(seq, c):
    return [(it[0], it[1]*c) if it[0] == 'K' else (it[0], it[1], it[2]*c) for it in seq]

def seq_suzuki4(pairs, kin=True):
    s = 1/(4 - 4**(1/3)); S = seq_strang(pairs, kin)
    return scale(S, s)*2 + scale(S, 1-4*s) + scale(S, s)*2

def relabel(seq, sig):
    return [it if it[0] == 'K' else ('P', (sig[it[1][0]], sig[it[1][1]]), it[2]) for it in seq]

def rand_antisym(m, rng, Zsector=None):
    v = rng.normal(size=(m.n,)*m.N) + 1j*rng.normal(size=(m.n,)*m.N)
    v = m.antisym(v); return v/np.linalg.norm(v)

def slater(m, orbs, coeffs=None):
    """antisymmetrized product of single-particle vectors (each length n)."""
    vs = []
    for o in orbs:
        if np.ndim(o) == 0:
            e = np.zeros(m.n, complex); e[o] = 1; vs.append(e)
        else: vs.append(np.asarray(o, complex))
    v = vs[0]
    for e in vs[1:]: v = np.multiply.outer(v, e)
    v = m.antisym(v); return v/np.linalg.norm(v)

def leak(m, v):
    return np.linalg.norm(v - m.antisym(v))

# characters of S3, S4 via cycle type
def cycle_type(p):
    seen = set(); ct = []
    for a in range(len(p)):
        if a in seen: continue
        L = 0; b = a
        while b not in seen: seen.add(b); b = p[b]; L += 1
        ct.append(L)
    return tuple(sorted(ct, reverse=True))

CHAR = {3: {'[3]': {(1,1,1):1,(2,1):1,(3,):1}, '[2,1]': {(1,1,1):2,(2,1):0,(3,):-1},
            '[1,1,1]': {(1,1,1):1,(2,1):-1,(3,):1}},
        4: {'[4]': {(1,1,1,1):1,(2,1,1):1,(2,2):1,(3,1):1,(4,):1},
            '[3,1]': {(1,1,1,1):3,(2,1,1):1,(2,2):-1,(3,1):0,(4,):-1},
            '[2,2]': {(1,1,1,1):2,(2,1,1):0,(2,2):2,(3,1):-1,(4,):0},
            '[2,1,1]': {(1,1,1,1):3,(2,1,1):-1,(2,2):-1,(3,1):0,(4,):1},
            '[1,1,1,1]': {(1,1,1,1):1,(2,1,1):-1,(2,2):1,(3,1):1,(4,):-1}}}

def irrep_weights(m, v):
    out = {}
    for lab, ch in CHAR[m.N].items():
        d = ch[(1,)*m.N]
        w = np.zeros_like(v)
        for p in m.perms: w += ch[cycle_type(p)] * m.permute(v, p)
        w *= d/len(m.perms)
        out[lab] = np.linalg.norm(w)**2
    return out

def antisym_basis(m, max_cols=None, rng=None):
    combs = list(itertools.combinations(range(m.n), m.N))
    if max_cols is not None and len(combs) > max_cols:
        idx = rng.choice(len(combs), max_cols, replace=False); combs = [combs[i] for i in sorted(idx)]
    Q = np.zeros((m.n,)*m.N + (len(combs),), complex)
    for c, oc in enumerate(combs):
        for p, s in zip(m.perms, m.sgn):
            Q[tuple(oc[p[a]] for a in range(m.N)) + (c,)] = s/math.sqrt(len(m.perms))
    return Q

def op_norms(m, UQ, UexQ):
    """UQ, UexQ: (n,)*N+(k,) blocks. returns (||(1-PA)U Q||, ||PA(U-Uex)Q||, ||(U-Uex)Q||)"""
    k = UQ.shape[-1]; D = m.n**m.N
    A = m.antisym(UQ)
    L = (UQ - A).reshape(D, k); E = (A - UexQ).reshape(D, k); T = (UQ - UexQ).reshape(D, k)
    f = lambda X: np.sqrt(max(np.linalg.eigvalsh(X.conj().T @ X).max(), 0))
    return f(L), f(E), f(T)
