import os
"""Shared helpers for the S_N-invariant Schmidt / twirl route (scratch, not part of qnu)."""
import sys, math, itertools
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..'))
import numpy as np
import scipy.sparse as sp
from qnu import grid, hamiltonians as HM, weights as W

NF = 3

def mom_G(modes, dE_tol=None):
    """Momentum-only pair operator G (M^2 x M^2), index p*M+q, G[D',D]=conj f(D') f(D)
    restricted to (Z, class) blocks.  H_nunu = 2 mu G (x) Pi_sym."""
    M = len(modes)
    G = np.zeros((M*M, M*M), complex)
    midx = {tuple(z): i for i, z in enumerate(modes)}
    for m1, m2, u in HM._block_sets(modes, dE_tol, W.EQ_TOL):
        idx = m1*M + m2
        G[np.ix_(idx, idx)] += np.outer(u, u.conj())
    return G

def labels(modes, dE_tol=None):
    """list of (Z, class) labels with nonzero weight and for each ordered pair its label index"""
    M = len(modes); midx = {tuple(z): i for i, z in enumerate(modes)}
    lab = -np.ones(M*M, int); keys = []
    for b, ci, c in HM.selected_classes(modes, dE_tol, W.EQ_TOL):
        fv = b.fvals[c]
        if np.sum(abs(fv)**2) <= 1e-12: continue
        k = len(keys); keys.append((b.Z, ci))
        for i in c:
            p, q = b.pairs[i]; lab[midx[p]*M + midx[q]] = k
    return keys, lab

def realign(G, M):
    """R[(p,p'),(q,q')] = G[(p,q),(p',q')]  (operator-Schmidt matrix)."""
    return G.reshape(M, M, M, M).transpose(0, 2, 1, 3).reshape(M*M, M*M)

def herm_schmidt(G, M, tol=1e-10):
    """G = sum_a c_a B_a (x) B_a with Hermitian orthonormal B_a (Frobenius).  Uses a
    Hermitian orthonormal operator basis E_k so the coefficient matrix is real symmetric."""
    # Hermitian orthonormal basis of M x M matrices
    E = []
    for i in range(M):
        e = np.zeros((M, M)); e[i, i] = 1; E.append(e.astype(complex))
    for i in range(M):
        for j in range(i+1, M):
            e = np.zeros((M, M), complex); e[i, j] = e[j, i] = 1/np.sqrt(2); E.append(e)
            e = np.zeros((M, M), complex); e[i, j] = -1j/np.sqrt(2); e[j, i] = 1j/np.sqrt(2); E.append(e)
    E = np.array(E)                       # (M^2, M, M)
    Ev = E.reshape(M*M, M*M)              # row k = vec(E_k)
    R = realign(G, M)                     # G = sum_{kl} C_kl E_k (x) E_l  <=> R = sum C_kl vec(E_k) vec(E_l)^T
    C = Ev.conj() @ R @ Ev.conj().T       # C_kl = <E_k (x) E_l, G>
    assert np.allclose(C.imag, 0, atol=1e-9), abs(C.imag).max()
    C = C.real; assert np.allclose(C, C.T, atol=1e-9)
    c, O = np.linalg.eigh(C)
    keep = np.abs(c) > tol * max(1, abs(c).max())
    B = np.einsum('ka,kij->aij', O[:, keep], E)
    return c[keep], B

def sp_embed(Mop, nf=NF):
    """momentum single-particle op -> (flavor (x) momentum) op, index a*M+m."""
    return np.kron(np.eye(nf), Mop)
