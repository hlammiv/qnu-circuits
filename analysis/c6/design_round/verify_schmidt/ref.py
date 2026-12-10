import os
"""Independent referee check of the twirl / Schmidt-group leak-free Trotter scheme."""
import sys, itertools, math, time
import numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..'))
from qnu import grid, hamiltonians as HM
from qnu.grid import kinetic_energy

def phi(z): return math.atan2(z[1], z[0])

def classes(modes, dE):
    """own: list of lists of ordered pair index p*M+q, grouped by Z (and gap-clustered energy if dE not None)."""
    M = len(modes); byZ = {}
    for p in range(M):
        for q in range(M):
            Z = (modes[p][0]+modes[q][0], modes[p][1]+modes[q][1])
            byZ.setdefault(Z, []).append(p*M+q)
    out = []
    for Z, prs in byZ.items():
        if dE is None: out.append((Z, 0, prs)); continue
        E = {i: kinetic_energy(modes[i//M]) + kinetic_energy(modes[i%M]) for i in prs}
        srt = sorted(prs, key=lambda i: (E[i], i))
        cl = [[srt[0]]]; rep = E[srt[0]]; ci = 0
        for i in srt[1:]:
            g = E[i]-rep
            if g <= 1e-9: cl[-1].append(i); continue
            if g >= dE: cl.append([i])
            else: cl[-1].append(i)
            rep = E[i]
        for c_i, c in enumerate(cl): out.append((Z, c_i, c))
    return out

def Fvec(modes):
    M = len(modes); u = np.array([np.exp(1j*phi(z)) for z in modes])
    one = np.ones(M)
    F = (np.kron(u, one) - np.kron(one, u))/np.sqrt(2)   # conj f(p,q)
    return F, u, one

def Gmom(modes, dE=None):
    M = len(modes); F, _, _ = Fvec(modes); G = np.zeros((M*M, M*M), complex)
    cls = classes(modes, dE); nonnull = []
    for Z, ci, c in cls:
        v = np.zeros(M*M, complex); v[c] = F[c]
        if np.linalg.norm(v) > 1e-9:
            G += np.outer(v, v.conj()); nonnull.append((Z, ci, c))
    return G, nonnull
