import os
"""Check A (N=2): helicity-spinor contact form vs qnu H_nunu on the truncated grids.

Claim: on a periodic L x L lattice (momentum conservation mod L), with
chi(p) = (e^{-i phi_p}, 1)/sqrt2 (positive helicity for p in the xy plane) and
the spin singlet s = (|01>-|10>)/sqrt2,

  H_nunu[z3 a3, z4 a4; z1 a1, z2 a2]
     = 8 mu * delta_{z1+z2 = z3+z4 (mod L)} <chi3 chi4|s><s|chi1 chi2> * Pi_sym[a3a4;a1a2]

i.e. H_nunu = (V^dag)^{x2} [8 mu V sum_x n_x (x) n_x (x) P_S (x) Pi_sym] V^{x2},
V|p> = |p>|chi(p)>.  The compression to the grid equals qnu's H_nunu iff no
umklapp pair (Z != Z' but Z = Z' mod L) exists inside the grid.
"""
import sys, math, itertools
import numpy as np
import scipy.sparse as sp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..'))
from qnu import grid, hamiltonians as HM

NF = 3
S = np.array([0, 1, -1]) / math.sqrt(2)  # placeholder


def chi(z):
    phi = math.atan2(z[1], z[0])
    return np.array([np.exp(-1j * phi), 1.0]) / math.sqrt(2)


def w(z1, z2):
    """<s|chi1 chi2> with s = (|01> - |10>)/sqrt2."""
    c1, c2 = chi(z1), chi(z2)
    return (c1[0] * c2[1] - c1[1] * c2[0]) / math.sqrt(2)


def contact_compressed(modes, L, mu):
    M = len(modes); n = NF * M
    groups = {}
    for m1, z1 in enumerate(modes):
        for m2, z2 in enumerate(modes):
            key = ((z1[0] + z2[0]) % L, (z1[1] + z2[1]) % L) if L else (z1[0] + z2[0], z1[1] + z2[1])
            groups.setdefault(key, []).append((m1, m2, w(z1, z2)))
    rows, cols, vals = [], [], []
    flav = HM._FLAVOR_TERMS
    for key, lst in groups.items():
        m1 = np.array([t[0] for t in lst]); m2 = np.array([t[1] for t in lst])
        wv = np.array([t[2] for t in lst])
        Gm = 8 * mu * np.outer(wv.conj(), wv)
        for a1p, a2p, a1, a2, Fv in flav:
            r = (a1p * M + m1) * n + (a2p * M + m2)
            c = (a1 * M + m1) * n + (a2 * M + m2)
            rows.append(np.repeat(r, len(c))); cols.append(np.tile(c, len(r)))
            vals.append(Fv * Gm.ravel())
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n * n, n * n))
    H.eliminate_zeros()
    return H


def out_of_grid_fraction(modes, L):
    """For each grid pair (z1,z2) (helicity locked), the fraction of ||C|z1 chi1, z2 chi2>||^2
    that stays inside (grid x grid, helicity locked), with C the contact term on the full
    L x L lattice (all p3 in Z_L^2, both spins).  Total norm^2 = (8mu)^2 L^2 |w|^2."""
    mset = set(map(tuple, modes))
    V = L * L
    fr = []
    half = (L - 1) // 2
    for z1 in modes:
        for z2 in modes:
            ww = abs(w(z1, z2)) ** 2
            if ww < 1e-14:
                continue
            Z = (z1[0] + z2[0], z1[1] + z2[1])
            inside = 0.0
            for z3 in modes:
                z4 = (Z[0] - z3[0], Z[1] - z3[1])
                # lattice representative of z4 in balanced range
                z4l = tuple(((c + half) % L) - half for c in z4)
                if z4l in mset:
                    inside += abs(w(z3, z4l)) ** 2
            fr.append(inside * ww / (V * ww))  # |<chi3chi4|s>|^2 summed / sum over all (=V)
    return np.array(fr)


if __name__ == "__main__":
    P = HM.Params(mu=0.05)
    for name, md in [("11 (zmax3 flux)", grid.modes(3, flux=True)),
                     ("28 (zmax3 full)", grid.modes(3, flux=False)),
                     ("35 (zmax5 flux)", grid.modes(5, flux=True))]:
        H = HM.H_nunu(md, P)
        for L in [None, 9, 13, 27, 81]:
            C = contact_compressed(md, L, P.mu)
            d = abs(C - H)
            print(f"grid {name:16s} L={str(L):4s}  max|C-H| = {d.max():.3e}   "
                  f"||C-H||_F/||H||_F = {sp.linalg.norm(C-H)/sp.linalg.norm(H):.3e}  nnz(H)={H.nnz} nnz(C)={C.nnz}")
    print()
    for name, md, L in [("11", grid.modes(3, True), 9), ("11", grid.modes(3, True), 27),
                        ("28", grid.modes(3, False), 9), ("28", grid.modes(3, False), 27),
                        ("35", grid.modes(5, True), 27)]:
        fr = out_of_grid_fraction(md, L)
        print(f"grid {name} on {L}x{L} lattice: fraction of ||C psi||^2 staying in grid&helicity: "
              f"mean {fr.mean():.4f}, min {fr.min():.4f}, max {fr.max():.4f}")
