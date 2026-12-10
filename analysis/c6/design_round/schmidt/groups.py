"""Build S_N-invariant 'pair-commuting' groups for h' = 2 mu G (x) 1_flavor.
A group is (R, phi): R an M x M unitary (columns = single-particle basis), phi a real symmetric
M x M matrix; the group operator is O = sum_{i<j} (R(x)R) diag(phi) (R(x)R)^dag acting on particles i,j
(momentum only, identity on flavor).  All pair pieces of a group commute, so exp(-i t O) is exact."""
from common import *

def groups_schmidt(G, M, pref):
    c, B = herm_schmidt(G, M)
    out = []
    for ca, Ba in zip(c, B):
        beta, R = np.linalg.eigh(Ba)
        out.append((R, pref * ca * np.outer(beta, beta)))
    return out

def recon(groups, M):
    H = np.zeros((M*M, M*M), complex)
    for R, phi in groups:
        RR = np.kron(R, R)
        H += RR @ np.diag(phi.ravel()) @ RR.conj().T
    return H

def complete_basis(e1, e2):
    M = len(e1)
    X = np.column_stack([e1, e2, np.eye(M)])
    Q, _ = np.linalg.qr(X)
    Q[:, 0] = e1; Q[:, 1] = e2      # exact first columns (qr may flip phases)
    Q2, _ = np.linalg.qr(Q)
    Q2[:, :2] = np.column_stack([e1, e2])
    return Q2

def groups_twirl(modes, pref, ell, L, dE_tol=None):
    """Product twirl T_k = diag(exp(2 pi i k ell(p)/L)), k=0..L-1, ell additive single-particle
    integer labels injective (mod L) on the nonnull (Z[,shell]) classes.  Each k gives
    |F_k><F_k| = detGram |s_k><s_k| = detGram (Q (x) Q - sum sigma (x) sigma)/4 -> 3 groups."""
    M = len(modes)
    phi_p = np.array([W.azimuth(z) for z in modes])
    u = np.exp(1j * phi_p); one = np.ones(M, complex)
    gram = np.array([[np.vdot(u, u), np.vdot(u, one)], [np.vdot(one, u), np.vdot(one, one)]])
    det = float(np.linalg.det(gram).real)
    out = []
    for k in range(L):
        t = np.exp(2j * np.pi * k * ell / L)
        a, b = t * one, t * u
        e1 = a / np.linalg.norm(a)
        e2 = b - np.vdot(e1, b) * e1; e2 /= np.linalg.norm(e2)
        w = pref * det / L
        # g1 = (QQ - sz sz)/4 : diag in (e1,e2,...): +1/2 on (e1,e2),(e2,e1)
        R = complete_basis(e1, e2); phi = np.zeros((M, M)); phi[0, 1] = phi[1, 0] = 0.5 * w
        out.append((R, phi))
        # g2 = -sx sx/4 : basis e+- = (e1 +- e2)/sqrt2
        for (c1, c2) in [((1, 1), (1, -1)), ((1, 1j), (1, -1j))]:
            ep = (c1[0] * e1 + c1[1] * e2) / np.sqrt(2); em = (c2[0] * e1 + c2[1] * e2) / np.sqrt(2)
            R = complete_basis(ep, em); phi = np.zeros((M, M))
            phi[0, 0] = phi[1, 1] = -0.25 * w; phi[0, 1] = phi[1, 0] = 0.25 * w
            out.append((R, phi))
    return out, det

def ell_A(modes, a):
    return np.array([a[0] * z[0] + a[1] * z[1] for z in modes])
