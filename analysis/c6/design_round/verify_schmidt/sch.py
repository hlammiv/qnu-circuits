from ref import *
from fractions import Fraction
from scipy.linalg import expm, eigh

def sqfree(n):
    s, a = 1, 1; d = 2; m = n
    out = 1; sq = 1
    for d in range(2, int(math.isqrt(n))+1):
        while m % (d*d) == 0: m //= d*d; sq *= d
    return sq, m   # |p| = sq*sqrt(m)

def labvec(modes, energy):
    vs = []; basis = sorted({sqfree(z[0]**2+z[1]**2)[1] for z in modes})
    for z in modes:
        v = [z[0], z[1]]
        if energy:
            a, s = sqfree(z[0]**2+z[1]**2); v += [a if s == b else 0 for b in basis]
        vs.append(np.array(v))
    return vs

def additive_ok(modes, nonnull, vs):
    M = len(modes); sums = []
    for Z, ci, c in nonnull:
        S = {tuple(vs[i//M]+vs[i%M]) for i in c}
        if len(S) != 1: return False, 'class not constant'
        sums.append(S.pop())
    return len(set(sums)) == len(sums), sums

def find_cyclic(sums, ntries=20000, seed=1, Lmax=20000):
    rng = np.random.default_rng(seed); S = np.array(sums)
    for L in range(len(sums), Lmax):
        for _ in range(ntries if L < 200 else 2000):
            a = rng.integers(0, L, size=S.shape[1])
            if len(set((S @ a) % L)) == len(sums): return L, a
    return None

def twirl_groups(modes, vs, L, a, mu):
    """list of (R, Phi, coef) groups; O = coef * sum_{i<j} Phi(k_i,k_j) in basis R columns."""
    M = len(modes); F, u, one = Fvec(modes)
    l = np.array([int(v @ a) % L for v in vs])
    Wb, _ = np.linalg.qr(np.stack([one, u], 1))      # e1,e2 orthonormal basis of span(1,u)
    d = M*M - abs(u.sum())**2
    # complete to unitary
    Q, _ = np.linalg.qr(np.concatenate([Wb, np.random.default_rng(0).normal(size=(M, M-2))], 1))
    Q[:, :2] = Wb
    coef = 2*mu*d/L/4
    Pz = np.zeros((M, M)); Pz[0,0]=1; Pz[1,1]=-1; q = np.zeros(M); q[:2]=1
    z = np.diag(Pz)
    Phi1 = np.outer(q, q) - np.outer(z, z)
    Hd = np.eye(M, dtype=complex); Hd[:2,:2] = np.array([[1,1],[1,-1]])/np.sqrt(2)
    Sd = np.eye(M, dtype=complex); Sd[:2,:2] = np.array([[1,1],[1j,-1j]])/np.sqrt(2)
    xx = np.zeros(M); xx[0]=1; xx[1]=-1   # eigenvalues of sx in e+/e- ; sy in e+i/e-i
    out = []
    for k in range(L):
        T = np.diag(np.exp(2j*np.pi*k*l/L))
        R = T @ Q
        out.append((R, Phi1, coef))
        out.append((R @ Hd, -np.outer(xx, xx), coef))
        out.append((R @ Sd, -np.outer(xx, xx), coef))
    return out

def schmidt_groups(G, M, mu):
    # Hermitian orthonormal basis of MxM
    E = []
    for i in range(M):
        m = np.zeros((M,M), complex); m[i,i]=1; E.append(m)
    for i in range(M):
        for j in range(i+1, M):
            m = np.zeros((M,M), complex); m[i,j]=m[j,i]=1/np.sqrt(2); E.append(m)
            m = np.zeros((M,M), complex); m[i,j]=-1j/np.sqrt(2); m[j,i]=1j/np.sqrt(2); E.append(m)
    Gt = G.reshape(M,M,M,M)   # [p,q,r,s] = <pq|G|rs>
    # G = sum C_ab E_a (x) E_b ; C_ab = Tr[(E_a (x) E_b) G]
    Ea = np.array(E)
    C = np.einsum('arp,bsq,pqrs->ab', Ea, Ea, Gt)
    assert abs(C.imag).max() < 1e-10 and abs(C-C.T).max() < 1e-10
    w, V = eigh(C.real)
    out = []
    for c, v in zip(w, V.T):
        if abs(c) < 1e-10: continue
        B = np.einsum('a,aij->ij', v, Ea)
        b, R = eigh(B)
        out.append((R, np.outer(b, b), 2*mu*c))
    return out

def recon(groups, M):
    G = np.zeros((M*M, M*M), complex)
    for R, Phi, c in groups:
        D = np.diag(Phi.ravel()); RR = np.kron(R, R)
        G += c * RR @ D @ RR.conj().T
    return G
