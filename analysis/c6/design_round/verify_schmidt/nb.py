from sch import *

def ap1(psi, U, N):
    for ax in range(N):
        psi = np.moveaxis(np.tensordot(U, psi, axes=([1], [ax])), 0, ax)
    return psi

def ap2(psi, h, i, j, N, n):
    """apply (n^2 x n^2) operator (sparse or dense) to particles i,j"""
    x = np.moveaxis(psi, [i, j], [0, 1]); sh = x.shape
    y = (h @ x.reshape(n*n, -1)).reshape(sh)
    return np.moveaxis(y, [0, 1], [i, j])

def pair_h(G, M, mu):
    n = 3*M; S = np.zeros((9, 9))
    for a in range(3):
        for b in range(3): S[b*3+a, a*3+b] = 1
    Pis = (np.eye(9)+S)/2
    return sp.csr_matrix(2*mu*np.einsum('pqrs,abcd->apbqcrds', G.reshape(M,M,M,M), Pis.reshape(3,3,3,3)).reshape(n*n, n*n))

def Hact(psi, h1, h2, N, n):
    out = np.zeros_like(psi)
    for ax in range(N):
        out += np.moveaxis(np.tensordot(h1, psi, axes=([1], [ax])), 0, ax)
    for i, j in itertools.combinations(range(N), 2):
        out += ap2(psi, h2, i, j, N, n)
    return out

def exact(psi, h1, h2, N, n, T, dt=0.05, k=30):
    """Lanczos expm, own."""
    nst = int(round(T/dt))
    for _ in range(nst):
        V = [psi/np.linalg.norm(psi)]; nrm = np.linalg.norm(psi); a = []; b = []
        for m in range(k):
            w = Hact(V[-1], h1, h2, N, n)
            a.append(np.vdot(V[-1], w).real); w = w - a[-1]*V[-1]
            if m > 0: w = w - b[-1]*V[-2]
            for v in V: w = w - np.vdot(v, w)*v   # full reorth
            bb = np.linalg.norm(w)
            if m == k-1 or bb < 1e-13: break
            b.append(bb); V.append(w/bb)
        Tm = np.diag(a) + np.diag(b[:len(a)-1], 1) + np.diag(b[:len(a)-1], -1)
        c = expm(-1j*dt*Tm)[:, 0]
        psi = nrm*sum(ci*v for ci, v in zip(c, V))
    return psi

def perm_sign(pm):
    return (-1)**sum(1 for a in range(len(pm)) for b in range(a+1, len(pm)) if pm[a] > pm[b])

def antisym(psi, N):
    out = np.zeros_like(psi)
    for pm in itertools.permutations(range(N)):
        out += perm_sign(pm)*np.transpose(psi, pm)
    return out/math.factorial(N)

def leak2(psi, N):
    a = antisym(psi, N); return np.vdot(psi, psi).real - np.vdot(a, a).real, np.linalg.norm(psi - a)**2

def group_step(psi, R, Phi, c, dt, N, M):
    n = 3*M; Rf = np.kron(np.eye(3), R)
    psi = ap1(psi, Rf.conj().T, N)
    ph = np.zeros((M,)*N)
    for i, j in itertools.combinations(range(N), 2):
        sh = [1]*N; sh[i] = M; sh[j] = M
        ph = ph + Phi.reshape(sh)
    ph = np.exp(-1j*dt*c*ph)
    x = psi.reshape(sum([[3, M] for _ in range(N)], []))
    x = x*ph.reshape(sum([[1, M] for _ in range(N)], []))
    return ap1(x.reshape((n,)*N), Rf, N)
