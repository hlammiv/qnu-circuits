# E2: which commutators leak; Z-resolved; irreps of leak (N=3); in-space part
from lib import *
modes = grid.modes(3, True)[:5]
P = HM.Params(mu=0.1)
m = Model(modes, P, 3)
Q = antisym_basis(m); k = Q.shape[-1]; D = m.n**3
print('modes', modes, 'antisym dim', k)
def nrm(X):  # spectral norm of (D,k) block
    X = X.reshape(D, k); return np.sqrt(max(np.linalg.eigvalsh(X.conj().T@X).max(), 0))
def split(X):
    A = m.antisym(X); return nrm(X-A), nrm(A)
hp = {p: m.hpair(Q, *p) for p in m.pairs}
def comm(Ha, pa, Hb, pb, X):
    return m.app2(Ha, m.app2(Hb, X, *pb), *pa) - m.app2(Hb, m.app2(Ha, X, *pa), *pb)
H2 = m.H2s
C = {}
for a in range(3):
    for b in range(a+1, 3):
        pa, pb = m.pairs[a], m.pairs[b]
        X = comm(H2, pa, H2, pb, Q); C[(pa,pb)] = X
        print(f'[h{pa},h{pb}]: leak-part {split(X)[0]:.4e}  in-space part {split(X)[1]:.4e}')
X2 = -0.5*sum(C.values())
print('BCH2 of first-order (int-int): leak', f'{split(X2)[0]:.4e}', 'in-space', f'{split(X2)[1]:.4e}')
# predicted first-order leak per step ~ dt^2 * ||leak(X2)||
print('predicted leak at dt=0.1:', 0.01*split(X2)[0])
# kinetic: [K, sum h] symmetric?
Kv = lambda X: sum(m.app1(m.h1, X, i) for i in range(3))
XK = sum(Kv(m.hpair(Q,*p)) - m.hpair(Kv(Q),*p) for p in m.pairs)
print('[K, sum_p h_p] leak part', f'{split(XK)[0]:.2e}', ' single [K,h12] leak part',
      f'{split(Kv(hp[(0,1)]) - m.hpair(Kv(Q),0,1))[0]:.3e}')
# irreps of leaked vectors
X = (X2 - m.antisym(X2))
w = irrep_weights(m, X); tot = sum(w.values()); print('irrep weights of BCH2 leak:', {a: round(b/tot, 12) for a, b in w.items()})
# Z-resolved
bl = [b for b in W.z_blocks(modes) if not b.null and b.lam > 1e-12]
Zs = [b.Z for b in bl]
HZ = {Z: HM.H_nunu(modes, P, blocks=[Z]).tocsr() for Z in Zs}
print('nonnull Z blocks', [(b.Z, b.size, round(b.lam,3)) for b in bl])
tab = np.zeros((len(Zs), len(Zs))); tin = np.zeros_like(tab)
for i, Z in enumerate(Zs):
    for j, Z2 in enumerate(Zs):
        X = comm(HZ[Z], (0,1), HZ[Z2], (0,2), Q)
        tab[i, j], tin[i, j] = split(X)
np.set_printoptions(precision=2, linewidth=200)
print('leak part of [h^Z_12, h^Z\'_13] (rows Z, cols Z\'):'); print(tab)
print('same-Z diag:', np.diag(tab)); print('max offdiag', (tab - np.diag(np.diag(tab))).max())
# share of total: leak from sum over same-Z only vs cross-Z
def leakX2(sel):
    tot = 0
    for a in range(3):
        for b in range(a+1, 3):
            pa, pb = m.pairs[a], m.pairs[b]
            for Z in Zs:
                for Z2 in Zs:
                    if sel(Z, Z2): tot = tot + comm(HZ[Z], pa, HZ[Z2], pb, Q)
    return split(-0.5*tot)[0]
print('BCH2 leak from same-Z commutators only:', f'{leakX2(lambda a,b: a==b):.4e}',
      ' cross-Z only:', f'{leakX2(lambda a,b: a!=b):.4e}')
