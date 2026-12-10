# E6: gauge freedom h'_ij = h_ij + P^S_ij X P^S_ij (X acts only on pair-SYMMETRIC states, invisible
# to the exact dynamics on fermions).  Can X cancel the O(dt^2) leak of the first-order product?
from lib import *
import sys
modes = grid.modes(2, True) if sys.argv[1] == 'M4' else grid.modes(3, True)[:5]
P = HM.Params(mu=0.1)
m = Model(modes, P, 3, kin=False)
n = m.n; M = m.M
rng = np.random.default_rng(5)
nv = int(sys.argv[2]) if len(sys.argv) > 2 else 12
Vs = np.stack([rand_antisym(m, rng) for _ in range(nv)], axis=-1)   # (n,n,n,nv)
# pair-symmetric basis per total pair momentum
Zof = {}
for s1 in range(n):
    for s2 in range(n):
        z = np.add(modes[s1 % M], modes[s2 % M]); Zof.setdefault(tuple(z), []).append((s1, s2))
basis = []   # list of (Zkey, vector of length n*n)
for Z, lst in Zof.items():
    seen = set()
    for (s1, s2) in lst:
        if (s2, s1) in seen or (s1, s2) in seen: continue
        seen.add((s1, s2)); v = np.zeros(n*n)
        v[s1*n+s2] += 1; v[s2*n+s1] += 1; v /= np.linalg.norm(v)
        basis.append((Z, v))
byZ = {}
for Z, v in basis: byZ.setdefault(Z, []).append(v)
print('pair-sym dim', len(basis), 'blocks', len(byZ), 'unknowns (complex)', sum(len(b)**2 for b in byZ.values()))
pr = m.pairs  # order (01),(02),(12)
H2 = m.H2s
h = {p: m.app2(H2, Vs, *p) for p in pr}
# baseline second-order generator S0 = sum_{a<b} [h_a, h_b] on Vs
def S_of(Xop):   # Xop: dense n^2 x n^2 or None
    hp = (lambda Y, p: m.app2(H2, Y, *p) + (m.app2(Xop, Y, *p) if Xop is not None else 0))
    tot = 0
    for a in range(3):
        for b in range(a+1, 3):
            pa, pb = pr[a], pr[b]
            tot = tot + hp(hp(Vs, pb), pa) - hp(hp(Vs, pa), pb)
    return tot
L0 = S_of(None); L0 = L0 - m.antisym(L0)
print('baseline leak of sum of ordered commutators (Frobenius over vectors):', np.linalg.norm(L0))
cols = []; keys = []
for Z, bl in byZ.items():
    B = np.array(bl)   # d x n^2
    for u in range(len(bl)):
        for v in range(len(bl)):
            E = np.outer(B[u], B[v])          # |b_u><b_v|
            # linear part: sum_{a<b} X_a h_b - X_b h_a
            tot = 0
            for a in range(3):
                for b in range(a+1, 3):
                    pa, pb = pr[a], pr[b]
                    tot = tot + m.app2(E, h[pb], *pa) - m.app2(E, h[pa], *pb)
            tot = tot - m.antisym(tot)
            cols.append(tot.ravel()); keys.append((Z, u, v))
A = np.array(cols).T
print('system', A.shape)
x, res, rk, sv = np.linalg.lstsq(A, -L0.ravel(), rcond=None)
r = np.linalg.norm(A @ x + L0.ravel())
print('rank', rk, 'residual leak after optimal X:', r, ' ratio', r/np.linalg.norm(L0))
np.save('e6_x.npy', x)
