# E7: leading (dt^2) leak of the first-order product for ALL 720 pair orderings, N=4;
# also check that the second-order generator has zero in-space part for every ordering.
from lib import *
modes = [(1,-1),(1,0),(1,1),(2,0)]
m = Model(modes, HM.Params(mu=0.1), 4, kin=False)
rng = np.random.default_rng(11)
Vs = np.stack([rand_antisym(m, rng) for _ in range(3)], axis=-1)
pr = m.pairs; H2 = m.H2s
h = {p: m.app2(H2, Vs, *p) for p in pr}
C = {}
for a in pr:
    for b in pr:
        if a < b: C[(a, b)] = m.app2(H2, h[b], *a) - m.app2(H2, h[a], *b)
L = []; I = []
for order in itertools.permutations(range(6)):
    ps = [pr[k] for k in order]
    tot = 0
    for x in range(6):
        for y in range(x+1, 6):
            a, b = ps[x], ps[y]
            tot = tot + (C[(a, b)] if a < b else -C[(b, a)])
    A = m.antisym(tot)
    L.append(0.5*np.linalg.norm(tot - A)); I.append(0.5*np.linalg.norm(A))
L = np.array(L); I = np.array(I)
print('N=4 first-order dt^2 leak coefficient over 720 orderings: min %.4e max %.4e  distinct values %d' % (L.min(), L.max(), len(np.unique(np.round(L, 10)))))
print('max in-space part of dt^2 generator over orderings: %.2e' % I.max())
