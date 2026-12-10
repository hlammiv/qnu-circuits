"""Smallest cyclic group Z_L with an additive character labelling l(p)=a.(p, sqrtcoords(p)) mod L
that is injective on the nonnull (Z[,shell]) labels -> number of twirl points (exact twirl)."""
import sys; sys.argv=['x']
exec(open('additive.py').read().split("rng = np.random")[0])
rng = np.random.default_rng(0)
def min_L(lab, tries=4000, Lmax=None):
    n = len(lab)
    for L in range(n, Lmax or 20*n):
        A = rng.integers(0, L, size=(tries, lab.shape[1]))
        V = (A @ lab.T) % L
        V.sort(axis=1)
        ok = np.all(np.diff(V, axis=1) > 0, axis=1)
        if ok.any(): return L, A[np.argmax(ok)]
    return None
for zmax, flux in [(1, False), (2, False), (3, True), (3, False), (5, True)]:
    modes = grid.modes(zmax, flux=flux); M = len(modes); S, C = sqfree_coords(modes)
    for dE in [None, 0.0]:
        cls = nz_pairs(modes, dE)
        if dE is None: lab = np.array([Z for Z, pr in cls])
        else: lab = np.array([np.r_[Z, C[pr[0][0]] + C[pr[0][1]]] for Z, pr in cls])
        box = int(np.prod(lab.max(0) - lab.min(0) + 1))
        r = min_L(lab, tries=3000 if M > 20 else 20000)
        print(f"M={M} {'A' if dE is None else 'B(dE=0)'}: labels={len(lab)} product-box={box} min cyclic L={r[0]} a={r[1]}", flush=True)
