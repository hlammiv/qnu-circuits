"""Treatment (B): are the (Z, energy-class) labels level sets of an ADDITIVE single-particle
function (needed for an exact product twirl)?  Then: smallest cyclic twirl (number of x points)."""
from common import *
from sympy import factorint
import itertools

def sqfree_coords(modes):
    """|p| = a * sqrt(s), s squarefree -> coordinate vector over the set of s."""
    out = []
    for z in modes:
        n2 = z[0]**2 + z[1]**2
        a, s = 1, 1
        for pr, e in factorint(n2).items():
            a *= pr**(e//2); s *= pr**(e % 2)
        out.append((s, a))
    S = sorted({s for s, _ in out})
    C = np.zeros((len(modes), len(S)), int)
    for i, (s, a) in enumerate(out): C[i, S.index(s)] = a
    return S, C

def nz_pairs(modes, dE):
    M = len(modes); midx = {tuple(z): i for i, z in enumerate(modes)}
    cls = []
    for b, ci, c in HM.selected_classes(modes, dE, W.EQ_TOL):
        pr = [(midx[b.pairs[i][0]], midx[b.pairs[i][1]]) for i in c if abs(b.fvals[i]) > 1e-9]
        if pr: cls.append((b.Z, pr))
    return cls

rng = np.random.default_rng(1)
import sys
sets = [(1, False), (2, False), (3, True), (3, False), (5, True)] if len(sys.argv)<2 else [(3, False), (5, True)]
for zmax, flux in sets:
    modes = grid.modes(zmax, flux=flux); M = len(modes)
    S, C = sqfree_coords(modes)
    for dE in ([0.0, 0.1, 0.3, 1.0, None] if M<20 else [0.0, 0.1, 0.3, None]):
        cls = nz_pairs(modes, dE)
        # linear constraints g(p)+g(q)-g(p0)-g(q0)=0 inside a class
        rows = []
        for Z, pr in cls:
            p0, q0 = pr[0]
            for p, q in pr[1:]:
                r = np.zeros(M); r[p] += 1; r[q] += 1; r[p0] -= 1; r[q0] -= 1
                if np.any(r): rows.append(r)
        A = np.array(rows) if rows else np.zeros((0, M))
        # null space
        if len(A):
            u, s, vt = np.linalg.svd(A); rk = int((s > 1e-9).sum()); N_ = vt[rk:].T
        else:
            N_ = np.eye(M)
        # generic g in nullspace (linear functions a.p always included)
        g = N_ @ rng.normal(size=N_.shape[1])
        vals = {}
        ok = True
        for k, (Z, pr) in enumerate(cls):
            p, q = pr[0]; key = (Z, round(g[p] + g[q], 7))
            if key in vals: ok = False
            vals[key] = k
        print(f"M={M} dE={dE}: nonnull classes={len(cls)}  additive-separable={ok}  (nullspace dim {N_.shape[1]})")
        if ok and dE is not None:
            # integer labels: Z (2 comps) + sqfree coords; search small projection l = a.Z + b.c
            lab = []
            for Z, pr in cls:
                p, q = pr[0]; lab.append(np.r_[Z, C[p] + C[q]])
            lab = np.array(lab)
            # check sqfree coords are constant within classes (true for dE=0 only)
            const = all(len({tuple(np.r_[Z, C[p] + C[q]]) for p, q in pr}) == 1 for Z, pr in cls)
            if not const:
                print("   (classes not level sets of the sqrt-coordinates; skip integer search)"); continue
            spread_box = np.prod(lab.max(0) - lab.min(0) + 1)
            best = None
            rngc = range(-12, 13)
            nd = lab.shape[1]
            R = 15 if M < 20 else 60
            for trial in range(20000 if M<20 else 6000):
                a = rng.integers(-R, R+1, size=nd)
                l = lab @ a
                if len(set(l)) < len(l): continue
                sp_ = l.max() - l.min() + 1
                # cyclic group Z_L: injective mod L for L>=spread; try smaller L
                for L in range(len(l), sp_ + 1):
                    if len(set(l % L)) == len(l):
                        if best is None or L < best[0]: best = (L, a.copy())
                        break
            print(f"   integer labels dims={nd} (Z + sqrt{S}); product box={spread_box}; "
                  f"best cyclic twirl L={best[0]} with coeffs {best[1]} (lower bound = {len(cls)})")
