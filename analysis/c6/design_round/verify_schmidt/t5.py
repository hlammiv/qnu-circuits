# universal additive-label test: is there ANY phase twirl T(x)T (T diagonal single-particle) that is
# constant on every nonnull class and separates distinct classes?  Characters of Z^M / R, R = relation lattice.
from ref import *
import sympy
for zmax, flux, dE in [(3, True, 0.3), (3, True, 1.0), (2, False, 1.0), (3, True, 0.1), (3, True, 0.0)]:
    modes = grid.modes(zmax, flux=flux); M = len(modes)
    G, nn = Gmom(modes, dE)
    def vec(i):
        v = [0]*M; v[i//M] += 1; v[i%M] += 1; return v
    # only pairs with nonzero F matter? A twirl must be constant on the support of P_c F; include pairs with F!=0
    F, _, _ = Fvec(modes)
    rel = []; reps = []
    for Z, ci, c in nn:
        cc = [i for i in c if abs(F[i]) > 1e-12]
        r0 = vec(cc[0]); reps.append(r0)
        for i in cc[1:]:
            rel.append([a-b for a, b in zip(vec(i), r0)])
    R = sympy.Matrix(rel).T if rel else sympy.zeros(M, 0)
    rankR = R.rank()
    merged = 0; mergedQ = 0
    # classes c1,c2 are inseparable iff reps diff in Z-span of R (check Q-span first)
    for a in range(len(reps)):
        for b in range(a+1, len(reps)):
            d = sympy.Matrix([x-y for x, y in zip(reps[a], reps[b])])
            if R.row_join(d).rank() == rankR:
                mergedQ += 1
    print(f"M={M} dE={dE} classes={len(nn)} rank(rel)={rankR} pairs of classes inseparable over Q: {mergedQ}", flush=True)
